"""RentPO Multi-Turn RLVR Objective, Physical Attribution, and Fast-Replay Loss.

Exact mathematical reference implementation matching:
  - Paper Section 4.2, Equations (6)--(8), and Algorithm 1
  - Live Stage-1 DP-2 training code (`d087train/utility.py`, `d087train/update.py`,
    and `arms242.py`) that produced the frozen `Dory-4B-RentPO` (`T1@100`) checkpoint
  - Cross-architecture dense stabilizers (`beta_kl = 0.04` clamped Schulman k3 KL +
    zero-tool clarification gating) used in `B2-v2` (`Qwen3.5-4B`) and `Qwen3-4B`.

Parity checklist (Section 4.2 / Table 4):
  1. Single unified physical cost C_phys(tau; r) combining matched-prefill compute
     toll and horizon-weighted full/SWA KV rent, scaled by a single bounded scalar
     weight eta_cost(s) = 0.35 * min(s - 1, 24) / 24 (C_tilde = suffix_cost / (C + C0)).
  2. Strict success gating S(tau): failed trajectories pay ZERO rent and ZERO toll;
     all-fail cohorts (max R_task == 0) and length-truncated rollouts (hit_max_len)
     emit strictly zero advantage.
  3. Turn-level suffix return R_task,t - eta_cost * S(tau) * C_tilde_phys,t with
     zero-padded leave-one-out (LOO) group-relative advantages A_t(tau).
  4. Dr. GRPO fixed constant denominator: `max(n_active, min_active_floor) * L_const`
     (calibrated from Step-0 mean decode length, e.g., L_const = 415.1736 on T1).
  5. Token-level Truncated Importance Sampling (TIS, cap = 2.0) + asymmetric PPO
     clipping [0.8, 1.28] + dual-clip (3 * A_i for A_i < 0).
  6. beta_kl = 0.0 by default for looped Dory Stage-1 (and beta_kl = 0.04 preset
     with clamped [-5, 5] Schulman k3 KL for dense backbones).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import fmean, median
from typing import Any, Literal, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CalibratedRates:
    """Single-H100 hardware-calibrated physical cost rates (Section 4.3 / Table 4).

    Defaults are the exact frozen Step-0 calibration rates from `t1-123/driver/plan.json`
    for Dory-4B (`L_io = 32`, `L_core = 40`, `f_full = 0.25`).
    """

    alpha_pf: float = 0.07988314486057084
    rho_full: float = 0.0021192089870867787
    rho_swa: float = 0.0024132985139168443
    f_full: float = 0.25
    l_io: float = 32.0
    l_core: float = 40.0
    gamma: float = 1.0

    def __post_init__(self) -> None:
        for name in ("alpha_pf", "rho_full", "rho_swa"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid calibrated rate {name}={val!r}")
        if self.alpha_pf <= 0.0:
            raise ValueError("alpha_pf must be strictly positive")
        if not (0.0 <= self.f_full <= 1.0):
            raise ValueError(f"f_full must lie in [0, 1], got {self.f_full}")
        if self.l_io < 0.0 or self.l_core < 0.0 or (self.l_io + self.l_core) <= 0.0:
            raise ValueError("l_io + l_core must be strictly positive")

    def normalized_depth(self, depth_r: int) -> float:
        """Normalized effective depth d_norm(r) = (L_io + L_core * r^gamma) / (L_io + L_core)."""
        if depth_r < 1:
            raise ValueError(f"depth_r must be >= 1, got {depth_r}")
        return (self.l_io + self.l_core * (float(depth_r) ** self.gamma)) / (self.l_io + self.l_core)


@dataclass(frozen=True)
class Step0Normalizers:
    """Frozen Step-0 calibration constants `(C0, L_const)` (Section 4.2 / Table 4).

    Defaults are the exact measured Step-0 values from `t1-123` (144 draws, 73 successes).
    """

    c0: float = 1129.0961866215052
    l_const: float = 415.1736111111111

    def __post_init__(self) -> None:
        if not (math.isfinite(self.c0) and self.c0 > 0.0):
            raise ValueError(f"c0 must be finite and positive, got {self.c0}")
        if not (math.isfinite(self.l_const) and self.l_const > 0.0):
            raise ValueError(f"l_const must be finite and positive, got {self.l_const}")


@dataclass(frozen=True)
class RentPOConfig:
    """Hyperparameters matching Paper Section 4.2, Eq. (6)--(8), and Table 4.

    The default configuration reproduces Stage-1 Looped Dory (`T1@100`, `beta_kl = 0.0`).
    Use `RentPOConfig.dense_kl_anchored()` for the dense cross-architecture recipe
    (`B2-v2` Qwen3.5-4B / Qwen3-4B, `beta_kl = 0.04`).
    """

    alpha_prefix: float = 0.20
    eta_max: float = 0.35
    eta_warmup_steps: int = 24
    cost_only_on_success: bool = True
    zero_pad_shorter: bool = True
    tis_cap: float = 2.0
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.28
    dual_clip_c: float = 3.0
    beta_kl: float = 0.0
    kl_delta_clamp: float = 5.0
    min_active_floor: int = 48
    spurious_tool_penalty: float = 1.0
    allowed_depths: tuple[int, ...] = (1, 2, 4)

    def __post_init__(self) -> None:
        if not (0.0 <= self.alpha_prefix < 1.0):
            raise ValueError(f"alpha_prefix must be in [0, 1), got {self.alpha_prefix}")
        if not (0.0 <= self.eta_max < 1.0 - self.alpha_prefix):
            raise ValueError(
                f"eta_max ({self.eta_max}) must satisfy 0 <= eta_max < 1 - alpha_prefix ({1.0 - self.alpha_prefix})"
            )
        if self.eta_warmup_steps < 1:
            raise ValueError("eta_warmup_steps must be >= 1")
        if self.tis_cap < 1.0:
            raise ValueError("tis_cap must be >= 1.0")
        if self.dual_clip_c < 1.0:
            raise ValueError("dual_clip_c must be >= 1.0")
        if self.beta_kl < 0.0:
            raise ValueError("beta_kl must be >= 0.0")
        if self.min_active_floor < 1:
            raise ValueError("min_active_floor must be >= 1")

    @classmethod
    def dense_kl_anchored(cls) -> RentPOConfig:
        """Cross-architecture dense preset (`B2-v2` Qwen3.5-4B & Qwen3-4B)."""
        return cls(beta_kl=0.04, allowed_depths=(1,))


@dataclass(frozen=True)
class TurnRecord:
    """Single turn telemetry inside a rollout trajectory (matches `d087train/utility.py`)."""

    prefill_new: int
    decode: int
    thought: int
    keep: int
    window: int
    match: bool
    hit_max_len: bool = False
    is_zero_tool_turn: bool = False
    emitted_tool_call: bool = False


@dataclass(frozen=True)
class TrajectoryRecord:
    """Multi-turn rollout record inside a same-depth cohort G_{u,r}."""

    k: int
    r: int
    target_turns: int
    success: bool
    turns: tuple[TurnRecord, ...]
    uid: str | None = None


@dataclass(frozen=True)
class TrajectoryAdvantageResult:
    """Turn-level utility and LOO advantage breakdown for one trajectory."""

    k: int
    active: bool
    cost: float
    task: float
    turn_costs: tuple[float, ...]
    turn_credits: tuple[float, ...]
    returns: tuple[float, ...]
    advantages: tuple[float, ...]


CostMode = Literal["rentpo", "no_rent", "trajectory_scalar", "zero_price"]


def eta_schedule(step: int, cfg: RentPOConfig | None = None) -> float:
    """Linear warmup schedule `eta_cost(s) = eta_max * min(s - 1, warmup) / warmup`."""
    cfg = cfg or RentPOConfig()
    if type(step) is not int or step < 1:
        raise ValueError(f"step must be a positive int, got {step!r}")
    return cfg.eta_max * min(step - 1, cfg.eta_warmup_steps) / float(cfg.eta_warmup_steps)


def _coerce_trajectory(item: TrajectoryRecord | Mapping[str, Any]) -> TrajectoryRecord:
    if isinstance(item, TrajectoryRecord):
        return item
    turns = tuple(
        t
        if isinstance(t, TurnRecord)
        else TurnRecord(
            prefill_new=t["prefill_new"],
            decode=t["decode"],
            thought=t["thought"],
            keep=t["keep"],
            window=t["window"],
            match=t["match"],
            hit_max_len=t["hit_max_len"],
            is_zero_tool_turn=bool(t.get("is_zero_tool_turn", False)),
            emitted_tool_call=bool(t.get("emitted_tool_call", False)),
        )
        for t in item["turns"]
    )
    return TrajectoryRecord(
        k=item["k"],
        r=item["r"],
        target_turns=item["target_turns"],
        success=item["success"],
        turns=turns,
        uid=item.get("uid"),
    )


def compute_trajectory_physical_costs(
    item: TrajectoryRecord | Mapping[str, Any],
    rates: CalibratedRates | None = None,
    cfg: RentPOConfig | None = None,
    cost_mode: CostMode = "rentpo",
) -> tuple[bool, float, list[float], list[float]]:
    """Compute exact per-turn physical costs and prefix-monotone task credits (Eq. 6).

    Matches `d087train/utility.py::_trajectory` and `arms242.py::cost_transform`:
      - `rentpo` (T1): turn cost `d_norm(r)*(alpha_pf*p + n) + f_full*rho_full*keep + (1-f_full)*rho_swa*window`
      - `no_rent` (A1): sets `rho_full = rho_swa = 0` (loop toll only)
      - `trajectory_scalar` (A2): places total physical cost `C_phys` on the final turn
        `[0, ..., 0, C_phys]` so every turn receives the identical trajectory-level scalar
        cost penalty instead of causal turn-level suffix rent-to-go
      - `zero_price` (A0): computes physical telemetry unchanged; pricing weight eta = 0
    """
    rates = rates or CalibratedRates()
    cfg = cfg or RentPOConfig()
    traj = _coerce_trajectory(item)

    if type(traj.target_turns) is not int or not (0 < len(traj.turns) <= traj.target_turns):
        raise ValueError("bad turn count")
    if type(traj.r) is not int or traj.r not in cfg.allowed_depths:
        raise ValueError(f"unknown depth {traj.r!r}")
    if type(traj.success) is not bool:
        raise ValueError("invalid outcome")

    rho_full = 0.0 if cost_mode == "no_rent" else rates.rho_full
    rho_swa = 0.0 if cost_mode == "no_rent" else rates.rho_swa
    d_norm = rates.normalized_depth(traj.r)

    good = True
    valid = True
    costs: list[float] = []
    credits: list[float] = []
    n_turns = len(traj.turns)

    for i, turn in enumerate(traj.turns):
        vals = (turn.prefill_new, turn.decode, turn.thought, turn.keep, turn.window)
        if not all(type(v) is int and v >= 0 for v in vals):
            raise ValueError("invalid token count")
        if not (turn.thought <= turn.decode and turn.window <= turn.keep <= turn.thought * (n_turns - 1 - i)):
            raise ValueError("impossible retained history")
        if type(turn.hit_max_len) is not bool or type(turn.match) is not bool:
            raise ValueError("invalid termination or prefix flag")

        # keep and window already aggregate retained thought tokens over remaining turns.
        rent = rates.f_full * rho_full * turn.keep + (1.0 - rates.f_full) * rho_swa * turn.window
        toll = d_norm * (rates.alpha_pf * turn.prefill_new + turn.decode)
        costs.append(toll + rent)

        valid &= not turn.hit_max_len
        spurious = turn.is_zero_tool_turn and turn.emitted_tool_call
        good &= turn.match and valid and (not spurious)
        if spurious:
            credits.append(-cfg.spurious_tool_penalty)
        else:
            credits.append(cfg.alpha_prefix / float(traj.target_turns) if good else 0.0)

    if traj.success and not (good and n_turns == traj.target_turns):
        raise ValueError("invalid success")
    if traj.success:
        credits[-1] += 1.0 - cfg.alpha_prefix

    total_cost = math.fsum(costs)
    if not (math.isfinite(total_cost) and total_cost > 0.0):
        raise ValueError("invalid cost")

    if cost_mode == "trajectory_scalar":
        costs = [0.0] * (n_turns - 1) + [total_cost]

    return valid, total_cost, costs, credits


def calibrate_step0_constants(
    samples: Sequence[TrajectoryRecord | Mapping[str, Any]],
    rates: CalibratedRates | None = None,
    cfg: RentPOConfig | None = None,
) -> Step0Normalizers:
    """Calibrate frozen Step-0 `(C0, L_const)` from initial policy draws (`utility.py:calibrate`)."""
    rates = rates or CalibratedRates()
    cfg = cfg or RentPOConfig()
    successful_costs: list[float] = []
    lengths: list[int] = []
    for raw in samples:
        traj = _coerce_trajectory(raw)
        valid, cost, _, _ = compute_trajectory_physical_costs(traj, rates=rates, cfg=cfg)
        lengths.append(sum(t.decode for t in traj.turns))
        if valid and traj.success:
            successful_costs.append(cost)
    if not successful_costs or not lengths or fmean(lengths) <= 0.0:
        raise ValueError("Step 0 calibration lacks valid successes")
    return Step0Normalizers(c0=float(median(successful_costs)), l_const=float(fmean(lengths)))


def compute_turn_level_advantages(
    groups: Mapping[Any, Sequence[TrajectoryRecord | Mapping[str, Any]]],
    step: int,
    normalizers: Step0Normalizers | None = None,
    rates: CalibratedRates | None = None,
    cfg: RentPOConfig | None = None,
    cost_mode: CostMode = "rentpo",
) -> dict[Any, list[TrajectoryAdvantageResult]]:
    """Compute exact turn-level suffix utilities and zero-padded LOO advantages (Eq. 7).

    Invariants enforced verbatim from Section 4.2 & `d087train/utility.py`:
      - Bounded normalized cost: `suffix_cost / (C_phys + C0) in (0, 1)`.
      - Strict success gating (`cost_only_on_success=True`): failed rollouts pay 0 cost,
        guaranteeing every successful rollout (`U_0 > 1 - eta_max = 0.65`) strictly
        dominates every failed rollout (`U_0 <= alpha_prefix * (T-1)/T < 0.20`).
      - Truncated rollouts (`hit_max_len=True`) are masked out of `usable`.
      - All-fail cohorts (`max R_task <= 0`) emit strictly zero advantage.
      - When `cfg.zero_pad_shorter=True` (Eq. 7), shorter trajectories in `usable`
        contribute 0.0 at turns `t > T_{tau'}` so late-turn valid rollouts keep
        unbiased LOO credit. Setting `zero_pad_shorter=False` matches the
        `reached`-only subset variant in `d087train/utility.py`.
    """
    normalizers = normalizers or Step0Normalizers()
    rates = rates or CalibratedRates()
    cfg = cfg or RentPOConfig()
    eta = 0.0 if cost_mode == "zero_price" else eta_schedule(step, cfg)

    out: dict[Any, list[TrajectoryAdvantageResult]] = {}
    for key, raw_items in groups.items():
        items = [_coerce_trajectory(x) for x in raw_items]
        if len(items) < 2 or len({x.k for x in items}) != len(items):
            raise ValueError("incomplete or duplicate trajectories")
        if len({(x.r, x.target_turns, x.uid) for x in items}) != 1:
            raise ValueError("mixed prompts, depths or horizons")

        records: list[dict[str, Any]] = []
        usable: list[dict[str, Any]] = []
        for item in items:
            valid, cost, costs, credits = compute_trajectory_physical_costs(
                item, rates=rates, cfg=cfg, cost_mode=cost_mode
            )
            apply_cost = item.success or (not cfg.cost_only_on_success)
            rate = eta / (cost + normalizers.c0) if apply_cost else 0.0
            returns = [math.fsum(credits[i:]) - rate * math.fsum(costs[i:]) for i in range(len(costs))]
            row = {
                "k": item.k,
                "active": False,
                "cost": cost,
                "task": math.fsum(credits),
                "turn_costs": costs,
                "turn_credits": credits,
                "returns": returns,
                "advantages": [0.0] * len(costs),
            }
            records.append(row)
            if valid:
                usable.append(row)

        if len(usable) >= 2 and any(r["task"] > 0.0 for r in usable):
            target_turns = items[0].target_turns
            if cfg.zero_pad_shorter:
                n = len(usable)
                for i in range(target_turns):
                    reached = [r for r in usable if len(r["returns"]) > i]
                    if not reached:
                        break
                    summed = math.fsum(r["returns"][i] if len(r["returns"]) > i else 0.0 for r in usable)
                    for row in reached:
                        row["active"] = True
                        row["advantages"][i] = (n * row["returns"][i] - summed) / float(n - 1)
            else:
                for i in range(target_turns):
                    reached = [r for r in usable if len(r["returns"]) > i]
                    if len(reached) < 2:
                        break
                    n = len(reached)
                    summed = math.fsum(r["returns"][i] for r in reached)
                    for row in reached:
                        row["active"] = True
                        row["advantages"][i] = (n * row["returns"][i] - summed) / float(n - 1)

        out[key] = [
            TrajectoryAdvantageResult(
                k=r["k"],
                active=r["active"],
                cost=r["cost"],
                task=r["task"],
                turn_costs=tuple(r["turn_costs"]),
                turn_credits=tuple(r["turn_credits"]),
                returns=tuple(r["returns"]),
                advantages=tuple(r["advantages"]),
            )
            for r in records
        ]
    return out


def clamped_schulman_k3_kl(
    logp_policy: np.ndarray,
    logp_ref: np.ndarray,
    delta_clamp: float = 5.0,
) -> np.ndarray:
    """Non-negative, low-variance Schulman k3 KL estimator clamped for BF16 stability.

    Matches live dense trainers (`s2_b2v2_trainer_v3.py`, `s2_update.py`):
        delta = clip(logp_ref - logp_policy, -delta_clamp, +delta_clamp)
        k3    = expm1(delta) - delta >= 0
    Equals 0 iff logp_policy == logp_ref.
    """
    delta = np.asarray(logp_ref, dtype=np.float64) - np.asarray(logp_policy, dtype=np.float64)
    clamped = np.clip(delta, -delta_clamp, delta_clamp)
    k3 = np.expm1(clamped) - clamped
    return np.maximum(k3, 0.0)


def rentpo_policy_loss(
    logp_new: Sequence[np.ndarray],
    logp_old: Sequence[np.ndarray],
    logp_vllm: Sequence[np.ndarray],
    turn_advantages: Sequence[float | np.ndarray],
    l_const: float,
    *,
    logp_ref: Sequence[np.ndarray] | None = None,
    cfg: RentPOConfig | None = None,
    min_active_floor: int | None = None,
) -> tuple[float, dict[str, float]]:
    """Exact RentPO TIS + Dual-Clip PPO + Dr. GRPO L_const loss (Eq. 8 / `update.py:policy_loss`).

    Args:
        logp_new: Per-turn (or per-segment) current actor token log-probs.
        logp_old: Behavior replay actor token log-probs (detached snapshot).
        logp_vllm: Online rollout engine (`vLLM`) token log-probs for TIS correction.
        turn_advantages: Per-turn scalar advantage `A_t(tau)` or per-token advantage array.
        l_const: Frozen Step-0 constant decode-length normalizer `L_const` (Dr. GRPO).
        logp_ref: Optional reference model token log-probs (used only when `cfg.beta_kl > 0`).
        cfg: RentPO hyperparameters (`beta_kl = 0.0` default for looped Dory).
        min_active_floor: Overrides `cfg.min_active_floor` (defaults to `len(active)` if set to 1).

    Returns:
        `(loss, metrics)` where `loss = -(sum_i sg(omega_i) * s_i^dual) / scale` (+ optional KL),
        with `scale = max(n_active, floor) * l_const`.
    """
    cfg = cfg or RentPOConfig()
    if not (math.isfinite(l_const) and l_const > 0.0):
        raise ValueError(f"l_const must be finite and positive, got {l_const}")
    n_segments = len(turn_advantages)
    if not (len(logp_new) == len(logp_old) == len(logp_vllm) == n_segments):
        raise ValueError("logp_new, logp_old, logp_vllm, and turn_advantages must have identical length")
    if cfg.beta_kl > 0.0 and (logp_ref is None or len(logp_ref) != n_segments):
        raise ValueError("logp_ref with matching length is required when beta_kl > 0")

    floor = cfg.min_active_floor if min_active_floor is None else min_active_floor
    if floor < 1:
        raise ValueError("min_active_floor must be >= 1")

    active_count = 0
    total_tokens = 0
    total_pg_num = 0.0
    total_kl_num = 0.0
    total_bkl = 0.0
    total_tis_clipped = 0
    total_tis_sum = 0.0
    total_tis_sq = 0.0
    log_tis_cap = math.log(cfg.tis_cap)

    for idx in range(n_segments):
        lp_n = np.asarray(logp_new[idx], dtype=np.float64)
        lp_o = np.asarray(logp_old[idx], dtype=np.float64)
        lp_v = np.asarray(logp_vllm[idx], dtype=np.float64)
        if lp_n.size == 0:
            continue
        if not (lp_n.shape == lp_o.shape == lp_v.shape):
            raise ValueError("Per-segment logp arrays must have identical shape")

        adv_arr = np.asarray(turn_advantages[idx], dtype=np.float64)
        if adv_arr.ndim == 0:
            adv_vec = np.full_like(lp_n, float(adv_arr))
        else:
            if adv_arr.shape != lp_n.shape:
                raise ValueError("Token-level advantage shape must match logp shape")
            adv_vec = adv_arr

        if np.any(adv_vec != 0.0):
            active_count += 1

        # Token-level Truncated Importance Sampling: omega_i = min(pi_old / pi_vllm, tis_cap)
        log_tis = lp_o - lp_v
        tis_weight = np.exp(np.minimum(log_tis, log_tis_cap))

        # Asymmetric PPO clip [1 - eps_low, 1 + eps_high] + Dual-Clip (3 * A_i for A_i < 0)
        ratio = np.exp(np.clip(lp_n - lp_o, -20.0, 20.0))
        clipped_ratio = np.clip(ratio, 1.0 - cfg.clip_eps_low, 1.0 + cfg.clip_eps_high)
        surr = np.minimum(ratio * adv_vec, clipped_ratio * adv_vec)
        surr = np.where(adv_vec < 0.0, np.maximum(surr, cfg.dual_clip_c * adv_vec), surr)

        total_pg_num += float(np.sum(tis_weight * surr))
        total_tokens += int(lp_n.size)
        total_bkl += float(np.sum(np.expm1(log_tis) - log_tis))
        total_tis_clipped += int(np.sum(log_tis > log_tis_cap))
        total_tis_sum += float(np.sum(tis_weight))
        total_tis_sq += float(np.sum(tis_weight * tis_weight))

        if cfg.beta_kl > 0.0 and logp_ref is not None:
            lp_r = np.asarray(logp_ref[idx], dtype=np.float64)
            kl = clamped_schulman_k3_kl(lp_n, lp_r, delta_clamp=cfg.kl_delta_clamp)
            total_kl_num += float(np.sum(kl))

    if total_tokens == 0:
        return 0.0, {
            "tokens": 0.0,
            "active_segments": 0.0,
            "scale": float(floor) * l_const,
            "behavior_kl": 0.0,
            "tis_clip_frac": 0.0,
            "tis_ess_ratio": 0.0,
            "ref_kl_mean": 0.0,
        }

    scale = float(max(active_count, floor)) * l_const
    loss = (-total_pg_num + cfg.beta_kl * total_kl_num) / scale
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite RentPO policy loss")

    ess = (total_tis_sum * total_tis_sum) / total_tis_sq if total_tis_sq > 0.0 else 0.0
    metrics = {
        "tokens": float(total_tokens),
        "active_segments": float(active_count),
        "scale": scale,
        "behavior_kl": total_bkl / float(total_tokens),
        "tis_clip_frac": float(total_tis_clipped) / float(total_tokens),
        "tis_ess_ratio": ess / float(total_tokens),
        "ref_kl_mean": total_kl_num / float(total_tokens) if cfg.beta_kl > 0.0 else 0.0,
    }
    return float(loss), metrics
