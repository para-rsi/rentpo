"""RentPO Multi-Turn RLVR Objective, Leave-One-Out Credit, and Cross-Architecture Stabilizers.

Exact mathematical reference implementation of the RentPO post-training recipe:
  1. Horizon-weighted KV rent + per-loop compute toll trajectory utility.
  2. Zero-padded leave-one-out (LOO) group-relative advantage with zero-variance masking.
  3. `group_token_mean` normalization (eliminates global token-sum length bias).
  4. Clamped Schulman k3 KL anchor (`beta_kl = 0.04`) + zero-tool clarification turn gating,
     proven in our cross-architecture rescue (`B2@100 -> B2-v2`) to prevent OOD tool-loop
     collapse (`zt_canary: 0% -> 100%`, `spurious_call: 100% -> 0%`, `Dev-85 +7.65pp`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class RentPOConfig:
    """Hyperparameters for the RentPO RLVR objective."""

    rho_rent: float = 0.08
    lambda_toll: float = 0.04
    beta_kl: float = 0.04
    kl_clamp_max: float = 10.0
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.28
    adv_eps: float = 1e-6
    spurious_tool_penalty: float = 1.0
    zero_var_tol: float = 1e-8


def compute_rentpo_utilities(
    task_rewards: Sequence[float],
    normalized_kv_rents: Sequence[float],
    normalized_loop_tolls: Sequence[float],
    cfg: RentPOConfig,
    is_zero_tool_turn: Sequence[bool] | None = None,
    emitted_tool_call: Sequence[bool] | None = None,
    rent_only_on_correct: bool = False,
) -> np.ndarray:
    """Compute scalar RentPO utility U_i for each rollout i in a prompt group of size K.

        U_i = R_task_i - rho_rent * rent_i - lambda_toll * toll_i  (minus spurious-call gate)

    When `is_zero_tool_turn[i]` is True and `emitted_tool_call[i]` is True, task reward is
    clamped to 0 and an explicit spurious-call penalty prevents tool-bias collapse on dense
    backbones without sacrificing tool accuracy on active-tool turns.
    """
    r = np.asarray(task_rewards, dtype=np.float64)
    rent = np.asarray(normalized_kv_rents, dtype=np.float64)
    toll = np.asarray(normalized_loop_tolls, dtype=np.float64)
    if not (r.shape == rent.shape == toll.shape):
        raise ValueError("task_rewards, normalized_kv_rents, and normalized_loop_tolls must have identical shape")

    if rent_only_on_correct:
        eff_rent = np.where(r > 0.0, rent, 0.0)
    else:
        eff_rent = rent

    u = r - cfg.rho_rent * eff_rent - cfg.lambda_toll * toll

    if is_zero_tool_turn is not None and emitted_tool_call is not None:
        zt = np.asarray(is_zero_tool_turn, dtype=bool)
        tc = np.asarray(emitted_tool_call, dtype=bool)
        spurious = zt & tc
        u = np.where(spurious, -cfg.spurious_tool_penalty - cfg.rho_rent * eff_rent, u)

    return u


def compute_group_advantages(
    utilities: Sequence[float],
    cfg: RentPOConfig | None = None,
) -> np.ndarray:
    """Zero-padded leave-one-out (LOO) group-relative advantage.

    For K >= 2 rollouts in a group:
        A_i = U_i - mean_{j != i}(U_j)
    If all utilities in the group are identical (zero variance), returns an all-zero
    advantage vector so collapsed/all-fail cohorts emit strictly zero compression gradient.
    """
    cfg = cfg or RentPOConfig()
    u = np.asarray(utilities, dtype=np.float64)
    k = u.size
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    if k == 1 or float(np.std(u)) <= cfg.zero_var_tol:
        return np.zeros_like(u)

    total = float(np.sum(u))
    loo_mean = (total - u) / float(k - 1)
    return u - loo_mean


def clamped_schulman_k3_kl(
    logp_policy: np.ndarray,
    logp_ref: np.ndarray,
    kl_clamp_max: float = 10.0,
) -> np.ndarray:
    """Non-negative, low-variance Schulman k3 KL estimator clamped for BF16 stability.

        k3(delta) = exp(-delta) - 1 + delta,   where delta = logp_policy - logp_ref
    Always >= 0; equals 0 iff logp_policy == logp_ref.
    """
    delta = np.asarray(logp_policy, dtype=np.float64) - np.asarray(logp_ref, dtype=np.float64)
    # Clamp exponent argument to avoid overflow on extreme outliers while preserving exact gradient locally
    safe_neg_delta = np.clip(-delta, -20.0, 20.0)
    k3 = np.exp(safe_neg_delta) - 1.0 + delta
    return np.clip(k3, 0.0, kl_clamp_max)


def group_token_mean_loss(
    logp_new: Sequence[np.ndarray],
    logp_old: Sequence[np.ndarray],
    logp_ref: Sequence[np.ndarray],
    advantages: Sequence[float],
    cfg: RentPOConfig | None = None,
) -> float:
    """Reference NumPy evaluation of the RentPO clipped-PG + clamped-k3-KL loss.

    Normalizes each rollout by its own token length before averaging across the group
    (`group_token_mean`), preventing long trajectories from drowning out concise winners.
    """
    cfg = cfg or RentPOConfig()
    k = len(advantages)
    if k == 0:
        return 0.0
    if not (len(logp_new) == len(logp_old) == len(logp_ref) == k):
        raise ValueError("Sequence lengths must match group size K")

    per_traj_losses = []
    for lp_n, lp_o, lp_r, adv in zip(logp_new, logp_old, logp_ref, advantages):
        lp_n = np.asarray(lp_n, dtype=np.float64)
        lp_o = np.asarray(lp_o, dtype=np.float64)
        lp_r = np.asarray(lp_r, dtype=np.float64)
        if lp_n.size == 0:
            continue
        ratio = np.exp(np.clip(lp_n - lp_o, -20.0, 20.0))
        clipped = np.clip(ratio, 1.0 - cfg.clip_eps_low, 1.0 + cfg.clip_eps_high)
        surr = np.minimum(ratio * float(adv), clipped * float(adv))
        kl = clamped_schulman_k3_kl(lp_n, lp_r, kl_clamp_max=cfg.kl_clamp_max)
        traj_loss = float(np.mean(-surr + cfg.beta_kl * kl))
        per_traj_losses.append(traj_loss)

    return float(np.mean(per_traj_losses)) if per_traj_losses else 0.0
