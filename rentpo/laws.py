"""Segment-Composition Law (S3), Additive Baseline (A8), Write-or-Loop Rent Rule, and Router.

Exact mathematical implementation matching Paper Section 2 (Propositions 1 & 2,
Equations 2--4), Section 3.2 (Equation 5: S3 vs. A8), and Section 4.3:
  1. Segment-Composition Law (Prop. 1 / Eq. 2 & Eq. 5):
       k_max(r, b)  = (1 + b / s_c) * 2^((d_norm(r) - d_tilde_c) / a_tilde_c)
       A_{c,k}(r,b) = eps_c + (1 - eps_c) * sigmoid(beta_c * log2(k_max(r, b) / k))
     Equivalently in S3 log-odds form (with eps_c = 0, mu_c = 2^(1 / a_tilde_c)):
       logit P_c^S3(r, b; k) = alpha_{c,k} + beta_c * log(s_c + b)
                               + beta_c * (d_norm(r) - 1) * log(mu_c)
     Well-defined for ALL budgets b >= 0 (including b = 0) when s_c > 0.
     Closed-form loop worth (Eq. 3):
       lambda_c(r -> r'; b) = (s_c + b) * (mu_c^(d_norm(r') - d_norm(r)) - 1).
  2. Write-or-Loop Rent Rule (Def. 2, Prop. 2 / Eq. 4):
       C_W = ell_z * (g + rho * H)           [preserve; or (m + 1) * ell_z * g under discard]
       C_L = (m + 1) * c_d * Delta_r(k)      [recomputed across ALL m + 1 uses]
     Write is optimal iff C_W < C_L (or r_0 + Delta_r(k) > R), giving critical
     horizon H* and continuous-relaxation critical composition length log2 k*(H, m).
  3. 2-Parameter Physical-Law Depth Router with fail-closed fallback to r = 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Mapping, Sequence, Tuple


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normalized_effective_depth(
    depth_r: int | float,
    l_io: float = 32.0,
    l_core: float = 40.0,
    gamma: float = 1.0,
) -> float:
    """Normalized effective depth d_norm(r) = (L_io + L_core * r^gamma) / (L_io + L_core).

    Defaults match Dory-4B (`L_io = 32`, `L_core = 40`, `gamma = 1.0`):
      r=1 -> 1.0000, r=2 -> 1.5556 (112/72), r=4 -> 2.6667 (192/72).
    For Inkling-2-Mini (`L_io = 12`, `L_core = 12`, `gamma = 1.0`):
      r=1 -> 1.0, r=3 -> 2.0, r=5 -> 3.0.
    """
    if depth_r < 1:
        raise ValueError(f"depth_r must be >= 1, got {depth_r}")
    if l_io < 0.0 or l_core < 0.0 or (l_io + l_core) <= 0.0:
        raise ValueError("l_io + l_core must be strictly positive")
    if gamma <= 0.0:
        raise ValueError("gamma must be > 0")
    return (l_io + l_core * (float(depth_r) ** gamma)) / (l_io + l_core)


def write_or_loop_costs(
    remaining_horizon_h: float,
    reuse_count_m: float,
    extra_loop_toll_c_d: float,
    kv_rent_rho: float,
    write_overhead_g: float = 0.0,
    write_tokens_ell_z: float = 1.0,
    delta_r: float = 1.0,
    retention_mode: Literal["preserve", "discard"] = "preserve",
) -> Tuple[float, float]:
    """Return exact `(C_W, C_L)` from Proposition 2 (Section 2).

    Under `preserve`:
      C_W = ell_z * (g + rho * H)
      C_L = (m + 1) * c_d * delta_r    (recomputed on current turn + m future reuses)
    Under `discard` (Prediction P2c):
      C_W = (m + 1) * ell_z * g
      C_L = (m + 1) * c_d * delta_r
    """
    if remaining_horizon_h < 0.0 or reuse_count_m < 0.0:
        raise ValueError("remaining_horizon_h and reuse_count_m must be >= 0")
    if extra_loop_toll_c_d < 0.0 or kv_rent_rho < 0.0 or write_overhead_g < 0.0:
        raise ValueError("cost coefficients must be >= 0")
    if write_tokens_ell_z < 0.0 or delta_r < 0.0:
        raise ValueError("write_tokens_ell_z and delta_r must be >= 0")

    c_loop = (reuse_count_m + 1.0) * extra_loop_toll_c_d * delta_r
    if retention_mode == "discard":
        c_write = (reuse_count_m + 1.0) * write_tokens_ell_z * write_overhead_g
    else:
        c_write = write_tokens_ell_z * (write_overhead_g + kv_rent_rho * remaining_horizon_h)
    return c_write, c_loop


def write_or_loop_horizon_boundary(
    reuse_count_m: float,
    extra_loop_toll_per_tok: float,
    kv_rent_per_tok_per_turn: float,
    write_overhead_per_tok: float = 0.0,
    *,
    write_tokens_ell_z: float = 1.0,
    delta_r: float = 1.0,
) -> float:
    """Closed-form critical remaining horizon H* for Proposition 2 (Write iff H < H*).

    Comparing Write `C_W = ell_z * (g + rho * H)` against Loop `C_L = (m + 1) * c_d * delta_r`
    across ALL `m + 1` uses (current turn plus `m` future reuses, Definition 2):
        H* = max(0, ((m + 1) * c_d * delta_r - ell_z * g) / (ell_z * rho)).

    Returns:
        Non-negative critical horizon H*. Write is net-optimal iff H < H*.
    """
    if reuse_count_m < 0.0:
        raise ValueError("reuse_count_m must be >= 0")
    if extra_loop_toll_per_tok < 0.0 or kv_rent_per_tok_per_turn < 0.0 or write_overhead_per_tok < 0.0:
        raise ValueError("cost rates must be >= 0")
    if write_tokens_ell_z <= 0.0 or delta_r < 0.0:
        raise ValueError("write_tokens_ell_z must be > 0 and delta_r >= 0")

    numerator = (reuse_count_m + 1.0) * extra_loop_toll_per_tok * delta_r - write_tokens_ell_z * write_overhead_per_tok
    if kv_rent_per_tok_per_turn == 0.0:
        return math.inf if numerator > 0.0 else 0.0
    return max(0.0, numerator / (write_tokens_ell_z * kv_rent_per_tok_per_turn))


def write_or_loop_log2_k_star(
    remaining_horizon_h: float,
    reuse_count_m: float,
    *,
    a_tilde_c: float,
    d_tilde_c: float,
    delta_l: float,
    ell_z: float,
    write_overhead_g: float,
    kv_rent_rho: float,
    loop_toll_c_d: float,
    r_0: int = 1,
    r_max: int = 4,
    l_io: float = 32.0,
    l_core: float = 40.0,
    retention_mode: Literal["preserve", "discard"] = "preserve",
) -> float:
    """Exact continuous-relaxation critical composition length log2 k*(H, m) (Eq. 4).

    Under `preserve` (gamma = 1, delta_L = L_core / D(1)):
        log2 k*(H, m) = min(
            log2 k_cap,
            (1 / a_tilde_c) * [d_norm(r_0) - d_tilde_c + (delta_L * ell_z * (g + rho * H)) / ((m + 1) * c_d)]
        )
    Under `discard` (Prediction P2c), `(g + rho * H)` becomes `(m + 1) * g`, canceling
    `(m + 1)` and flattening `log2 k*` into a constant independent of both `H` and `m`.
    """
    if remaining_horizon_h < 0.0 or reuse_count_m < 0.0:
        raise ValueError("remaining_horizon_h and reuse_count_m must be >= 0")
    if a_tilde_c <= 0.0 or loop_toll_c_d <= 0.0:
        raise ValueError("a_tilde_c and loop_toll_c_d must be strictly positive")

    d_r0 = normalized_effective_depth(r_0, l_io=l_io, l_core=l_core, gamma=1.0)
    d_rmax = normalized_effective_depth(r_max, l_io=l_io, l_core=l_core, gamma=1.0)
    log2_k_cap = (d_rmax - d_tilde_c) / a_tilde_c

    if retention_mode == "discard":
        write_term = (delta_l * ell_z * write_overhead_g) / loop_toll_c_d
    else:
        write_term = (delta_l * ell_z * (write_overhead_g + kv_rent_rho * remaining_horizon_h)) / (
            (reuse_count_m + 1.0) * loop_toll_c_d
        )

    unclipped = (d_r0 - d_tilde_c + write_term) / a_tilde_c
    return min(log2_k_cap, unclipped)


@dataclass(frozen=True)
class SegmentCompositionLaw:
    """Exact Multiplicative Segment-Composition Law S3 (Proposition 1, Eq. 2, Eq. 3, Eq. 5).

    Models pass probability as:
        k_max(r, b)  = (1 + b / s_c) * mu_c^(d_norm(r) - d_tilde_c)
        A_{c,k}(r,b) = eps_c + (1 - eps_c) * sigmoid(beta_c * (log(s_c + b) - log(s_c)
                         + (d_norm(r) - d_tilde_c) * log(mu_c) - log(k)))

    Equivalently, absorbing `-beta_c * (log(s_c) + (d_tilde_c - 1)*log(mu_c) + log(k))` into
    `alpha_{c,k}` gives Equation (5) verbatim:
        logit P_c^S3(r, b; k) = alpha_{c,k} + beta_c * log(s_c + b)
                                + beta_c * (d_norm(r) - 1) * log(mu_c).

    Key structural properties verified in Section 2 & 3:
      - Defined cleanly at `budget_b = 0` (`s_c > 0` prevents log(0) singularity).
      - Strictly multiplicative depth-budget coupling (no ad-hoc `log(r) * log(b)` cross-term).
      - Closed-form loop worth Eq. (3): `lambda_c(r -> r'; b) = (s_c + b) * (mu_c^(d_norm(r') - d_norm(r)) - 1)`.
      - Knowledge invariance (A5): `mu_KR = 1.0` yields `lambda_KR = 0.0`.
    """

    s_c: float
    beta_c: float
    mu_c: float
    d_tilde_c: float = 1.0
    eps_c: float = 0.0
    l_io: float = 32.0
    l_core: float = 40.0
    gamma: float = 1.0

    def __post_init__(self) -> None:
        if self.s_c <= 0.0:
            raise ValueError(f"s_c must be > 0, got {self.s_c}")
        if self.mu_c <= 0.0:
            raise ValueError(f"mu_c must be > 0, got {self.mu_c}")
        if not (0.0 <= self.eps_c < 1.0):
            raise ValueError(f"eps_c must lie in [0, 1), got {self.eps_c}")

    @classmethod
    def from_prop1(
        cls,
        *,
        s_c: float,
        a_tilde_c: float,
        d_tilde_c: float,
        beta_c_log2: float,
        eps_c: float = 0.0,
        l_io: float = 32.0,
        l_core: float = 40.0,
        gamma: float = 1.0,
    ) -> SegmentCompositionLaw:
        """Construct directly from Proposition 1 `(a_tilde_c, d_tilde_c, beta_c_log2)` (Eq. 2)."""
        if a_tilde_c <= 0.0:
            raise ValueError("a_tilde_c must be > 0")
        mu_c = 2.0 ** (1.0 / a_tilde_c)
        # Convert log2 slope into natural-log slope: beta_log2 * log2(x) = (beta_log2 / ln 2) * ln(x)
        return cls(
            s_c=s_c,
            beta_c=beta_c_log2 / math.log(2.0),
            mu_c=mu_c,
            d_tilde_c=d_tilde_c,
            eps_c=eps_c,
            l_io=l_io,
            l_core=l_core,
            gamma=gamma,
        )

    def d_norm(self, depth_r: int | float) -> float:
        return normalized_effective_depth(depth_r, l_io=self.l_io, l_core=self.l_core, gamma=self.gamma)

    def k_max(self, depth_r: int | float, budget_b: float) -> float:
        """Maximum solvable composition length k_max(r, b) from Equation (2)."""
        if budget_b < 0.0:
            raise ValueError(f"budget_b must be >= 0, got {budget_b}")
        d_r = self.d_norm(depth_r)
        return (1.0 + float(budget_b) / self.s_c) * (self.mu_c ** (d_r - self.d_tilde_c))

    def predict_logit(self, depth_r: int | float, budget_b: float, steps_k: float, alpha_ck: float | None = None) -> float:
        """Evaluate Equation (2)/(5) log-odds at `(r, b, k)` (valid for all `budget_b >= 0`)."""
        if budget_b < 0.0:
            raise ValueError(f"budget_b must be >= 0, got {budget_b}")
        if steps_k <= 0.0:
            raise ValueError(f"steps_k must be > 0, got {steps_k}")
        d_r = self.d_norm(depth_r)
        if alpha_ck is not None:
            return alpha_ck + self.beta_c * math.log(self.s_c + float(budget_b)) + (
                self.beta_c * (d_r - 1.0) * math.log(self.mu_c)
            )
        return self.beta_c * math.log(self.k_max(depth_r, budget_b) / float(steps_k))

    def predict_prob(
        self,
        depth_r: int | float,
        budget_b: float,
        steps_k: float = 1.0,
        alpha_ck: float | None = None,
    ) -> float:
        """Evaluate Equation (2) pass probability `A_{c,k}(r, b) = eps_c + (1 - eps_c) * sigmoid(logit)`."""
        logit = self.predict_logit(depth_r=depth_r, budget_b=budget_b, steps_k=steps_k, alpha_ck=alpha_ck)
        return self.eps_c + (1.0 - self.eps_c) * _sigmoid(logit)

    def loop_worth(self, r: int | float, r_prime: int | float, budget_b: float) -> float:
        """Closed-form loop worth Eq. (3): `lambda_c(r -> r'; b) = (s_c + b) * (mu_c^(d_norm(r') - d_norm(r)) - 1)`."""
        if budget_b < 0.0:
            raise ValueError(f"budget_b must be >= 0, got {budget_b}")
        delta_d = self.d_norm(r_prime) - self.d_norm(r)
        return (self.s_c + float(budget_b)) * ((self.mu_c ** delta_d) - 1.0)


@dataclass(frozen=True)
class AdditiveLawA8:
    """Equal-parameter Additive competitor A8 from Section 3.2:

        logit P_c^A8(r, b; k) = alpha_{c,k} + beta_c * log(s_c + b + gamma_c * (d_norm(r) - 1)).
    """

    s_c: float
    beta_c: float
    gamma_c: float
    l_io: float = 32.0
    l_core: float = 40.0
    gamma: float = 1.0

    def __post_init__(self) -> None:
        if self.s_c <= 0.0:
            raise ValueError("s_c must be > 0")

    def predict_prob(self, depth_r: int | float, budget_b: float, alpha_ck: float) -> float:
        if budget_b < 0.0:
            raise ValueError(f"budget_b must be >= 0, got {budget_b}")
        d_r = normalized_effective_depth(depth_r, l_io=self.l_io, l_core=self.l_core, gamma=self.gamma)
        inner = self.s_c + float(budget_b) + self.gamma_c * (d_r - 1.0)
        if inner <= 0.0:
            raise ValueError(f"Non-positive additive argument {inner}")
        return _sigmoid(alpha_ck + self.beta_c * math.log(inner))


@dataclass(frozen=True)
class LawDepthRouter:
    """Two-parameter physical-law pre-prefill depth router with fail-closed r=2 fallback.

    Given per-depth predicted success probabilities `p_hat[r]` and normalized hardware
    depth multipliers `compute_mult[r] = d_norm(r)`, selects:
        r* = argmax_{r in depths} ( p_hat[r] - lambda_toll * (compute_mult[r] - 1.0) )
    If the margin over `fallback_depth` does not clear `min_utility_margin`, fails closed
    to `fallback_depth` (default r = 2, the empirically validated Pareto knee).
    """

    depths: Tuple[int, ...] = (1, 2, 4)
    compute_mult: Mapping[int, float] = None  # type: ignore[assignment]
    lambda_toll: float = 0.04
    min_utility_margin: float = 0.0
    fallback_depth: int = 2

    def __post_init__(self) -> None:
        if self.compute_mult is None:
            object.__setattr__(
                self,
                "compute_mult",
                {r: normalized_effective_depth(r, l_io=32.0, l_core=40.0) for r in self.depths},
            )

    def score_depths(self, p_hat: Mapping[int, float]) -> Dict[int, float]:
        return {
            r: float(p_hat[r]) - self.lambda_toll * (float(self.compute_mult[r]) - 1.0)
            for r in self.depths
            if r in p_hat
        }

    def select_depth(self, p_hat: Mapping[int, float]) -> int:
        scores = self.score_depths(p_hat)
        if not scores:
            return self.fallback_depth
        best_r = max(scores, key=lambda r: (scores[r], -r))
        if self.fallback_depth in scores:
            if scores[best_r] - scores[self.fallback_depth] < self.min_utility_margin:
                return self.fallback_depth
        return best_r

    def evaluate_pool(
        self,
        records: Sequence[Mapping[str, object]],
    ) -> Dict[str, float]:
        """Offline paired evaluation of the router on a multi-depth rollout pool."""
        if not records:
            return {"n": 0.0, "accuracy": 0.0, "avg_r": float(self.fallback_depth), "avg_compute_mult": 1.0}
        acc_sum = 0.0
        r_sum = 0.0
        comp_sum = 0.0
        util_sum = 0.0
        for rec in records:
            p_hat = rec["p_hat"]  # type: ignore[index]
            outcomes = rec["outcomes"]  # type: ignore[index]
            r = self.select_depth(p_hat)  # type: ignore[arg-type]
            y = float(outcomes[r])  # type: ignore[index]
            cm = float(self.compute_mult[r])
            acc_sum += y
            r_sum += float(r)
            comp_sum += cm
            util_sum += y - self.lambda_toll * (cm - 1.0)
        n = float(len(records))
        return {
            "n": n,
            "accuracy": acc_sum / n,
            "avg_r": r_sum / n,
            "avg_compute_mult": comp_sum / n,
            "net_utility": util_sum / n,
        }
