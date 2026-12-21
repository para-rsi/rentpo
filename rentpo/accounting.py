"""Horizon-aware KV context rent and per-loop compute toll accounting.

Implements the physical dual-currency cost model from:
  "Tokens Pay Rent, Loops Pay a Toll: Budget-Conditioned Compute Allocation
   for Long-Horizon Agents" (ICML 2027).

Key physical quantities:
  1. Persistent KV Context Rent:
       A_think = sum_{t=1}^{T} L_t * (T - t)          (under `preserve` mode)
     Weighted by architecture full-attention fraction `f_full` and per-token KV footprint
     (bytes/token), capturing memory residency and decode attention bandwidth over all
     remaining turns H_t = T - t.
  2. Transient Per-Loop Compute Toll:
     Under `last-loop` KV caching, increasing recurrent depth r_t from 1 -> 2 -> 4 adds
     per-token compute & KV-read bandwidth proportional to the shared-block pass count
     WITHOUT allocating extra persistent KV slots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence


@dataclass(frozen=True)
class ArchitectureKVSpec:
    """Hardware-grounded KV and recurrent-block specification for a backbone."""

    name: str
    params_b: float
    f_full: float
    kv_kib_per_tok: float
    is_looped: bool
    shared_layer_fraction: float = 0.0
    kv_cache_mode: Literal["last_loop", "all_loops", "dense"] = "dense"

    def compute_multiplier(self, depth_r: int) -> float:
        """Relative FLOPs/bandwidth multiplier at recurrent depth `r` (r=1 -> 1.0)."""
        if depth_r < 1:
            raise ValueError(f"depth_r must be >= 1, got {depth_r}")
        if not self.is_looped or depth_r == 1:
            return 1.0
        # Non-shared layers run once; shared core runs `depth_r` times.
        return (1.0 - self.shared_layer_fraction) + self.shared_layer_fraction * float(depth_r)

    def effective_kv_kib_per_tok(self, depth_r: int = 1) -> float:
        """Persistent KV footprint (KiB/token) after writing a token to context."""
        if self.kv_cache_mode == "all_loops" and self.is_looped:
            return self.kv_kib_per_tok * float(depth_r)
        # Under `last_loop` caching (and dense models), persistent KV does NOT scale with r.
        return self.kv_kib_per_tok


# Pre-registered paper architectures (exact hardware specs from H100 profiling)
DORY_4B_SPEC = ArchitectureKVSpec(
    name="Dory-4B (Hybrid-SWA Looped)",
    params_b=4.0,
    f_full=0.25,
    kv_kib_per_tok=36.0,
    is_looped=True,
    shared_layer_fraction=0.556,  # r=1 -> 1.00x, r=2 -> 1.556x, r=4 -> 2.667x
    kv_cache_mode="last_loop",
)

QWEN35_4B_SPEC = ArchitectureKVSpec(
    name="Qwen3.5-4B (Hybrid-GDN Dense)",
    params_b=4.0,
    f_full=0.25,
    kv_kib_per_tok=32.0,
    is_looped=False,
    kv_cache_mode="dense",
)

QWEN35_9B_SPEC = ArchitectureKVSpec(
    name="Qwen3.5-9B (Hybrid-GDN Dense)",
    params_b=9.0,
    f_full=0.25,
    kv_kib_per_tok=32.0,
    is_looped=False,
    kv_cache_mode="dense",
)

QWEN3_4B_SPEC = ArchitectureKVSpec(
    name="Qwen3-4B (Pure Full-Attention Dense)",
    params_b=4.0,
    f_full=1.00,
    kv_kib_per_tok=144.0,
    is_looped=False,
    kv_cache_mode="dense",
)

INKLING_26B_MOE_SPEC = ArchitectureKVSpec(
    name="Inkling-2-Mini (26.4B Looped MoE, per-pass KV)",
    params_b=26.4,
    f_full=1.00,
    kv_kib_per_tok=64.0,
    is_looped=True,
    shared_layer_fraction=0.50,  # r=1 -> 1.0x, r=3 -> 2.0x, r=5 -> 3.0x
    kv_cache_mode="all_loops",
)

OURO_2_6B_SPEC = ArchitectureKVSpec(
    name="Ouro-2.6B (Pure Full-Attention Looped, last-loop KV)",
    params_b=2.6,
    f_full=1.00,
    kv_kib_per_tok=96.0,
    is_looped=True,
    shared_layer_fraction=0.75,
    kv_cache_mode="last_loop",
)


@dataclass(frozen=True)
class TurnMetrics:
    """Observed token and depth telemetry for a single agent turn."""

    thought_tokens: int
    answer_tokens: int
    depth_r: int = 1


@dataclass(frozen=True)
class EpisodeCostBreakdown:
    """Exact dual-currency cost accounting for a multi-turn episode."""

    num_turns: int
    total_thought_tokens: int
    total_answer_tokens: int
    horizon_thought_area: float
    uniform_thought_area: float
    effective_kv_mib_turns: float
    total_compute_toll_tokens: float
    mean_depth_r: float


def effective_context_rent(
    thought_tokens: int,
    remaining_horizon: int,
    spec: ArchitectureKVSpec,
    depth_r: int = 1,
    retention_mode: Literal["preserve", "discard"] = "preserve",
) -> float:
    """Persistent KV rent (in MiB-turns) incurred by emitting `thought_tokens` with H turns left.

    Under `preserve`, written thinking tokens occupy KV cache for every remaining turn H = T - t.
    Under `discard`, thinking tokens are dropped after the current turn (zero cross-turn rent).
    """
    if thought_tokens < 0 or remaining_horizon < 0:
        raise ValueError("thought_tokens and remaining_horizon must be non-negative")
    if retention_mode == "discard" or remaining_horizon == 0:
        return 0.0
    kv_mib_per_tok = spec.effective_kv_kib_per_tok(depth_r) / 1024.0
    return float(thought_tokens) * float(remaining_horizon) * kv_mib_per_tok


def loop_compute_toll(
    generated_tokens: int,
    depth_r: int,
    spec: ArchitectureKVSpec,
) -> float:
    """Extra transient compute cost (in r=1 equivalent tokens) from looping at depth `r`."""
    if generated_tokens < 0:
        raise ValueError("generated_tokens must be non-negative")
    mult = spec.compute_multiplier(depth_r)
    return float(generated_tokens) * max(0.0, mult - 1.0)


def compute_episode_cost(
    turns: Sequence[TurnMetrics],
    spec: ArchitectureKVSpec,
    retention_mode: Literal["preserve", "discard"] = "preserve",
) -> EpisodeCostBreakdown:
    """Compute exact horizon-weighted KV rent and per-loop compute toll for an episode."""
    T = len(turns)
    if T == 0:
        return EpisodeCostBreakdown(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 1.0)

    total_th = 0
    total_ans = 0
    horizon_area = 0.0
    effective_kv_mib_turns = 0.0
    total_toll = 0.0
    depth_sum = 0

    for idx, turn in enumerate(turns):
        remaining_h = T - 1 - idx
        total_th += turn.thought_tokens
        total_ans += turn.answer_tokens
        depth_sum += turn.depth_r

        if retention_mode == "preserve":
            horizon_area += float(turn.thought_tokens * remaining_h)
            effective_kv_mib_turns += effective_context_rent(
                turn.thought_tokens, remaining_h, spec, depth_r=turn.depth_r, retention_mode="preserve"
            )
        # Answer tokens always persist across remaining turns in conversation history
        effective_kv_mib_turns += (
            float(turn.answer_tokens * remaining_h) * (spec.effective_kv_kib_per_tok(turn.depth_r) / 1024.0)
        )
        total_toll += loop_compute_toll(turn.thought_tokens + turn.answer_tokens, turn.depth_r, spec)

    # Mean horizon factor (T - 1) / 2 used by the flat uniform-penalty ablation (A2)
    uniform_area = float(total_th) * 0.5 * float(max(0, T - 1))

    return EpisodeCostBreakdown(
        num_turns=T,
        total_thought_tokens=total_th,
        total_answer_tokens=total_ans,
        horizon_thought_area=horizon_area,
        uniform_thought_area=uniform_area,
        effective_kv_mib_turns=effective_kv_mib_turns,
        total_compute_toll_tokens=total_toll,
        mean_depth_r=depth_sum / float(T),
    )
