"""RentPO: Tokens Pay Rent, Loops Pay a Toll.

Core library for horizon-aware KV rent accounting, per-loop compute toll pricing,
segment-composition & write-or-loop laws, and multi-turn RentPO RLVR training.
"""

from rentpo.accounting import (
    DORY_4B_SPEC,
    INKLING_26B_MOE_SPEC,
    OURO_2_6B_SPEC,
    QWEN3_4B_SPEC,
    QWEN35_4B_SPEC,
    QWEN35_9B_SPEC,
    ArchitectureKVSpec,
    EpisodeCostBreakdown,
    TurnMetrics,
    compute_episode_cost,
    effective_context_rent,
    loop_compute_toll,
)
from rentpo.laws import (
    LawDepthRouter,
    SegmentCompositionLaw,
    write_or_loop_horizon_boundary,
)
from rentpo.objective import (
    RentPOConfig,
    clamped_schulman_k3_kl,
    compute_group_advantages,
    compute_rentpo_utilities,
    group_token_mean_loss,
)

__version__ = "0.1.0"

__all__ = [
    "DORY_4B_SPEC",
    "INKLING_26B_MOE_SPEC",
    "OURO_2_6B_SPEC",
    "QWEN3_4B_SPEC",
    "QWEN35_4B_SPEC",
    "QWEN35_9B_SPEC",
    "ArchitectureKVSpec",
    "EpisodeCostBreakdown",
    "TurnMetrics",
    "compute_episode_cost",
    "effective_context_rent",
    "loop_compute_toll",
    "LawDepthRouter",
    "SegmentCompositionLaw",
    "write_or_loop_horizon_boundary",
    "RentPOConfig",
    "clamped_schulman_k3_kl",
    "compute_group_advantages",
    "compute_rentpo_utilities",
    "group_token_mean_loss",
]
