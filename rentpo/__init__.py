"""RentPO: Tokens Pay Rent, Loops Pay a Toll.

Core library for horizon-aware KV rent accounting, per-loop compute toll pricing,
segment-composition & write-or-loop laws (Propositions 1 & 2, Equations 2--5),
and exact multi-turn RentPO RLVR attribution and loss (Equations 6--8).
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
    AdditiveLawA8,
    LawDepthRouter,
    SegmentCompositionLaw,
    normalized_effective_depth,
    write_or_loop_costs,
    write_or_loop_horizon_boundary,
    write_or_loop_log2_k_star,
)
from rentpo.objective import (
    CalibratedRates,
    RentPOConfig,
    Step0Normalizers,
    TrajectoryAdvantageResult,
    TrajectoryRecord,
    TurnRecord,
    calibrate_step0_constants,
    clamped_schulman_k3_kl,
    compute_trajectory_physical_costs,
    compute_turn_level_advantages,
    eta_schedule,
    rentpo_policy_loss,
)

__version__ = "0.2.0"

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
    "AdditiveLawA8",
    "LawDepthRouter",
    "SegmentCompositionLaw",
    "normalized_effective_depth",
    "write_or_loop_costs",
    "write_or_loop_horizon_boundary",
    "write_or_loop_log2_k_star",
    "CalibratedRates",
    "RentPOConfig",
    "Step0Normalizers",
    "TrajectoryAdvantageResult",
    "TrajectoryRecord",
    "TurnRecord",
    "calibrate_step0_constants",
    "clamped_schulman_k3_kl",
    "compute_trajectory_physical_costs",
    "compute_turn_level_advantages",
    "eta_schedule",
    "rentpo_policy_loss",
]
