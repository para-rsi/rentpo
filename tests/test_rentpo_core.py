"""Unit tests for RentPO core accounting, laws, objective, and repo hygiene."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rentpo import (
    DORY_4B_SPEC,
    INKLING_26B_MOE_SPEC,
    OURO_2_6B_SPEC,
    QWEN3_4B_SPEC,
    QWEN35_4B_SPEC,
    LawDepthRouter,
    RentPOConfig,
    SegmentCompositionLaw,
    TurnMetrics,
    clamped_schulman_k3_kl,
    compute_episode_cost,
    compute_group_advantages,
    compute_rentpo_utilities,
    effective_context_rent,
    group_token_mean_loss,
    loop_compute_toll,
    write_or_loop_horizon_boundary,
)


def test_horizon_weighted_kv_rent_vs_discard_and_uniform() -> None:
    # Early heavy turn vs late heavy turn: identical total thought tokens (1000)
    early_heavy = [TurnMetrics(800, 50, depth_r=2), TurnMetrics(100, 50, depth_r=2), TurnMetrics(100, 50, depth_r=2)]
    late_heavy = [TurnMetrics(100, 50, depth_r=2), TurnMetrics(100, 50, depth_r=2), TurnMetrics(800, 50, depth_r=2)]

    c_early = compute_episode_cost(early_heavy, DORY_4B_SPEC, retention_mode="preserve")
    c_late = compute_episode_cost(late_heavy, DORY_4B_SPEC, retention_mode="preserve")
    c_discard = compute_episode_cost(early_heavy, DORY_4B_SPEC, retention_mode="discard")

    # Identical total thoughts & identical uniform area (A2 ablation cannot distinguish them!)
    assert c_early.total_thought_tokens == c_late.total_thought_tokens == 1000
    assert c_early.uniform_thought_area == c_late.uniform_thought_area == pytest.approx(1000.0)
    # Horizon-weighted KV rent sharply penalizes early bloat (800*2 + 100*1 = 1700 vs 100*2 + 100*1 = 300)
    assert c_early.horizon_thought_area == pytest.approx(1700.0)
    assert c_late.horizon_thought_area == pytest.approx(300.0)
    assert c_early.effective_kv_mib_turns > c_late.effective_kv_mib_turns
    # Discard incurs zero thought horizon area
    assert c_discard.horizon_thought_area == 0.0


def test_last_loop_caching_invariance_and_loop_toll() -> None:
    # Under last-loop caching, persistent KV rent does NOT scale with r=1/2/4
    rent_r1 = effective_context_rent(1000, 5, DORY_4B_SPEC, depth_r=1)
    rent_r2 = effective_context_rent(1000, 5, DORY_4B_SPEC, depth_r=2)
    rent_r4 = effective_context_rent(1000, 5, DORY_4B_SPEC, depth_r=4)
    assert rent_r1 == pytest.approx(rent_r2) == pytest.approx(rent_r4)
    # Full-attention dense Qwen3-4B pays 4.5x more KV rent per token than Hybrid-GDN Qwen3.5-4B
    assert effective_context_rent(1000, 5, QWEN3_4B_SPEC) > 4.0 * effective_context_rent(1000, 5, QWEN35_4B_SPEC)

    # Loop compute toll strictly increases with r=1 -> 2 -> 4
    t1 = loop_compute_toll(1000, 1, DORY_4B_SPEC)
    t2 = loop_compute_toll(1000, 2, DORY_4B_SPEC)
    t4 = loop_compute_toll(1000, 4, DORY_4B_SPEC)
    assert t1 == 0.0
    assert 0.0 < t2 < t4

    # Cross-architecture KV cache laws: Ouro-2.6B (last-loop) is invariant in r,
    # whereas Inkling-26.4B MoE (per-pass / all_loops) scales linearly with r=1/3/5
    assert effective_context_rent(1000, 5, OURO_2_6B_SPEC, depth_r=4) == pytest.approx(
        effective_context_rent(1000, 5, OURO_2_6B_SPEC, depth_r=1)
    )
    assert effective_context_rent(1000, 5, INKLING_26B_MOE_SPEC, depth_r=5) == pytest.approx(
        5.0 * effective_context_rent(1000, 5, INKLING_26B_MOE_SPEC, depth_r=1)
    )


def test_write_or_loop_boundary_and_laws() -> None:
    h_star = write_or_loop_horizon_boundary(
        reuse_count_m=4.0,
        extra_loop_toll_per_tok=0.556,
        kv_rent_per_tok_per_turn=0.10,
        write_overhead_per_tok=0.224,
    )
    assert h_star == pytest.approx(20.0)
    assert write_or_loop_horizon_boundary(0.0, 0.5, 0.1, 0.2) == 0.0
    assert math.isinf(write_or_loop_horizon_boundary(1.0, 0.5, 0.0))

    law = SegmentCompositionLaw(alpha=0.2, beta_r=1.1, beta_b=0.8, gamma_k=0.9)
    p1 = law.predict_prob(depth_r=1, budget_b=4096, steps_k=16)
    p2 = law.predict_prob(depth_r=2, budget_b=4096, steps_k=16)
    p4 = law.predict_prob(depth_r=4, budget_b=4096, steps_k=16)
    assert 0.0 < p1 < p2 < p4 < 1.0


def test_dynamic_depth_router_fail_closed() -> None:
    router = LawDepthRouter(lambda_toll=0.05, min_utility_margin=0.01, fallback_depth=2)
    # Easy task where r=1 already matches r=2 -> selects r=1 (saves toll)
    assert router.select_depth({1: 0.95, 2: 0.96, 4: 0.96}) == 1
    # Medium task where r=2 gives big jump over r=1, r=4 marginal -> selects r=2
    assert router.select_depth({1: 0.45, 2: 0.72, 4: 0.73}) == 2
    # Hard compositional task where r=4 leaps well above toll -> selects r=4
    assert router.select_depth({1: 0.20, 2: 0.40, 4: 0.65}) == 4


def test_rentpo_objective_loo_zero_var_kl_and_zero_tool_gate() -> None:
    cfg = RentPOConfig(rho_rent=0.10, lambda_toll=0.05, beta_kl=0.04)

    # Zero-variance all-fail cohort MUST emit strictly zero gradient (prevents v3/v3.5 collapse)
    assert np.allclose(compute_group_advantages([0.0, 0.0, 0.0, 0.0], cfg), 0.0)

    # LOO advantages sum strictly to 0
    u = compute_rentpo_utilities(
        task_rewards=[1.0, 1.0, 0.0, 0.0],
        normalized_kv_rents=[0.2, 0.8, 0.3, 0.9],
        normalized_loop_tolls=[0.5, 0.5, 0.5, 0.5],
        cfg=cfg,
    )
    adv = compute_group_advantages(u, cfg)
    assert adv.sum() == pytest.approx(0.0, abs=1e-12)
    # Lower-rent winner beats higher-rent winner
    assert adv[0] > adv[1] > 0.0

    # Zero-tool clarification gate strictly penalizes spurious tool calls
    u_zt = compute_rentpo_utilities(
        task_rewards=[1.0, 1.0],
        normalized_kv_rents=[0.1, 0.1],
        normalized_loop_tolls=[0.0, 0.0],
        cfg=cfg,
        is_zero_tool_turn=[True, True],
        emitted_tool_call=[False, True],
    )
    assert u_zt[0] > 0.0 and u_zt[1] < 0.0

    # Clamped Schulman k3 KL is strictly non-negative and zero at equality
    lp = np.array([-1.0, -2.0, -0.5])
    assert np.allclose(clamped_schulman_k3_kl(lp, lp), 0.0)
    assert np.all(clamped_schulman_k3_kl(lp + 0.3, lp) > 0.0)
    assert np.all(clamped_schulman_k3_kl(lp - 0.3, lp) > 0.0)

    # group_token_mean_loss finite and well-behaved
    loss = group_token_mean_loss(
        logp_new=[lp, lp - 0.1],
        logp_old=[lp, lp],
        logp_ref=[lp, lp],
        advantages=[1.0, -1.0],
        cfg=cfg,
    )
    assert math.isfinite(loss)


def test_repo_hygiene_no_internal_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    forbidden = ("/mnt/disk4/zhangzhendong", "para-rsi.feishu", "gho_")
    for py in root.rglob("*.py"):
        if py.name == "test_rentpo_core.py":
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            assert pat not in text, f"Forbidden internal string {pat!r} found in {py}"
