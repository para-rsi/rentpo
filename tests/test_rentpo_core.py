"""Unit tests for RentPO core accounting, laws (Eq. 2-5), objective (Eq. 6-8), and repo hygiene.

Includes exact numerical parity tests ported from the live Stage-1 training verifier
(`d087train/test_utility.py` and `arms242.py`) alongside Proposition 1/2 invariants.
"""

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
    AdditiveLawA8,
    CalibratedRates,
    LawDepthRouter,
    RentPOConfig,
    SegmentCompositionLaw,
    Step0Normalizers,
    TrajectoryRecord,
    TurnMetrics,
    TurnRecord,
    calibrate_step0_constants,
    clamped_schulman_k3_kl,
    compute_episode_cost,
    compute_trajectory_physical_costs,
    compute_turn_level_advantages,
    effective_context_rent,
    eta_schedule,
    loop_compute_toll,
    normalized_effective_depth,
    rentpo_policy_loss,
    write_or_loop_costs,
    write_or_loop_horizon_boundary,
    write_or_loop_log2_k_star,
)


def _make_row(
    k: int,
    decode: int = 32,
    ok: bool = True,
    match: bool = True,
    hit: bool = False,
    r: int = 1,
) -> TrajectoryRecord:
    return TrajectoryRecord(
        k=k,
        r=r,
        target_turns=1,
        success=ok,
        turns=(
            TurnRecord(
                prefill_new=100,
                decode=decode,
                thought=10,
                keep=0,
                window=0,
                match=match,
                hit_max_len=hit,
            ),
        ),
    )


def test_horizon_weighted_kv_rent_vs_discard_and_uniform() -> None:
    early_heavy = [TurnMetrics(800, 50, depth_r=2), TurnMetrics(100, 50, depth_r=2), TurnMetrics(100, 50, depth_r=2)]
    late_heavy = [TurnMetrics(100, 50, depth_r=2), TurnMetrics(100, 50, depth_r=2), TurnMetrics(800, 50, depth_r=2)]

    c_early = compute_episode_cost(early_heavy, DORY_4B_SPEC, retention_mode="preserve")
    c_late = compute_episode_cost(late_heavy, DORY_4B_SPEC, retention_mode="preserve")
    c_discard = compute_episode_cost(early_heavy, DORY_4B_SPEC, retention_mode="discard")

    assert c_early.total_thought_tokens == c_late.total_thought_tokens == 1000
    assert c_early.horizon_thought_area == pytest.approx(1700.0)
    assert c_late.horizon_thought_area == pytest.approx(300.0)
    assert c_early.effective_kv_mib_turns > c_late.effective_kv_mib_turns
    assert c_discard.horizon_thought_area == 0.0


def test_last_loop_caching_invariance_and_loop_toll() -> None:
    rent_r1 = effective_context_rent(1000, 5, DORY_4B_SPEC, depth_r=1)
    rent_r2 = effective_context_rent(1000, 5, DORY_4B_SPEC, depth_r=2)
    rent_r4 = effective_context_rent(1000, 5, DORY_4B_SPEC, depth_r=4)
    assert rent_r1 == pytest.approx(rent_r2) == pytest.approx(rent_r4)
    assert effective_context_rent(1000, 5, QWEN3_4B_SPEC) > 4.0 * effective_context_rent(1000, 5, QWEN35_4B_SPEC)

    t1 = loop_compute_toll(1000, 1, DORY_4B_SPEC)
    t2 = loop_compute_toll(1000, 2, DORY_4B_SPEC)
    t4 = loop_compute_toll(1000, 4, DORY_4B_SPEC)
    assert t1 == 0.0
    assert 0.0 < t2 < t4

    assert effective_context_rent(1000, 5, OURO_2_6B_SPEC, depth_r=4) == pytest.approx(
        effective_context_rent(1000, 5, OURO_2_6B_SPEC, depth_r=1)
    )
    assert effective_context_rent(1000, 5, INKLING_26B_MOE_SPEC, depth_r=5) == pytest.approx(
        5.0 * effective_context_rent(1000, 5, INKLING_26B_MOE_SPEC, depth_r=1)
    )


def test_write_or_loop_proposition2_m_plus_1_and_eq4() -> None:
    # Proposition 2: Loop recomputes across ALL (m + 1) uses (Def. 2 / Eq. 4).
    # At m=4, c_d=0.556, rho=0.10, g=0.224: ((4+1)*0.556 - 0.224) / 0.10 = 25.56
    h_star = write_or_loop_horizon_boundary(
        reuse_count_m=4.0,
        extra_loop_toll_per_tok=0.556,
        kv_rent_per_tok_per_turn=0.10,
        write_overhead_per_tok=0.224,
    )
    assert h_star == pytest.approx(((4.0 + 1.0) * 0.556 - 0.224) / 0.10)
    # Exact tie at H = H*
    c_w, c_l = write_or_loop_costs(h_star, 4.0, 0.556, 0.10, 0.224)
    assert c_w == pytest.approx(c_l)

    # At m=0 (current turn only), Write still beats Loop if g < c_d and H < (c_d - g)/rho
    assert write_or_loop_horizon_boundary(0.0, 0.5, 0.1, 0.2) == pytest.approx(3.0)
    assert write_or_loop_horizon_boundary(0.0, 0.2, 0.1, 0.5) == 0.0
    assert math.isinf(write_or_loop_horizon_boundary(1.0, 0.5, 0.0, 0.1))

    # Eq. (4) predictions P2a/P2b/P2c:
    # - P2a: log2 k* rises linearly in H under preserve
    # - P2b: falls with reuse m
    # - P2c: under discard, flattens into a constant independent of H and m
    kwargs = dict(
        a_tilde_c=0.4,
        d_tilde_c=0.8,
        delta_l=40.0 / 72.0,
        ell_z=16.0,
        write_overhead_g=0.5,
        kv_rent_rho=0.05,
        loop_toll_c_d=12.0,
        r_0=1,
        r_max=4,
    )
    k_h0 = write_or_loop_log2_k_star(0.0, 1.0, **kwargs)
    k_h5 = write_or_loop_log2_k_star(5.0, 1.0, **kwargs)
    k_h10 = write_or_loop_log2_k_star(10.0, 1.0, **kwargs)
    assert k_h0 < k_h5 < k_h10
    assert (k_h10 - k_h5) == pytest.approx(k_h5 - k_h0)  # linear in H below cap
    assert write_or_loop_log2_k_star(5.0, 3.0, **kwargs) < k_h5  # falls with m

    d0 = write_or_loop_log2_k_star(0.0, 0.0, retention_mode="discard", **kwargs)
    d10 = write_or_loop_log2_k_star(10.0, 5.0, retention_mode="discard", **kwargs)
    assert d0 == pytest.approx(d10)  # P2c constant under discard


def test_segment_composition_law_eq2_eq3_eq5_and_b_zero() -> None:
    # Exact normalized depth d_norm(r) = (32 + 40*r) / 72 for Dory
    assert normalized_effective_depth(1) == pytest.approx(1.0)
    assert normalized_effective_depth(2) == pytest.approx(112.0 / 72.0)
    assert normalized_effective_depth(4) == pytest.approx(192.0 / 72.0)

    law = SegmentCompositionLaw(s_c=64.0, beta_c=1.2, mu_c=4.0, d_tilde_c=1.0, eps_c=0.02)
    # Must be well-defined at budget_b = 0 (no log(0) error!)
    p_b0_r1 = law.predict_prob(depth_r=1, budget_b=0, steps_k=16)
    p_b0_r2 = law.predict_prob(depth_r=2, budget_b=0, steps_k=16)
    p_b0_r4 = law.predict_prob(depth_r=4, budget_b=0, steps_k=16)
    assert 0.02 < p_b0_r1 < p_b0_r2 < p_b0_r4 < 1.0

    # Closed-form loop worth Eq. (3): A(r, b + lambda(r -> r'; b)) == A(r', b) exactly
    for b in (0.0, 128.0, 1024.0, 4096.0):
        lam = law.loop_worth(1, 2, b)
        assert law.predict_prob(1, b + lam, steps_k=16) == pytest.approx(
            law.predict_prob(2, b, steps_k=16), rel=1e-12, abs=1e-12
        )

    # Knowledge invariance (A5): mu_KR = 1.0 => lambda_KR = 0.0
    kr_law = SegmentCompositionLaw(s_c=64.0, beta_c=1.0, mu_c=1.0)
    assert kr_law.loop_worth(1, 4, 2048.0) == pytest.approx(0.0)
    assert kr_law.predict_prob(1, 2048.0, steps_k=4) == pytest.approx(kr_law.predict_prob(4, 2048.0, steps_k=4))

    # Additive competitor A8 also works at b=0
    a8 = AdditiveLawA8(s_c=64.0, beta_c=1.0, gamma_c=200.0)
    assert a8.predict_prob(1, 0.0, alpha_ck=-4.0) < a8.predict_prob(4, 0.0, alpha_ck=-4.0)


def test_dynamic_depth_router_fail_closed() -> None:
    router = LawDepthRouter(lambda_toll=0.05, min_utility_margin=0.01, fallback_depth=2)
    assert router.select_depth({1: 0.95, 2: 0.96, 4: 0.96}) == 1
    assert router.select_depth({1: 0.45, 2: 0.72, 4: 0.73}) == 2
    assert router.select_depth({1: 0.20, 2: 0.40, 4: 0.65}) == 4


def test_stage1_live_utility_exact_numerical_parity() -> None:
    """Bit-for-bit parity with live `d087train/test_utility.py` & `arms242.py`."""
    rates = CalibratedRates(alpha_pf=0.1, rho_full=0.2, rho_swa=0.1, f_full=0.25, l_io=32.0, l_core=40.0)
    norm = Step0Normalizers(c0=100.0, l_const=32.0)
    cfg = RentPOConfig()

    # 1. Step-0 calibration parity: (C0=47.0, L_const=42.0)
    cal = calibrate_step0_constants([_make_row(0), _make_row(1, 42), _make_row(2, 52, ok=False, match=False)], rates, cfg)
    assert (cal.c0, cal.l_const) == pytest.approx((47.0, 42.0))
    with pytest.raises(ValueError):
        calibrate_step0_constants([_make_row(2, 52, ok=False, match=False)], rates, cfg)

    # 2. Warmup schedule & zero-sum LOO advantages (step=1 -> eta=0, step=13 -> eta=0.175, step=25 -> eta=0.35)
    assert eta_schedule(1, cfg) == pytest.approx(0.0)
    assert eta_schedule(13, cfg) == pytest.approx(0.175)
    assert eta_schedule(25, cfg) == pytest.approx(0.35)
    assert eta_schedule(100, cfg) == pytest.approx(0.35)

    rows = [_make_row(0), _make_row(1, 42), _make_row(2, 52)]
    res25 = compute_turn_level_advantages({"p": rows}, step=25, normalizers=norm, rates=rates, cfg=cfg)["p"]
    assert all(r.active for r in res25)
    assert res25[0].advantages[0] > 0.0 > res25[2].advantages[0]
    assert sum(r.advantages[0] for r in res25) == pytest.approx(0.0, abs=1e-12)
    res1 = compute_turn_level_advantages({"p": rows}, step=1, normalizers=norm, rates=rates, cfg=cfg)["p"]
    assert res1[0].advantages == (0.0,)
    res13 = compute_turn_level_advantages({"p": rows}, step=13, normalizers=norm, rates=rates, cfg=cfg)["p"]
    assert res13[0].returns[0] == pytest.approx(1.0 - 0.175 * 42.0 / 142.0)

    # 3. All-fail cohort emits strictly zero gradient (even with different costs)
    all_fail = [_make_row(i, 10 + i, ok=False, match=False) for i in range(3)]
    res_fail = compute_turn_level_advantages({"p": all_fail}, step=25, normalizers=norm, rates=rates, cfg=cfg)["p"]
    assert all((not r.active) and r.advantages == (0.0,) for r in res_fail)

    # 4. Success gating S(tau) + hit_max_len truncation masking
    a, b, c = compute_turn_level_advantages(
        {"p": [_make_row(0), _make_row(1, 400, ok=False, match=False), _make_row(2, 70, ok=False, match=False, hit=True)]},
        step=25,
        normalizers=norm,
        rates=rates,
        cfg=cfg,
    )["p"]
    assert a.cost == pytest.approx(42.0)
    assert a.advantages[0] == pytest.approx(1.0 - 0.35 * 42.0 / 142.0)
    assert b.returns == (0.0,)  # failed rollout pays ZERO cost
    assert a.active and b.active and (not c.active)

    # 5. Multi-turn suffix attribution at r=4 verified in test_multi_turn_suffix_and_ablation_modes_and_zero_padding
    with pytest.raises(ValueError):
        compute_turn_level_advantages({"p": [_make_row(1), _make_row(1)]}, step=25, normalizers=norm, rates=rates, cfg=cfg)
    with pytest.raises(ValueError):
        compute_turn_level_advantages({"p": [_make_row(0), _make_row(1, r=2)]}, step=25, normalizers=norm, rates=rates, cfg=cfg)
    with pytest.raises(ValueError):
        compute_turn_level_advantages({"p": [_make_row(0), _make_row(1, hit=True)]}, step=25, normalizers=norm, rates=rates, cfg=cfg)


def test_multi_turn_suffix_and_ablation_modes_and_zero_padding() -> None:
    rates = CalibratedRates(alpha_pf=0.1, rho_full=0.2, rho_swa=0.1, f_full=0.25, l_io=32.0, l_core=40.0)
    norm = Step0Normalizers(c0=100.0, l_const=32.0)
    cfg = RentPOConfig()

    t0 = TurnRecord(prefill_new=100, decode=32, thought=10, keep=10, window=4, match=True)
    t1_ok = TurnRecord(prefill_new=100, decode=32, thought=10, keep=0, window=0, match=True)
    t1_bad = TurnRecord(prefill_new=100, decode=32, thought=10, keep=0, window=0, match=False)
    p_ok = TrajectoryRecord(k=0, r=4, target_turns=2, success=True, turns=(t0, t1_ok))
    q_fail = TrajectoryRecord(k=1, r=4, target_turns=2, success=False, turns=(t0, t1_bad))

    # Exact `d087train/test_utility.py::test_cost` numbers
    ra, rb = compute_turn_level_advantages({"p": [p_ok, q_fail]}, step=25, normalizers=norm, rates=rates, cfg=cfg)["p"]
    assert ra.cost == pytest.approx(84.0 * 192.0 / 72.0 + 0.8)
    assert rb.task == pytest.approx(0.1)
    assert rb.returns == pytest.approx((0.1, 0.0))
    assert ra.returns[1] == pytest.approx(0.9 - 0.35 * 112.0 / (100.0 + ra.cost))

    # A2 trajectory-scalar mode (`arms242.py` parity): returns[0] - returns[1] == 0.1 (identical cost across turns)
    ra_a2, _ = compute_turn_level_advantages(
        {"p": [p_ok, q_fail]}, step=25, normalizers=norm, rates=rates, cfg=cfg, cost_mode="trajectory_scalar"
    )["p"]
    assert ra_a2.turn_costs == pytest.approx((0.0, ra.cost))
    assert (ra_a2.returns[0] - ra_a2.returns[1]) == pytest.approx(0.1)

    # A1 no-rent mode (`rho_full = rho_swa = 0`): drops the 0.8 KV rent term
    _, cost_a1, _, _ = compute_trajectory_physical_costs(p_ok, rates=rates, cfg=cfg, cost_mode="no_rent")
    assert cost_a1 == pytest.approx(84.0 * 192.0 / 72.0)

    # A0 zero-price mode: unchanged task RTG [1.0, 0.9]
    ra_a0, _ = compute_turn_level_advantages(
        {"p": [p_ok, q_fail]}, step=25, normalizers=norm, rates=rates, cfg=cfg, cost_mode="zero_price"
    )["p"]
    assert ra_a0.returns == pytest.approx((1.0, 0.9))

    # Eq. (7) zero-padding fixes late-turn zeroing when only 1 rollout reaches turn 2
    q_short = TrajectoryRecord(
        k=1,
        r=4,
        target_turns=2,
        success=False,
        turns=(TurnRecord(prefill_new=100, decode=32, thought=10, keep=0, window=0, match=False),),
    )
    ra_pad, _ = compute_turn_level_advantages({"p": [p_ok, q_short]}, step=25, normalizers=norm, rates=rates, cfg=cfg)["p"]
    assert ra_pad.advantages[1] == pytest.approx(ra_pad.returns[1])  # non-zero late-turn LOO credit!

    # Reached-only mode (`zero_pad_shorter=False`) zeros turn 2 when fewer than 2 rollouts reach it
    cfg_reached = RentPOConfig(zero_pad_shorter=False)
    ra_reach, _ = compute_turn_level_advantages(
        {"p": [p_ok, q_short]}, step=25, normalizers=norm, rates=rates, cfg=cfg_reached
    )["p"]
    assert ra_reach.advantages[1] == 0.0


def test_tis_dual_clip_lconst_and_clamped_kl_loss() -> None:
    # Default Stage-1 looped Dory config: beta_kl = 0.0
    cfg_main = RentPOConfig()
    assert cfg_main.beta_kl == 0.0

    lp_old = np.array([-1.0, -2.0, -0.5])
    # Huge positive importance shift log_tis = 5.0 must be capped at tis_cap = 2.0
    lp_vllm = lp_old - 5.0
    # Ratio = exp(1.5) ~ 4.48 triggers dual-clip 3 * A_i on negative advantage A = -1.0
    lp_new = lp_old + 1.5

    loss, metrics = rentpo_policy_loss(
        logp_new=[lp_new],
        logp_old=[lp_old],
        logp_vllm=[lp_vllm],
        turn_advantages=[-1.0],
        l_const=415.1736111111111,
        cfg=cfg_main,
        min_active_floor=1,
    )
    # Expected: every token has tis_weight = 2.0, surr = max(ratio * -1, 3 * -1) = -3.0 -> loss = -sum(2*(-3)) / L_const
    expected_loss = (3.0 * 2.0 * 3.0) / 415.1736111111111
    assert loss == pytest.approx(expected_loss, rel=1e-12)
    assert metrics["tis_clip_frac"] == pytest.approx(1.0)
    assert metrics["scale"] == pytest.approx(415.1736111111111)
    assert metrics["ref_kl_mean"] == 0.0

    # Dense cross-architecture preset: beta_kl = 0.04 with [-5, 5]-clamped Schulman k3 KL
    cfg_dense = RentPOConfig.dense_kl_anchored()
    assert cfg_dense.beta_kl == pytest.approx(0.04)
    assert np.allclose(clamped_schulman_k3_kl(lp_old, lp_old), 0.0)
    assert np.all(clamped_schulman_k3_kl(lp_old + 0.3, lp_old) > 0.0)
    assert np.all(clamped_schulman_k3_kl(lp_old - 0.3, lp_old) > 0.0)
    # Extreme delta clamped at 5.0 -> expm1(5) - 5
    assert clamped_schulman_k3_kl(np.array([-100.0]), np.array([0.0]))[0] == pytest.approx(math.expm1(5.0) - 5.0)

    loss_kl, metrics_kl = rentpo_policy_loss(
        logp_new=[lp_old + 0.2],
        logp_old=[lp_old],
        logp_vllm=[lp_old],
        turn_advantages=[1.0],
        l_const=100.0,
        logp_ref=[lp_old],
        cfg=cfg_dense,
        min_active_floor=1,
    )
    assert math.isfinite(loss_kl)
    assert metrics_kl["ref_kl_mean"] > 0.0


def test_repo_hygiene_no_internal_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    forbidden = ("/mnt/disk4/zhangzhendong", "para-rsi.feishu", "gho_")
    for py in root.rglob("*.py"):
        if py.name == "test_rentpo_core.py":
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            assert pat not in text, f"Forbidden internal string {pat!r} found in {py}"
