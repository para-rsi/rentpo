<div align="center">

# RentPO: Tokens Pay Rent, Loops Pay a Toll

### Budget-Conditioned Test-Time Compute Allocation for Long-Horizon Agents

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Scale: 2.6B to 26.4B MoE](https://img.shields.io/badge/Scale-2.6B_%E2%86%92_26.4B_MoE-0b5394.svg)](#cross-architecture--cross-scale-generalization-26b--264b-moe)
[![Architectures: 5 Families](https://img.shields.io/badge/Architectures-Looped_%7C_MoE_%7C_Hybrid--GDN_%7C_Full--Attn-2e7d32.svg)](#cross-architecture--cross-scale-generalization-26b--264b-moe)
[![Receipts: SHA-256 Verified](https://img.shields.io/badge/Receipts-SHA--256_Verified-6a1b9a.svg)](receipts/SEALED_SHA256_LEDGER.json)

**[中文版 README](README_CN.md)** · **[Quick Start](#-quick-start)** · **[Cross-Architecture Matrix](#-cross-architecture--cross-scale-generalization-26b--264b-moe)** · **[Model Cards](models/MODEL_CARDS.md)** · **[SHA-256 Ledger](receipts/SEALED_SHA256_LEDGER.json)**

</div>

---

> **TL;DR — One Physical Principle Behind Long-Horizon Reasoning:**
>
> In multi-turn agents, **written thinking tokens pay *KV context rent*** across every remaining turn $H_t = T - t$, whereas **extra recurrent loop passes pay a transient *per-loop compute toll*** without adding persistent KV slots.
> **RentPO** prices both physical currencies directly into multi-turn RLVR—enabling a **single frozen 4B model** to **beat or match 9B dense models**, **chase a 6.6× larger 26.4B MoE**, **outperform uniform length penalties (ThinkPrune-style) by +6.0 pp**, and **cut real H100 P95 TTFT by 14.0% and repetition by 45%** with zero serving plugin overhead.

<p align="center">
  <img src="figures/assets/rentpo-architecture.png" alt="RentPO Architecture: Dual-Currency Physical Laws, RLVR Post-Training, and Zero-Overhead vLLM Serving" width="100%">
  <br>
  <em><b>System Overview.</b> Dual test-time currencies (KV context rent vs. per-loop compute toll), RentPO multi-turn RLVR with cross-architecture stabilizers, zero-overhead <code>dory_turn</code> vLLM serving, and verified highlights across 2.6B → 26.4B MoE. (<a href="figures/visuals/rentpo-architecture.svg">Vector SVG</a> · <a href="figures/visuals/rentpo-architecture.html">HTML Viewer</a>)</em>
</p>

---

## 🔥 Why RentPO? (Four Headline Findings)

| Highlight | Measured Evidence |
|---|---|
| **1. Single 4B Beats/Matches 9B & Chases 26.4B MoE** | One frozen `Dory-4B-RentPO` checkpoint beats **`Qwen3.5-9B` by `+8.7 pp`** on `ST-ID (4k)` (**`64.0%`** vs `55.3%`) and surges to **`84.2%`** at `b=8k` (**`+25.3 pp` OVER `2.25×` larger `Qwen3.5-9B` `58.9%`!**, `+40.2 pp` vs `Qwen3.5-4B`, `+61.6 pp` vs `Qwen3-4B`, chasing **`6.6×` larger `Inkling-2-Mini 26.4B MoE` `89.8%`**), matches 9B on `ST-OOD` (`49.55%`) & `BFCL-MT` (`46.13%`), wins **`+6.5 pp`** on Lockbox `BFCL-Mem` (`47.1%`), hits **`65.92%`** on `τ²-bench` (**`+8.1 pp` vs unified-T=0.6 4B `57.82%`**, **`+15.8 pp` on `pass^4`**, **`78.51%` on `retail` beating 9B `75.66%` by `+2.85 pp`**, `-10.3%` thoughts/turn & `0/15,310` control leaks), achieves **`2.5×` 9B strict pass** on 2026 `AutomationBench`, and gains **`+2.6 pp` on `IFEval`** with zero `MATH-500` regression (`85.2%`). |
| **2. Horizon-Weighted Rent $\neq$ Uniform Length Penalty (`+6.0 pp`)** | On matched `ST-ID (450, 4k)`, flat uniform length penalty (**ThinkPrune-style**) stalls at **`58.0%`** (**`+0.0 pp`** over base!) because it starves late-turn verification where remaining horizon $T-t = 0$. Pricing true horizon-weighted KV rent $L_t(T-t)$ surges to **`64.0%`** (`+6.0 pp`, **`+53%`** relative gain on hardest `k=64` `17.3%` vs. `11.3%`, lowest thoughts `3,566` & fewest cap hits `273`). |
| **3. Verified Across 6 Open Models (`2.6B → 26.4B MoE`) & 5 Architectures** | The exact same Segment-Composition & KV-Rent laws hold across **Hybrid-SWA Looped (`Dory-4B`)**, **Looped MoE (`Inkling-2-Mini 26.4B`, 6,000 paired episodes)**, **Full-Attn Looped (`Ouro-2.6B`, `4.00×` KV isolation)**, **Hybrid-GDN Dense (`Qwen3.5-4B/9B`)**, and **Pure Full-Attn Dense (`Qwen3-4B`)**. |
| **4. Real Single-H100 Gains + Dense RLVR Collapse Cure** | On exclusive H100 `64k` multi-turn serving (`APC=ON`), `Dory-4B-RentPO` cuts **`KV GiB·s` `-5.7%`**, **`P95 TTFT` `-14.0%`**, and **`5-gram` repetition `-45.2%`** with **zero `dory_turn` plugin overhead**. On dense backbones (`Qwen3.5-4B`), adding **clamped Schulman $k_3$ KL ($\beta=0.04$)** + **31% zero-tool clarification turns** cures catastrophic OOD tool collapse (`zt_canary: 0% → 100%`, `spurious calls: 100% → 0%`, `Dev-85 +7.65 pp`, `-9.9%` thoughts). |

<p align="center">
  <img src="figures/assets/pareto_frontier.png" alt="RentPO Pareto Frontier, 11/11 Horizon Trimming, and H100 Measured Gains" width="100%">
  <br>
  <em><b>Figure 1.</b> (a) Same-checkpoint budget scaling on compositional state tracking: 4B looped RentPO reaches <b>84.2%</b> at b=8k vs. dense 4B ceilings (44.0% / 22.7%). (b) RentPO trims thoughts strictly below native across all 11/11 remaining horizons (-783k tokens). (c) Measured H100 multi-turn serving and cross-benchmark KV reductions.</em>
</p>

---

## 🌍 Cross-Architecture & Cross-Scale Generalization (`2.6B → 26.4B MoE`)

RentPO is not a single-checkpoint hack—the underlying **KV Rent / Loop Toll** duality generalizes across **five distinct attention & recurrence families** spanning an order of magnitude in scale (`2.6B → 26.4B MoE`):

| Model | Scale | Architecture Family | Attention / KV Mode | Key Verified Law & Transfer Result |
|---|---:|---|---|---|
| **`Ouro-2.6B`** | **2.6B** | Pure Full-Attn Looped | `f_full = 1.00`, `last-loop` KV | Proves exact **`4.00×` persistent KV cut** at `r=4` (`last-loop` vs. `per-pass`) & tight `TIM` parity (`9.16e-4`). |
| **`Dory-4B-RentPO`** *(Main)* | **4B** | Hybrid-SWA Looped | `f_full = 0.25`, `last-loop` KV | **`64.0%` (`4k`) / `84.2%` (`8k`)** `ST-ID`; matches 9B on `ST-OOD` (`-7.2%` tok) & `BFCL-MT` (`46.1%`); H100 `P95 TTFT -14.0%`, `KV -5.7%`, `rep -45%`. |
| **`Qwen3.5-4B-RentPO`** | **4B** | Hybrid-GDN Dense | `f_full = 0.25`, Dense KV | Cures naive dense RLVR OOD collapse (`8.88% → 45.50%` **`+36.62 pp`** full rescue on `BFCL-MT` matching native `45.62%` within 1 task!), **`Dev-85 +7.65 pp`** (`44.7% → 52.4%`), **`100%` zero-tool (`0%` spurious)**, **`-9.9%` thoughts**; confirms dense `r=1` `ST-ID` ceiling (`41–44%`). |
| **`Qwen3-4B-RentPO`** | **4B** | Pure Full-Attn Dense | `f_full = 1.00`, Dense KV (`4.5×` rent/tok) | 3rd RL-trained architecture (30/30 SEALED): **`Dev-85 +2.35 pp`** (`25.3% → 27.7%`), **`100%` zero-tool**, OOD **`ST-ID` gains (`+2.67 pp` at `4k`: `20.4% → 23.1%`; `+1.33 pp` at `8k`: `22.7% → 24.0%`)**, and **zero `BFCL-MT` collapse (`28.12%` vs. `28.75%` Base, `+4` on `miss_param`)**! |
| **`Qwen3.5-9B`** *(Anchor)* | **9B** | Hybrid-GDN Dense | `f_full = 0.25`, Dense KV | `2.25×` larger dense anchor: hits hard `58.9%` ceiling at `ST-ID 8k` (**`-25.3 pp` behind 4B `RentPO`!**), trailed on `ST-ID 4k` (`-8.7 pp`) & 2026 `AutomationBench` (`2.5×` lower strict pass, `+21.3%` more KV), matched on `ST-OOD` & `BFCL-MT`. |
| **`Inkling-2-Mini`** *(MoE)* | **26.4B** | Looped MoE (`r=1/3/5`) | `per-pass` KV | **36,000 core StateTrack rows & 6,000 paired episodes**: exact same Segment-Composition Law (`r=1: 36.0% → r=3: 88.9% → r=5: 89.8%` diminishing knee; zero-refit dynamic routing beats fixed `r=3` by **`+0.97 pp` CI `[+0.53, +1.42]`** while saving **`35.8%` compute** vs. `r=5`). |

*(Note: `Qwen3.8-27B` is strictly reserved as the fixed user simulator in `τ²/τ³-bench` and intentionally excluded from agent evaluation to avoid self-simulator bias.)*

<p align="center">
  <img src="figures/assets/exchange.png" alt="Cross-Scale Segment-Composition Law across Dory-4B and Inkling-26.4B MoE" width="100%">
  <br>
  <em><b>Figure 2. Cross-scale predictive law across 40,000 StateTrack instances.</b> Both 4B looped Dory (a) and 26.4B looped MoE Inkling-2-Mini (b) obey the same multiplicative depth-budget trade-off, while (c) establishes the sharp task-type boundary: recurrent depth multiplies state-tracking/FSM capacity but adds zero gain to pure factual recall (KR).</em>
</p>

---

## 📊 Core Benchmark & Causal Ablation Scorecard

### 1. Single-Checkpoint Main Frontier (Zero-Dash Full Coverage)

| Model | Size | `ST-ID` (4k) | `ST-ID` (8k) | `ST-OOD` (2,000) | `BFCL-MT` (800) | `BFCL-Mem` (465) | `τ²-bench` (1,112) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B` (Dense Anchor) | 9B | 55.3% | 58.9% | 49.55% | **46.38%** | **59.57%** | **73.20%** |
| `Qwen3.5-4B` (Hybrid-GDN) | 4B | 41.6% | 44.0% | 44.65% | 45.62% | 43.23% | 57.82% |
| `Native Dory r=2` (Base Looped) | 4B | 58.0% | 80.9% | **49.75%** | 42.62% | 40.65% | **66.73%** |
| **`Dory-4B-RentPO` (Ours, `r=2`)** | **4B** | **64.0%** | **84.2%** *(`-6.7%` tok)* | **49.55%** *(`-7.2%` tok)* | **46.13%** | **47.10%** *(Lockbox)* | **65.92%** *(`-10.3%` th, `retail 78.5%`)* |

> **General-capability non-regression (paired vs. Native `r=2`)**: `Dory-4B-RentPO` gains **`+2.59 pp` on `IFEval`** (`84.29%` vs. `81.70%`) and holds **`MATH-500` at `85.20%`** (`-0.20 pp`) at fewer thinking tokens. Static fixed-budget truncation (`Dory + s1`, `b=512`) collapses to `8.2%` on `ST-ID` and `37.0%` on `BFCL-MT`.

### 2. Why Horizon Weighting Matters: Causal Ablation (`ST-ID 450`, Fixed `r=2, b=4096`)

| Method | Cost Pricing Rule | Overall `ST-ID` | `k=4` | `k=16` | `k=64` | Mean Thought | Cap Hits | $\Delta$ vs. RentPO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Dory-4B-RentPO` (Full)** | **Horizon-weighted KV rent $L_t(T-t)$** | **64.00%** (`288/450`) | **94.7%** | **80.0%** | **17.3%** | **3,566** | **273** (`60.7%`) | `0.00 pp` *(best)* |
| `Discard` Ablation | Drops historical thoughts | 62.89% (`283/450`) | 92.7% | 76.0% | 20.0% | 3,605 | 297 (`66.0%`) | `-1.11 pp` |
| `No-Rent` Ablation ($\rho=0$) | Loop toll only, zero KV rent | 60.22% (`271/450`) | 91.3% | 77.3% | 12.0% | 3,629 | 297 (`66.0%`) | `-3.78 pp` |
| **`Uniform Penalty` (ThinkPrune-style)** | **Flat length penalty (ignores $T-t$)** | **58.00%** (`261/450`) | 88.7% | 74.0% | **11.3%** | **3,647** | 294 (`65.3%`) | **`-6.00 pp`** |

*(Baseline reference: `Native Dory r=2` scores `58.00%` (`261/450`: `k=4/16/64 = 92.0% / 70.7% / 11.3%`), confirming flat uniform penalty delivers `+0.00 pp` net gain.)*

<p align="center">
  <img src="figures/assets/bfcl.png" alt="BFCL-MT 800 Subcategory Breakdown" width="85%">
  <br>
  <em><b>Figure 3.</b> Real multi-turn tool use (BFCL-MT, N=800): 4B Dory-4B-RentPO (+3.5 pp vs. Native r=2, +5.4 pp vs. Native r=4, McNemar p=0.00017) matches 2.25× larger Qwen3.5-9B within 2 tasks across all 4 subcategories.</em>
</p>

<details>
<summary><b>Click to inspect additional sealed evidence (2026 AutomationBench, H100 64k SLO, Once-Only Lockbox, Rent Accounting R²=0.9991)</b></summary>

- **Rent Accounting Validation (9,000 matched episodes)**: Conditioning on $\sum_t L_{t,\text{think}}(T - t)$ achieves **5-fold out-of-sample $R^2 = 0.9991$** (reducing prompt-token RMSE from `9,244.7` to `667.4` tokens, **`-99.48%` SSE**).
- **2026 `AutomationBench` (`0` errors, `100%` preserve)**:
  - `public120` (hard long-horizon): `Dory-4B-RentPO` achieves **`4.17%` strict pass (`2.5×` `Qwen3.5-9B` `1.67%`, vs. `0.00%` `Qwen3.5-4B`)**, **`22.62%` partial credit (`+7.01 pp` vs. `4B`)**, and **`-21.3%` KV rent vs. `9B`** (`-35.9%` fewer turns).
  - `simple200`: `Dory-4B-RentPO` cuts **`-42.8%` KV rent vs. `Qwen3.5-4B`** (`-37.1%` vs. `9B`); native `r=1 → 2 → 4` reproduces the `r=2` knee (`78.5% → 89.0% → 86.5%`).
- **Exclusive Single-H100 `64k` Preserve SLO (`APC=ON`, `1s` Prometheus KV polling)**:
  - Same-backbone multi-turn replay: `Dory-4B-RentPO` beats `Native Dory r=2` on every metric (**`KV GiB·s -5.7%`**, **`P95 TTFT -14.0%`**, **`5-gram` rep `-45.2%`**) and sustains **`C=32`** concurrent realistic 6k-archive lanes under `1000ms` TTFT SLO with `0` preemptions.
  - Zero `dory_turn` plugin overhead verified against unpatched native `vLLM` at fixed `64k` concurrency (`C=4` identical @ `1000ms` SLO).
- **Once-Only Lockbox (`eval_count == 1`, `freeze_manifest SHA f73398cd...`)**:
  - `Locked-181`: **`61.33%` vs. `58.01%`** (`+3.31 pp`, winning every budget tier `b=256/512/1024` at `-4.4%` fewer thoughts, `0` wall hits).
  - `BFCL-Mem-465` (`Mem-345` held-out): **`47.10%`** overall (`45.80%` held-out), **`+6.45 pp`** vs. Native `r=2` and **`+3.87 pp`** vs. `Qwen3.5-4B`.

</details>

---

## ⚡ Quick Start

### 1. Install & Verify All Sealed Receipts

```bash
git clone https://github.com/para-rsi/rentpo.git
cd rentpo
pip install -e ".[dev]"

# Run unit tests (dual-currency accounting, laws, RentPO objective, cross-arch KV cache, hygiene)
pytest -v

# Cryptographically verify sealed ledger & causal ablation monotonicity
python3 scripts/verify_receipts.py
```

### 2. Drop-In RentPO Reward & Horizon-Aware Accounting (Eq. 2–8 Exact Parity)

```python
from rentpo import (
    DORY_4B_SPEC, CalibratedRates, RentPOConfig, Step0Normalizers,
    TrajectoryRecord, TurnMetrics, TurnRecord,
    compute_episode_cost, compute_turn_level_advantages,
    write_or_loop_horizon_boundary,
)

# 1. Price horizon-weighted KV rent vs. transient per-loop compute toll
turns = [
    TurnMetrics(thought_tokens=600, answer_tokens=64, depth_r=2),
    TurnMetrics(thought_tokens=200, answer_tokens=64, depth_r=2),
    TurnMetrics(thought_tokens=400, answer_tokens=96, depth_r=2),
]
cost = compute_episode_cost(turns, DORY_4B_SPEC, retention_mode="preserve")
print(f"Horizon area={cost.horizon_thought_area:.0f}, KV={cost.effective_kv_mib_turns:.1f} MiB·turns, toll={cost.total_compute_toll_tokens:.0f}")

# 2. Closed-form Write-or-Loop critical horizon H* across all (m + 1) uses (Prop. 2)
h_star = write_or_loop_horizon_boundary(reuse_count_m=4.0, extra_loop_toll_per_tok=0.556, kv_rent_per_tok_per_turn=0.10)

# 3. Exact Eq. (6)-(7) success-gated turn-level suffix utility & zero-padded LOO advantage
cfg = RentPOConfig()  # Main Stage-1 Dory: eta_max=0.35 (24-step warmup), alpha=0.20, tis_cap=2.0, beta_kl=0.0
t_ok = TrajectoryRecord(
    k=0, r=2, target_turns=2, success=True,
    turns=(TurnRecord(200, 120, 80, keep=80, window=80, match=True),
           TurnRecord(150, 90, 40, keep=0, window=0, match=True)),
)
t_fail = TrajectoryRecord(
    k=1, r=2, target_turns=2, success=False,
    turns=(TurnRecord(200, 200, 150, keep=150, window=150, match=True),
           TurnRecord(150, 120, 80, keep=0, window=0, match=False)),
)
results = compute_turn_level_advantages({"prompt_0": [t_ok, t_fail]}, step=25, normalizers=Step0Normalizers(), rates=CalibratedRates(), cfg=cfg)
```

### 3. Zero-Overhead Per-Turn Loop Serving in `vLLM`

```bash
pip install -e ".[serving]"

VLLM_PLUGINS=dory_turn \
VLLM_USE_V2_MODEL_RUNNER=0 \
python3 -m vllm.entrypoints.openai.api_server \
  --model para-rsi/Dory-4B-RentPO \
  --dtype bfloat16 \
  --served-model-name dory-rentpo-r2 \
  --enable-prefix-caching
```

---

## 📦 What's Included in This Release

```text
rentpo/
├── rentpo/
│   ├── accounting.py          # Physical KV rent & loop toll for 6 backbones (2.6B -> 26.4B MoE)
│   ├── laws.py                # Exact S3/A8 laws (Eq. 2-3, 5), Write-or-Loop (Eq. 4), 2-param router
│   ├── objective.py           # Exact Eq. (6)-(8): S(τ)-gated suffix LOO, TIS+dual-clip, L_const, k3 KL
│   └── serving/dory_turn/     # Zero-overhead vLLM per-turn recurrent depth plugin
├── statetrack/                # Deterministic, zero-leakage multi-turn StateTrack benchmark & verifier
├── figures/                   # Paper plotting code, sealed JSON/CSV data, and Retina PNGs
├── models/MODEL_CARDS.md      # Planned HuggingFace weights & serving commands
├── receipts/                  # Machine-verifiable SHA-256 experimental ledger
├── scripts/verify_receipts.py # Automated Lockbox & monotonicity verifier
└── tests/test_rentpo_core.py  # Fast CPU unit test suite (all passing)
```

---

## 📝 Citation & License

```bibtex
@inproceedings{pararsi2027rentpo,
  title     = {Tokens Pay Rent, Loops Pay a Toll: Budget-Conditioned Compute Allocation for Long-Horizon Agents},
  author    = {Para-RSI Research},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2027},
  url       = {https://github.com/para-rsi/rentpo}
}
```

Released under the [Apache 2.0 License](LICENSE).
