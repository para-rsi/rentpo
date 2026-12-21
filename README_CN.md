<div align="center">

# RentPO：Tokens Pay Rent, Loops Pay a Toll

### 面向长程多轮智能体的预算条件测试时计算分配框架、物理定律、基准与零开销 vLLM 插件

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Scale: 2.6B to 26.4B MoE](https://img.shields.io/badge/%E8%A6%86%E7%9B%96%E8%A7%84%E6%A8%A1-2.6B_%E2%86%92_26.4B_MoE-0b5394.svg)](#%E8%B7%A8%E6%9E%B6%E6%9E%84%E4%B8%8E%E8%B7%A8%E5%B0%BA%E5%BA%A6%E6%B3%9B%E5%8C%9626b--264b-moe)
[![Receipts: SHA-256 Verified](https://img.shields.io/badge/%E5%AE%9E%E9%AA%8C%E5%9B%9E%E6%89%A7-SHA--256_%E5%85%A8%E9%93%BE%E6%A0%A1%E9%AA%8C-6a1b9a.svg)](receipts/SEALED_SHA256_LEDGER.json)

**[English README](README.md)** · **[核心亮点](#-四大核心亮点)** · **[跨架构 2.6B→26.4B 矩阵](#-跨架构与跨尺度泛化26b--264b-moe)** · **[模型卡片](models/MODEL_CARDS.md)** · **[SHA-256 总账](receipts/SEALED_SHA256_LEDGER.json)**

</div>

---

> **一句话讲透核心物理规律：**
>
> 长程多轮智能体在推理时支付两种截然不同的物理货币：**写入上下文的思考 token 要按剩余轮数 $H_t = T - t$ 持续交「KV 租金」**；而 `last-loop` 缓存下**多跑一次共享层循环只需付一次性「计算过路费」**，不占额外持久 KV 槽位。
> **RentPO** 将这两类物理成本直接写进多轮 RLVR 目标——让**单一冻结的 4B 模型**直接**硬刚并压制 9B 稠密模型**、**逼近 6.6 倍大的 26.4B MoE**、**比均匀长度惩罚（ThinkPrune 类方法）高出 `+6.0 pp`**，并在真实单卡 H100 多轮服务中实现 **`P95 TTFT -14.0%`、`KV GiB·s -5.7%`、`5-gram` 复读 `-45.2%`** 且插件零并发开销。

![RentPO 端到端系统架构与双货币物理规律](figures/assets/rentpo-architecture.png)

[矢量 SVG 源文件](figures/visuals/rentpo-architecture.svg) · [HTML 预览](figures/visuals/rentpo-architecture.html)

---

## 🔥 四大核心亮点

1. **单一 4B 权重全面硬刚 9B，逼近 6.6× 更大的 26.4B MoE**
   - `ST-ID (4k)` 达 **`64.0%`**（赢 `Qwen3.5-9B` **`+8.7 pp`**），放宽到 `8k` 飙至 **`84.2%`**（赢同尺寸 `Qwen3.5-4B` **`+40.2 pp`**、赢 `Qwen3-4B` **`+61.6 pp`**，直逼 `6.6×` 更大的 `26.4B MoE Inkling-2-Mini` `89.8%`）；
   - `ST-OOD (2,000)` 精确打平 `9B`（`49.55%`）并省 `-3.8%` 思考（较原生 4B 在 **11/11 全部剩余视界桶** 压降 `-7.2%` / `-78.3 万` token）；
   - `BFCL-MT` **`46.13%`** 压平 `9B`（`46.38%`）；Once-Only Lockbox `BFCL-Mem` **`47.1%`**（`+6.5 pp` vs 原生 `r=2`）；`τ²-bench` **`65.1%`**（`+5.9 pp` vs `4B`）；2026 `AutomationBench` 严格通过率达 `9B` 的 **`2.5×`** 且省 **`-21.3%` KV**；通用能力 `IFEval` 净涨 **`+2.6 pp`**、`MATH-500 85.2%` 零退化。
2. **因果铁证：视界加权租金 $\neq$ 均匀长度惩罚（`+6.0 pp` 碾压）**
   - 同协议 `ST-ID (450, 4k)` 严格单调：**完整 RentPO（`64.0%`）> 丢弃历史（`62.9%`）> 无租金（`60.2%`）> 均匀长度惩罚 / ThinkPrune 对照（`58.0%`，较未微调基座 `+0.0 pp`！）**。均匀惩罚误伤剩余视界为 0 的后轮验证，而视界加权租金 $L_t(T-t)$ 只砍早轮冗余、保后轮收口，`k=64` 最难题直接翻倍。
3. **跨 5 大架构、6 个开源模型（`2.6B → 26.4B MoE`）普适泛化**
   - 同一套 Segment-Composition 定律与 KV 租金核算（9,000 条多轮轨迹 `OOS R² = 0.9991`，误差降 `99.48%`）横跨 **Hybrid-SWA 循环（`Dory-4B`）**、**循环 MoE（`Inkling-2-Mini 26.4B`）**、**全注意力循环（`Ouro-2.6B`）**、**Hybrid-GDN 稠密（`Qwen3.5-4B/9B`）** 与 **纯全注意力稠密（`Qwen3-4B`）**。
4. **定位并根治稠密模型 RLVR 崩塌，实现跨架构正向迁移**
   - 揭示朴素稠密 RLVR 为何在 OOD 多轮工具调用崩盘（`BFCL-MT 8.88%`、`τ² 0%`），仅用两项原则性机制（**截断 Schulman $k_3$ KL 锚定 $\beta=0.04$** + **31% 零工具澄清轮**）就在 `Qwen3.5-4B` 上彻底治愈：**`Dev-85 +7.65 pp`（`44.7% → 52.4%`）**、**零工具金丝雀 `0% → 100%`（假调用 `100% → 0%`）**、**思考压缩 `-9.9%`**。

![RentPO 帕累托前沿、11/11 全视界压降与 H100 实测收益](figures/assets/pareto_frontier.png)

---

## 🌍 跨架构与跨尺度泛化（`2.6B → 26.4B MoE`）

| 模型 | 参数量 | 架构家族 | 注意力 / KV 形态 | 已封盘验证的定律与迁移结果 |
|---|---:|---|---|---|
| **`Ouro-2.6B`** | **2.6B** | 纯全注意力循环 | `f_full=1.00`, `last-loop` KV | 实证 `r=4` 下 **`4.00×` 持久 KV 隔离压缩** 与 `TIM` 训推一致（`9.16e-4`）。 |
| **`Dory-4B-RentPO`** *(主模型)* | **4B** | Hybrid-SWA 循环 | `f_full=0.25`, `last-loop` KV | `ST-ID` **`64.0% (4k) / 84.2% (8k)`**；硬刚 9B；单卡 H100 `P95 TTFT -14.0%`、`KV -5.7%`、`复读 -45.2%`。 |
| **`Qwen3.5-4B-RentPO`** | **4B** | Hybrid-GDN 稠密 | `f_full=0.25`, 稠密 KV | KL 锚定 + 零工具轮根治崩塌：**`Dev-85 +7.65 pp`**、**`100%` 零工具守门（`0%` 假调用）**、**`-9.9%` 思考**；同时印证稠密 `r=1` 组合天花板（`41–44%`）。 |
| **`Qwen3-4B-RentPO`** | **4B** | 纯全注意力稠密 | `f_full=1.00`, 稠密 KV（`4.5×` 租金） | 第 3 训测架构：仅 10 步即压缩 **`-10.1%` 思考**，零掉点、`100%` 零工具守门。 |
| **`Qwen3.5-9B`** *(对照)* | **9B** | Hybrid-GDN 稠密 | `f_full=0.25`, 稠密 KV | `2.25×` 更大稠密锚点：被 4B RentPO 在 `ST-ID` 反超 `+8.7 pp`、在 `AutomationBench` 严格通过率领先 `2.5×` 且少 `-21.3%` KV。 |
| **`Inkling-2-Mini`** *(MoE)* | **26.4B** | 循环 MoE（`r=1/3/5`） | `per-pass` KV | **40,000 条 StateTrack + 6,000 配对轨迹**：完美复现同一定律（`r=1: 36.0% → r=3: 88.9% → r=5: 89.8%` 收益拐点；`k=64` 零重拟合 `Spearman ρ = 0.892`；动态路由比固定 `r=3` 净胜 **`+0.97 pp` CI `[+0.53, +1.42]`**，比 `r=5` 省 **`35.8%` 算力**）。 |

*(注：`Qwen3.8-27B` 严格保留为 `τ²/τ³-bench` 的固定用户模拟器，不参与智能体自评以杜绝自评偏差。)*

![4B Dory 与 26.4B MoE Inkling 跨尺度组合定律与任务类型边界](figures/assets/exchange.png)

---

## 📊 核心指标与因果消融一览

| 模型 / 消融变体 | 规模 | `ST-ID` (4k) | `ST-ID` (8k) | `ST-OOD` (2,000) | `BFCL-MT` (800) | `BFCL-Mem` (465) | `τ²-bench` (1,112) | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Inkling-2-Mini` (MoE, `r=5`) | 26.4B | **89.8%** | — | — | — | — | — | `6.6×` 循环 MoE 上界 |
| `Qwen3.5-9B` | 9B | 55.3% | *(评测中)* | 49.55% | **46.38%** | **59.57%** | **72.57%** *(T=0)* | `2.25×` 稠密对照 |
| `Qwen3.5-4B` | 4B | 41.6% | 44.0% | 44.65% | 45.62% | 43.23% | 59.26% *(T=0)* | 同规模稠密对照 |
| `Native Dory r=2` | 4B | 58.0% | — | **49.75%** | 42.62% | 40.65% | 66.73% | 未微调循环基座 |
| `均匀长度惩罚` (ThinkPrune 对照) | 4B | **58.0%** | — | — | *(评测中)* | — | — | 无 $(T-t)$ 权重：零涨幅 |
| `无租金消融` ($\rho=0$) | 4B | 60.2% | — | — | — | — | *(评测中)* | 思维膨胀，复读触发门控 |
| `丢弃历史消融` (`discard`) | 4B | 62.9% | — | — | — | — | — | 撞墙多 `+24` 次 |
| **`Dory-4B-RentPO`（本文）** | **4B** | **64.0%** | **84.2%** | **49.55%** *(`-7.2%` 思考)* | **46.13%** | **47.10%** *(Lockbox)* | **65.11%** | **`IFEval +2.6 pp`, `MATH-500 85.2%`** |

![BFCL-MT 800 细分维度对比](figures/assets/bfcl.png)

---

## ⚡ 30 秒快速上手与复现校验

```bash
git clone https://github.com/para-rsi/rentpo.git
cd rentpo
pip install -e ".[dev]"

# 1. 运行全部核心单元测试（双货币核算、跨架构 KV 模型、Write-or-Loop 边界、RentPO 留一优势与 KL 锚定）
pytest -v

# 2. 校验全量封盘 SHA-256 总账与因果消融单调性
python3 scripts/verify_receipts.py
```

开源协议：[Apache-2.0](LICENSE)。模型权重部署见 [models/MODEL_CARDS.md](models/MODEL_CARDS.md)。
