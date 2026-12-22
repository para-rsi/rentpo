# RentPO Model Checkpoints & Cross-Scale Reference Anchors

All RentPO checkpoints are trained purely on open-source backbones and verifiable multi-turn RLVR data with zero proprietary API distillation. Every weight file is SHA-256 pinned prior to once-only Lockbox evaluation.

## 1. Released RentPO Checkpoints (Planned HuggingFace Collection: `para-rsi/rentpo`)

| Model | Backbone | Architecture | `f_full` | Recommended Serving | Headline Verified Results | SHA-256 Pin |
|---|---|---|---:|---|---|---|
| **`para-rsi/Dory-4B-RentPO`** *(Flagship)* | `Dory-1.0-4B` (4B) | Hybrid-SWA Looped (`last-loop` KV) | `0.25` | `r=2` via `dory_turn` vLLM plugin | `ST-ID 4k 64.0%` (`8k 84.2%`, `-6.7%` th), `ST-OOD 49.6%` (`-7.2%` th), `BFCL-MT 46.1%`, `BFCL-Mem 47.1%`, `τ² 65.9%` (`-10.3%` th, `retail 78.5%`), `IFEval 84.3%`, `MATH-500 85.2%`, `0%` H100 `64k` plugin overhead | `07142f9e...` |
| **`para-rsi/Qwen3.5-4B-RentPO`** *(Cross-Arch #2)* | `Qwen3.5-4B` (4B) | Hybrid-GDN Dense | `0.25` | Standard `vLLM` (`qwen3_xml`, `T=0.6`) | `Dev-85 52.35%` (`+7.65 pp`), `zt_canary 100.0%` (`0.0%` spurious), `th -9.9%`, `BFCL-MT 45.50%` (`+36.62 pp` full rescue vs naive `8.88%`), `ST-ID 4k 41.33%` (`-2.3%` th) | `288b2a44...` |
| **`para-rsi/Qwen3-4B-RentPO`** *(Cross-Arch #3)* | `Qwen3-4B` (4B) | Pure Full-Attention Dense | `1.00` | Standard `vLLM` (`hermes`, `T=0.6`) | `Dev-85 27.65%` (`+2.35 pp`), `zt_canary 100.0%` (`0.0%` spurious), OOD `ST-ID 4k 23.11%` (`+2.67 pp`) / `8k 24.00%` (`+1.33 pp`) | `3417e9c9...` |

## 2. Cross-Scale Reference Backbones Evaluated (`2.6B → 26.4B MoE`)

| Reference Model | Scale | Architecture | Role in Study |
|---|---:|---|---|
| **`Ouro-2.6B`** | 2.6B | Pure Full-Attn Looped (`last-loop`) | Native `4.00×` persistent KV isolation proof (`r=4` vs `per-pass`) & `TIM` parity (`9.16e-4`). |
| **`Qwen3.5-9B`** | 9B | Hybrid-GDN Dense | `2.25×` dense anchor across `ST-ID/OOD`, `BFCL-MT`, `BFCL-Mem`, `AutomationBench`, and `64k` H100 SLO. |
| **`Inkling-2-Mini`** | 26.4B MoE | Looped MoE (`r=1/3/5`, `per-pass`) | `6.6×` looped MoE upper anchor across 36,000 core `StateTrack` rows (`k=64` zero-refit `ρ=0.90, MAE 9.6pp`) & 6,000 paired dynamic-routing episodes (`+0.97 pp` CI > 0, `-35.8%` compute vs `r=5`). |
| **`Qwen3.8-27B`** | 27B | Dense | Fixed user simulator in `τ²/τ³-bench` only (never evaluated as an agent to prevent self-simulator bias). |

## 3. Serving `Dory-4B-RentPO` with Zero-Overhead `vLLM` Plugin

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
