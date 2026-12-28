# Learned Future-Attention Salience for $O(1)$ KV Consolidation in Hybrid Linear-Attention LLMs

**Author:** Wandrille du Chalard de Taveau (*Independent Researcher — LogiDense Research, France*)  
**Contact:** `wanduchalard@gmail.com` | https://github.com/rdcdt1/logidense-fr | [Interactive Colab T4 Demo](https://colab.research.google.com/github/rdcdt1/logidense-fr/blob/main/paper_b/demo/Paper_B_Interactive_Demo.ipynb)  
**Hardware Testbed:** Single consumer laptop NVIDIA RTX 4070 (`8,188 MiB` VRAM, SM 8.9, strictly offline)

---

## Abstract

Hybrid linear-attention language models such as `Qwen3.5-4B` replace 24 of 32 Transformer layers with fixed-$O(1)$-state Gated Delta Networks, yet their remaining 8 full-attention layers still incur linear $O(L)$ KV-cache growth. We introduce **Internalized $O(1)$ Learned KV-Consolidation**, a lightweight per-KV-head module trained in **21.4–71.4 s** (`3,140.3 MiB` peak VRAM) via exact layer-local post-RoPE SDPA distillation over 72 disjoint `1.5k–2.1k` sequences while keeping the 4-bit quantized backbone strictly frozen (`KL = 0.000`).

Across strictly offline evaluations with **`0.00 MiB` external CPU spill**:
1. **Hybrid Division-of-Labor & Competitor Knockout:** Crisp `learned_salience_only` (`1.06M` params = **`2.02 MiB`** BF16) cuts held-out SDPA error by **`-53.7%`** (`0.06981 -> 0.03230`) and achieves **`12/12` (100%)** evicted `4k–32k` NIAH (`p = 0.00049`), **`9/9` (100%)** real `16k–64k` multi-hop QA (`p = 0.00391`), and **`4/6` (66.7%)** custom RULER-style `16k–32k` diagnostics (`100%` Multi-Value & 4-Hop Variable Tracking) — while `StreamingLLM`, `KV-Norm`, `learned_latent_only`, `DeltaS` (`arXiv:2609.27470`), and true accumulated post-RoPE `H2O` all score **`0%`**.
2. **Cross-Architecture Mechanistic Proof:** On dense 36-layer `Qwen3-4B` (`0` GDN layers, `24.99M` params), `learned_salience_only` still wins all 5 baselines (`-42.1%` SDPA err, `3/9` vs `0/9` NIAH), yet hybrid `Qwen3.5-4B` achieves **`3x` higher evicted recall** (`100%` vs `33.3%`) at **`4.7x` fewer total parameters** because its 24 GDN layers continuously carry residual context.
3. **Zero-Spill Scaling to `10.49M` Tokens, Multi-Fact Saturation & Unseen `8k` PPL:** Using fused Triton `causal_conv1d_fn` (`2.52x` faster, `3,074 tok/s`), our consolidator scales zero-shot to **`1.05M`**, **`2.10M`** (`20.00 MiB` KV), and **`10,485,760` tokens (`10.49M`, `5,120` folds)** at **`26.00 MiB`** fixed GPU KV (`75.50 MiB` total GPU state; `12,603x` smaller KV than `Qwen3.5-4B`'s `320 GiB`) via a verified extreme-value `M_sal` phase transition (`64 -> 128 -> 256`). At `16k`, raising runtime `M_sal` from `32 -> 512` (`0 s` retraining) scales `K = 4..32` simultaneous passcode recall from `40.6% -> 100.0%` (`32/32` passcodes), while unseen `8k` real-document perplexity stays rock-solid (`3.2212` vs `3.1728` rolling, `+0.048`, and `2.9899` Full-KV).
4. **Complementary Dual-Channel `4k` STEM Parity (`n=100`):** Standalone `2.02 MiB` `learned_salience_only` matches Full-KV on `MMLU-Pro STEM` (`35/50 = 70.0%`) and lifts `MATH Level-5` to `34/50` (`68.0%`, `+4.0 pp` over rolling), while adding Channel 2 (`learned_dual_channel`, `10.56 MiB`) lifts `MATH Level-5` to **`38/50` (`76.0%`)** vs `37/50` Full-KV (`73/100` vs `72/100` combined, `p = 0.0312` vs rolling).
5. **Manifold-Aligned Composition:** Stacking frozen-backbone `O(1)` KV with a `KL = 0.000` on-policy reflector preserves accuracy (`19/45` vs `18/45` Base), whereas stacking atop a `KL = 0.065`-shifted SFT LoRA collapses `MATH Level-5` (`68% -> 28%`, `p = 0.0129`).

---

## Key Summary Tables

### 1. Competitor Head-to-Head (`Qwen3.5-4B`, Equalized `M_sal` Budgets)

| Eviction Policy | Evicted NIAH 4k–32k (`n=12`) | Real QA 16k–64k (`n=9`) | RULER-Style 16k–32k (`n=6`) | Unseen 8k PPL |
|---|---:|---:|---:|---:|
| `Full O(L) KV` (`256 MiB` @ 8k) | — | — | — | `2.9899` |
| `naive_rolling` (StreamingLLM) | `0/12 (0.0%)` | `0/9 (0.0%)` | `0/6 (0/26 items)` | `3.1728` |
| `heuristic_deltas` (`DeltaS`) | `0/12 (0.0%)` | `0/9 (0.0%)` | `0/6 (0/26 items)` | `3.1639` |
| `heuristic_h2o_accum` (True H2O) | `0/12 (0.0%)` | `0/9 (0.0%)` | `0/6 (0/26 items)` | `3.1566` |
| **`learned_salience_only` (`2.02 MiB`)** | **`12/12 (100%, p=0.00049)`** | **`9/9 (100%, p=0.00391)`** | **`4/6 (100% MV & 4-Hop VT)`** | **`3.2212`** |

### 2. Cross-Architecture Proof: Dense `Qwen3-4B` (36L) vs. Hybrid `Qwen3.5-4B` (24 GDN + 8L)

| Method on Dense `Qwen3-4B` (36L) | Held-Out SDPA Err | vs. Roll | Dense Evicted NIAH (`n=9`) | Hybrid Evicted NIAH (`n=12`) |
|---|---:|---:|---:|---:|
| `naive_rolling` | `0.04625` | `0.0%` | `0/9 (0.0%)` | `0/12 (0.0%)` |
| `learned_latent_only` | `0.04386` | `-5.2%` | `0/9 (0.0%)` | `0/12 (0.0%)` |
| `heuristic_kv_norm` | `0.03736` | `-19.2%` | `0/9 (0.0%)` | `0/12 (0.0%)` |
| `heuristic_h2o_snapkv` | `0.03612` | `-21.9%` | `0/9 (0.0%)` | `0/12 (0.0%)` |
| `learned_dual_channel` | `0.02892` | `-37.5%` | `0/9 (0.0%)` | `11/12 (91.7%)` |
| **`learned_salience_only`** | **`0.02680`** | **`-42.1%`** | **`3/9 (33.3%)`** | **`12/12 (100%)`** |

### 3. Zero-Retrain Multi-Fact Capacity Saturation (`16,384t`, `K = 4..32` Buried Passcodes)

| Runtime `M_sal` | Fixed KV | `K=4` | `K=8` | `K=16` | `K=32` | Avg Recall |
|---:|---:|---:|---:|---:|---:|---:|
| `32` | `22.84 MiB` | `100%` | `37.5%` | `18.8%` | `6.2%` | `40.6%` |
| `64` | `23.84 MiB` | `100%` | `62.5%` | `18.8%` | `6.2%` | `46.9%` |
| `128` | `25.84 MiB` | `100%` | `100%` | `68.8%` | `75.0%` | `85.9%` |
| `256` | `29.84 MiB` | `100%` | `100%` | `100%` | `96.9%` | `99.2%` |
| **`512`** | **`37.84 MiB`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100.0%`** |

### 4. Sealed Lockbox V2 `4,096`-Token STEM Reasoning (`n=100`)

| KV Regime (`4,096t`) | `MATH L5` (`n=50`) | `MMLU-Pro STEM` (`n=50`) | Combined (`n=100`) | Max Fixed KV |
|---|---:|---:|---:|---:|
| Naive Rolling (`Win1024`) | `32/50 (64.0%)` | `32/50 (64.0%)` | `64/100 (64.0%)` | `57.62 MiB` |
| Full `O(L)` KV Baseline | `37/50 (74.0%)` | `35/50 (70.0%)` | `72/100 (72.0%)` | `153.44 MiB` |
| `learned_salience_only` (`2.02 MiB`) | `34/50 (68.0%)` | **`35/50 (70.0%)`** | `69/100 (69.0%)` | **`47.4–47.6 MiB`** |
| **`learned_dual_channel` (`10.56 MiB`)** | **`38/50 (76.0%, p=0.0312)`** | **`35/50 (70.0%)`** | **`73/100 (73.0%)`** | **`47.4–48.6 MiB`** |

### 5. Mutable-Fact 5× Conflicting Overwrite Audit (`16k + 32k`, `n=24`) & Zero-Retrain `SpanOverwriteBank` Fix

| Eviction Policy | Fixed KV | Strict `v5` (`n=24`) | Value-Exact `v5` | `16k` (`n=12`) | `32k` (`n=12`) | Stale (`v1–v4`) | Static NIAH (`n=12`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_rolling` (StreamingLLM) | `20.0 MiB` | `0/24 (0.0%)` | `0/24` | `0/12` | `0/12` | `0/24 (0.0%)` | `0/12` |
| `learned_salience_only` (token) | `20.0 MiB` | `0/24 (0.0%)` | `0/24` | `0/12` | `0/12` | `3/24 (12.5%)` | **`12/12`** |
| `token_nms_score_priority` | `20.0 MiB` | `0/24 (0.0%)` | `0/24` | `0/12` | `0/12` | `4/24 (16.7%)` | `12/12` |
| `token_nms_recency_priority` | `20.0 MiB` | `0/24 (0.0%)` | `0/24` | `0/12` | `0/12` | `2/24 (8.3%)` | `12/12` |
| `span64_no_overwrite` (`2×32t`) | `20.0 MiB` | `0/24 (0.0%)` | `0/24` | `0/12` | `0/12` | `11/24 (45.8%)` | `10/12` |
| `span64_key_overwrite` (`2×32t`) | `20.0 MiB` | `6/24 (25.0%)` | `9/24 (37.5%)` | `4/12` | `2/12` | `1/24 (4.2%)` | `10/12` |
| `span128_no_overwrite` (`4×32t`) | `22.0 MiB` | `0/24 (0.0%)` | `0/24` | `0/12` | `0/12` | `18/24 (75.0%)` | `10/12` |
| `span128_key_overwrite` (`4×32t`) | `22.0 MiB` | `11/24 (45.8%)` | `17/24 (70.8%)` | `5/12 (7/12 val)` | `6/12 (10/12 val)` | `1/24 (4.2%, -94.4%)` | `10/12` |
| **`span128_centered_overwrite` (vec., `2.9–3.1k tok/s`)** | **`22.0 MiB`** | **`16/24 (66.7%)`** | **`19/24 (79.2%)`** | **`9/12 (10/12 val)`** | **`7/12 (9/12 val)`** | **`0/24 (0.0%)`** | `10/12` |

- **Continual `100k`–`256k` Horizon (`8` facts in `4` span slots, equalized `22.0 MiB` KV):** `naive_rolling` and `token_level_salience_nms` both score `0/16 (0.0%)`; `span_overwrite_bank` is the sole survivor (`2/8 = 25.0%` at `100k`, `1/8 = 12.5%` at `256k`, `0%` stale), bounded by 4-slot capacity saturation (`4×32t = 128` for 8 facts), false-overwrite churn (`349`/`887` triggers), and unvectorized Python fold loops (`507 tok/s`).
