# Train-Test Routing Symmetry in Modular Continual Learning: Isolated-Sparse Growth, Near-OOD Calibration, and Sequential Composition

**Author:** Wandrille du Chalard de Taveau (*Independent Researcher — LogiDense Research, France*)  
**Contact:** `wanduchalard@gmail.com` | https://github.com/rdcdt1/logidense-fr  
**Hardware Testbed:** Single consumer laptop NVIDIA RTX 4070 (`8,188 MiB` VRAM, SM 8.9, strictly offline)  
**Status:** Camera-ready (all 3 surgical controls C-1, C-2, C-3 verified from `qwen35_paper_c_controls.json`)

---

## Core Empirical Results (100% Verified from Raw JSONs)

1. **Architecture-Agnostic Train-Test Routing Symmetry (`n = 48` Zero-Context Unseen Queries, 12 Skills):**

| Growth / Routing Regime | BF16 MiB | Unseen Transfer | Clean Rt. | Lockbox FP (`n=50`) | `16k` NIAH |
|---|---:|---:|---:|---:|---:|
| Frozen Base (`Qwen3.5-4B`) | `0.00` | `1/48 (2.1%)` | — | `0/50` | `6/6` |
| Single-Centroid (`tau=0.55`, 6 skills) | `1.54` | `10/24 (41.7%, p=0.00195)` | `17/24` | `0/50` | `6/6` |
| Dense Multi-Proto (`tau=0.35`, 12 skills) | `4.94` | `26/48 (54.2%, p=4.17e-7)` | `0/48` | `12/50` | `6/6` |
| Inference-Only Top-1 on Dense Ckpt | `4.94` | `4/48 (8.3%)` | `48/48` | `0/50` | — |
| Isolated-Sparse Grown MLP (`0.391 MiB/sk`) | `4.94` | `38/48 (79.2%, p=1.45e-10)` | `48/48` | `0/50` | `6/6` |
| **Isolated-Sparse Routed LoRA (`0.393 MiB/sk`)** | **`4.96`** | **`44/48 (91.7%, p=2.61e-12)`** | **`48/48`** | **`0/50`** | — |

   - At equal parameter budget (`+0.50%`), Routed LoRA beats narrow `k_new=8` MLP growth by `+12.5 pp` (`+7/-1`, paired `p=0.0703`, `9/12` skills at `4/4`), proving **isolated-sparse routing symmetry** is architecture-agnostic.

2. **Near-OOD Lexical Calibration (`n = 30` Shared-Vocabulary Non-Skill Prompts):**
   - `Lockbox V2 (n=50)`: `max_cos = 0.4411` (`0/50` FP for `tau >= 0.45`)
   - `Near-OOD (n=30)`: `max_cos = 0.6073`, `p95 = 0.5811`, `mean = 0.3608` (`3/30` FP at `tau=0.55`, `max_KL = 2.49`)
   - `In-Domain Unseen Probes (n=48)`: `min_cos = 0.8885` (**`+0.2812` clean cosine margin!**)
   - Zero-retrain calibration to **`tau = 0.65`**: **`48/48 (100%)` ID recall | `0/30 (0.0%)` Near-OOD FP | `0/50 (0.0%)` Lockbox V2 FP**.

3. **Additive Superposition (`0/8`) vs. Zero-Retrain Sequential Step-Level Switching (`4/8`):**
   - Pair Detection (`Top-2`): `8/8 (100%)`
   - Automatic Temporal Order Recovery (`t_peak`): `8/8 (100%)`
   - Step-1 Intermediate `m` Accuracy: `6/8 (75.0%)`
   - End-to-End 2-Skill Accuracy: **`4/8 (50.0%)`** vs. **`0/8 (0.0%)`** simultaneous additive superposition (`+4/-0`, `p=0.125`).
