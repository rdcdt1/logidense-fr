# 16-Bit BF16 Host-RAM Engram Sidecar Verdict & Final `LogiDense-Unified-4B` Architecture Blueprint

**Date:** 2026-12-14  
**Hardware & Backbone:** Single Laptop RTX 4070 (`8,188 MiB` VRAM, 100% local offline) | Frozen `uint4-asym-g64` Marlin INT4 `Qwen3-4B-Instruct-2507` (`2.566 GB` VRAM, SNR `21.05 dB`).  
**Engram Artifacts:** `engram_sidecar.py`, `eval_engram_sidecar_bench.py`, `tests/test_engram_sidecar.py` (`4/4` CPU PASS), `results/niah_memory/engram_sidecar_bench.json` (`2,541.5s` live GPU).

---

## Part 1: Empirical Verdict on 16-Bit BF16 Host-RAM Dynamic Engram Sidecar

We implemented DeepSeek-Engram's exact multi-head deterministic 2/3-gram hash table in **Host CPU RAM (`0.0 MB` GPU table VRAM, `4.19 MB` BF16 Host RAM)** + **context-aware gated residual sidecar** (`L2, L15`, `2.66M` GPU params, step-0 bit-exact `0.0` drift) on frozen `Qwen3-4B` Marlin INT4 and tested it head-to-head against our verified `LivingPlasticOverlay` & Tiered Episodic Memory baselines:

| Experiment (`0`-Context on Frozen `Qwen3-4B`) | BF16 Host-RAM Engram (`L2, L15`) | `LivingPlasticOverlay` (`r=8 / r=16`, `L12..28`) | 3-Layer Tiered Episodic RAG |
|---|---:|---:|---:|
| **Near-Duplicate Numeric IDs (`Unit-0001..0016`)** | `0.0% (0/16)` (`CE 7.75 → 2.74`, `KL=0.0042`) | `12.5% / 18.8%` | *(exact via Tier 1)* |
| **Near-Duplicate Numeric IDs (`Unit-0001..0064`)** | `0.0% (0/32)` (`CE 7.67 → 1.48`, `KL=0.0018`) | — | *(exact via Tier 1)* |
| **Distinct Entities (`N=64`, Verbatim / Paraphrase)** | `6.2% (2/32) / 0.0%` (`KL=0.0027`, `+9.4%` lat) | `28.1% / 29.2%` (`r=16: 46.9% / 50.0%`) | **`83.3–100.0%`** |
| **Distinct Entities (`N=128`, Verbatim / Paraphrase)** | `12.5% (4/32) / 0.0%` (`KL=0.0030`, `+21.1%` lat) | — | **`83.3–100.0%`** |

### Precision Ablation on the Exact Trained `N=128` Engram Table (`Exp 3B`)
| Table Precision | `0`-Ctx Verbatim Recall | Active-Slot SNR (dB) | Host RAM Footprint | GPU Table VRAM | Anchor KL |
|---|---:|---:|---:|---:|---:|
| `FP32` (32-bit) | `12.5% (4/32)` | `999.00 dB` | `8.389 MB` | **`0.0 MB`** | `0.00263` |
| **`BF16` (16-bit)** | `12.5% (4/32)` | **`55.54 dB`** | **`4.194 MB`** | **`0.0 MB`** | `0.00304` |
| `INT8` (per-row) | `12.5% (4/32)` | `46.83 dB` | `2.163 MB` | **`0.0 MB`** | `0.00334` |
| `INT4` (`g=32`) | `12.5% (4/32)` | **`22.30 dB`** (`-33.2 dB`!) | `1.180 MB` | **`0.0 MB`** | `0.00304` |
| `INT2` (`g=32`) | `12.5% (4/32)` | **`4.87 dB`** (`-50.7 dB`!) | `0.655 MB` | **`0.0 MB`** | `0.00329` |

### Brutally Honest Takeaway on Engram
1. **Why post-hoc Engram failed on frozen `Qwen3-4B`:** DeepSeek/Qwen4 Engram works because **all 36 backbone layers are co-trained from scratch** to attend to early-layer $N$-gram residual injections and route them forward across tokens. Bolting a local 2/3-gram residual hook onto already-frozen `L2/L15` cannot steer multi-token answer generation 6–8 tokens later (`0%` on `Unit-XXXX`, `6–12.5%` on distinct entities, `0%` on paraphrases).
2. **When 16-bit BF16 Engram DOES apply:** Confirmed the **`-33.2 dB` SNR cliff** when dropping Engram tables from `BF16` (`55.5 dB`) to `INT4` (`22.3 dB`). If we ever adopt a **natively Engram-pretrained backbone** (e.g., Qwen4 / DeepSeek Engram), keep its Engram table in **16-bit BF16 (or `Q8_0`) in Host RAM** while quantizing dense layers to 4-bit — **do NOT bolt a post-hoc Engram onto frozen `Qwen3-4B`**.

---

## Part 2: Final `LogiDense-Unified-4B` Best-of-Everything Architecture Blueprint

Combining **strictly the verified winners** from our full RTX 4070 research campaign (fitting comfortably in **`~4.1–4.6 GB` VRAM** on an `8 GB` laptop GPU):

### Kept Winners (Every Number Verified Live on RTX 4070)
1. **Frozen Base Engine (`2.57 GB` VRAM):** `Qwen3-4B-Instruct-2507` in `Marlin uint4-asym-g64` (`21.05 dB` SNR, zero disk overhead).
2. **Cognitive Reasoning Core (`+0.10 GB` VRAM):** `CoDA PingPong RLVR v1` (`[12..21]`, `13.26M` params, `T=3, omega=0.15`) — **`62.0%` vs `46.0%`** on sealed `math_l5` (`+16.0 pp`, `+8/-0`, McNemar `p=0.00781`), `24.0%` vs `22.0%` on `code_live` (`2.1×` lower truncation), `50.0%` on AIME `n=10` w/ `[CAS]` retro KV refinement.
3. **Lossless Decode Accelerator (`+1.02 GB` static KV/CG):** Dual-Graph Shared-Stem Self-Speculative `T=1 → T=3` — **`40.01 tok/s`** (`1.65×` vs `T=3`, `81.8%` of `T=1` speed, `94.6–98.2%` acceptance, bit-exact `T=3` output, `0 MB` extra draft weights).
4. **Latent World-Model Co-Pilot (`+0.01 GB` VRAM):** `1.36M`-param `StepJEPA + SIGReg` dynamics & outcome critic on Layer 17 — **`0.776 AUROC` at token `128`** (`+0.125` over Logprob, `+0.047` over matched `Static-Probe`), **`0.938 AUROC` at full**, `1.80×` rollout effective rank via `SIGReg`, retaining **`96.9%`** of correct solutions while saving **`16.4%`** decode tokens via `@384t` early-abort.
5. **3-Layer Tiered Episodic Memory + Infinite I/O (`0 MB` extra VRAM, `4.5–14 MB` CPU RAM):**
   - *Layer 1 (Working, 7d)* raw chunks + *Layer 2 (Mid-Term)* zero-oracle `8.65×` weekly digest + **Sentence-Level Hybrid Reranker** (`top-20 → top-12`): **`83.3%`** on a 90-day `367K`-token high-entropy history (`6/6` multi-month evolution, `4/4` `D=16` look-alike flood, `4/4` core, `4/4` absent abstain), **`100.0% (12/12)`** on `593,716`-token NIAH at flat `3.03 GB` VRAM, and **`6,144`-token** continuous rollover output at flat `22 tok/s`.
6. **Living Neocortical Plasticity (`+0.01 GB` VRAM, `2.6–5.2 MB` BF16/INT8):** `LivingPlasticOverlay` with `KL <= 0.035` trust-region guard strictly reserved for **procedural/behavioral habits & outcome-verified skill compilation** — **`100.0% (20/20)`** `0`-ctx habit internalization on unseen topics (vs `20.0%` Flat RAG at `+404t`), and **`+8.00 pp` (`46% → 54%`, `-91t`, `-21.2%` draft rejections, `KL=0.00073`)** standalone `T=1` lift from compiling just `298` outcome-verified `T=3` pivots.

### Explicitly Cut (Empirically Disproven on Frozen `Qwen3-4B`)
- **Post-hoc bolted-on `N`-gram Engram (`0–12.5%`):** Requires pretraining co-adaptation of the backbone.
- **Pure-neural `512t` mean-pooled chunk RAG (`0–8.3%`):** Suffers `25×` signal dilution & hubness.
- **High-cardinality trivia / numeric IDs in LoRA plastic weights (`12.5%` Unit-IDs, `28%` @ `N=64`):** Keep trivia in Tiered Episodic RAG; keep plastic weights for habits & verified skills.
- **Compiling unverified/truncated `T=3` traces (`-5.0 pp`):** Gate skill compilation strictly on verified solutions.
- **Passive 1-layer Procrustes `LLM → JEPA → LLM` injection without a trained receiver (`+2 pp` Lookahead / `-2 pp` Planned):** Procrustes (`273×` safer than MLP) solves the geometric bridge, but large lifts require a trained receiver gate.
