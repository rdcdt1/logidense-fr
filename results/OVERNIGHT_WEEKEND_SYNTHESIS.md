# LogiDense-FR Overnight Weekend Synthesis (Tracks 1 → 2 → 3 → OOD → Qwen3.5-4B)

*Compiled `2026-11-28 08:20` across collaborative sessions `5b678180` (CPU forensics, Stopper v2/v3.5, Blind Audit, ALU v2, unified inference, Qwen3.5 shim) and `888edaae` (GPU Tracks 1–3, OOD/K=8, Qwen3.5 live verification).*

---

## 1. End-to-End Trajectory on Strictly Unseen `rlvr_val` (`disjoint_140` & `disjoint_he_80`)

| System Milestone | `disjoint_140` (`n=140`) | `disjoint_he_80` (`n=80`) | `full_val` (`n=200`) | Unseen `C→W` | R1 Ans-AUROC (`disj_140`) |
|---|---:|---:|---:|---:|---:|
| Thinker v2 No-ALU `pass@1` | 66.43% | 62.50% | 65.00% | 0.00% | 0.6825 (`H1 q_t`) |
| Thinker v2 No-ALU + Stopper v2 `wMV2@4` | 70.71% | 67.50% | 71.50% | 0.00% | 0.8385 (`StepTx v2 no-q`) |
| **Track 1:** Thinker v2 + **Native Symbolic ALU v1** `pass@1` (zero training, zero Z3) | 80.00% | 78.75% | 80.50% | 0.00% | 0.7363 (`S2` ALU-shifted) |
| **Track 1:** Thinker v2 + ALU v1 + Stopper v2 `Hybrid wMV2@4` | 83.57% | 82.50% | 85.00% | 1.43% | 0.7417 (`PromptXAttn v2`) |
| **Track 1 + v3.5 Selector** (CPU rescore: Blind Audit + Greedy Prior) | 84.29% | 83.75% | 85.50% | 0.71% / **0.00%** | — |
| **Track 2+3:** Thinker RLVR v3 (`--use-alu`) + **Stopper v3 `Adaptive wMV2@4 + BlindAudit (τ=0.85)`** (`mean_T = 2.29–2.37`, `-44%` extra toks) | **87.14%** (`Valid 65.71%`) | **88.75%** (`Valid 58.75%`) | **87.00%** (`Valid 68.50%`) | **0.00%** | **0.9137** (`PromptXAttn v3`) |
| **Track 2+3:** Thinker RLVR v3 (`--use-alu`) + **Stopper v3 `Hybrid6 wMV2@4`** (full `K=4`) | **87.86%** (`+21.43 pp` vs No-ALU p@1) | **88.75%** (`+26.25 pp` vs No-ALU p@1) | **87.00%** | **0.00%** (`disj`) | **0.9029** (`Hybrid6 v3`) |
| *Track 2+3 Oracle@4 Ceiling (`K=4`)* | *91.43%* | *91.25%* | *91.50%* | *0.00%* | — |

### Per-Family Breakdown on Strictly Unseen `disjoint_140` (`n=140`)

| Family | n | v2 No-ALU p@1 | v2 +ALU p@1 | v2 +ALU +S2 `wMV2` | v3 +ALU p@1 | **v3 +ALU +S3 `wMV2@4`** | v3 `Oracle@4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arithmetic` | 20 | 35.0% | 100.0% | 95.0% | 100.0% | **100.0%** | 100.0% |
| `set` | 21 | 71.4% | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% |
| `logic` | 24 | 91.7% | 91.7% | 100.0% | 87.5% | **100.0%** | 100.0% |
| `disjunctive` | 25 | 84.0% | 84.0% | 88.0% | 72.0% | **84.0%** | 92.0% |
| `ordering` | 24 | 50.0% | 50.0% | 58.3% | 45.8% | **75.0%** (`+16.7 pp`) | 75.0% |
| `graph` | 26 | 61.5% | 61.5% | 65.4% | 57.7% | **73.1%** (`+7.7 pp`) | 84.6% |

- **All 9 `arithmetic` + `set` + `logic` subfamilies** are at **`100.0%`** under `v3 + ALU + Stopper v3 wMV2@4`.
- **`ordering` (`disjoint_140`)** reached **`75.0%` — 100% of `Oracle@4`**, up `+16.7 pp` over Track 1 (`58.3%`), with `full_ordering` Stopper v3 AUROC at **`0.9774` (`StepTx`) / `0.9699` (`Hybrid6`)**.

---

## 2. Stopper v3 Breakthrough (Eliminating ALU Distribution Shift)

Forensics ([ALU_FORENSICS_REPORT.md](file:///c:/Users/Iphone/logidense-fr/stopper_lab/outputs/forensics/ALU_FORENSICS_REPORT.md)) revealed why Stopper v2 dropped from `0.83 → 0.74` on ALU drafts: its AUROC on `alu_hits == 0` stayed `0.8702`, but collapsed to **`0.3689`** on `alu_hits > 0` because injected ALU tokens caused surprise spikes.

Training **Stopper v3** (`DualHeadCompactStepTx` + `DualHeadPromptStepStopper` 3-seed ensembles, `Hybrid6 no-q`) directly on `1,116` Inline-KV ALU drafts + `280` synthetic `gold_trace_2r` pairs completely solved the shift ([POST_V3_CPU_ANALYSIS.md](file:///c:/Users/Iphone/logidense-fr/stopper_lab/outputs/v3_alu/post_cpu/POST_V3_CPU_ANALYSIS.md), [TRACK3_V3_ALU_PAIRED_REPORT.md](file:///c:/Users/Iphone/logidense-fr/stopper_lab/outputs/v3_alu/TRACK3_V3_ALU_PAIRED_REPORT.md)):

| Slice | n | Stopper v2 (`Hybrid`) | **Stopper v3 (`StepTx`)** | **Stopper v3 (`PromptXAttn`)** | **Stopper v3 (`Hybrid6`)** | H1 `q_t` |
|---|---:|---:|---:|---:|---:|---:|
| `disjoint_alu_hits > 0` | 50 | 0.3689 *(on v2+ALU)* | 0.9200 | **0.9644** | **0.9333** | 0.7244 |
| `disjoint_all` | 140 | 0.8033 *(on v3+ALU)* | 0.8984 | **0.9137** | **0.9029** | 0.6744 |
| `disjoint_he` | 80 | 0.8307 *(on v3+ALU)* | 0.9350 | **0.9381** | **0.9342** | 0.6172 |
| `full_val` | 200 | 0.8164 *(on v3+ALU)* | 0.9248 | **0.9340** | **0.9269** | 0.6535 |
| Internal cal ECE (`n=200`) | 200 | — | 0.0745 | 0.0642 | **0.0464** | — |

---

## 3. OOD Benchmarks & Plain-CoT Transfer

### Plain-CoT General Transfer (`eval_rlvr_transfer.py`, `n=50/cat` — [h1_v3_transfer_transfer_verdict.txt](file:///c:/Users/Iphone/logidense-fr/results/h1_v3_transfer_transfer_verdict.txt))
| Benchmark | Qwen3-4B Base | Thinker v3 (`final`) | Δ |
|---|---:|---:|---:|
| `code_creation` (HumanEval) | 80.0% (40/50) | **94.0% (47/50)** | **+14.0 pp** (all-time high!) |
| `math_bench` (MATH Level-5) | 30.0% (15/50) | **42.0% (21/50)** | **+12.0 pp** |
| `mmlu_pro` | 58.0% (29/50) | 56.0% (28/50) | -2.0 pp |
| `bbh` | 76.0% (38/50) | 72.0% (36/50) | -4.0 pp |
| **Big-5 Overall (`n=200`)** | **61.0%** | **66.0% (132/200)** | **+5.0 pp** |

### Zero-Shot OOD `BBH` with Stopper v3 (`n=40` hard, `K=4`, ZERO BBH training data — live from [saturday_push.log](file:///c:/Users/Iphone/logidense-fr/results/saturday_push.log))
- `pass@1`: `50.0%` → `MV@4`: `65.0%` → **`PromptXAttn v3 wMV2@4`: `67.5%` (`+17.5 pp` over `pass@1`, beating `MV@4` and `StepTx v3` `62.5%`!)** (`Oracle@4 = 77.5%`).
- Zero-shot OOD Ans-AUROC: **`PromptXAttn v3 = 0.8900`**, `Hybrid6 v3 = 0.8875`, `StepTx v3 = 0.8825` vs `Stopper v2 Hybrid = 0.8625`.

---

## 4. Zero-Gold Engineering Modules Built & Verified Overnight

1. **Blind Symbolic Trace Auditor ([blind_trace_audit.py](file:///c:/Users/Iphone/logidense-fr/stopper_lab/blind_trace_audit.py)):** `<0.2 ms` CPU, zero prompt/gold/Z3. Verified **`0 / 128` (`0.00%`) FPR on `process_valid=True` drafts** and **`33 / 44` (`75.0%`) recall on R1 failures** on Thinker v3 (`29 / 39 = 74.4%` and `0 / 131 = 0.00%` valid FPR on Track 1).
2. **Blind ALU v2 Extensions (prototyped in [alu_v2_prototype.py](file:///c:/Users/Iphone/logidense-fr/stopper_lab/alu_v2_prototype.py), promoted into [symbolic_alu.py](file:///c:/Users/Iphone/logidense-fr/symbolic_alu.py)):** Adds `: =` spaced chain sums, `CHAIN ... ; hops =`, and `CHECK: pos k =` indexing into the model's own `CHAIN:`. Audited across all 2,400 tasks: **`5,925 / 5,925` (`100.00%`) exact match, `0` false triggers**.
3. **Listwise Reranker Studies ([listwise_reranker.py](file:///c:/Users/Iphone/logidense-fr/stopper_lab/listwise_reranker.py), [late_listwise_stack.py](file:///c:/Users/Iphone/logidense-fr/stopper_lab/late_listwise_stack.py)):** Proved cross-candidate attention improves isolated scoring (`+5.07 AUROC / +9.38 Pair / +3.85 pp Bo4` on 5-fold CV `n=260`), while confirming `Hybrid6_noq` remains superior for calibrated global `K=1` halting (`ECE 0.0464` vs `0.1499`) and parameter-free symmetric `wMV2` + `BlindTraceAudit` dominates `K=4` selection.
4. **Unified Production Inference Engine ([logidense_infer.py](file:///c:/Users/Iphone/logidense-fr/logidense_infer.py) + [test_v35_and_infer.py](file:///c:/Users/Iphone/logidense-fr/stopper_lab/tests/test_v35_and_infer.py)):** Single clean API wiring auto-resolved `Thinker` (`v3 → v2`), `symbolic_alu` v2, `InlineBatchedExtractor`, `Stopper v3 Hybrid6 (no-q)`, `BlindTraceAudit` early-stop gate, and symmetric `GroupConsensusSelector`.

---

## 5. Monday `Qwen3.5-4B` Step-Up Readiness ([qwen35_compat_report.md](file:///c:/Users/Iphone/logidense-fr/results/qwen35_compat_report.md))

- **5/6 checks passed out of the box** on RTX 4070 8 GB (`37.0s`):
  - Loads text-only `Qwen3_5ForCausalLM` (`32` layers = `24` Gated DeltaNet `linear_attention` + `8` `full_attention`, `d_lm = 2560`, `vocab = 248,077`, `32.46M` LoRA params) in **`3,099 MiB` VRAM**.
  - 512-token `_chunked_lm_logps` RLVR backward pass peaks at just **`3,651 MiB` VRAM** (`3.49 s/step`, <45% of 8 GB!).
  - Inline tap hooks (`[15, 20, 26, 31]` + `norm`) and live `symbolic_alu` continuation (`STEP: z := y * 3 = 57`) work natively.
- **Only shim needed (`Qwen3_5DynamicCache` + `reorder_cache`):**
  - Already patched into [train_halting.py](file:///c:/Users/Iphone/logidense-fr/train_halting.py) by `888edaae` AND extended with a zero-`cat` preallocated full-attention buffer variant (`PreallocQwen3_5DynamicCache`) + full-attention tap-layer option (`[15, 19, 27, 31]`) in [qwen35_compat_helpers.py](file:///c:/Users/Iphone/logidense-fr/qwen35_compat_helpers.py).

---

## 6. Currently Running (`08:20`, GPU `5,676 MiB` / `55°C`, owned by `888edaae`)

Live log: [saturday_push.log](file:///c:/Users/Iphone/logidense-fr/results/saturday_push.log)
1. **Push A ([eval_saturday_ood_and_k8.py](file:///c:/Users/Iphone/logidense-fr/eval_saturday_ood_and_k8.py)):** Completed OOD `BBH` (`PromptXAttn v3 = 0.8900 AUROC / 67.5%`); now running OOD `MATH Level-5` (`n=50`, `K=4`, Plain-CoT & Mode-2+ALU v2) + **`Adaptive K=8` (`ALU v2 + Stopper v3 + BlindTraceAudit`)** on unseen `disjoint_140` targeting `90%+`.
2. **Push B ([verify_qwen35_pipeline.py](file:///c:/Users/Iphone/logidense-fr/verify_qwen35_pipeline.py)):** Live GPU verification of the `Qwen3_5DynamicCache` shim + stratified `n=60` zero-shot +ALU v2 baseline on `Qwen3.5-4B`.
3. **Push C:** 1 live RLVR backward step of `train_halting.py --model Qwen/Qwen3.5-4B --lora-target all-linear --use-alu`.
