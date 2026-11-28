# Saturday Push A Report: Zero-Shot OOD (BBH & MATH-L5) + Adaptive K=8 (ALU v2 + Stopper v3 + Blind Audit)

- **Adapter:** `C:\Users\Iphone\logidense-fr\adapters\native_mg_halt_v3\final` | **Elapsed:** `202.3 min`

## 1. Zero-Shot OOD Benchmarks (`K=4` Fresh-KV + Stopper v3 + ALU v2)

| Benchmark | n | ALU Hits | pass@1 | MV@4 | **Stopper v3 Hybrid wMV2@4** | PromptXAttn v3 wMV2@4 | Oracle@4 | v3 Hyb AUROC | v2 Hyb AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ood_bbh_mode2_alu` | 40 | 0 | 50.0% | 65.0% | **65.0%** | 67.5% | 77.5% | 0.8875 | 0.8625 |
| `ood_math_l5_cot` | 50 | 0 | 42.0% | 42.0% | **44.0%** | 44.0% | 48.0% | 0.8112 | 0.7849 |
| `ood_math_l5_mode2_alu` | 50 | 322 | 0.0% | 0.0% | **0.0%** | 0.0% | 0.0% | None | None |

## 2. Adaptive K-Scaling Law on `disjoint_140` (`ALU v2 + Stopper v3 + Blind Audit`)

| Strategy | **Final Ans** | Δ vs p@1 | Valid | C→W | W→C | mean_T | Extra Toks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `K1_greedy_alu_v2` | **77.86%** | +0.00 | 60.71% | 0.00% | 0.00% | 1.00 | 0 |
| `K4_adapt_wmv2` | **82.86%** | +5.00 | 64.29% | 1.43% | 6.43% | 2.37 | 361 |
| `K4_adapt_audit_wmv2` | **83.57%** | +5.71 | 62.86% | 0.71% | 6.43% | 2.37 | 361 |
| `K4_adapt_px_audit_wmv2` | **84.29%** | +6.43 | 64.29% | 0.00% | 6.43% | 2.20 | 336 |
| `K4_adapt_mv` | **83.57%** | +5.71 | 64.29% | 0.71% | 6.43% | 2.37 | 361 |
| `K4_oracle` | **87.86%** | +10.00 | 68.57% | 0.00% | 10.00% | 2.37 | 361 |
| `K8_adapt_wmv2` | **85.00%** | +7.14 | 65.00% | 0.71% | 7.86% | 4.20 | 850 |
| `K8_adapt_audit_wmv2` | **85.71%** | +7.86 | 66.43% | 1.43% | 9.29% | 4.20 | 850 |
| `K8_adapt_px_audit_wmv2` | **86.43%** | +8.57 | 66.43% | 0.71% | 9.29% | 3.80 | 792 |
| `K8_adapt_mv` | **85.00%** | +7.14 | 64.29% | 0.71% | 7.86% | 4.20 | 850 |
| `K8_oracle` | **92.14%** | +14.29 | 72.14% | 0.00% | 14.29% | 4.20 | 850 |

## 2. Adaptive K-Scaling Law on `disjoint_he_80` (`ALU v2 + Stopper v3 + Blind Audit`)

| Strategy | **Final Ans** | Δ vs p@1 | Valid | C→W | W→C | mean_T | Extra Toks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `K1_greedy_alu_v2` | **76.25%** | +0.00 | 53.75% | 0.00% | 0.00% | 1.00 | 0 |
| `K4_adapt_wmv2` | **83.75%** | +7.50 | 60.00% | 1.25% | 8.75% | 2.35 | 404 |
| `K4_adapt_audit_wmv2` | **83.75%** | +7.50 | 57.50% | 0.00% | 7.50% | 2.35 | 404 |
| `K4_adapt_px_audit_wmv2` | **83.75%** | +7.50 | 57.50% | 0.00% | 7.50% | 2.24 | 382 |
| `K4_adapt_mv` | **85.00%** | +8.75 | 60.00% | 0.00% | 8.75% | 2.35 | 404 |
| `K4_oracle` | **88.75%** | +12.50 | 63.75% | 0.00% | 12.50% | 2.35 | 404 |
| `K8_adapt_wmv2` | **86.25%** | +10.00 | 60.00% | 0.00% | 10.00% | 4.15 | 972 |
| `K8_adapt_audit_wmv2` | **85.00%** | +8.75 | 60.00% | 1.25% | 10.00% | 4.15 | 972 |
| `K8_adapt_px_audit_wmv2` | **86.25%** | +10.00 | 58.75% | 1.25% | 11.25% | 3.89 | 918 |
| `K8_adapt_mv` | **86.25%** | +10.00 | 58.75% | 0.00% | 10.00% | 4.15 | 972 |
| `K8_oracle` | **92.50%** | +16.25 | 65.00% | 0.00% | 16.25% | 4.15 | 972 |

## 3. Per-Family Breakdown on Strictly Unseen `disjoint_140` (Adaptive K=8 + ALU v2 + Blind Audit)

| Family | n | K=1 p@1 | Adapt K=4 +Audit | Adapt K=8 wMV2 | **Adapt K=8 +Audit** | K=8 Oracle |
|---|---:|---:|---:|---:|---:|---:|
| `arithmetic` | 20 | 100.0% | 95.0% | 95.0% | **95.0%** | 100.0% |
| `disjunctive` | 25 | 76.0% | 84.0% | 84.0% | **92.0%** | 92.0% |
| `graph` | 26 | 61.5% | 65.4% | 65.4% | **61.5%** | 84.6% |
| `logic` | 24 | 87.5% | 95.8% | 95.8% | **95.8%** | 95.8% |
| `ordering` | 24 | 50.0% | 66.7% | 75.0% | **75.0%** | 83.3% |
| `set` | 21 | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% |

