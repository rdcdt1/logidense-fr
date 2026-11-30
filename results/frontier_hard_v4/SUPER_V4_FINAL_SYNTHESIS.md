# LogiDense-FR Master Frontier-Hard Synthesis (Base → v3 → Super-V4 → v4_soup → v5_mega Ablation)

## 1. Six-Suite Unsaturated Frontier-Hard Progression (`n=30/suite`, `180` Hard Problems)

| Frontier-Hard Suite | `Qwen3-4B Base` | `Qwen3.5-4B` | `Thinker v3` | `Super-V4` (K=1) | `v4_soup` (K=1) | `v5_mega` (Abl.) | `Super-V4 Hyb@4` | `Super-V4 LW4+Aud@4` | `Oracle@4` | Δ (`Routed K=4 − Base`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` | 13.3% | 16.7% | 33.3% | 46.7% | 33.3% | 36.7% | **50.0%** | **43.3%** | 56.7% | **+36.7 pp** |
| `math_l5` | 23.3% | 16.7% | 30.0% | 23.3% | 23.3% | 23.3% | **26.7%** | **30.0%** | 43.3% | **+3.3 pp** |
| `mmlu_pro_stem` | 50.0% | 50.0% | 63.3% | 60.0% | 60.0% | 60.0% | **70.0%** | **66.7%** | 80.0% | **+20.0 pp** |
| `physics_hard` | 33.3% | 30.0% | 46.7% | 50.0% | 50.0% | 26.7% | **46.7%** | **46.7%** | 50.0% | **+13.3 pp** |
| `code_live` | 0.0% | 3.3% | 3.3% | 10.0% | 10.0% | 6.7% | **20.0%** | **23.3%** | 23.3% | **+23.3 pp** |
| `code_hard` | 0.0% | 0.0% | 6.7% | 13.3% | 10.0% | 10.0% | **16.7%** | **20.0%** | 23.3% | **+20.0 pp** |
| **6-Suite Macro Mean (`180`)** | **20.0%** | **19.4%** | **30.6%** | **33.9%** | **31.1%** | **27.2%** | **38.3%** | **38.3%** | **46.1%** | **+19.4 pp** |

> **Blind Domain-Routed `K=4` (`Hyb wMV2@4` on non-code + `Hyb+LW4+BlindCodeAudit` on code):** **39.4%** (`+19.4 pp` / **`1.97×`** Base `20.0%`, capturing **`85.5%`** of `Oracle@4 = 46.1%`!)

## 2. Mode-2 + ALU v2/v3 Direct Benchmarks (`frontier_v2`, `code_reveng_mod`, `v5_algo_val`)

| Direct Mode-2 Suite | `Thinker v3` K=1 | `Super-V4` K=1 | `Super-V4` K=4 (`wMV2`) | `v5_mega` K=1 (ALU v3) |
|---|---:|---:|---:|---:|
| `frontier_v2` (Mode-2 +ALU) | `0.0%` (`0/50`) | **23.3%** | **26.7%** *(Orc 36.7%)* | — |
| `code_reveng_mod` (`n=80` +ALU) | 0.0% | **30.0%** | **36.7%** *(Orc 36.7%)* | **31.2%** |
| `v5_algo_val` (`n=80`, timed complexity + I/O algo + NT) | — | — | — | **27.5%** |

## 3. Stopper v4 + Listwise v4 + BlindCodeAudit Held-Out Verification

| Held-Out `rlvr_val` Suite | n | pass@1 | v3 wMV2@4 | v4 Hyb wMV2@4 | **v4+LW4+Audit** | Oracle@4 | v3 AUROC | v4 Hyb AUROC | **LW4 AUROC** | **LW4 Pair** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` | 40 | 35.0% | 35.0% | 32.5% | **32.5%** | 35.0% | 0.9395 | 0.9674 | **0.9739** | **0.6667** |
| `code_reveng_mod` | 60 | 36.7% | 36.7% | 35.0% | **36.7%** | 36.7% | 0.6162 | 0.9958 | **0.9906** | **0.6818** |

## 4. Strictly Disjoint Lockbox Anti-Overfitting Audit (`seed=99999`, SHA-256 0-Overlap with `dev_2026`, Plain-CoT `K=1`)

| Lockbox Suite (`seed=99999`) | n | Dev Base (`2026`) | Dev Super-V4 (`2026`) | Dev Δ | **Lockbox Base (`99999`)** | **Lockbox Super-V4 (`99999`)** | **Lockbox Δ** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` *(25/25 `ordering_csp_hard`)* | 25 | 13.3% | 46.7% | **+33.3 pp** | **12.0%** | **8.0%** | **-4.0 pp** |
| `math_l5` | 25 | 23.3% | 23.3% | **+0.0 pp** | **16.0%** | **32.0%** | **+16.0 pp** |
| `mmlu_pro_stem` | 25 | 50.0% | 60.0% | **+10.0 pp** | **40.0%** | **48.0%** | **+8.0 pp** |
| `physics_hard` | 21 | 33.3% | 50.0% | **+16.7 pp** | **52.4%** | **57.1%** | **+4.8 pp** |
| `code_live` | 25 | 0.0% | 10.0% | **+10.0 pp** | **0.0%** | **24.0%** | **+24.0 pp** |
| `code_hard` | 25 | 0.0% | 13.3% | **+13.3 pp** | **0.0%** | **24.0%** | **+24.0 pp** |
| **5 External Unseen Suites Mean** | **121** | **21.3%** | **31.3%** | **+10.0 pp** | **21.7%** | **37.0%** | **+15.4 pp** |
| **6-Suite Macro Mean** | **146** | **20.0%** | **33.9%** | **+13.9 pp** | **20.1%** | **32.2%** | **+12.1 pp** |
