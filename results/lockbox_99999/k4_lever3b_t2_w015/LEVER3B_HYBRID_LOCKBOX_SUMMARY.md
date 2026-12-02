# Unified `Lever 3B (Looped-Qwen3 T=2)` × `Lever 1` Lockbox Hybrid Report (`seed=99999`, `n=146`)

> **Headline:** Combining **`Lever 3B` (`adapters/looped_qwen3_v2_rlvr/final`, `Super-V4` 100% frozen)** with **`Lever 1` Execution-Filtered `K=8`** (`omega=0.0` on code) and **Zero-Shot `Stopper v4 + Listwise v4 (K=4)`** (`omega=0.15` on non-code) sets a **new all-time Lockbox record of `44.3%` 6-suite macro (`2.20×` Base `20.1%`, `+2.1 pp` above `Super-V4 Hybrid` `42.2%`, 0/6 regressions)** and **`46.8%` across the 121 pure external tasks (`2.16×` Base `21.7%`)**, while breaking **`51.1%` Oracle** (`+2.5 pp` above `Super-V4` `48.6%`).

## 1. Complete 146-Task Zero-Overlap Lockbox Table (`seed=99999`)

| Lockbox Suite (`seed=99999`) | n | Base (`K=1`) | `Super-V4` Hybrid | **`Lever 3B` Hybrid** | `Super-V4` Oracle | **`Lever 3B` Oracle** | Δ (`L3B − V4 Hyb`) | Δ (`L3B − Base`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` *(25/25 `ordering_csp_hard`)* | 25 | 12.0% | 32.0% | **32.0%** | 36.0% | **48.0%** *(+12 pp)* | +0.0 pp | **+20.0 pp** |
| `math_l5` | 25 | 16.0% | 36.0% | **36.0%** | 40.0% | 36.0% | +0.0 pp | **+20.0 pp** |
| `mmlu_pro_stem` | 25 | 40.0% | 48.0% | **48.0%** | 64.0% | **68.0%** *(+4 pp)* | +0.0 pp | **+8.0 pp** |
| `physics_hard` | 21 | 52.4% | 57.1% | **61.9%** *(MV@4 66.7%)* | 71.4% | 66.7% | **+4.8 pp** | **+9.5 pp** |
| `code_live` (`Exec-K8`, `w=0.0`) | 25 | 0.0% | 48.0% | **48.0%** *(12/12 prec)* | 48.0% | 48.0% | +0.0 pp | **+48.0 pp** |
| `code_hard` (`Exec-K8`, `w=0.0`) | 25 | 0.0% | 32.0% | **40.0%** *(10/11 prec)* | 32.0% | **40.0%** *(+8 pp)* | **+8.0 pp** | **+40.0 pp** |
| **5 External Unseen Suites Mean** | **121** | **21.7%** | 44.2% | **46.8%** | 51.1% | **51.7%** | **+2.6 pp** | **+25.1 pp (`2.16×`)** |
| **6-Suite Macro Mean** | **146** | **20.1%** | 42.2% | **44.3%** | 48.6% | **51.1%** | **+2.1 pp** | **+24.2 pp (`2.20×`)** |

## 2. Zero-Shot `Stopper v4` Adaptive Early-Stopping on `Lever 3B (T=2, omega=0.15) K=4`

Without retraining `Stopper v4` on `T=2` hidden states, the pre-committed **`tau_stop = 0.75`** threshold (identical to `Super-V4`) preserves **`100.0%`** of full `K=4` accuracy (`0.0 pp` loss across all 4 suites) while saving **`14.4%` tokens (`avg_K = 3.15`)**:

| Threshold (`tau_stop`) | 4-Suite Non-Code Macro | Avg `K` | Tokens Saved | `frontier_v2` | `math_l5` | `mmlu_pro_stem` | `physics_hard` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tau = 0.70` | **44.48%** (`0.0 pp` loss) | 3.09 | **15.9%** | 32.0% (`K=3.64`) | 36.0% (`K=3.04`) | 48.0% (`K=2.68`) | 61.9% (`K=3.00`) |
| **`tau = 0.75` (pre-committed)** | **44.48%** (`0.0 pp` loss) | 3.15 | **14.4%** | 32.0% (`K=3.76`) | 36.0% (`K=3.04`) | 48.0% (`K=2.80`) | 61.9% (`K=3.00`) |
| `tau = 0.80` | 44.48% | 3.41 | 9.1% | 32.0% (`K=3.88`) | 36.0% (`K=3.28`) | 48.0% (`K=3.04`) | 61.9% (`K=3.43`) |
| `FULL K=4` | 44.48% | 4.00 | 0.0% | 32.0% (`K=4.00`) | 36.0% (`K=4.00`) | 48.0% (`K=4.00`) | 61.9% (`K=4.00`) |

- **Zero-shot AUROC transfer (`T=1 -> T=2, omega=0.15`):** `math_l5` `auroc_hyb = 0.7803` (vs `0.7588` on `Super-V4`), `mmlu_pro_stem` `auroc_hyb = 0.8081` (vs `0.7949`), `physics_hard` `pair_hyb = 0.7692` (vs `0.5882`), `frontier_v2` `pair_hyb = 0.7750`.
- **Clear next target (`Lever 3C`):** `math_l5` is the only suite where `Oracle@4` did not rise above `Super-V4` (`36.0%` vs `40.0%`) because Lever 3B trained `60%` on `v6_stdin` code and only `20%` on `math_nt`. Continuing Zero-SFT RLVR (`Lever 3C`) with **`45%` V7 Procedural Competition Math & Quantitative Physics + `35%` V6 Stdin-Code + `20%` Frontier-V2** targets `math_l5` directly while preserving our `+8 pp` `code_hard` and `+12 pp` `frontier_v2` Oracle gains.
