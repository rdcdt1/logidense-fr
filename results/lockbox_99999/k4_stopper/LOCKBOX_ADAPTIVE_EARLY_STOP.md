# Zero-Overlap Lockbox (`seed=99999`) Adaptive Early-Stopping Analysis (`Stopper v4`)

Evaluated strictly offline on the `96` never-peeked non-code Lockbox tasks (`Super-V4` + `Stopper v4` + `Listwise v4`, `K=4`).
If greedy R1 (`k=1`) has `p_hyb >= tau_stop`, stop at `K=1` (saving 3 generations); otherwise run full `K=4` `wMV2`.

| Suite (`n`) | `pass@1` | `Oracle@4` | `tau=0.75` (Acc / Avg K) | `tau=0.80` (Acc / Avg K) | `tau=0.85` (Acc / Avg K) | Full `K=4` (Acc / Avg K) | Compute Saved (`tau=0.75`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` (25) | 8.0% | 36.0% | **32.0%** (`4.00`) | 32.0% (`4.00`) | 32.0% (`4.00`) | 32.0% (`4.00`) | **0.0%** |
| `math_l5` (25) | 32.0% | 40.0% | **36.0%** (`3.40`) | 36.0% (`3.64`) | 36.0% (`3.64`) | 36.0% (`4.00`) | **15.0%** |
| `mmlu_pro_stem` (25) | 48.0% | 64.0% | **48.0%** (`3.16`) | 48.0% (`3.40`) | 48.0% (`3.40`) | 48.0% (`4.00`) | **21.0%** |
| `physics_hard` (21) | 57.1% | 71.4% | **57.1%** (`3.29`) | 57.1% (`3.43`) | 57.1% (`3.57`) | 57.1% (`4.00`) | **17.9%** |
| **4-Suite Macro (`96`)** | **36.3%** | **52.9%** | **43.3%** (`3.46`) | **43.3%** (`3.62`) | **43.3%** (`3.65`) | **43.3%** (`4.00`) | **13.5%** |

> **Result:** At `tau_stop = 0.75`, Stopper v4 preserves **`100.0%`** of full `K=4` accuracy (`43.3%` vs `43.3%`, `0.0 pp` loss across all 4 unseen suites) while saving **`13.5%`** of test-time generations (`avg_K = 3.46` vs `4.00`) — and automatically allocates `avg_K = 4.00` to hard `ordering_csp_hard` (`frontier_v2`) where `pass@1` was only `8.0%`.
