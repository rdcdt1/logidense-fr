# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `lockbox_v2_superv4_t1_1024`

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` | **Adapter:** `adapters/native_mg_halt_v4_super/final` | **Loop:** `adapters/looped_qwen3_v3_rlvr_v7/final` (`T=1`, `omega=0.0`) | **max_new:** `1024`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `aime_24_25` | 60 | **1.7%** (1/60) | 1010t | 96.7% | 0.00 | 31.57 |
| `olympiad_physics` | 50 | **8.0%** (4/50) | 834t | 56.0% | 0.00 | 29.33 |
| `frontier_v2` | 50 | **46.0%** (23/50) | 594t | 22.0% | 0.00 | 22.47 |
| `math_l5` | 50 | **46.0%** (23/50) | 734t | 46.0% | 0.00 | 26.83 |
| `mmlu_pro_stem` | 50 | **46.0%** (23/50) | 383t | 18.0% | 0.00 | 19.79 |
| `code_live` | 50 | **4.0%** (2/50) | 908t | 66.0% | 0.00 | 28.67 |
| `code_hard` | 50 | **14.0%** (7/50) | 915t | 68.0% | 0.00 | 29.15 |
| **External Suites Mean (6)** | — | **19.9%** | — | — | — | — |
| **All Suites Macro Mean (7)** | — | **23.7%** | — | — | — | — |
