# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `lever3c_4096_n20`

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` | **Adapter:** `adapters/native_mg_halt_v4_super/final` | **Loop:** `adapters/looped_qwen3_v3_rlvr_v7/final` (`T=2`, `omega=0.15`) | **max_new:** `4096`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `mmlu_pro_stem` | 20 | **40.0%** (8/20) | 738t | 10.0% | 0.15 | 35.74 |
| `math_l5` | 20 | **75.0%** (15/20) | 951t | 0.0% | 0.15 | 41.55 |
| `aime_24_25` | 20 | **35.0%** (7/20) | 3312t | 55.0% | 0.15 | 110.49 |
| `code_live` | 20 | **30.0%** (6/20) | 1434t | 5.0% | 0.15 | 55.42 |
| **External Suites Mean (4)** | — | **45.0%** | — | — | — | — |
| **All Suites Macro Mean (4)** | — | **45.0%** | — | — | — | — |
