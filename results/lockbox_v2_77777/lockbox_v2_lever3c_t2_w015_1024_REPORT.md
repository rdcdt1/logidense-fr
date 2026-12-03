# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `lockbox_v2_lever3c_t2_w015_1024`

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` | **Adapter:** `adapters/native_mg_halt_v4_super/final` | **Loop:** `adapters/looped_qwen3_v3_rlvr_v7/final` (`T=2`, `omega=0.15`) | **max_new:** `1024`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `aime_24_25` | 60 | **3.3%** (2/60) | 1004t | 95.0% | 0.15 | 45.09 |
| `olympiad_physics` | 50 | **10.0%** (5/50) | 865t | 62.0% | 0.15 | 40.88 |
| `frontier_v2` | 50 | **48.0%** (24/50) | 630t | 30.0% | 0.15 | 31.0 |
| `math_l5` | 50 | **50.0%** (25/50) | 733t | 42.0% | 0.15 | 37.31 |
| `mmlu_pro_stem` | 50 | **50.0%** (25/50) | 356t | 14.0% | 0.15 | 25.42 |
| `code_live` | 50 | **12.0%** (6/50) | 865t | 54.0% | 0.15 | 41.05 |
| `code_hard` | 50 | **18.0%** (9/50) | 860t | 50.0% | 0.15 | 40.61 |
| **External Suites Mean (6)** | — | **23.9%** | — | — | — | — |
| **All Suites Macro Mean (7)** | — | **27.3%** | — | — | — | — |
