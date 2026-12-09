# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `coda_pp_rlvr_v1_marlin_t3_w015_2048_n50`

- **Model:** `marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507` | **Adapter:** `None` | **Loop:** `adapters/coda_pingpong_rlvr_v1/final` (`T=3`, `omega=0.15`) | **max_new:** `2048`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `math_l5` | 50 | **62.0%** (31/50) | 1445t | 38.0% | 0.15 | 56.52 |
| `mmlu_pro_stem` | 50 | **58.0%** (29/50) | 1214t | 28.0% | 0.15 | 58.51 |
| **External Suites Mean (2)** | — | **60.0%** | — | — | — | — |
| **All Suites Macro Mean (2)** | — | **60.0%** | — | — | — | — |
