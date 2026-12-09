# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `base_marlin_t1_2048_n50`

- **Model:** `marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507` | **Adapter:** `None` | **Loop:** `adapters/coda_pingpong_rlvr_v1/final` (`T=1`, `omega=0.0`) | **max_new:** `2048`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `math_l5` | 50 | **46.0%** (23/50) | 1524t | 50.0% | 0.00 | 30.98 |
| `mmlu_pro_stem` | 50 | **60.0%** (30/50) | 1236t | 34.0% | 0.00 | 30.45 |
| **External Suites Mean (2)** | — | **53.0%** | — | — | — | — |
| **All Suites Macro Mean (2)** | — | **53.0%** | — | — | — | — |
