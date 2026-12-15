# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `multiloop_nested_cross_t3_w015_2048_n50`

- **Model:** `marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507` | **Adapter:** `None` | **Loop:** `adapters/multiloop_nested_cross_rlvr/final` (`T=3`, `omega=0.15`) | **max_new:** `2048`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `math_l5` | 50 | **54.0%** (27/50) | 1459t | 44.0% | 0.15 | 71.77 |
| `mmlu_pro_stem` | 50 | **64.0%** (32/50) | 1198t | 32.0% | 0.15 | 67.0 |
| **External Suites Mean (2)** | — | **59.0%** | — | — | — | — |
| **All Suites Macro Mean (2)** | — | **59.0%** | — | — | — | — |
