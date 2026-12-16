# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `layer_walker_v1_t3_w015_2048_n50`

- **Model:** `marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507` | **Adapter:** `None` | **Loop:** `adapters/layer_walker_rlvr_v1/final` (`T=3`, `omega=0.15`) | **max_new:** `2048`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `math_l5` | 50 | **42.0%** (21/50) | 1502t | 52.0% | 0.15 | 69.99 |
| `mmlu_pro_stem` | 50 | **56.0%** (28/50) | 1268t | 36.0% | 0.15 | 67.98 |
| **External Suites Mean (2)** | — | **49.0%** | — | — | — | — |
| **All Suites Macro Mean (2)** | — | **49.0%** | — | — | — | — |
