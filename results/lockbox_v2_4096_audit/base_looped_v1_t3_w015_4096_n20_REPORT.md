# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `base_looped_v1_t3_w015_4096_n20`

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` | **Adapter:** `None` | **Loop:** `adapters/base_looped_v1_rlvr_v8/final` (`T=3`, `omega=0.15`) | **max_new:** `4096`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `mmlu_pro_stem` | 20 | **70.0%** (14/20) | 2137t | 30.0% | 0.15 | 77.91 |
| `math_l5` | 20 | **65.0%** (13/20) | 2105t | 25.0% | 0.15 | 73.68 |
| `aime_24_25` | 20 | **30.0%** (6/20) | 3534t | 65.0% | 0.15 | 96.08 |
| `code_live` | 20 | **20.0%** (4/20) | 3413t | 70.0% | 0.15 | 100.14 |
| **External Suites Mean (4)** | — | **46.2%** | — | — | — | — |
| **All Suites Macro Mean (4)** | — | **46.2%** | — | — | — | — |
