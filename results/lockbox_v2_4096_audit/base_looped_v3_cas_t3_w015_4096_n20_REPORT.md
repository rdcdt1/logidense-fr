# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `base_looped_v3_cas_t3_w015_4096_n20`

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` | **Adapter:** `None` | **Loop:** `adapters/base_looped_v3_cas_rlvr/final` (`T=3`, `omega=0.15`) | **max_new:** `4096`

| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |
|---|---:|---:|---:|---:|---:|---:|
| `mmlu_pro_stem` | 20 | **55.0%** (11/20) | 2273t | 30.0% | 0.15 | 76.01 |
| `math_l5` | 20 | **60.0%** (12/20) | 2128t | 25.0% | 0.15 | 76.52 |
| `aime_24_25` | 20 | **30.0%** (6/20) | 3556t | 65.0% | 0.15 | 99.09 |
| `code_live` | 20 | **15.0%** (3/20) | 3610t | 75.0% | 0.15 | 100.9 |
| **External Suites Mean (4)** | — | **40.0%** | — | — | — | — |
| **All Suites Macro Mean (4)** | — | **40.0%** | — | — | — | — |
