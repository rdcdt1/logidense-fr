# Frontier-Hard Benchmark Report: `qwen3_4b_v3_all6_cot_k1`

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` | **Adapter:** `adapters/native_mg_halt_v3/final` | **K:** `1` | **ALU v2:** `False`

| Suite | n | pass@1 | `wMV2@K` (Hyb) | `wMV2@K` (PX) | Oracle@K | Hyb AUROC | PX AUROC | ALU Hits | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` | 30 | **33.3%** | **33.3%** | 33.3% | 33.3% | 0.86 | 0.83 | 0 | 16.77 |
| `math_l5` | 30 | **30.0%** | **30.0%** | 30.0% | 30.0% | 0.8254 | 0.8148 | 0 | 17.48 |
| `mmlu_pro_stem` | 30 | **63.3%** | **63.3%** | 63.3% | 63.3% | 0.866 | 0.8517 | 0 | 13.92 |
| `physics_hard` | 30 | **46.7%** | **46.7%** | 46.7% | 46.7% | 0.7589 | 0.7723 | 0 | 11.56 |
| `code_live` | 30 | **3.3%** | **3.3%** | 3.3% | 3.3% | 0.4138 | 0.4138 | 0 | 17.72 |
| `code_hard` | 30 | **6.7%** | **6.7%** | 6.7% | 6.7% | 0.6607 | 0.6786 | 0 | 17.78 |

## Frontier-Hard v2 Per-Subfamily Breakdown

| Subfamily | n | pass@1 | wMV2@K | Oracle@K |
|---|---:|---:|---:|---:|
| `arith_inverse_crt` | 6 | **50.0%** | **50.0%** | 50.0% |
| `disjunctive_nested_sat` | 6 | **66.7%** | **66.7%** | 66.7% |
| `graph_waypoint_wsp` | 6 | **0.0%** | **0.0%** | 0.0% |
| `ordering_csp_hard` | 6 | **16.7%** | **16.7%** | 16.7% |
| `set_inclusion_exclusion` | 6 | **33.3%** | **33.3%** | 33.3% |
