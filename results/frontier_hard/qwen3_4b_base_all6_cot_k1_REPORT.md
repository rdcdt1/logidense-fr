# Frontier-Hard Benchmark Report: `qwen3_4b_base_all6_cot_k1`

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` | **Adapter:** `None` | **K:** `1` | **ALU v2:** `False`

| Suite | n | pass@1 | `wMV2@K` (Hyb) | `wMV2@K` (PX) | Oracle@K | Hyb AUROC | PX AUROC | ALU Hits | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` | 30 | **13.3%** | **13.3%** | 13.3% | 13.3% | 0.8365 | 0.7981 | 0 | 17.5 |
| `math_l5` | 30 | **23.3%** | **23.3%** | 23.3% | 23.3% | 0.7888 | 0.7267 | 0 | 17.35 |
| `mmlu_pro_stem` | 30 | **50.0%** | **50.0%** | 50.0% | 50.0% | 0.7556 | 0.7511 | 0 | 17.47 |
| `physics_hard` | 30 | **33.3%** | **33.3%** | 33.3% | 33.3% | 0.83 | 0.79 | 0 | 17.34 |
| `code_live` | 30 | **0.0%** | **0.0%** | 0.0% | 0.0% | None | None | 0 | 17.79 |
| `code_hard` | 30 | **0.0%** | **0.0%** | 0.0% | 0.0% | None | None | 0 | 17.77 |

## Frontier-Hard v2 Per-Subfamily Breakdown

| Subfamily | n | pass@1 | wMV2@K | Oracle@K |
|---|---:|---:|---:|---:|
| `arith_inverse_crt` | 6 | **0.0%** | **0.0%** | 0.0% |
| `disjunctive_nested_sat` | 6 | **33.3%** | **33.3%** | 33.3% |
| `graph_waypoint_wsp` | 6 | **0.0%** | **0.0%** | 0.0% |
| `ordering_csp_hard` | 6 | **0.0%** | **0.0%** | 0.0% |
| `set_inclusion_exclusion` | 6 | **33.3%** | **33.3%** | 33.3% |
