# Frontier-Hard Benchmark Report: `qwen35_4b_nothink_all6_cot_k1`

- **Model:** `Qwen/Qwen3.5-4B` | **Adapter:** `None` | **K:** `1` | **ALU v2:** `False`

| Suite | n | pass@1 | `wMV2@K` (Hyb) | `wMV2@K` (PX) | Oracle@K | Hyb AUROC | PX AUROC | ALU Hits | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` | 30 | **16.7%** | **16.7%** | 16.7% | 16.7% | 0.5 | 0.5 | 0 | 71.05 |

## Frontier-Hard v2 Per-Subfamily Breakdown

| Subfamily | n | pass@1 | wMV2@K | Oracle@K |
|---|---:|---:|---:|---:|
| `arith_inverse_crt` | 6 | **0.0%** | **0.0%** | 0.0% |
| `disjunctive_nested_sat` | 6 | **66.7%** | **66.7%** | 66.7% |
| `graph_waypoint_wsp` | 6 | **0.0%** | **0.0%** | 0.0% |
| `ordering_csp_hard` | 6 | **16.7%** | **16.7%** | 16.7% |
| `set_inclusion_exclusion` | 6 | **0.0%** | **0.0%** | 0.0% |
