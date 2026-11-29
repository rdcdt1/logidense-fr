# K=4 Listwise + BlindCodeAudit Frontier-Hard Report: `v4_super_k4_listwise`

- **Adapter:** `adapters/native_mg_halt_v4_super/final` | **Stopper Dir:** `stopper_lab/outputs/v4_super` | **K:** `4` | **α_lw:** `0.4`

| Suite | n | pass@1 | MV@K | Hyb wMV2@K | **Hyb+LW+Audit wMV2@K** | Oracle@K | Hyb AUROC | LW AUROC | Pair LW | Audit Vetoes | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` | 30 | 46.7% | 46.7% | 50.0% | **43.3%** | 56.7% | 0.7702 | 0.7816 | 0.6341 | 0 | 58.69 |
| `math_l5` | 30 | 23.3% | 30.0% | 26.7% | **30.0%** | 43.3% | 0.6098 | 0.6361 | 0.7273 | 0 | 64.66 |
| `mmlu_pro_stem` | 30 | 60.0% | 66.7% | 70.0% | **66.7%** | 80.0% | 0.7741 | 0.7241 | 0.6047 | 0 | 45.35 |
| `physics_hard` | 30 | 50.0% | 46.7% | 46.7% | **46.7%** | 50.0% | 0.6998 | 0.6945 | 0.92 | 0 | 37.2 |
| `code_live` | 30 | 10.0% | 20.0% | 20.0% | **23.3%** | 23.3% | 0.7164 | 0.7309 | 0.7273 | 87 | 69.99 |
| `code_hard` | 30 | 13.3% | 16.7% | 16.7% | **20.0%** | 23.3% | 0.6334 | 0.6139 | 0.7083 | 82 | 69.9 |
