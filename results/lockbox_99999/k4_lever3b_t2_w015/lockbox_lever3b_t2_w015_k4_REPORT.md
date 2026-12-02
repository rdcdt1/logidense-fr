# K=4 Listwise + BlindCodeAudit Frontier-Hard Report: `lockbox_lever3b_t2_w015_k4`

- **Adapter:** `adapters/native_mg_halt_v4_super/final` | **Loop:** `adapters/looped_qwen3_v2_rlvr/final` (`T=2`, `omega=0.15`) | **Stopper Dir:** `stopper_lab/outputs/v4_super` | **K:** `4` | **α_lw:** `0.4`

| Suite | n | pass@1 | MV@K | Hyb wMV2@K | **Hyb+LW+Audit wMV2@K** | Oracle@K | Hyb AUROC | LW AUROC | Pair LW | Audit Vetoes | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` | 25 | 12.0% | 32.0% | 32.0% | **32.0%** | 48.0% | 0.6819 | 0.4988 | 0.525 | 0 | 60.11 |
| `math_l5` | 25 | 28.0% | 36.0% | 36.0% | **36.0%** | 36.0% | 0.7803 | 0.7827 | 0.8125 | 0 | 60.17 |
| `mmlu_pro_stem` | 25 | 48.0% | 44.0% | 48.0% | **48.0%** | 68.0% | 0.8081 | 0.765 | 0.5172 | 0 | 39.49 |
| `physics_hard` | 21 | 57.1% | 66.7% | 61.9% | **61.9%** | 66.7% | 0.7323 | 0.7125 | 0.6923 | 0 | 37.8 |
