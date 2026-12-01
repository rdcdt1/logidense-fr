# K=4 Listwise + BlindCodeAudit Frontier-Hard Report: `lockbox_v4_super_k4`

- **Adapter:** `adapters/native_mg_halt_v4_super/final` | **Stopper Dir:** `stopper_lab/outputs/v4_super` | **K:** `4` | **α_lw:** `0.4`

| Suite | n | pass@1 | MV@K | Hyb wMV2@K | **Hyb+LW+Audit wMV2@K** | Oracle@K | Hyb AUROC | LW AUROC | Pair LW | Audit Vetoes | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `math_l5` | 25 | 32.0% | 36.0% | 32.0% | **36.0%** | 40.0% | 0.7588 | 0.8392 | 0.8947 | 0 | 56.87 |
| `mmlu_pro_stem` | 25 | 48.0% | 48.0% | 48.0% | **48.0%** | 64.0% | 0.7949 | 0.7418 | 0.5 | 0 | 39.33 |
| `physics_hard` | 21 | 57.1% | 57.1% | 57.1% | **57.1%** | 71.4% | 0.7778 | 0.7472 | 0.2353 | 0 | 30.34 |
| `frontier_v2` | 25 | 8.0% | 32.0% | 32.0% | **32.0%** | 36.0% | 0.713 | 0.8059 | 0.7931 | 0 | 57.76 |
