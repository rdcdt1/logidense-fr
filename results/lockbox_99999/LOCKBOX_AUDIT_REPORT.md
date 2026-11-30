# Strictly Disjoint Lockbox Anti-Overfitting Audit (`seed=99999`, 0 Overlap with `seed=2026`)

Plain-English CoT (`K=1`, Mode-2 OFF, ALU OFF). Every problem verified SHA-256 disjoint from `dev_2026`.

| Suite | Lockbox n | Dev Base (`2026`) | Dev Super-V4 (`2026`) | Dev Δ | **Lockbox Base (`99999`)** | **Lockbox Super-V4 (`99999`)** | **Lockbox Δ** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frontier_v2` | 25 | 13.3% | 46.7% | **+33.3 pp** | **12.0%** | **8.0%** | **-4.0 pp** |
| `math_l5` | 25 | 23.3% | 23.3% | **+0.0 pp** | **16.0%** | **32.0%** | **+16.0 pp** |
| `mmlu_pro_stem` | 25 | 50.0% | 60.0% | **+10.0 pp** | **40.0%** | **48.0%** | **+8.0 pp** |
| `physics_hard` | 21 | 33.3% | 50.0% | **+16.7 pp** | **52.4%** | **57.1%** | **+4.8 pp** |
| `code_live` | 25 | 0.0% | 10.0% | **+10.0 pp** | **0.0%** | **24.0%** | **+24.0 pp** |
| `code_hard` | 25 | 0.0% | 13.3% | **+13.3 pp** | **0.0%** | **24.0%** | **+24.0 pp** |
| **6-Suite Macro Mean** | **146** | **20.0%** | **33.9%** | **+13.9 pp** | **20.1%** | **32.2%** | **+12.1 pp** |
