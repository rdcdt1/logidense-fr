# FWSP (`Protected FisherGate` + `OrthGate`) Real-Data CPU Benchmark (`0` GPU)

- **Reference:** *Do We Really Need an LLM for Weight-Space Programming?* (`arXiv:2611.34612`)
- **Code:** [fwsp_protected_edit.py](file:///c:/Users/Iphone/logidense-fr/fwsp_protected_edit.py) | **Tests:** [tests/test_fwsp_protected_edit.py](file:///c:/Users/Iphone/logidense-fr/tests/test_fwsp_protected_edit.py)
- **Real `Qwen3-4B` Hidden States (`d=2560`, zero GPU):**
  - Train (`5`-fold strictly task-grouped CV): `stopper_lab/outputs/v4_super/train_features_v4_super.pt` (`792` rollouts, `198` unique tasks)
  - Zero-shot cross-checkpoint held-out transfer: `stopper_lab/outputs/features/val_features.pt` (`160` rollouts)
  - Protected normal-reasoning subspace `H_protect`: all valid intermediate reasoning steps strictly prior to halt + prompt representations

## 1. Causal Layer Localization (`[17, 23, 29, 35]`, `k = 64`)

| Layer | `MeanDiff` CV *(Val)* | `Fisher` CV *(Val)* | **`Protected FisherGate (k=64)` CV *(Val)*** | Leakage `Prot_RMS` *(Fisher → Prot)* | Orth Err | Solve Time (CPU) |
|---:|---:|---:|---:|---:|---:|---:|
| **17** | `0.8273` *(0.6985)* | `0.9430` *(0.7225)* | **`0.9402`** *(**0.7304**)* | `1.308 → 0.328` (**4.0×** less) | `8.8e-17` | `~800 ms` |
| **23** | `0.8324` *(0.7678)* | `0.9374` *(0.7667)* | **`0.9382`** *(0.7409)* | `1.630 → 0.654` (**2.5×** less) | `1.3e-16` | `~721 ms` |
| **29** | `0.8536` *(**0.7945**)* | **`0.9498`** *(0.6823)* | **`0.9485`** *(0.6370)* | `4.523 → 1.141` (**4.0×** less) | `1.4e-16` | `~659 ms` |
| **35** | `0.7896` *(0.6376)* | `0.9401` *(0.6973)* | **`0.9378`** *(**0.7064**)* | `2.247 → 0.711` (**3.2×** less) | `1.3e-16` | `~734 ms` |

## 2. Layer-35 (`lm_head` Readout) Subspace-Entanglement Capability Boundary Sweep

| Protected Rank `k` | Normal Variance Protected | **5-Fold CV AUROC** | **Zero-Shot Val Transfer AUROC** | Normal Leakage `Prot_RMS` | **Signal-to-Leakage `SNR`** |
|---:|---:|---:|---:|---:|---:|
| `0` *(unprotected)* | `0.0%` | `0.9401` | `0.6973` | `2.2474` | `2.38` |
| `16` | `88.1%` | `0.9383` | `0.6799` | `1.2033` | `3.53` |
| `32` | `92.3%` | `0.9377` | `0.7062` | `0.9207` | `4.40` |
| `64` | `95.3%` | `0.9378` | `0.7064` | `0.7106` | `5.52` |
| `128` | `97.3%` | `0.9384` | `0.7171` | `0.5519` | `6.74` |
| `256` | `98.6%` | `0.9361` | `0.7279` | `0.3869` | `8.91` |
| **`512`** | **`99.5%`** | **`0.9343`** | **`0.7317`** *(**+3.44 pp**!)* | **`0.2299`** *(**9.8×** less!)* | **`13.40`** *(**5.6×** higher!)* |

## 3. `Super-V4` LoRA `OrthGate` Subspace Audit (`layers 24..35`, `o_proj + down_proj`, `k = 64`)
- **Collision energy inside top-64 normal-reasoning subspace:** `9.1%`
- **Orthogonal target energy retained:** **`90.9%`**
- **Post-projection orthogonality error:** `5.00e-08` (computed and exported to `adapters/superv4_orthgate_k64_l24_35` in **`802.9 ms` on CPU**, `0` GPU)
- **Rank-1 Protected FisherGate readout artifact:** `results/fwsp_cpu_audit/protected_fishergate_l35_k64.safetensors` (`10 KB`, ready for zero-hook `lm_head` calibration once GPU clears)
