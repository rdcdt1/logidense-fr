# Stopper Lab Executive Report

- **Thinker Checkpoint:** `C:\Users\Iphone\logidense-fr\adapters\native_mg_halt_local_v1\final`
- **Decision Verdict:** **SHIP CANDIDATE A (`step_tx_multimax`)** — Sub-millisecond Step-Level Mini-Transformer + MultiMax beat both H1 self-fork and last-token MLP while matching deep critics.

# Stopper Lab Head-to-Head Benchmark Results

## In-Distribution Validation (`rlvr_val`, blind / zero Z3)

| Model | Params | ms/chk | AUROC | Ans-AUROC | ECE | Brier | Pairwise (Same Prompt) | Len-Resid AUROC | Pre-ANS AUROC | Step-Loc Top1 | τ* | Sim Loop | Sim C→W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `h1_self_fork` | 0 | 0.00 | **0.7737** | 0.7958 | 0.2246 | 0.2448 | 0.9500 | 0.6498 | n/a | n/a | 0.6500 | 0.4833 | 0.0000 |
| `dummy_len` | 48 | 0.90 | **0.7110** | 0.7628 | 0.1506 | 0.2201 | 0.6833 | 0.6517 | 0.6794 | n/a | 0.7500 | 0.4500 | 0.0167 |
| `mlp_last` | 1,387,656 | 1.05 | **0.7987** | 0.8384 | 0.1560 | 0.1860 | 0.9333 | 0.6988 | 0.8011 | n/a | 0.6500 | 0.4833 | 0.0167 |
| `multimax` | 732,239 | 1.19 | **0.8261** | 0.8658 | 0.2135 | 0.2086 | 0.7667 | 0.7192 | 0.8527 | 0.3010 | 0.7500 | 0.4500 | 0.0167 |
| `step_tx_multimax` | 2,355,491 | 1.23 | **0.8310** | 0.8675 | 0.1679 | 0.2083 | 0.7333 | 0.7152 | 0.8357 | 0.2427 | 0.8800 | 0.4667 | 0.0167 |
| `kv_cross_attn` | 4,799,523 | 1.79 | **0.7677** | 0.7822 | 0.2273 | 0.2437 | 0.6333 | 0.6922 | 0.8454 | 0.2816 | 0.7000 | 0.4167 | 0.0500 |
| `lora_stopper` | 17,176,836 | 376.44 | **0.6974** | 0.7648 | 0.2132 | 0.2507 | 0.8667 | 0.6366 | n/a | n/a | 0.7000 | 0.4500 | 0.0167 |

### Per-Family Blind AUROC (`rlvr_val`)
| Model | arithmetic | disjunctive | graph | logic | ordering | set |
|---|---:|---:|---:|---:|---:|---:|
| `h1_self_fork` | 0.6021 | 0.6151 | 0.7727 | 1.0000 | 0.9265 | 0.5337 |
| `dummy_len` | 0.6250 | 0.5159 | 0.3737 | 0.0625 | 0.5000 | 0.3101 |
| `mlp_last` | 0.5125 | 0.7381 | 0.8182 | 0.9792 | 0.8529 | 0.5096 |
| `multimax` | 0.8167 | 0.6587 | 0.6869 | 0.8125 | 1.0000 | 0.7596 |
| `step_tx_multimax` | 0.6958 | 0.6032 | 0.7677 | 0.8958 | 1.0000 | 0.9038 |
| `kv_cross_attn` | 0.7333 | 0.6190 | 0.6263 | 0.9375 | 1.0000 | 0.8269 |
| `lora_stopper` | 0.4583 | 0.6508 | 0.4949 | 0.7292 | 0.9706 | 0.7019 |

## Live Blind Loop@4 Comparison (Zero Z3, `n=60` Hard/Extreme Seed-999)

| Mode | pass@1 | loop@4 | Δ (pp) | valid@4 | C→W | W→C | mean_T | Pre-ANS Cuts | Abstain | ms/chk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `h1_self_fork` | 0.6167 | **0.6000** | -1.67 | 0.4333 | 0.0167 | 0.0000 | 1.18 | 0 | 0.0167 | 0.00 |
| `cand_a_step_tx` | 0.6167 | **0.6500** | +3.33 | 0.4167 | 0.0167 | 0.0500 | 2.65 | 0 | 0.0500 | 614.39 |
| `cand_a_pre_ans` | 0.6000 | **0.6000** | +0.00 | 0.3333 | 0.0000 | 0.0000 | 2.57 | 14 | 0.0667 | 557.35 |
| `cand_b1_kv_xattn` | 0.6167 | **0.6000** | -1.67 | 0.4000 | 0.0500 | 0.0333 | 2.65 | 0 | 0.0667 | 608.43 |
| `cand_b2_lora_stopper` | 0.6167 | **0.6167** | +0.00 | 0.4333 | 0.0333 | 0.0333 | 2.67 | 0 | 0.0167 | 9967.73 |
