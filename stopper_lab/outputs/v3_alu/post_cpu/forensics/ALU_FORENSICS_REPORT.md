# Track 2+3 (Thinker v3 + Stopper v3 + ALU) Structural Forensics (`n=200` `rlvr_val`)

## 1. Executive Breakdown
- **R1 Greedy Failures (`full_val`):** `44 / 200` (`err_types`: `{'halluc_or_invalid_steps': 19, 'truncated_no_ans': 19, 'wrong_ans_complete_trace': 6}`)
- **Unsolved Even by Oracle@4 (`full_val` / `disjoint_140`):** `17 / 200` (`12 / 140`) — `{'disjunctive_case': 3, 'ordering_rank': 10, 'graph_topo_pos': 1, 'graph_weighted_path': 3}` (`err_types`: `{'halluc_or_invalid_steps': 10, 'truncated_no_ans': 7}`)
- **Reranker Gap (Oracle solved, `wMV2@4` missed):** `9 / 200` (`5 / 140`)
- **C→W Flips (`wMV2@4` broke a correct greedy R1):** `1 / 200`
- **Candidate count distribution (`K=1` early stop vs `K=4`):** `{'4': 200}` | by R1 correctness: `{'len=4_p1=True': 156, 'len=4_p1=False': 44}`

## 2. Subfamily Frontier Table (`full_val`, `n=200`)

| Subfamily | n | K=4 Sampled | R1 ALU Hits | p@1 | wMV2@4 | Oracle@4 | Rerank Gap | Unsolved | Mean Toks (OK / Fail) | Failure Modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `ordering_rank` | 33 | 33 | 0 | 42.4% | 66.7% | 69.7% | +3.0 pp | 10 | 279.4 / 461.1 | `{'truncated_no_ans': 12, 'halluc_or_invalid_steps': 7}` |
| `graph_weighted_path` | 11 | 11 | 109 | 54.5% | 63.6% | 72.7% | +9.1 pp | 3 | 342.8 / 370.2 | `{'halluc_or_invalid_steps': 3, 'wrong_ans_complete_trace': 1, 'truncated_no_ans': 1}` |
| `graph_shortest_path` | 12 | 12 | 0 | 58.3% | 75.0% | 100.0% | +25.0 pp | 0 | 162.7 / 165.8 | `{'wrong_ans_complete_trace': 3, 'halluc_or_invalid_steps': 2}` |
| `graph_topo_pos` | 10 | 10 | 0 | 70.0% | 70.0% | 90.0% | +20.0 pp | 1 | 165.7 / 247.3 | `{'halluc_or_invalid_steps': 2, 'truncated_no_ans': 1}` |
| `disjunctive_case` | 33 | 33 | 0 | 72.7% | 84.9% | 90.9% | +6.1 pp | 3 | 204.9 / 273.6 | `{'halluc_or_invalid_steps': 5, 'truncated_no_ans': 4}` |
| `logic_binary` | 8 | 8 | 0 | 87.5% | 100.0% | 100.0% | +0.0 pp | 0 | 114.9 / 384.0 | `{'truncated_no_ans': 1}` |
| `logic_mc_deep` | 17 | 17 | 0 | 88.2% | 100.0% | 100.0% | +0.0 pp | 0 | 111.8 / 131.5 | `{'wrong_ans_complete_trace': 2}` |
| `arith_composite` | 6 | 6 | 30 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 98.3 / None | `{}` |
| `arith_modular` | 8 | 8 | 34 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 119.1 / None | `{}` |
| `arith_pipeline` | 13 | 13 | 111 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 166.6 / None | `{}` |
| `arith_state_trace` | 7 | 7 | 47 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 139.1 / None | `{}` |
| `logic_negation` | 8 | 8 | 0 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 148.8 / None | `{}` |
| `set_multi_op_card` | 22 | 22 | 104 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 204.0 / None | `{}` |
| `set_relation` | 12 | 12 | 40 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 176.1 / None | `{}` |

## 3. Stopper Discrimination Diagnosis on ALU Drafts

| Slice | n | Pos Rate | StepTx | PromptXAttn | Hybrid6 | H1 `q_t` |
|---|---:|---:|---:|---:|---:|---:|
| `disjoint_all` | 140 | 75.7% | 0.8984 | 0.9137 | **0.9029** | 0.6744 |
| `disjoint_alu_hits>0` | 50 | 90.0% | 0.92 | 0.9644 | **0.9333** | 0.7244 |
| `disjoint_alu_hits==0` | 90 | 67.8% | 0.8841 | 0.8802 | **0.879** | 0.647 |
| `full_ordering` | 33 | 42.4% | 0.9774 | 0.9624 | **0.9699** | 0.4793 |
| `full_graph` | 33 | 60.6% | 0.7154 | 0.7615 | **0.7308** | 0.6135 |
| `full_disjunctive` | 33 | 72.7% | 0.9398 | 0.8935 | **0.9167** | 0.5972 |
| `full_k4_all_cands_flat` | 560 | 77.3% | 0.8913 | 0.8936 | **0.8959** | 0.7317 |

## 4. Exact C→W Flips (Correct Greedy R1 Broken by wMV2@4)

- **`rlvr-graph-wsp-265`** (`graph_weighted_path`, disjoint=False, gold=`None`): `[{'k': 1, 'ok': True, 'val': True, 'ans_key': '37', 'p_hyb': 0.89941, 'p_step': 0.86288, 'p_px': 0.93594, 'h1_q': 0.7773, 'alu_hits': 9, 'n_tok': 306}, {'k': 2, 'ok': False, 'val': False, 'ans_key': '38', 'p_hyb': 0.50928, 'p_step': 0.50392, 'p_px': 0.51463, 'h1_q': 0.40733, 'alu_hits': 8, 'n_tok': 266}, {'k': 3, 'ok': False, 'val': False, 'ans_key': '38', 'p_hyb': 0.80035, 'p_step': 0.7517, 'p_px': 0.84899, 'h1_q': 0.65135, 'alu_hits': 10, 'n_tok': 331}, {'k': 4, 'ok': False, 'val': False, 'ans_key': '38', 'p_hyb': 0.81261, 'p_step': 0.76312, 'p_px': 0.86209, 'h1_q': 0.67918, 'alu_hits': 9, 'n_tok': 304}]`

## 5. Exact Reranker Gap Cases (`disjoint_140`: Oracle Solved, wMV2 Missed)

- **`rlvr-disj-82`** (`disjunctive_case`, p1_ok=False, n_ok=1/4, ok_keys=`['TRUE']`, picked=`FALSE`, counts=`{'FALSE': 3, 'TRUE': 1}`, max_ok=0.9806, max_bad=0.7056, argmax_wins=True)
- **`rlvr-graph-sp-27`** (`graph_shortest_path`, p1_ok=False, n_ok=1/4, ok_keys=`['3']`, picked=`4`, counts=`{'4': 3, '3': 1}`, max_ok=0.3988, max_bad=0.8433, argmax_wins=False)
- **`rlvr-disj-386`** (`disjunctive_case`, p1_ok=False, n_ok=1/4, ok_keys=`['TRUE']`, picked=`FALSE`, counts=`{'FALSE': 2, 'TRUE': 1}`, max_ok=0.7532, max_bad=0.8769, argmax_wins=False)
- **`rlvr-graph-sp-148`** (`graph_shortest_path`, p1_ok=False, n_ok=1/4, ok_keys=`['5']`, picked=`4`, counts=`{'4': 2, '9': 1, '5': 1}`, max_ok=0.3315, max_bad=0.83, argmax_wins=False)
- **`rlvr-graph-sp-34`** (`graph_shortest_path`, p1_ok=False, n_ok=1/4, ok_keys=`['3']`, picked=`4`, counts=`{'4': 3, '3': 1}`, max_ok=0.7886, max_bad=0.8181, argmax_wins=False)

## 6. Diagnostic Group-Selection Policies (Zero Retraining)

| Policy | Disjoint-140 Ans | Disjoint C→W / W→C | Full-200 Ans | Full C→W / W→C |
|---|---:|---|---:|---|
| `hyb_wmv2_base` | **87.86%** | 0 / 17 | **87.00%** | 1 / 19 |
| `hyb_wmv2_greedy_prior_1.35` | **86.43%** | 0 / 15 | **86.00%** | 1 / 17 |
| `hyb_wmv3_sharp` | **87.86%** | 0 / 17 | **87.00%** | 1 / 19 |
| `hyb_wmv3_greedy_1.35` | **86.43%** | 0 / 15 | **86.00%** | 1 / 17 |
| `px_wmv3_greedy_1.35` | **86.43%** | 0 / 15 | **86.00%** | 1 / 17 |
| `hyb_max_cluster_score` | **87.86%** | 0 / 17 | **87.00%** | 1 / 19 |

## 7. Sample Missed / Structural Expressions in R1 Failures

### `arith_pipeline` (1 matches)
- `r1 + r2 ; gross = 52`
### `graph_shortest_path` (12 matches)
- `CHAIN: Gate-7 -> Gate-22 -> Gate-13 -> Gate-20 -> Gate-4 END ; hops = 4`
- `CHAIN: Switch-29 -> Switch-17 -> Switch-18 -> Switch-19 END ; hops = 3`
- `CHAIN: Relay-18 -> Relay-29 -> Relay-14 -> Relay-12 -> Relay-10 END ; hops = 4`
- `CHAIN: Hub-26 -> Hub-23 -> Hub-7 -> Hub-20 -> Hub-6 -> Hub-10 END ; hops = 5`
- `CHAIN: Node-4 -> Node-17 -> Node-23 -> Node-28 -> Node-6 -> Node-19 END ; hops = 5`
- `CHAIN: Hub-20 -> Hub-26 -> Hub-19 -> Hub-24 -> Hub-14 END ; hops = 4`
- `CHAIN: Gate-1 -> Gate-18 -> Gate-20 -> Gate-12 END ; hops = 3`
- `CHAIN: Vault-22 -> Vault-17 -> Vault-1 -> Vault-26 -> Vault-20 -> Vault-27 END ; hops = 5`
### `graph_topo_pos` (21 matches)
- `crushing BECAUSE: indeg = 0`
- `CHECK: pos 3 = roasting`
- `rolling BECAUSE: indeg = 0`
- `CHECK: pos 3 = roasting`
- `regalloc BECAUSE: indeg = 0`
- `CHECK: pos 5 = binder`
- `culture BECAUSE: indeg = 0`
- `CHECK: pos 3 = catalog`
### `graph_weighted_path` (12 matches)
- `CHAIN: Bay-13 -> Bay-29 -> Bay-24 -> Bay-4 -> Bay-1 END : = 12 + 7 + 12 + 6 = 37`
- `CHAIN: Switch-8 -> Switch-4 -> Switch-7 -> Switch-6 -> Switch-1 END : = 9 + 12 + 10 + 6 = 37`
- `CHAIN: Gate-20 -> Gate-13 -> Gate-16 -> Gate-10 END : = 8 + 9 + 10 = 27`
- `STEP: Router-14 -> Router-13 ; dist Router-13 = 11`
- `CHAIN: Router-14 -> Router-13 -> Router-8 -> Router-29 -> Router-9 END : = 11 + 9 + 6 + 13 = 39`
- `CHAIN: Bay-3 -> Bay-22 -> Bay-1 -> Bay-13 -> Bay-6 -> Bay-29 END : = 7 + 8 + 6 + 10 + 25 = 56`
- `CHAIN: Cell-14 -> Cell-5 -> Cell-19 -> Cell-8 -> Cell-29 END : = 9 + 17 + 6 + 11 = 43`
- `CHAIN: Switch-3 -> Switch-9 -> Switch-16 -> Switch-20 END : = 10 + 8 + 20 = 38`
### `ordering_rank` (20 matches)
- `CHECK: pos 3 = Hemlock`
- `CHECK: pos 3 = Harmonic`
- `CHECK: pos 6 = Feldspar`
- `CHECK: pos 4 = Dwingeloo`
- `CHECK: pos 6 = Obsidian`
- `CHECK: pos 6 = Guaymas`
- `CHECK: pos 2 = Dragon`
- `CHECK: pos 7 = Engadine`
### `set_relation` (1 matches)
- `C ∪ BA = {2, 3, 5, 6, 7, 10, 13, 14, 16, 17, 18, 20}`
