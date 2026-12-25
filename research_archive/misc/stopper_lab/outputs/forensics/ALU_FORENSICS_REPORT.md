# Track-1 ALU Structural Failure & Reranker Gap Forensics (`n=200` `rlvr_val`)

## 1. Executive Breakdown
- **R1 Greedy Failures (`full_val`):** `39 / 200` (`err_types`: `{'halluc_or_invalid_steps': 20, 'truncated_no_ans': 14, 'wrong_ans_complete_trace': 5}`)
- **Unsolved Even by Oracle@4 (`full_val` / `disjoint_140`):** `20 / 200` (`15 / 140`) — `{'disjunctive_case': 4, 'ordering_rank': 8, 'graph_weighted_path': 5, 'graph_topo_pos': 2, 'graph_shortest_path': 1}` (`err_types`: `{'truncated_no_ans': 6, 'halluc_or_invalid_steps': 12, 'wrong_ans_complete_trace': 2}`)
- **Reranker Gap (Oracle solved, `wMV2@4` missed):** `10 / 200` (`8 / 140`)
- **C→W Flips (`wMV2@4` broke a correct greedy R1):** `2 / 200`
- **Candidate count distribution (`K=1` early stop vs `K=4`):** `{'1': 107, '4': 93}` | by R1 correctness: `{'len=1_p1=True': 98, 'len=4_p1=False': 30, 'len=4_p1=True': 63, 'len=1_p1=False': 9}`

## 2. Subfamily Frontier Table (`full_val`, `n=200`)

| Subfamily | n | K=4 Sampled | R1 ALU Hits | p@1 | wMV2@4 | Oracle@4 | Rerank Gap | Unsolved | Mean Toks (OK / Fail) | Failure Modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `graph_weighted_path` | 11 | 2 | 110 | 45.5% | 54.5% | 54.5% | +0.0 pp | 5 | 356.8 / 373.0 | `{'wrong_ans_complete_trace': 2, 'halluc_or_invalid_steps': 3, 'truncated_no_ans': 1}` |
| `ordering_rank` | 33 | 22 | 0 | 45.5% | 57.6% | 75.8% | +18.2 pp | 8 | 301.0 / 415.8 | `{'halluc_or_invalid_steps': 10, 'truncated_no_ans': 8}` |
| `graph_shortest_path` | 12 | 7 | 0 | 66.7% | 66.7% | 91.7% | +25.0 pp | 1 | 162.1 / 160.8 | `{'wrong_ans_complete_trace': 2, 'halluc_or_invalid_steps': 2}` |
| `graph_topo_pos` | 10 | 1 | 0 | 70.0% | 80.0% | 80.0% | +0.0 pp | 2 | 165.0 / 247.3 | `{'halluc_or_invalid_steps': 2, 'truncated_no_ans': 1}` |
| `disjunctive_case` | 33 | 6 | 0 | 84.9% | 87.9% | 87.9% | +0.0 pp | 4 | 200.0 / 268.8 | `{'halluc_or_invalid_steps': 3, 'truncated_no_ans': 2}` |
| `logic_binary` | 8 | 1 | 0 | 87.5% | 100.0% | 100.0% | +0.0 pp | 0 | 117.4 / 384.0 | `{'truncated_no_ans': 1}` |
| `logic_mc_deep` | 17 | 2 | 0 | 88.2% | 100.0% | 100.0% | +0.0 pp | 0 | 101.4 / 272.5 | `{'truncated_no_ans': 1, 'wrong_ans_complete_trace': 1}` |
| `arith_composite` | 6 | 6 | 30 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 98.3 / None | `{}` |
| `arith_modular` | 8 | 4 | 34 | 100.0% | 87.5% | 100.0% | +12.5 pp | 0 | 118.4 / None | `{}` |
| `arith_pipeline` | 13 | 6 | 110 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 165.2 / None | `{}` |
| `arith_state_trace` | 7 | 5 | 47 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 139.1 / None | `{}` |
| `logic_negation` | 8 | 1 | 0 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 151.1 / None | `{}` |
| `set_multi_op_card` | 22 | 20 | 104 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 203.7 / None | `{}` |
| `set_relation` | 12 | 10 | 40 | 100.0% | 100.0% | 100.0% | +0.0 pp | 0 | 176.1 / None | `{}` |

## 3. Stopper v2 Discrimination Diagnosis on ALU Drafts

| Slice | n | Pos Rate | StepTx v2 | PromptXAttn v2 | Hybrid6 v2 | H1 `q_t` |
|---|---:|---:|---:|---:|---:|---:|
| `disjoint_all` | 140 | 80.0% | 0.7264 | 0.7417 | **0.7363** | 0.6853 |
| `disjoint_alu_hits>0` | 50 | 90.0% | 0.3644 | 0.3244 | **0.3689** | 0.4844 |
| `disjoint_alu_hits==0` | 90 | 74.4% | 0.8689 | 0.8715 | **0.8702** | 0.7278 |
| `full_ordering` | 33 | 45.5% | 0.9074 | 0.8889 | **0.9111** | 0.5815 |
| `full_graph` | 33 | 60.6% | 0.7231 | 0.7269 | **0.7192** | 0.5462 |
| `full_disjunctive` | 33 | 84.9% | 0.7857 | 0.7714 | **0.7786** | 0.6536 |
| `full_k4_all_cands_flat` | 338 | 73.7% | 0.7003 | 0.7311 | **0.7181** | 0.6739 |

## 4. Exact C→W Flips (Correct Greedy R1 Broken by wMV2@4)

- **`rlvr-arith-mod-99`** (`arith_modular`, disjoint=True, gold=`None`): `[{'k': 1, 'ok': True, 'val': True, 'ans_key': '72', 'p_hyb': 0.04886, 'p_step': 0.00511, 'p_px': 0.0926, 'h1_q': 0.62246, 'alu_hits': 6, 'n_tok': 146}, {'k': 2, 'ok': False, 'val': False, 'ans_key': '44', 'p_hyb': 0.05323, 'p_step': 0.00555, 'p_px': 0.1009, 'h1_q': 0.46879, 'alu_hits': 7, 'n_tok': 159}, {'k': 3, 'ok': False, 'val': False, 'ans_key': '44', 'p_hyb': 0.04834, 'p_step': 0.00508, 'p_px': 0.0916, 'h1_q': 0.59267, 'alu_hits': 6, 'n_tok': 143}, {'k': 4, 'ok': True, 'val': True, 'ans_key': '72', 'p_hyb': 0.04994, 'p_step': 0.00525, 'p_px': 0.09462, 'h1_q': 0.65135, 'alu_hits': 6, 'n_tok': 146}]`
- **`rlvr-order-78`** (`ordering_rank`, disjoint=True, gold=`None`): `[{'k': 1, 'ok': True, 'val': True, 'ans_key': '(E)', 'p_hyb': 0.49079, 'p_step': 0.48525, 'p_px': 0.49633, 'h1_q': 0.16452, 'alu_hits': 0, 'n_tok': 178}, {'k': 2, 'ok': False, 'val': False, 'ans_key': '(A)', 'p_hyb': 0.86206, 'p_step': 0.93836, 'p_px': 0.78575, 'h1_q': 0.53121, 'alu_hits': 0, 'n_tok': 179}, {'k': 3, 'ok': True, 'val': True, 'ans_key': '(E)', 'p_hyb': 0.49079, 'p_step': 0.48525, 'p_px': 0.49633, 'h1_q': 0.18243, 'alu_hits': 0, 'n_tok': 178}, {'k': 4, 'ok': False, 'val': False, 'ans_key': '(A)', 'p_hyb': 0.82187, 'p_step': 0.90857, 'p_px': 0.73518, 'h1_q': 0.53121, 'alu_hits': 0, 'n_tok': 179}]`

## 5. Exact Reranker Gap Cases (`disjoint_140`: Oracle Solved, wMV2 Missed)

- **`rlvr-arith-mod-99`** (`arith_modular`, p1_ok=True, n_ok=2/4, ok_keys=`['72']`, picked=`44`, counts=`{'72': 2, '44': 2}`, max_ok=0.0499, max_bad=0.0532, argmax_wins=False)
- **`rlvr-graph-sp-27`** (`graph_shortest_path`, p1_ok=False, n_ok=1/4, ok_keys=`['3']`, picked=`4`, counts=`{'4': 3, '3': 1}`, max_ok=0.3936, max_bad=0.7564, argmax_wins=False)
- **`rlvr-graph-sp-86`** (`graph_shortest_path`, p1_ok=False, n_ok=1/4, ok_keys=`['4']`, picked=`5`, counts=`{'5': 2, '4': 1, '3': 1}`, max_ok=0.127, max_bad=0.1824, argmax_wins=False)
- **`rlvr-order-78`** (`ordering_rank`, p1_ok=True, n_ok=2/4, ok_keys=`['(E)']`, picked=`(A)`, counts=`{'(E)': 2, '(A)': 2}`, max_ok=0.4908, max_bad=0.8621, argmax_wins=False)
- **`rlvr-order-230`** (`ordering_rank`, p1_ok=False, n_ok=1/4, ok_keys=`['(E)']`, picked=`(A)`, counts=`{'(D)': 1, '(E)': 1, '(A)': 2}`, max_ok=0.8312, max_bad=0.8806, argmax_wins=False)
- **`rlvr-order-342`** (`ordering_rank`, p1_ok=False, n_ok=1/4, ok_keys=`['(E)']`, picked=`(D)`, counts=`{'(C)': 1, '(D)': 1, '(E)': 1}`, max_ok=0.4905, max_bad=0.8328, argmax_wins=False)
- **`rlvr-order-322`** (`ordering_rank`, p1_ok=False, n_ok=1/4, ok_keys=`['(C)']`, picked=`(F)`, counts=`{'(F)': 1, '(C)': 1}`, max_ok=0.5007, max_bad=0.6706, argmax_wins=False)
- **`rlvr-graph-sp-34`** (`graph_shortest_path`, p1_ok=False, n_ok=2/4, ok_keys=`['3']`, picked=`4`, counts=`{'4': 2, '3': 2}`, max_ok=0.5209, max_bad=0.6359, argmax_wins=False)

## 6. Diagnostic Group-Selection Policies (Zero Retraining)

| Policy | Disjoint-140 Ans | Disjoint C→W / W→C | Full-200 Ans | Full C→W / W→C |
|---|---:|---|---:|---|
| `hyb_wmv2_base` | **83.57%** | 2 / 7 | **85.00%** | 2 / 11 |
| `hyb_wmv2_greedy_prior_1.35` | **84.29%** | 1 / 7 | **85.50%** | 1 / 11 |
| `hyb_wmv3_sharp` | **82.86%** | 3 / 7 | **84.50%** | 3 / 11 |
| `hyb_wmv3_greedy_1.35` | **83.57%** | 2 / 7 | **85.00%** | 2 / 11 |
| `px_wmv3_greedy_1.35` | **83.57%** | 2 / 7 | **85.00%** | 2 / 11 |
| `hyb_max_cluster_score` | **83.57%** | 2 / 7 | **85.00%** | 2 / 11 |

## 7. Sample Missed / Structural Expressions in R1 Failures

### `graph_shortest_path` (12 matches)
- `CHAIN: Gate-7 -> Gate-22 -> Gate-13 -> Gate-20 -> Gate-4 END ; hops = 4`
- `CHAIN: Switch-29 -> Switch-17 -> Switch-18 -> Switch-19 END ; hops = 3`
- `CHAIN: Relay-18 -> Relay-29 -> Relay-14 -> Relay-12 -> Relay-10 END ; hops = 4`
- `CHAIN: Hub-26 -> Hub-23 -> Hub-7 -> Hub-27 -> Hub-20 -> Hub-6 END ; hops = 5`
- `CHAIN: Node-4 -> Node-13 -> Node-25 -> Node-24 -> Node-19 END ; hops = 4`
- `CHAIN: Hub-20 -> Hub-26 -> Hub-19 -> Hub-24 -> Hub-14 END ; hops = 4`
- `CHAIN: Gate-1 -> Gate-18 -> Gate-20 -> Gate-12 END ; hops = 3`
- `CHAIN: Vault-22 -> Vault-17 -> Vault-1 -> Vault-26 -> Vault-20 -> Vault-27 END ; hops = 5`
### `graph_topo_pos` (26 matches)
- `crushing BECAUSE: indeg = 0`
- `CHECK: pos 3 = roasting`
- `rolling BECAUSE: indeg = 0`
- `CHECK: pos 3 = roasting`
- `regalloc BECAUSE: indeg = 0`
- `CHECK: pos 5 = binder`
- `culture BECAUSE: indeg = 0`
- `CHECK: pos 3 = catalog`
### `graph_weighted_path` (17 matches)
- `CHAIN: Bay-13 -> Bay-29 -> Bay-24 -> Bay-4 -> Bay-1 END : = 12 + 7 + 12 + 6 = 37`
- `STEP: Switch-8 -> Switch-4 ; dist Switch-4 := 9`
- `STEP: Switch-8 -> Switch-11 ; dist Switch-11 := 24`
- `STEP: Switch-8 -> Switch-15 ; dist Switch-15 := 38`
- `CHAIN: Switch-8 -> Switch-4 -> Switch-7 -> Switch-1 END : = 9 + 12 + 17 = 38`
- `CHAIN: Gate-20 -> Gate-13 -> Gate-16 -> Gate-10 END : = 8 + 9 + 10 = 27`
- `STEP: Router-14 -> Router-13 ; dist Router-13 = 11`
- `STEP: Router-14 -> Router-8 ; dist Router-8 = 20`
### `ordering_rank` (24 matches)
- `CHECK: pos 3 = Hemlock`
- `CHECK: pos 6 = Kaolin`
- `CHECK: pos 3 = Harmonic`
- `CHECK: pos 6 = Feldspar`
- `CHECK: pos 4 = Dwingeloo`
- `CHECK: pos 6 = Basalt`
- `CHECK: pos 6 = Obsidian`
- `CHECK: pos 6 = Guaymas`
### `set_relation` (1 matches)
- `C ∪ BA = {2, 3, 5, 6, 7, 10, 13, 14, 16, 17, 18, 20}`
