# Post-Stage-2 CPU Analysis: Track-1 Verification Dry-Run

- **Source items:** `results/alu_ablation/alu_eval_items.json` | **Elapsed:** `43.8s` (100% CPU)
- **R1 failures (`full_val`):** `39` | **Unsolved Oracle@4:** `20` (`disjoint_140`: `15`) — `{'disjunctive_case': 4, 'ordering_rank': 8, 'graph_weighted_path': 5, 'graph_topo_pos': 2, 'graph_shortest_path': 1}`

## 1. Stopper ALU-Shift Check (AUROC on `alu_hits > 0` vs `alu_hits == 0`)

| Slice | n | Pos Rate | StepTx | PromptXAttn | **Hybrid6** | H1 `q_t` |
|---|---:|---:|---:|---:|---:|---:|
| `disjoint_all` | 140 | 80.0% | 0.7264 | 0.7417 | **0.7363** | 0.6853 |
| `disjoint_alu_hits>0` | 50 | 90.0% | 0.3644 | 0.3244 | **0.3689** | 0.4844 |
| `disjoint_alu_hits==0` | 90 | 74.4% | 0.8689 | 0.8715 | **0.8702** | 0.7278 |
| `full_ordering` | 33 | 45.5% | 0.9074 | 0.8889 | **0.9111** | 0.5815 |
| `full_graph` | 33 | 60.6% | 0.7231 | 0.7269 | **0.7192** | 0.5462 |
| `full_disjunctive` | 33 | 84.9% | 0.7857 | 0.7714 | **0.7786** | 0.6536 |
| `full_k4_all_cands_flat` | 338 | 73.7% | 0.7003 | 0.7311 | **0.7181** | 0.6739 |

## 2. `GroupConsensusSelector` (`v3.5` Blind Audit + Greedy wMV2) Offline Rescore

| Slice | n | pass@1 | Base wMV2@4 | **`v3.5` Selector** | Valid | C→W (Base → v3.5) | Oracle@4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `disjoint_140` | 140 | 80.00% | 83.57% | **84.29%** | 65.00% | 2 → **1** | 89.29% |
| `disjoint_he_80` | 80 | 78.75% | 82.50% | **83.75%** | 61.25% | 1 → **0** | 88.75% |
| `full_200` | 200 | 80.50% | 85.00% | **85.50%** | 66.50% | 2 → **1** | 90.00% |

## 3. Blind Trace Self-Consistency Audit (Zero Gold, Zero Prompt, Zero Z3)
- **Recall on R1 failures:** `29 / 39` (`74.4%`) | **Precision:** `87.9%`
- **False-Positive Rate on `process_valid = True` drafts:** `0 / 131` (`0.00%`)
- **Violations caught:** `{'missing_ans': 14, 'rank_arith_err': 10, 'rank_dup_val': 9, 'rank_chain_contradiction': 7, 'degenerate_loop': 4, 'bfs_suboptimal_vs_own_trace': 3, 'pos_mismatch': 3, 'wsp_suboptimal_vs_own_trace': 2, 'disj_all_cases_reach_rokeb504004_but_ans_false': 1, 'topo_step_overflow': 1, 'topo_duplicate_step_entity': 1}`

## 4. Blind ALU v2 Prototype Offline Replay
- **False triggers on prose/code:** `0`
- **Extension stats:** `{'v2_chain_pos': {'fires': 34, 'matched_model': 31, 'corrected_model': 3}, 'v2_chain_hops': {'fires': 12, 'matched_model': 12, 'corrected_model': 0}}` | **R1 corrections:** `3`

## 5. 10-Param Late Listwise Meta-Stack (Nested 5-Fold OOF on Internal Cal, `n=47` groups)

| Method | Ans-AUROC | Within-Prompt Pair | ECE | Bo4 argmax | C→W / W→C |
|---|---:|---:|---:|---:|---|
| `Hybrid6_noq` | 0.8912 | 0.7097 | 0.0868 | 76.60% | 2 / 3 |
| **`LateListwise_OOF`** | **0.866** | **0.6774** | **0.1281** | **74.47%** | 2 / 2 |
