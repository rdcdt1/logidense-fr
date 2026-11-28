# Post-Stage-2 CPU Analysis: Track 2+3 (Thinker v3 + Stopper v3 + ALU)

- **Source items:** `stopper_lab/outputs/v3_alu/v3_alu_eval_items.json` | **Elapsed:** `44.0s` (100% CPU)
- **R1 failures (`full_val`):** `44` | **Unsolved Oracle@4:** `17` (`disjoint_140`: `12`) — `{'disjunctive_case': 3, 'ordering_rank': 10, 'graph_topo_pos': 1, 'graph_weighted_path': 3}`

## 1. Stopper ALU-Shift Check (AUROC on `alu_hits > 0` vs `alu_hits == 0`)

| Slice | n | Pos Rate | StepTx | PromptXAttn | **Hybrid6** | H1 `q_t` |
|---|---:|---:|---:|---:|---:|---:|
| `disjoint_all` | 140 | 75.7% | 0.8984 | 0.9137 | **0.9029** | 0.6744 |
| `disjoint_alu_hits>0` | 50 | 90.0% | 0.92 | 0.9644 | **0.9333** | 0.7244 |
| `disjoint_alu_hits==0` | 90 | 67.8% | 0.8841 | 0.8802 | **0.879** | 0.647 |
| `full_ordering` | 33 | 42.4% | 0.9774 | 0.9624 | **0.9699** | 0.4793 |
| `full_graph` | 33 | 60.6% | 0.7154 | 0.7615 | **0.7308** | 0.6135 |
| `full_disjunctive` | 33 | 72.7% | 0.9398 | 0.8935 | **0.9167** | 0.5972 |
| `full_k4_all_cands_flat` | 560 | 77.3% | 0.8913 | 0.8936 | **0.8959** | 0.7317 |

## 2. `GroupConsensusSelector` (`v3.5` Blind Audit + Greedy wMV2) Offline Rescore

| Slice | n | pass@1 | Base wMV2@4 | **`v3.5` Selector** | Valid | C→W (Base → v3.5) | Oracle@4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `disjoint_140` | 140 | 75.71% | 87.86% | **87.14%** | 65.00% | 0 → **0** | 91.43% |
| `disjoint_he_80` | 80 | 72.50% | 88.75% | **87.50%** | 56.25% | 0 → **0** | 91.25% |
| `full_200` | 200 | 78.00% | 87.00% | **87.00%** | 68.00% | 1 → **0** | 91.50% |

## 3. Blind Trace Self-Consistency Audit (Zero Gold, Zero Prompt, Zero Z3)
- **Recall on R1 failures:** `33 / 44` (`75.0%`) | **Precision:** `86.8%`
- **False-Positive Rate on `process_valid = True` drafts:** `0 / 128` (`0.00%`)
- **Violations caught:** `{'missing_ans': 19, 'rank_dup_val': 10, 'rank_arith_err': 9, 'rank_chain_contradiction': 6, 'degenerate_loop': 4, 'bfs_suboptimal_vs_own_trace': 3, 'pos_mismatch': 2, 'disj_all_cases_reach_rokeb504004_but_ans_false': 1, 'disj_all_cases_reach_widar508204_but_ans_false': 1, 'wsp_suboptimal_vs_own_trace': 1, 'topo_step_overflow': 1, 'topo_duplicate_step_entity': 1}`

## 4. Blind ALU v2 Prototype Offline Replay
- **False triggers on prose/code:** `0`
- **Extension stats:** `{'v2_chain_pos': {'fires': 29, 'matched_model': 27, 'corrected_model': 2}, 'v2_chain_hops': {'fires': 12, 'matched_model': 12, 'corrected_model': 0}}` | **R1 corrections:** `2`

## 5. 10-Param Late Listwise Meta-Stack (Nested 5-Fold OOF on Internal Cal, `n=50` groups)

| Method | Ans-AUROC | Within-Prompt Pair | ECE | Bo4 argmax | C→W / W→C |
|---|---:|---:|---:|---:|---|
| `Hybrid6_noq` | 0.9059 | 0.75 | 0.0464 | 72.00% | 3 / 6 |
| **`LateListwise_OOF`** | **0.8855** | **0.75** | **0.1499** | **72.00%** | 3 / 6 |
