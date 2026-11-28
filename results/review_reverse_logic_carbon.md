### Executive Verdict

**Training on "reverse logic" right now is a distraction (#4 ROI at best), and 2 of its 4 flavors will actively break your verifier or degrade `pass@1`.**

Inspecting your codebase and live outputs reveals two facts that reframe the bottleneck:
1. **Candidate A already hit your current Thinker’s Z3 oracle loop ceiling.** On `n=60` hard/extreme tasks, external `loop_probe.py` *with exact gold-free Z3 critiques and `max_new=512`* gets `63.3% → 66.7%` (**`+3.3 pp`**, fixing only `2/22` wrong R1s; [loop_probe_h1_local_verdict.txt](file:///C:/Users/Iphone/logidense-fr/results/loop_probe_h1_local_verdict.txt#L1-L8)). Blind `cand_a_step_tx` (`61.7% → 65.0%`, **`+3.33 pp`**, `3/23` fixed; [cand_a_step_tx.json](file:///C:/Users/Iphone/logidense-fr/stopper_lab/outputs/live/cand_a_step_tx.json#L1-L13)) **already captures 100% of the multi-round gain the H1 Thinker can currently deliver.**
2. **Three concrete bugs in `stopper_lab` are crippling Rounds 2–4 right now** (causing valid Round-2 scores to collapse to `~0.039`; see §2). Fix those and de-anchor Round-1 KV pollution before touching your symbolic DSL.

---

### 1. Critique of the 4 "Reverse Logic" Flavors

| Flavor | Verdict | Technical Why (Grounded in LogiDense-FR) |
|---|---|---|
| **(a) Post-draft Reverse Verification** (`CoT → ANS → VERIFY → CHECK`) | **Conditional YES on `CONTINUE` / inline CSP clues ONLY; TRAP on every R1** | **Where it helps:** A 4-bit 4B residual stream cannot reliably detect `27 * 13 = 361` or a subtly violated `between(A,B,2)` rank constraint in one forward vector (`arithmetic` blind AUROC = `0.696`); explicit inverse arithmetic or per-clue substitution spends tokens to turn a hidden-state blind spot into a trivial comparison. **Why R1-everywhere fails:** ~62% of R1s are already right; appending `VERIFY:` after `ANS:` anchors on the already-emitted answer (rubber-stamping) while burning 60–120 tokens of your `max_len=1280` budget. |
| **(b) Verifiable Inverse / Abductive Tasks** (`Output+Ops → Init`, `~Q → ~P`) | **Modest YES (~15% single-pass RLVR mix), NOT a halting fix** | Good auxiliary data for operator bidirectionality (helps `arith_state_trace` at `28.6%` and `math_bench` transfer at `42%`) *only* when packaged as standalone forward-verifiable tasks. Does nothing to fix `W→C` when a draft fails at test time. |
| **(c) Backward Chaining** (`GOAL ← SUBGOAL ← PREMISE`) | **HYPE / TRAP for 4 of 6 families** | Your strongest subfamily is *already* `logic_mc_deep` (`70.6%` valid, `90%` hard `pass@1`). Your weakest subfamilies—`arith_composite` (`16.7%`), `ordering_rank` (`21.2%`), `graph_weighted_path` (`27.3%`), `arith_state_trace` (`28.6%`)—are **forward state-accumulation, Dijkstra relaxation, and global permutation CSPs** where backward chaining from an unknown integer or unknown permutation is ill-posed. Splitting a `r=16` LoRA across `->` and `<-` adds a derivation-order entropy tax. |
| **(d) Answer-first Reversed Traces** (`ANS` before CoT) | **HARD NO (Anti-Pattern)** | Committing `ANS:` at token 1 destroys multi-hop autoregressive computation, forces single-pass guessing on 7-hop chains, and trains post-hoc rationalization—guaranteed to spike your `47%` hallucination rate and tank `pass@1`. |

---

### 2. Opportunity-Cost Ranking: What Actually Beats Reverse Logic Right Now?

Reading [live_stopper_loop.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/live_stopper_loop.py), [models.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/models.py), and [cand_a_step_tx.json](file:///C:/Users/Iphone/logidense-fr/stopper_lab/outputs/live/cand_a_step_tx.json) exposes why `W→C` is `5.0%`:
- **Bug A — Cross-round `MultiMax` / `min_sl` poisoning:** [live_stopper_loop.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/live_stopper_loop.py#L90-L99) (and [extract_rollouts.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/extract_rollouts.py#L505-L516)) prepends prior-round steps (`prev_h`) with `step_mask=True`, and `StepTransformerMultiMaxStopper.forward` ([models.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/models.py#L293-L298)) pools `min_sl` and `MultiMax` across **all unmasked steps—including Round 1’s broken steps!** Once R1 has one `-3.5` step logit, Rounds 2–4 are mathematically pinned to `~0.035–0.05` (e.g., `rlvr-order-205`: `[0.8677, 0.039, 0.0396, 0.0395]` in [cand_a_step_tx.json](file:///C:/Users/Iphone/logidense-fr/stopper_lab/outputs/live/cand_a_step_tx.json#L941-L946)).
- **Bug B — OOD `CONTRA: step_k\nSTEP:` injection + `rev_max=224` truncation:** [live_stopper_loop.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/live_stopper_loop.py#L433) injects `step_k` (`24%` Top-1, never seen in H0/H1 training where `CONTRA:` carries semantic tags like `missing_negation` in [build_halting_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_halting_tasks.py#L884)), swallows `"STEP:"` into `prior_ctx` so `r_text` lacks a leading marker (`opens_symbolic=False`) and skips `GIVEN:`/`CHAIN:`/`SPLIT:`, and caps Round 2 at `rev_max=224` ([live_stopper_loop.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/live_stopper_loop.py#L511)), truncating `ordering_rank` / `graph_weighted_path` repairs before `=> ANS:`.
- **Bug C — KV-cache self-anchoring:** Keeping 350 tokens of flawed Round 1 in `past_kv` causes the 4B Thinker to copy its own variable bindings/permutations even when Z3 gives exact error tags (`loop_probe.py` only fixes `2/22`).

#### Ranked Top 4 Next Moves
1. **#1 (Highest ROI, Zero LLM Training): Fix Stopper Round-Isolation + Pit De-Anchored `Best-of-4` Reranking against Clean Retry.**
   Restrict `min_sl`/`MultiMax` to `cur_round_offset:` (`cur_h`), drop `\nSTEP:` from `fb`, raise `rev_max` to `384/512`, and test **parallel independent `K=4` sampling (`1` greedy + `3` at `temp=0.6`, fresh KV cache) reranked by Candidate A**. This completely eliminates R1 KV anchoring, `step_k` OOD prompts, and sequential latency (`rollout_bs=8`), while fixing the sole `C→W` (`rlvr-graph-topo-92`, where `tau_abstain` overwrote a correct R1; [cand_a_step_tx.json](file:///C:/Users/Iphone/logidense-fr/stopper_lab/outputs/live/cand_a_step_tx.json#L842-L861)).
2. **#2: Forward Curriculum + DSL Upgrade on the 4 Weak Subfamilies (`ordering`, `arith_composite/state_trace`, `graph_weighted_path`).**
   H1 only ran **31 NF4 grad steps** (`2 × 100` tasks; [run_local_h1.py](file:///C:/Users/Iphone/logidense-fr/run_local_h1.py#L140-L150)). `ordering` (`30%` hard `pass@1`) and `arithmetic` (`40%`) fail in Round 1. Oversampling weak subfamilies (70% weight) with explicit domain-elimination steps (`STEP: E ∈ {2,3}`) and clean-context R2 repair RLVR attacks the `47%` hallucination rate at its root.
3. **#3: Scale Candidate A Data (`470 → 1,800` rounds) + Add Prompt-Premise Cross-Attention & Dual (`ans` vs `proc`) Heads.**
   `StepTransformerMultiMaxStopper` currently ignores `prompt_h` ([models.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/models.py#L262-L279)). In `arithmetic`, `355 // 4 = 88` is locally valid (`step_valid=1` in [step_parser.py](file:///C:/Users/Iphone/logidense-fr/stopper_lab/step_parser.py#L403-L409)) despite using the wrong prompt divisor; in `disjunctive` (`AUROC 0.603`), `90%` `ans_correct` collides with `45.5%` strict `round_valid`. Attending `step_h → prompt_h` + 4× data + decoupled `P(ans_valid)` / `P(proc_valid)` heads directly fixes both blind spots.
4. **#4: Targeted Inline Clue-Check (`ordering`) + 15% Inverse-Arithmetic Aux Tasks (the ONLY worthwhile Reverse Logic slice).**
   Only after #1–#3: require `ordering` drafts to verify clues against the candidate chain *before* `=> ANS:`, and add 15% inverse pipeline tasks.

---

### 3. Hidden Verifier & Reward-Hacking Traps (Code-Verified)

If you naively train on reverse logic right now, `reward_symbolic.py` will punish valid traces or reward fake ones:
1. **`_verify_arithmetic` & `_verify_set` Penalize Back-Substitution as Hallucination (`-0.20`):**
   Lines 936–948 and 1246–1266 of [reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L936-L948) require **`last_val == sym_ans == gold`**. If the model computes `total := 49` and appends an inverse check `STEP: inv := (49 - 7) // 7 = 6`, `last_val` becomes `6 != 49`, triggering `arith_ans_mismatch` (`process_score = 0.0`, `hallucinated = True`, `hall_penalty = 0.20`)!
2. **Post-`ANS:` `CHECK:` Stripping Creates Unverified Sycophancy:**
   `_strip_halting_fork_meta` ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L127-L142)) and `extract_round_text` ([native_symbolic.py](file:///C:/Users/Iphone/logidense-fr/native_symbolic.py#L113-L135)) strip everything from post-`ANS:` `CHECK:` onward before grading. Any reverse check placed there gets **zero Z3/AST verification**, so RLVR immediately learns sycophantic `CHECK: VERIFY OK` rubber-stamping.
3. **Backward / Contrapositive Edges Trigger `hallucinated_edge`:**
   `_verify_logic` ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L422-L530)) ignores `~` lines in fallback chains and enforces `steps[0][0] == start` and `(u, v) in fact_set`; `~Q -> ~P` or `Q <- P` scores `0.0`.
4. **Cumulative Budget & 8 GB Truncation Tax:**
   `score_halting_group` ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L2571-L2580)) sums `_symbolic_units` across *all rounds* against `1.6 * gold_word_budget`. Reverse-check bloat slashes `W_COMP` (`0.15`), overflows `max_len=1280` on 3-round `ordering`/`graph` episodes, and risks rigid template overfitting that degrades `code_creation` (`88%`) and `math_bench` (`42%`).

---

### 4. Smallest Falsifiable 1-Night Experiment (8 GB RTX 4070, ~2.5 Hours)

Run a clean **zero-LLM-training ablation first (~55 min)**, followed by a conditional **1-round targeted LoRA update (~90 min)** only if needed:

1. **Step 1 (5 min, CPU/GPU): Patch Stopper Round-Isolation & Retrain Candidate A**
   - Mask `min_sl` and `MultiMax` in `StepTransformerMultiMaxStopper` to `steps[cur_round_offset:]` only (prior-round steps remain context keys in the Transformer encoder, never pooled into current-round error max) and retrain on cached rollouts.
2. **Step 2 (~50 min, 8 GB GPU): Paired 3-Arm Blind `K=4` / `T=4` Eval on `n=60` Hard/Ext (Seed 999)**
   Sharing the exact greedy Round 1 (`pass@1 = 61.7%`, 23 wrong R1s) and guarding `ABSTAIN` so parseable symbolic answers are never overwritten:
   - **Arm A (Fixed Sequential Retry):** Inject clean ` CONTRA: re-verify\n` (no `\nSTEP:`, `rev_max=384/512`, `temp=0.5`) + fixed Candidate A Best-of-Rounds.
   - **Arm B (De-Anchored `Best-of-4` Candidate-A Rerank):** Sample 3 additional independent Round-1 drafts (`temp=0.6`, `rollout_bs=8`, clean KV cache) + pick $\arg\max_{k \in 1..4} s_{\text{CandA}}(z_k)$.
   - **Arm C (Falsification Test for Flavor 1a):** Same as Arm A, but prompt Round 2 on `arithmetic`/`ordering` to substitute R1’s `ANS:` into inverse ops/clues inside `GIVEN:` comments before re-deriving.
3. **Kill / Go Criteria:**
   - **Kill Reverse Logic (Flavor 1a)** if **Arm B $\ge$ Arm C** on blind accuracy (proving KV de-anchoring + Candidate-A selection beats reverse self-checking without DSL/verifier surgery) or if Arm C lifts `W→C` by `< +3.3 pp` over Arm A.
   - **Go Criteria:** Fixed Candidate A blind `rlvr_val` AUROC reaches **`>= 0.85`** (Round-2 score collapse eliminated), and the winning inference arm achieves **`>= 68.3%` blind accuracy (`>= +6.7 pp` over `pass@1`)**, **`W→C >= 10.0%` (`>= 6/60`)**, and **`C→W <= 1.7%` (`<= 1/60`)** at zero general-domain bleed (`disable_adapter()`). If Arm B wins, spend the remaining 90 min of the night running 1 round of H1 (`120` weak-family-oversampled tasks × `K=4`, ~40 grad steps) using **Best-of-K Candidate-A / Z3 winners** to push base `pass@1` on `ordering` and `arithmetic`.
