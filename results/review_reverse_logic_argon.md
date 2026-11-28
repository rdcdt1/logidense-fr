Here is an independent technical evaluation grounded directly in your verifier and trainer code ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py), [native_symbolic.py](file:///C:/Users/Iphone/logidense-fr/native_symbolic.py), [train_halting.py](file:///C:/Users/Iphone/logidense-fr/train_halting.py), and [stopper_lab/DESIGN.md](file:///C:/Users/Iphone/logidense-fr/stopper_lab/DESIGN.md)).

---

## 1. Critique of the 4 "Reverse Logic" Flavors

### (a) Post-Draft Reverse Verification (`Forward CoT → ANS → VERIFY → CHECK:`)
* **Verdict:** **Useful ONLY as a Round-2+ targeted falsification step on Constraint/Search families (`ordering`, `disjunctive`, `graph`); BAD as a universal Round-1 suffix.**
* **Why:**
  1. **Non-invertibility breaks arithmetic/set:** Your weakest arithmetic subfamilies (`arith_composite` 16.7%, `arith_pipeline` 38.5%, `arith_modular` 50.0%) rely heavily on non-injective operators (`//`, `%`, `GCD`, `LCM`, `MIN`, `MAX` in [native_symbolic.py](file:///C:/Users/Iphone/logidense-fr/native_symbolic.py#L37-L39)). You cannot invert `rem := good % 12 = 6` back to premises.
  2. **Confirmation bias in single-pass:** When the same autoregressive stream generates `ANS:` and immediately generates `VERIFY:` in Round 1, it conditions on its own faulty hidden state and rubber-stamps the error—the exact same failure mode that gave `h1_self_fork` `W→C = 0.0%` and `mean_T = 1.18`.
  3. **Where it *does* work:** In `ordering_rank` (21.2%) and `disjunctive_case` (45.5%), verification is **constraint substitution, not operator inversion** (plugging the candidate permutation `E1 > E2 > ...` into each prompt clue, or checking `CASE:` coverage against `SPLIT:`). Triggering a compact constraint-audit **only on Round 2+ when Candidate A fires `CONTINUE`** avoids penalizing `pass@1` token budgets.

### (b) Verifiable Inverse / Abductive Tasks (`Output + Ops → Initial State`, `¬Q → ¬P`, "which clue fails?")
* **Verdict:** **High-value curriculum augmentation—specifically for training Round-2+ error diagnosis and repair.**
* **Why:** Right now, your Thinker has a **5.0% repair rate (`3/23` wrong R1s fixed)** when Candidate A says `CONTINUE`. Why? Because forward derivation (`GIVEN → ANS`) and abduction/debugging (*"Given candidate chain $X$ and premises $P$, identify which premise/step is violated"*) are distinct computational skills. Training on verifiable abductive tasks ("Given permutation $S$ and 5 clues, output the violated clue tag `adj(A,B)` and the repaired permutation") directly teaches the exact transition needed inside `CHECK: CONTRA: <diag> \n STEP:`.

### (c) Goal-Directed Backward Chaining (`GOAL ← SUBGOAL ← PREMISE`)
* **Verdict:** **Dangerous Trap.** Do not do this.
* **Why:**
  1. **Parser incompatibility:** `_extract_impl_chains` ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L395-L443)) and `_verify_logic` ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L489-L542)) enforce forward directed edges `(u, v) in fact_set` starting at `steps[0][0] == start`. Reversing chain order either triggers immediate `hallucinated_edge` / `disconnected_chain` penalties or requires fragile dual-direction parsers that open new reward-hacking loopholes.
  2. **Pretraining conflict:** Qwen3-4B's code/math priors (`math_bench +12.0 pp`, `code_creation +8.0 pp`) are overwhelmingly forward-causal (`state_t -> state_{t+1}`). Fighting pretrained causal direction with rank-16 LoRA will degrade OOD transfer.

### (d) Answer-First Reversed Traces (`ANS` before reasoning)
* **Verdict:** **Guaranteed Poison.**
* **Why:** Autoregressive transformers compute intermediate hidden states causally. Emitting `ANS:` at token 5 forces a 4B model to guess the multi-hop answer in a single forward pass before any scratchpad compute exists, reducing the remaining trace to post-hoc rationalization.

---

## 2. Opportunity-Cost Ranking: Top 4 Next Moves

Reverse logic is **not** your #1 highest-ROI move. Look at your two binding constraints:
1. Candidate A (`step_tx_multimax`) **already detects errors** (`0.831` AUROC, `mean_T = 2.65`, `+3.33 pp`), **but 20 of 23 wrong Round-1 drafts fail to repair (`W→C = 5.0%`)**.
2. Why does repair fail? First, Candidate A's **`Step-Loc Top1` is only `24.3%`**—so 76% of the time, injecting `CONTRA: recheck step k` points the Thinker at a *valid* step! Second, during Stage H1 ([train_halting.py](file:///C:/Users/Iphone/logidense-fr/train_halting.py#L478-L502)), the Thinker was prompted with *exact Z3 semantic tags* (`order_violates(1/5:adj(A,B))`, `arith_err(rate)`, `missing_case(b)`), **not** blind positional hints (`recheck step k`), while Round 1's wrong tokens sit unmasked in `past_kv` anchoring Round 2.

| Rank | Candidate Move | Expected `loop@4` Gain | Cost / Risk | Why It Ranks Here |
| :--- | :--- | :---: | :---: | :--- |
| **#1** | **Inference-Time Best-of-$K$ + Branched KV Repair gated by Candidate A** (Zero training: if R1 `s_1 < tau_stop`, roll back `past_kv` to prompt [or first bad step] and sample $K=3$ diverse R2 branches at $T=0.7$, picking $\arg\max_k s_k$) | **`+5 to +8 pp`** | **~15 mins** (0 training) | Eliminates KV-cache anchoring on wrong R1 tokens AND fixes the `24%` step-localization mismatch immediately using Candidate A's strong `0.868` Answer-AUROC. |
| **#2** | **Train Thinker on Blind Counterfactual Repair + Abductive Clue-Check (Flavor 1b/1a on R2 only)** (SCoRe SFT/SimPO where R1 is an on-policy failure, hint is *Candidate A's actual blind cue*, and R2 does explicit constraint/branch audit before re-deriving) | **`+4 to +7 pp`** | **1 night** on 4070 | Directly attacks the `3/23` (`5%`) `W→C` conversion bottleneck by aligning training hints with test-time blind Stopper hints. |
| **#3** | **Fix Candidate A's `disjunctive` (`0.603`) & `arithmetic` (`0.696`) blind spots + scale stopper pool (`470 → 2,500` rounds)** | **`+2 to +4 pp`** | **3–4 hours** on 4070 | `470` rounds across 6 families is only ~25 prompts/family. Adding explicit structural features (branch-count delta `n_cases - n_split_branches`, equation LHS/RHS token-diff probe) will lift `disjunctive`/`arithmetic` AUROC $>0.80$. |
| **#4** | **Forward DSL Curriculum on Weak Subfamilies (`ordering_rank`, `arith_composite`, `graph_weighted_path`)** | **`+3 to +5 pp` (`pass@1`)** | **1 night** on 4070 | High value for `pass@1`, but only `31` grad steps in H1 means your multi-round repair mechanism is far more under-optimized than single-pass format. |

---

## 3. Hidden Failure Modes & Verifier / Reward-Hacking Traps

If you naively add reverse logic to symbolic training, four specific things will break in your current codebase:

1. **`_verify_arithmetic` & `_verify_set` `last_val` Corruption (Fatal Bug):**
   In [reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L937-L947) (`_verify_arithmetic`) and [reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L1251-L1266) (`_verify_set`), the verifier checks that the **last evaluated `STEP:` variable (`last_val`) equals `<|s_ans|>`**. If the model appends a reverse-check step before `ANS:` (e.g., `STEP: chk := ans - 30 = 156` to recover a prompt premise), `last_val` becomes `156` instead of `ans`, triggering `arith_ans_mismatch` (`process_score = 0.0, hallucinated = True`) on 100% of reverse-checked traces!
2. **Post-`ANS:` Stripping Blindness:**
   `_strip_halting_fork_meta` ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L127-L153)) and `extract_round_text` ([native_symbolic.py](file:///C:/Users/Iphone/logidense-fr/native_symbolic.py#L113-L135)) strip everything from post-`ANS:` `CHECK:` onward. If `VERIFY:` sits after `ANS: ... CHECK:`, the Z3/AST verifier never grades it—so RLVR will quickly learn **sycophantic rubber-stamping** (emitting fake `VERIFY: OK` strings that look plausible but perform zero math).
3. **Cumulative Budget & 8 GB `max_len=1536` Blowup:**
   `score_halting_group` ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py#L2571-L2580)) sums `_symbolic_units(rm)` across **all rounds `1..T_i`** against `target_budget = 1.6 * gold_word_budget`. Adding reverse-verification lines to every round inflates `cum_units`, slashing `comp_cum` (`w=0.15`) and pushing 3–4 round `ordering_rank` / `graph_weighted_path` episodes past `max_len` on 8 GB VRAM.

---

## 4. Smallest Falsifiable 1-Night Experiment (8 GB RTX 4070)

Before running another overnight LoRA training job, run a **2-phase falsifiable experiment** (Phase 1 takes **20 minutes, zero training**; Phase 2 takes **~4 hours overnight**):

* **Phase 1 (20-min Diagnostic Gate — Test KV-Anchoring vs. Hint-Mismatch on the existing 23 wrong R1s):**
  On the `n=60` hard/extreme benchmark with frozen H1 Thinker + frozen Candidate A (`cand_a_step_tx`), compare 3 repair protocols whenever Candidate A scores $s_1 < \tau_{\text{stop}}$:
  1. *Current Append:* Append `CONTRA: recheck step k\nSTEP:` to R1 KV cache (baseline: `W→C = 5.0%` [3/23]).
  2. *Generic Abductive Prompt (No Bad Step Index):* Drop the noisy `step k` index (which is wrong 76% of the time); inject `CONTRA: verify each constraint/branch and recompute\nSTEP:`.
  3. *KV-Reset + $K=2$ Branched Repair:* Crop `past_kv` back to the end of `GIVEN:` (or prompt) when $s_1 < \tau_{\text{stop}}$, sample 2 independent R2 drafts at $T=0.6$, and let Candidate A pick $\arg\max s_t$.
* **Phase 2 (4-Hour Overnight SCoRe Repair LoRA Update — only if Phase 1 confirms R2 repair responds):**
  Fine-tune H1 `final` for **40 grad steps** (`lr=5e-5`, SCoRe R1-masked) on `300` on-policy `(wrong R1, blind CONTRA cue, verified R2)` pairs where R2 uses a **1-line abductive fault header** (`CONTRA: violate(<clue_or_var>)`) followed by a clean re-derivation—requiring **zero changes** to [reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py) because `CONTRA: ...` is already stripped before Z3/AST grading.
* **Go / Kill Criteria:**
  * **GO:** Blind `loop@4` on `n=60` hard/ext reaches **$\ge 68.3\%$ (`+6.6 pp` over `pass@1`)**, `W→C` more than doubles (`3/23 → >= 7/23`, **$\ge 11.7\%$**), and `C→W <= 1.7%`.
  * **KILL:** If `W→C` remains $< 8\%$ and `loop@4 - pass@1 < +4.0 pp`, abandon reverse/abductive self-repair on 4B and pivot directly to **Candidate A Best-of-$N$ ($N=3$) parallel reranking + forward curriculum on `ordering_rank` / `arith_composite`**.
