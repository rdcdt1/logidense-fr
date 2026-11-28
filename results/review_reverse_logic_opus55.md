# Independent critique: reverse logic vs. the next move

I read `stopper_lab/DESIGN.md`. The shell command to grep `reward_symbolic.py` and `train_halting.py` crashed, so anything I say below about how the checker handles new line types is inferred, not checked. The main finding first.

## 0. The diagnosis

**Detecting errors isn't your bottleneck. Fixing them is.** With exact Z3 critique, `loop_probe` gave +3.3 pp. Blind Candidate A also gave +3.33 pp. A better stopper therefore buys almost nothing until the Thinker can actually repair: right now it fixes 3 of 23 wrong R1s, and that's with Z3 telling it where the error is.

**A caveat on your numbers:** every n=60 loop delta rests on about 4 changed items. Three fixes against one break is not statistically significant. Also, the 60 seed-999 items are part of the stopper's val split, so any thresholds tuned on them are biased upward. Treat all the ±3 pp claims as noise until they hold up on a disjoint n≥200 set.

## 1. The four flavors of reverse logic

**(a) Reverse verification after the draft: useful only as a narrow repair tool, a trap as an always-on step.**
- **Always-on:** the same weights that wrote the answer would write the `VERIFY:` lines. That's the confirmation bias you already measured (`prem_wrong_halt` 62.5%, `mean_T` collapse). With 50/50 verifier dropout, `VERIFY: OK` becomes free tokens and quickly turns into a rubber stamp.
- **Where it can work:** Round 2+, on families where a check is mechanical:
  - `arith_*`: run the inverse operations.
  - `ordering_rank`: re-evaluate every clue under the proposed assignment. This is cheap and exact.
  - Weighted graph paths: check that the edges exist and the sum is right.
- **Where it can't:** it cannot prove a path is optimal or that a disjunction is exhaustive. Your two worst families are exactly where back-substitution is weakest.

**(b) Inverse and abductive tasks: mostly the wrong framing, with one exception.**
- Output-to-initial-state abduction often has several valid answers. Matching against a single gold answer then penalises correct solutions, which is reward noise.
- The contrapositive is already a forward rule.
- **The exception:** "which premise or step fails?" is a minimal-unsatisfiable-core problem. Z3 can check it exactly, and it's the same skill as repair. Use it, but think of it as repair data, not reverse logic.

**(c) Backward chaining (goal ← subgoal): a trap at this scale.**
- **Checker mismatch:** a subgoal line claims "this would be sufficient", not "this is entailed by the givens". Your checker validates entailment, so it will either flag these lines as hallucinations or, worse, accept them as asserted facts.
- It adds branching and tokens.
- It gives no edge on shortest-path problems.
- `logic_mc_deep`, where it would naturally fit, is already your strongest family at 70.6%.

**(d) Answer-first traces: hard no for the Thinker.**
- The reasoning becomes a post-hoc rationalisation, so `process_valid` stops meaning anything.
- It removes the hook for the pre-answer gate.
- It amplifies confirmation bias.
- **One legitimate use:** wrong-answer-first traces make good hard negatives for training the stopper.

## 2. Ranking the next moves

1. **Train Round-2 repair, with false-alarm retention.** This is the winner, and it is not reverse logic.
   - Harvest repairs: take on-policy wrong R1s, add a `CONTRA: step k` hint, and keep only the repairs that Z3 confirms. Train with rejection-sampled SFT first, then RLVR.
   - Mix the hint sources: about 50% exact Z3 first-error, about 50% Candidate A argmin. Candidate A's top-1 localisation is only 24%, so the Thinker must learn to look beyond step k.
   - Include **correct R1s paired with false `CONTRA` hints**, where the target is to keep the answer. That trains against caving to a critique, which is what drives C→W.
   - Put it in a **separate `repair` adapter used only for rounds ≥2.** Pass@1 is then unchanged by construction and attribution stays clean.
   - Scoped reverse verification (a) goes in as one arm, not the base recipe.
2. **Best-of-N reranking with Candidate A.** Needs no training. At 4B, sampling several drafts in parallel often beats a sequential repair loop. Run it to learn whether pass@4 coverage even exists. A within-prompt pairwise-accuracy metric is the number to watch.
3. **Fix the forward format on weak families.** Give ordering a constraint-table format, arithmetic explicit state lines, and graph a frontier table. This is also where the clue-recheck from (a) belongs: as a forward closing step, not a separate reverse stage. Note the tiny sample sizes behind those per-family numbers (6, 7 and 11 items).
4. **Scale Candidate A's data and localisation.** Its value is capped until repair works. The only clear target is `disjunctive` (AUROC 0.60).

Not in the top four:
- **bf16 on a bigger GPU:** it adds a confound; do it once the recipe is fixed.
- **Flavors (c) and (d).**

## 3. Hidden failure modes

1. **The stopper goes blind.** Candidate A has never seen `VERIFY` steps: their step type and hidden-state profile are new to it. Confident `VERIFY: OK` lines will probably read as "sound", AUROC drops, and you'd wrongly blame reverse logic. Any format change means retraining the stopper.
2. **Circular verification in the checker.** Facts derived under the assumed answer can leak into the fact base, so the answer ends up proving itself. `VERIFY` blocks need assumption scoping. Claims like "¬ANS leads to a contradiction" must name the conflicting premise.
3. **Rubber-stamping.** Only reward `VERIFY` lines for discrimination: they must say FAIL on corrupted or wrong drafts and OK on correct ones, with each claim checked by Z3. Never reward their mere presence.
4. **Token budget.** `VERIFY` adds about 80–250 tokens per round. Over four rounds within `max_len=1280` that means truncation, then a missing `FINAL`, then a counted error. This would hit ordering and graph hardest and look like "reverse logic hurts".
5. **Transfer.** General queries go to the frozen base, so bleed there stays zero. But the adapter's math_bench and code_creation gains come from compact forward traces, and longer formats can erode them. Re-run the n=50 transfer check.

## 4. One-night experiment: repair-adapter A/B

**Phase 0 (inference only, about 1.5 h).** Take the stopper-lab train-split wrong R1s, roughly 150–250 of them.
- Test a 2×2: prompt `{plain CONTRA, CONTRA + scoped VERIFY back-substitution}` × hint `{Z3 oracle, Candidate A}`.
- Sample K=4 repairs per item at T=0.7, and record the Z3-confirmed repair rate.
- Also generate false-hint retention probes on about 100 correct R1s.

**Phase 1 (about 1 h).** Rejection-sampled SFT of a `repair` LoRA (r=16, NF4) on the confirmed repairs plus the retention examples, taken from the better Phase-0 prompt arm.

**Phase 2 (about 3 h).** Blind Candidate A `loop@4` with Best-of-Rounds, on n=200 held-out `rlvr_val` tasks that are disjoint from the 60. Compare the current Thinker-repairs against the repair adapter.

**Kill / Go criteria:**

| Outcome | Decision |
|---|---|
| Best Phase-0 arm with the oracle hint repairs <20% of wrong R1s | **Kill sequential repair at 4B.** Pivot to Best-of-N reranking. |
| The VERIFY arm beats plain by <8 pp repair rate on arith/ordering, or is any worse on disjunctive | **Drop reverse logic entirely.** |
| Phase 2: W→C ≥25% of wrong R1s (vs ~13%), C→W ≤2%, `loop@4 − pass@1` ≥ +4 pp (McNemar p<0.1), no transfer drop >2 pp | **Go.** Then move to RLVR on the repair adapter and retrain Candidate A on the new traces. |
| Repair rate rises but C→W >3% | **No-go as is.** The adapter is caving to false hints; increase retention data. |

**Bottom line:** reverse logic isn't your #1 move. Its only defensible form is a scoped back-substitution check used during repair. Run it as one arm of the repair experiment and let the data decide.
