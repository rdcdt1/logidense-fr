# TASK — Critical design memo: a "pure-logic sub-model" / brain-region with an adaptive halting loop

You are gemini-4-neon-xhigh, the critical design reviewer for **LogiDense-FR** (repo root = your working directory). Read the actual code/results before judging; do not trust prior claims blindly (one earlier Neon claim was false). Be honest about what is feasible on our budget vs what needs pretraining scale.

## User's new vision (verbatim)
> "can we build a new dimension of the thinking process like a model inside of the model that is pure logic like another atmosphere of the brain that will arrive at the thinking loop in this under model until getting the token and continue with that the thinking"

Interpretation: a dedicated **pure-logic reasoning region** ("another atmosphere of the brain") inside the model that enters an **iterative thinking loop**, iterating until it emits a **halting/commit token**, then hands the result back so the outer model **continues its thinking** with that result. This extends the earlier `<|s_final|>` halting-token idea into a "sub-model / brain-region" framing.

## Where the project stands (read these)
- `HALTING_TOKEN_MEMO.md` — your prior memo: external KV-cached verify-and-refine loop, `<|s_check|>`/`<|s_final|>`/`<|s_contra|>` fork, correctness-gated asymmetric stopping reward, 50/50 verifier dropout, channel-aware router; why Inkling-style internal recurrence is infeasible on Qwen3-4B.
- `NEON_STRATEGY_MEMO.md` — structural-ceiling verdict; ranked pivots.
- `native_symbolic.py` — native ASCII/Unicode symbolic notation (ZERO new embedding rows), `SYS_MODE2_NATIVE` trigger, `to_meta`/`to_ascii`, `score_native`.
- `train_native_rlvr.py` — native + base-KL (β=0.04) ReST-EM+ trainer; NEW `--mode-gated` flag (train symbolic adapter ONLY under the Mode-2 trigger; skip bare-NL annealing + all general-NL routing/anchor; DfPO degeneration negatives via `is_degenerate`).
- `modal_rlvr_mg.py` — the mode-gated run just launched (A10G, ~$3-4).
- `results/native_kl_v2_transfer_verdict.txt` + `results/native_kl_v2_transfer.jsonl` — best RLVR run: symbolic proc 0.545, code +6, MMLU-Pro +2, but BBH −34 (24/50 `<|im_end|>` spam = entropy collapse), disjunctive −36 (mode capture).
- `results/rlvr_v2_transfer.jsonl` — meta-token forensics.
- `design_rlvr_symbolic.md` — original design.

Key established facts: heavy pure-symbolic SFT + zero-KL SimPO caused −12..−24pp Big-5 bleed; native-vocab + KL halved it (−7.6pp) but KL alone cannot preserve general reasoning (χPO arXiv 2407.13399, Catastrophic Goodhart 2407.14503, DfPO Jang ICML 2024). **Mode-gating** (route general/OOD to frozen base via `disable_adapter()`) gives 0pp bleed by construction. Hardware: local RTX 4070 8GB (4-bit NF4) + Modal A10G 24GB (~$1.10/h). Base = Qwen/Qwen3-4B-Instruct-2507. Total phase spend so far ~$5.7; user rejects incremental false-economy de-risking — size runs properly.

## What to decide (the memo)
1. **Feasibility matrix** for "model inside a model / pure-logic atmosphere" on Qwen3-4B within 8GB / ~$5 per experiment:
   - (a) **Mode-gated symbolic adapter as a functionally-separate logic region** on the shared frozen backbone + external KV-cached verify→refine loop with `<|s_final|>` halting (the composition of mode-gating + your halting memo). Is this the honest, feasible realization of the user's "brain region"? What exactly is the "sub-model" (a LoRA policy delta? a second adapter stack? a small distilled logic model?) and the "switch" (trigger/router)?
   - (b) **True architectural recurrence** — Inkling looped transformer, CoTFormer/recurrent-depth, Coconut continuous-latent loop. Can ANY lightweight version be fine-tuned onto Qwen3-4B at our budget (e.g. loop a few middle layers at inference with learned message residuals / truncated BPTT), or is it strictly pretraining-scale? Cite literature; give a verdict, not hedging.
   - (c) Any cheaper middle path (e.g. latent "pause"/thinking tokens, a recurrent scratchpad buffer, depth-recurrence only at inference with no weight change) worth a probe.
2. **Control flow**: map "loop in the sub-model until the token, then continue outer thinking" precisely — outer base NL policy delegates a sub-problem into the symbolic region (trigger), region loops verify→refine until `<|s_final|>` + gold-free `verify_soundness` PASS, commits a verified answer, outer base resumes NL with that result. Where does the router live, how is the hand-off tokenized, how is KV-cache reused, how do we avoid dragging general NL/code into the loop (the bleed trap)?
3. **Training curriculum** to teach the region to loop AND halt calibrately (reuse your stopping reward + verifier dropout + synthetic backtracking), composed with mode-gating so general bleed stays 0. What must be true about single-pass skill before loops help (your prior ≥75% validity / ≤2pp bleed gate)? Does mode-gating change that prerequisite?
4. **Concrete next experiment** after the mode-gated run: smallest decisive probe, budget, go/no-go matrix, ranked against just improving single-pass skill (step-by-step ordering/graph traces + case-split primitives). State clearly whether the loop is worth building NOW or after single-pass skill is solid.
5. **Risks / reward hacks** specific to the sub-model framing (verifier-reliance collapse, infinite-loop / never-halt, premature commit, region bleed into outer NL, KV-cache growth).

## Output
WRITE the full memo to `SUBMODEL_LOOP_MEMO.md` in the repo root: bottom-line verdict first, then feasibility matrix, recommended architecture (with a concrete wire-protocol/control-flow sketch), training curriculum, next experiment + budget + go/no-go, risks. Ground every claim in our actual files/results or cited literature. If file writes are denied, emit the FULL memo markdown in your reply instead. End your reply with a 6-10 line plain summary I can relay to the user on mobile.
