# TASK — Implementable trained-halting-loop plan (make the thinking loop actually help)

You are gemini-4-neon-xhigh for **LogiDense-FR** (repo root = working dir). Read the actual code/results; verify before claiming.

## Where we are (verified 2026-11-24)
- Mode-gating WORKS: native_mg_v2_final (Qwen3-4B, r=16, step-by-step+disjunctive traces) = symbolic validity **0.615**, answer 0.74, zero bypass; transfer **Big-5 +6.0pp** (67.6→73.6), code +14, MATH +8, ZERO bleed. Skill trajectory 0.535→0.58→0.615; higher skill → better transfer.
- **Naive zero-training loop FAILED at every skill level**: loop_probe verdicts — native_kl_v2 -8.3pp, native_mg -16.7pp, native_mg_v2 -21.7pp, native_mg_v2_final -20.0pp (pass@1 vs loop@4, n=60 hard, T_max=4). WORSE at higher skill. Root cause: `verify_soundness` requires process_score==1.0, so correct-but-imperfect drafts get flagged unsound → the "draft INVALID, re-derive" refine prompt makes the model SECOND-GUESS CORRECT answers → wrong. No calibrated halting; refine biases toward changing answers.
- Qwen3.5-4B native mode-gated port benchmarked OK (stable reference GDN path, ~9.3s/step), full run training.

## Read these
HALTING_TOKEN_MEMO.md (your prior halting design: s_check/s_final/s_contra fork, asymmetric stopping reward, verifier dropout, router), SUBMODEL_LOOP_MEMO.md, loop_probe.py, verify_soundness.py, train_native_rlvr.py, reward_symbolic.py, native_symbolic.py, results/loop_probe_*_verdict.txt, results/native_mg_v2_final_transfer_verdict.txt.

## Deliver an EXECUTABLE plan (HALTING_IMPL_PLAN.md)
1. **Diagnosis + minimal probe fix**: confirm why the naive loop perturbs correct answers; specify the smallest change to loop control so it only refines GENUINE failures (hallucination/degeneration/unsound) and commits correct/confident drafts — gives a fair zero-training baseline before training.
2. **Synthetic backtracking data** (`build_halting_tasks.py` spec): programmatically generate 2-round trajectories (perturb 1 edge/step/ordering clue in round 1 → CHECK: CONTRA: <diag> → verified round 2 → CHECK: TRUE FINAL), ~35% of cold-start, Z3/exact-verifiable, contamination-guarded, native ASCII notation (FINAL is single token id 66959 in Qwen3; check Qwen3.5 vocab). Reuse build_stepwise_tasks.py generators.
3. **Reward changes** (reward_symbolic.py): correctness-gated asymmetric stopping reward (verified+voluntary halt at group-minimal rounds = +1.0; premature wrong halt -0.40; honest timeout -0.20; group-relative efficiency bonus; inter-round stalling penalty), 50/50 verifier dropout, degeneration negatives. Keep gold-free verify_soundness for inference.
4. **Trainer changes** (train_native_rlvr.py or new train_halting.py): halting curriculum stages, KV-cached external verify→refine rollout (T_max=4, max_round_tokens=96), channel-aware router (NL/code exit T=1), confidence-gated halting (1-token FINAL vs CONTRA fork, ECE/Brier calibration), mask harness-injected tokens.
5. **Prerequisite decision**: is single-pass validity 0.615 enough to START halting training, or push to ≥0.75 first (more rounds / better traces)? Recommend with reasoning + the cheapest path.
6. **First experiment + budget + go/no-go**: smallest decisive run on Modal A10G (~$3-5), what metric proves the trained loop beats pass@1 (target loop@T > pass@1 by ≥+6pp on hard/extreme, zero bleed), and the kill criteria.

Be concrete (function names, file edits, data schema, reward formulas). Ground in our actual results. End with a 6-10 line mobile summary. If file writes denied, emit the full plan in your reply.
