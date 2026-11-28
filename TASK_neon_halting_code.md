# TASK — IMPLEMENT the trained-halting-loop (write code, self-verify)

You are gemini-4-neon-xhigh for **LogiDense-FR** (repo root = working dir). You authored HALTING_IMPL_PLAN.md — now IMPLEMENT it as working, self-verified code. Read HALTING_IMPL_PLAN.md, train_native_rlvr.py, reward_symbolic.py, native_symbolic.py, verify_soundness.py, loop_probe.py, build_stepwise_tasks.py, data/rlvr_tasks_native_v2.jsonl. The user is asleep for 9h and delegated autonomous execution; produce code I can verify and run.

## Context (verified)
- Mode-gating native RLVR works: Qwen3-4B +6.0pp Big-5 zero bleed (73.6%). Symbolic validity plateau 0.615@256 (truncation+rambling).
- Fixed loop probe (3-tier severity, refine-only-hard, best-draft retention) = +1.7pp zero-training (ordering +10pp). Naive loop was -20pp. Trained halting targets loop@T >= pass@1+6pp.
- ' FINAL'=1 token (Qwen3 66959 / Qwen3.5 64697), ' TRUE'=8214/7957, ' CONTRA:' first tok 11570/11237. v2 golds up to 752 tok; rollout cap must be >=512.

## Deliverables (WRITE these files, then RUN self-checks)
1. **build_halting_tasks.py** per HALTING_IMPL_PLAN §2: reads data/rlvr_tasks_native_v2.jsonl, emits data/rlvr_tasks_halting.jsonl. For each coldstart+train task: gold_trace_1r (replace QED with `\nCHECK: TRUE FINAL`) + for stratified 35% a verified 2-round gold_trace_2r via per-family perturb_round1 (logic hallucinated edge, arith off-by-one propagate, set element drop/add, graph fake shortcut/weight err/topo swap, ordering constraint-violating swap, disjunctive missing case/hallucinated edge). target_sft = 2r if backtrack else 1r. sft_unmask_char_start = char after R1 CHECK: (SCoRe: mask prompt+corrupted R1, train CONTRA+R2+TRUE FINAL). Keep splits 300/1900/200, 0 contamination. `--check` MUST assert: 0 contaminated; 100% gold_trace_1r score_native reward>=0.95 & process==1.0; 100% R1 drafts severity hard (>=70% answer changes R1->R2); 100% R2 drafts reward>=0.95 & process==1.0; 100% prompt+target_sft <=1536 tokens (Qwen3 tokenizer). Print per-family counts + pass rates.
2. **reward_symbolic.py gold-free split** (§3.1): add gold_free param to _verify_* + verify_soundness_core that strips gold/target/opt_* keys, keeps prompt premises; per-family gold-free witness rules. Update verify_soundness.py to 3-tier severity (pass/soft/hard) using it. native_symbolic.to_meta normalize FINAL->qed. MUST keep `python reward_symbolic.py` self-tests + `python -m pytest tests/ -q` (81) passing.
3. **score_halting_group** (§3.2) in reward_symbolic.py: correctness-gated asymmetric R_halt (V gate, group-relative efficiency phi, P_halt table, P_dup Jaccard4, P_veto, P_deg, wrong-commit ceiling). Add self-tests asserting the dominance hierarchy (+1.0 verified-min-round > +0.70 forgot-FINAL > -0.20 honest-timeout > -0.40 premature-wrong).
4. **train_halting.py** (§4): import tested primitives from train_native_rlvr (load_native_model, save_ckpt, token_logps, masked_mean, kl_k3, ref_logps, is_degenerate, train_mode, make_opt). resolve_halting_tokens(tok) dynamic. Stage H0 SFT on target_sft with SCoRe masking (labels=-100 before sft_unmask_char_start) + KL. Stage H1 RLVR: KV-cached external verify->refine rollout (T_max=4, max_round_tokens sized for native ~384, halt on FINAL after ANS:, 50/50 verifier dropout, masked injected tokens), score_halting_group, SimPO pairs (degenerate/premature-wrong as negatives), BCE calibration on CHECK: fork (lam_cal=0.20). --mode-gated, --max-new 512, --max-len 1536. Reuse the padding-trim + pad_token_id fix. CLI mirrors train_native_rlvr (--stage/--resume/--rounds/--max-steps/--skip-gates/--out).

## Hard rules
- DO NOT break existing tests (81 pytest + reward self-tests). Run them and report.
- Run build_halting_tasks.py --check and report 100% invariants.
- Smoke train_halting.py --max-steps 3 on CPU-safe tiny config if possible (or document the Modal benchmark command).
- Keep changes surgical; native single-pass runs must stay untouched.
- Report: files written, test results, --check pass rates, any deviations from the plan + why. End with a 6-10 line mobile summary. If file writes denied, emit full code in reply.
