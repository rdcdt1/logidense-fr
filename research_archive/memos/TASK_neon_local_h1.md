# TASK: Design the local 8GB H1 halting-loop pilot (Qwen3-4B) — DESIGN ONLY

You are designing (NOT implementing) an overnight local run. Read the code thoroughly,
then write `LOCAL_H1_PLAN.md` in `C:\Users\Iphone\logidense-fr`. **Do NOT modify any .py
files or data files.** Cite file:line for every load-bearing claim. Flag anything you
could not verify.

## Context
- Project LogiDense-FR: mode-gated symbolic RLVR on Qwen/Qwen3-4B-Instruct-2507.
  Symbolic LoRA adapter active only under Mode-2 scratchpad trigger; general inputs ->
  frozen base via disable_adapter (0pp capability bleed by construction).
- Halting curriculum (see HALTING_IMPL_PLAN.md): Stage H0 = SFT on synthetic
  backtracking (65% 1-round / 35% 2-round, SCoRe R1-mistake masking). **H0 is DONE**
  (trained on Modal A10G bf16: 120 steps, smoothed loss 0.0573). Checkpoint downloaded
  and verified at `adapters/native_mg_halt_stage_h0/stage_h0/` (r=16, 7 linear targets,
  adapter_config.json valid).
- Stage H1 = multi-round ReST-EM+ with KV-cached verify->refine rollout (T_max=4),
  50/50 verifier dropout, gold-free 3-tier soundness (refine ONLY hard), asymmetric
  stopping reward (score_halting_group: verified-min-round +1.0 > forgot-FINAL +0.70 >
  timeout -0.20 > premature-wrong -0.40 > degenerate -0.50), 1-token BCE calibration
  (lam_cal 0.20), base-KL beta 0.04 (k3, clamped), SimPO contrastive with strict
  negatives, DfPO degeneration negatives. H1 has NEVER run yet.
- Zero-training loop probe already measured +1.7pp (loop@4 71.7% vs pass@1 70.0%, n60,
  results/loop_probe_fix_v2final_verdict.txt). Trained H1 target: loop@T >= pass@1+6pp.
- Modal credits exhausted; user's new GPU server may not arrive today. We must run H1
  LOCALLY overnight on the laptop.

## Local hardware/software (verified today)
- NVIDIA RTX 4070 Laptop, **8 GB VRAM**, Windows 11, CUDA 12.1
- torch 2.5.1+cu121, **transformers 5.4.0**, peft 0.21.3, bitsandbytes 0.50.2,
  NumPy 1.26.4, huggingface_hub 1.33.0
- The Modal pilot image used torch 2.10 + transformers>=5.9. **Analyze API compatibility
  of the H1 code path with transformers 5.4.0** (DynamicCache / past_key_values /
  cache_position / Qwen3 forward signatures / use_cache toggling). Do NOT recommend
  upgrading transformers or NumPy (tensorflow pins; environment is fragile).
- Local 4-bit Qwen3-4B generation ~30-40 tok/s batch-1; earlier QLoRA SFT fit ~3 GB.
- GPU is busy with an n=150 eval for ~6 more hours; H1 will be queued after it.
- Overnight budget ~6-9 h of GPU time. Power: AC sleep already disabled.

## Files to read (all in C:\Users\Iphone\logidense-fr)
- train_halting.py — especially run_h1_round, run_halting_episode (KV-cached rollout),
  rollout batching (is there a batch-size knob? K samples per task — sequential or
  batched?), the SimPO/KL/calibration loss passes, save_ckpt, telemetry fields.
- train_native_rlvr.py — load_native_model (4-bit path), kl_k3, token_logps, SimPO
  helpers, is_degenerate, gradient checkpointing / use_cache toggles.
- reward_symbolic.py (score_halting_group, verify_soundness_core), verify_soundness.py.
- HALTING_IMPL_PLAN.md; data/rlvr_tasks_halting.jsonl (splits: coldstart 300 /
  rlvr_train 1900 / rlvr_val 200; 770 two-round tasks).
- modal_halting.py (the bf16 A10G reference command).

## Deliverable: LOCAL_H1_PLAN.md with these sections
1. **VRAM budget per phase** (4-bit weights ~2.5GB + LoRA r16 + AdamW states + KV cache
   during rollout + SimPO fwd/bwd activations at max_len 1536). Identify the peak phase.
   Does it fit 8 GB? If not, the smallest config change (or minimal code shim) that fits.
2. **transformers 5.4.0 compatibility verdict**: list every API in the H1 path that
   differs between 5.4 and >=5.9. If blockers exist, propose minimal exact shims
   (file/line + diff) — do NOT apply them.
3. **Recommended pilot CLI** for 8GB overnight: --stage h1 --resume
   adapters/native_mg_halt_stage_h0/stage_h0 --rounds ? --tier-cap ? --K ?
   --grad-accum ? --max-len ? --max-new ? --val-subset ? etc. Justify each choice.
   Prefer the smallest scale that still yields a measurable signal (val valid/ans,
   stopping behavior, loop gain).
4. **Throughput estimate + ETA** from code structure + local 30-40 tok/s (rollout
   tokens/round, training s/step, total wall time for your recommended scale).
5. **Smoke procedure**: --tiny-smoke (CPU) command, then a tiny GPU smoke
   (--max-steps 3 --tier-cap-r1 8 or similar) — exact commands, expected outputs.
6. **Failure modes + abort criteria**: OOM (which phase), NaN loss, KL blowup,
   im_end/degeneration spam, reward hacking (premature FINAL), calibration collapse.
   Which telemetry.jsonl fields to watch and threshold values.
7. **Success criteria + morning eval plan**: val_eval.py @512, loop_probe.py with the
   halting adapter, small transfer eval. What numbers would justify scaling up on the
   user's new server.
8. **4-bit RL risks**: precision/stability differences vs the bf16 Modal H0; whether
   resuming a bf16-trained H0 adapter into 4-bit RL is sound; LR implications.

Be concrete and conservative. This runs unattended overnight — the plan must fail safe
(checkpoint saves, resume path, abort thresholds).
