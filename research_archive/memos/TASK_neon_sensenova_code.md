# TASK — IMPLEMENT SenseNova-Loop-9B native mode-gated RLVR trainer + launcher (write code, benchmark)

You are gemini-4-neon-xhigh for **LogiDense-FR** (repo root = working dir). You authored SENSENOVA_PORT_PLAN.md — now IMPLEMENT it. The user approved launching SenseNova on Modal L40S (it can't train on the 8GB laptop). Read SENSENOVA_PORT_PLAN.md, sensenova_modeling.py, train_native_rlvr.py, native_symbolic.py, reward_symbolic.py, modal_rlvr_qwen35_native.py, modal_sensenova_bench.py.

## CRITICAL: avoid file conflicts
Another task is editing reward_symbolic.py / verify_soundness.py / train_halting.py concurrently. **DO NOT edit train_native_rlvr.py, reward_symbolic.py, verify_soundness.py, native_symbolic.py.** Create NEW separate files: **train_sensenova.py** and **modal_sensenova_native.py**. Import tested primitives from train_native_rlvr (load_native_model is Qwen-specific — write a SenseNova loader; reuse token_logps, masked_mean, kl_k3, ref_logps, is_degenerate, make_opt, save_ckpt, grade/summarize/evaluate patterns by import or local copy). Use existing score_native / native_symbolic UNCHANGED.

## Deliverables
1. **train_sensenova.py** — native mode-gated symbolic RLVR for SenseNova-Loop-9B, per SENSENOVA_PORT_PLAN:
   - Loader: AutoModelForCausalLM trust_remote_code (transformers>=5.12), text-only (del model.model.visual; None on L40S), bf16, device_map auto, sdpa. Kernel fix = image omits fla/causal_conv1d.
   - LoRA target = the 12 text linears [q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj,gate_proj,up_proj,down_proj], r=16. mHC routers stay frozen (PEFT skips raw Parameters).
   - **set_use_cache(model, flag)** toggling model.config.use_cache AND model.config.text_config.use_cache AND base language_model config; pass use_cache=False on training/KL forwards.
   - Tokenizer: pad=248044(<|endoftext|>), eos=248046(<|im_end|>); generation_config.eos_token_id=[248046,248044], pad=248044; rollout eos list + trim stop_ids={248044,248046}; encode_sft appends tok.eos_token.
   - **prompt_string passes enable_thinking=False** in apply_chat_template (avoid think trap). Verify rendered string in benchmark.
   - Mode-gated (train only Mode-2 trigger, general->disable_adapter), base-KL β=0.04, SimPO strict negatives + degeneration negatives, padding-trim. LR s0=3e-5, rl=3e-6, clip 0.3. --max-new 512 --max-len 1280. CLI mirrors train_native_rlvr (--stage/--resume/--rounds/--max-steps/--skip-gates/--out/--mode-gated/--tasks data/rlvr_tasks_native_v2.jsonl).
2. **modal_sensenova_native.py** — Modal app, **gpu="L40S"** (48GB), image nvidia/cuda:12.8.1-devel + torch2.10cu128 + transformers==5.18.0 + peft + accelerate + bitsandbytes + einops + z3-solver + requests (NO fla/causal_conv1d). Ship train_sensenova.py + native_symbolic.py + reward_symbolic.py + metatoken_dict.py + train_native_rlvr.py + eval/* + data/rlvr_tasks_native_v2.jsonl + authentic_mix.jsonl + routing_tasks.jsonl. Volume rlvr-ckpts, HF_HOME=/ckpts/hf, out /ckpts/sensenova_mg. --benchmark flag (--max-steps 5 + 20-task rollout) FIRST.

## Self-verify (RUN)
- py_compile both files.
- Launch `modal run modal_sensenova_native.py --benchmark` on L40S: confirm loads text-only, finite loss (no NaN), use_cache toggle works (no grad-ckpt crash), enable_thinking=False renders correctly, measure s/step + rollout tok/s. Report numbers. Kill criteria: NaN, >35s/step, OOM.
- DO NOT launch the full pilot yet (I will verify + launch). Just benchmark.
- Report: files written, benchmark s/step + tok/s + finite, any deviations. End with 6-10 line mobile summary. If writes denied emit code in reply.
