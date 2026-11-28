# TASK — Port the native mode-gated symbolic RLVR + halting recipe to SenseNova-Loop-9B

You are gemini-4-neon-xhigh for **LogiDense-FR** (repo root = working dir). Read the actual code; verify before claiming.

## Context
SenseNova-Loop-9B (SenseTime, Apache-2.0 open weights, HF `sensenova/SenseNova-Loop-9B`) is a production looped transformer: ~9B stored / ~14.6B effective, 32 layers with the block [4,28) executed TWICE per pass (loop_settings counts=[2] start=4 end=28), two-stream mHC (manifold-constrained hyper-connections, Sinkhorn-normalized mixing), hybrid 3:1 linear:full attention, vocab 248320, multimodal (text+image→text). **Its text backbone IS Qwen3.5**: `sensenova_modeling.py` (downloaded to repo root) defines `SenseNovaLoopTextModel(hf.Qwen3_5TextModel)`, `MHCDecoderLayer(hf.Qwen3_5DecoderLayer)`, `MHCRouter(nn.Module)`, `_VisitCache`/`_CacheLayersView` (per-visit independent KV), config `SenseNovaLoopConfig(Qwen3_5Config)`, text_config.model_type="qwen3_5_text". Imports `transformers.models.qwen3_5.modeling_qwen3_5`. Module names: layer.self_attn / layer.linear_attn / layer.mlp. Generation supports DynamicCache only. tie_word_embeddings=False.

Our proven recipe (read train_native_rlvr.py, native_symbolic.py, reward_symbolic.py, modal_rlvr_qwen35_native.py, HALTING_IMPL_PLAN.md): native ASCII/Unicode symbolic CoT, ZERO new embedding rows, mode-gating (train only under Mode-2 trigger, route general to frozen base via disable_adapter), all-linear LoRA, base-KL β=0.04, DfPO degeneration negatives, padding-trim fix. Qwen3.5-4B port works (kernel-fixed: OMIT fla+causal_conv1d → stable PyTorch reference GDN path; ~9.3s/step). Mode-gating gave +5.2..6.0pp Big-5 zero bleed on Qwen3-4B. KEY discovered deficit: model rambles past the answer (halting problem) — halting curriculum is the next build.

## Read
sensenova_modeling.py (repo root), the HF config (loop_settings, mhc, text_config), train_native_rlvr.py, modal_rlvr_qwen35_native.py, HALTING_IMPL_PLAN.md, NEON_STRATEGY_MEMO.md.

## Deliver SENSENOVA_PORT_PLAN.md
1. **Loading**: exact AutoModel class + trust_remote_code handling for text-only RLVR (ignore vision tower; can we load just the text model + lm_head to save VRAM/compute? how does auto_map resolve?). Tokenizer/chat-template (vocab 248320, eos 248046/248044 discrepancy — resolve). Kernel fix (no fla) for the GDN linear attention; does mHC/Sinkhorn need anything special?
2. **LoRA targets**: all-linear on the Qwen3.5 text modules; should MHCRouter projections be targeted or frozen? loop weight-sharing means a LoRA on layer L is applied on BOTH visits — implications for gradient/expressivity. tie_word_embeddings=False → output head separate (native zero-new-rows still fine).
3. **Loop × RLVR interaction**: 2x forward/backward compute for [4,28); rollout generation cost (per-visit cache); does the internal loop help or hurt symbolic faithfulness? VRAM estimate bf16 9B on A10G 24GB + LoRA + KL disable_adapter forward (3 passes?). s/step estimate vs Qwen3.5-4B 9.3s.
4. **Recipe port**: concrete edits to train_native_rlvr.py / a modal_sensenova_native.py launcher (model id, trust_remote_code, lora-target, kernel-fixed image, max_new caps — note step-by-step golds up to 752 tok so rollout cap >=512). How disable_adapter KL works with the custom loop model.
5. **Halting synergy**: SenseNova already loops INTERNALLY (latent); our external symbolic verify-refine loop adds INSPECTABLE adaptive compute. Design how they compose; does internal loop reduce the external halting burden?
6. **First experiment + budget + go/no-go**: benchmark-first (modal_sensenova_bench.py already drafted — critique/fix it), then a small mode-gated RLVR run; budget estimate; kill criteria. Compare expected ceiling vs Qwen3-4B/3.5.

Be concrete (code edits, module names, VRAM/time numbers). Ground in the actual modeling code. End with a 6-10 line mobile summary. If file writes denied, emit the full plan in your reply.
