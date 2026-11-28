# SenseNova-Loop-9B Port Plan: Native Mode-Gated Symbolic RLVR + Halting

**Author:** Gemini 4 Neon · **Date:** 2026-11-24 · **Repo Root:** `C:\Users\Iphone\logidense-fr`  
**Target Checkpoint:** `sensenova/SenseNova-Loop-9B` (Apache-2.0, 32 physical / 56 virtual layers, `loop=[4,28)×2`, 2-stream FP32 mHC, 3:1 GDN:Full hybrid attention, vocab `248,320`, `tie_word_embeddings=False`)

> **Executive Summary of Code-Verified Findings (Verified Live Against `sensenova_modeling.py`, Cached `config.json`, `modeling_qwen3_5.py`, and `peft 0.21.3`):**  
> 1. **Two immediate crash bugs caught before spending `$1`:** (a) Drafted [modal_sensenova_bench.py](file:///C:/Users/Iphone/logidense-fr/modal_sensenova_bench.py#L28) imports `AutoModelForConditionalGeneration` (which **does not exist** in `transformers` → immediate `ImportError`); (b) `sensenova_modeling.py` requires **`transformers>=5.12`** (not `>=5.9`: on older 5.x, `MHCDecoderLayer.forward` crashes with `TypeError: Qwen3_5GatedDeltaNet.forward() got an unexpected keyword argument 'use_cache'`, and `_VisitCache` expects `DynamicCache.layers` instead of `Qwen3_5DynamicCache`).  
> 2. **Silent training crash + silent `<think>` truncation caught:** (a) Setting only `model.config.use_cache = False` in [train_native_rlvr.py](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L62) leaves `model.config.text_config.use_cache == True`, raising `ValueError: Disable use_cache when training with gradient checkpointing` inside `SenseNovaLoopTextModel.forward` ([L232-L233](file:///C:/Users/Iphone/logidense-fr/sensenova_modeling.py#L232-L233)); (b) Calling `apply_chat_template(..., add_generation_prompt=True)` without `enable_thinking=False` appends `<think>\n` — which already depressed base Qwen3.5-4B to `2.0%` on `math_bench` and `24.0%` on `mmlu_pro` in [qwen35_mg_transfer_verdict.txt](file:///C:/Users/Iphone/logidense-fr/results/qwen35_mg_transfer_verdict.txt).  
> 3. **VRAM & hardware verdict:** Text-only BF16 (dropping the 456M / `0.912 GB` ViT tower via a bitwise-verified 18-line subclass) uses **`17.914 GB`** for weights alone. Naive `train_native_rlvr.py` BF16 Stage-2 SimPO peaks at **`~25.5 GB` (OOMs Modal A10G 24 GB)** because both `pos` and `neg` autograd graphs + two `(1, L, 248320)` FP32 `log_softmax` tensors (`1.02 GB` each) stay live simultaneously. **Recommended GPU: Modal `L40S` (48 GB, `$1.95/hr`)** — `~1.8×` faster than A10G (`~12–16 s/step` vs `~22–28 s/step`), nearly **identical `$/step`**, zero OOM risk even at `max_len=1536` for halting, with **chunked `token_logps` + 2-pass decoupled SimPO** (saving `~3.5 GB`) included so an A10G 24 GB fallback (`r=8` tight bf16 or NF4 QLoRA) also exists.

---

## 1. Model Loading, Text-Only Stripping, Tokenizer/EOS, and Kernel/mHC Precision

### 1.1 Exact `auto_map` Resolution & Transformers Version Floor

Direct inspection of cached `models--sensenova--SenseNova-Loop-9B/snapshots/3cc220e9.../config.json` (and confirming `0` diff between cached `modeling_sensenova_loop.py` and repo-root [sensenova_modeling.py](file:///C:/Users/Iphone/logidense-fr/sensenova_modeling.py)):

```json
"model_type": "sensenova_loop",
"architectures": ["SenseNovaLoopForConditionalGeneration"],
"auto_map": {
  "AutoConfig": "modeling_sensenova_loop.SenseNovaLoopConfig",
  "AutoModel": "modeling_sensenova_loop.SenseNovaLoopModel",
  "AutoModelForCausalLM": "modeling_sensenova_loop.SenseNovaLoopForConditionalGeneration",
  "AutoModelForImageTextToText": "modeling_sensenova_loop.SenseNovaLoopForConditionalGeneration"
}
```

- **Exact Auto class:** Use **`AutoModelForCausalLM.from_pretrained("sensenova/SenseNova-Loop-9B", trust_remote_code=True, ...)`** (or `AutoModelForImageTextToText`). Because `auto_map["AutoModelForCausalLM"]` maps directly to `SenseNovaLoopForConditionalGeneration(hf.Qwen3_5ForConditionalGeneration)`, calling `AutoModelForCausalLM` works cleanly with `trust_remote_code=True` — whereas `AutoModelForConditionalGeneration` (used in the drafted `modal_sensenova_bench.py`) **does not exist** in `transformers`.
- **Mandatory `transformers>=5.12` floor:** Unlike `Qwen/Qwen3.5-4B` (which ran on `transformers 5.4+`), `sensenova_modeling.py` explicitly depends on the **Transformers 5.12+** unified cache & GDN refactor:
  1. `MHCDecoderLayer.forward` ([L340](file:///C:/Users/Iphone/logidense-fr/sensenova_modeling.py#L340)) forwards `**kwargs` (containing `use_cache` from [L312](file:///C:/Users/Iphone/logidense-fr/sensenova_modeling.py#L312)) into `self.linear_attn(...)`, which throws `TypeError: unexpected keyword argument 'use_cache'` on `transformers < 5.12` (verified locally on `5.4.0`).
  2. `SenseNovaLoopTextModel.forward` ([L236-L248](file:///C:/Users/Iphone/logidense-fr/sensenova_modeling.py#L236-L248)) requires `isinstance(past_key_values, DynamicCache)` and wraps it in `_VisitCache` ([L173-L205](file:///C:/Users/Iphone/logidense-fr/sensenova_modeling.py#L173-L205)) exposing `.layers` (`_CacheLayersView`, *"supports Transformers 5.12"*) and `.has_previous_state(virtual)` / `.update_conv_state(...)` / `.update_recurrent_state(...)` — incompatible with older `Qwen3_5DynamicCache` (which accessed `.conv_states[idx]` and a `.has_previous_state` property).
  3. **Action:** Pin **`transformers>=5.12`** (latest 5.x, e.g. `transformers>=5.12,<6.0`, or `pip install -U transformers` matching HF card `5.18+`) in all Modal images.

### 1.2 Exact Parameter Breakdown & Text-Only Loading (Dropping the 0.912 GB Vision Tower)

Verified via `accelerate.init_empty_weights()` on `SenseNovaLoopForConditionalGeneration(cfg)`:

| Component | Exact Parameters | BF16 Footprint | Notes |
|---|---:|---:|---|
| `model.visual` (27L ViT + `patch_embed` + `pos_embed` + `merger`) | `456,010,480` (`0.456B`) | **`0.912 GB`** | **Unused in text RLVR**; has `110` `nn.Linear` layers |
| `model.language_model.embed_tokens` (`248320 × 4096`) | `1,017,118,720` (`1.017B`) | `2.034 GB` | Frozen (`tie_word_embeddings=False`) |
| `lm_head` (`4096 × 248320`) | `1,017,118,720` (`1.017B`) | `2.034 GB` | Frozen, separate from `embed_tokens` |
| 24 physical `linear_attention` (GDN) layers (`d=4096, ff=12288`) | `5,244,130,080` (`5.244B`) | `10.488 GB` | `18` inside `[4,28)` executed twice (`42` virtual) |
| 8 physical `full_attention` layers (`16Q/4KV, hd=256, gate=True`) | `1,678,577,760` (`1.679B`) | `3.357 GB` | `6` inside `[4,28)` executed twice (`14` virtual) |
| 48 `MHCRouter` modules (`layers[4..27].mhc_{attn,ffn}`) | `3,146,112` (`3.15M`) | `0.013 GB` | **FP32 enforced** (`65,544 × 48 × 4 B = 12.58 MB`) |
| `model.language_model.norm` | `4,096` | `<0.01 MB` | RMSNorm `(1 + weight)` |
| **Total Text + `lm_head` (Stored)** | **`8,956,949,376` (`8.957B`)** | **`17.914 GB`** | **Drop `model.visual` to load only this** |
| **Total Full Multimodal (Stored)** | `9,412,959,856` (`9.413B`) | `18.826 GB` | Default `AutoModelForCausalLM` |
| **Effective Looped Parameters (`[4,28)` = `5.193B` × 2)** | **`14.150B` text** / `14.606B` MM | — | `56` virtual decoder layers per token |

**Why `AutoModelForCausalLM` does NOT auto-drop `model.visual` (unlike Qwen3.5-4B):**  
On `Qwen/Qwen3.5-4B`, there is no `auto_map`, so `AutoModelForCausalLM` resolves to `Qwen3_5ForCausalLM` (which ignores `^model.visual.*` and applies `conversion_mapping.py`'s `WeightRenaming(r"^model.language_model", "model")`). On `SenseNova-Loop-9B`, `auto_map` forces `SenseNovaLoopForConditionalGeneration`, which instantiates `self.model.visual`.

**Recommended Text-Only Loader (Bitwise-Verified, Zero Weight Renaming, 100% Multimodal-Adapter-Compatible):**  
Do **not** rename `model.language_model.* → model.*` into a separate `Qwen3_5ForCausalLM` hierarchy (that would break loading our trained LoRA back onto `SenseNovaLoopForConditionalGeneration` for multimodal use!). Instead, subclass the remote `SenseNovaLoopForConditionalGeneration` in ~18 lines so `self.model.visual = None` and `model.visual.*` keys are skipped during `from_pretrained` streaming:

```python
def load_sensenova_text_only(model_id, **from_pretrained_kw):
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    remote_cls = get_class_from_dynamic_module(
        cfg.auto_map["AutoModelForCausalLM"], model_id
    )
    remote_mod = sys.modules[remote_cls.__module__]

    class _TextOnlySenseNovaModel(hf.Qwen3_5Model):
        def __init__(self, config):
            hf.Qwen3_5PreTrainedModel.__init__(self, config)
            self.visual = None
            self.language_model = hf.Qwen3_5TextModel._from_config(config.text_config)
            self.rope_deltas = None
            self.post_init()

    class SenseNovaLoopTextOnlyForCausalLM(remote_cls):
        _keys_to_ignore_on_load_unexpected = [r"^mtp\.", r"^model\.visual\."]

        def __init__(self, config):
            remote_mod.execution_plan(config.to_dict())
            hf.Qwen3_5PreTrainedModel.__init__(self, config)
            self.model = _TextOnlySenseNovaModel(config)
            self.lm_head = torch.nn.Linear(
                config.text_config.hidden_size, config.text_config.vocab_size, bias=False
            )
            self.post_init()
            remote_mod._configure_text_model(self.model.language_model, config)

    return SenseNovaLoopTextOnlyForCausalLM.from_pretrained(
        model_id, config=cfg, **from_pretrained_kw
    )
```

- **Verified empirically** via `save_pretrained` → `from_pretrained` round-trip on a synthetic multimodal checkpoint: `missing_keys=set()`, `unexpected_keys=set()`, `mismatched_keys=set()`, **`0.0` max diff across all 125 text/mHC/`lm_head` tensors**, `model.visual is None`, `mhc_attn.weight.dtype == torch.float32`, **saves `0.912 GB` VRAM even at load peak**, and keeps canonical PEFT module paths (`base_model.model.model.language_model.layers.*`).
- *Simpler fallback (on 48 GB L40S where load peak doesn't matter):* load via standard `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`, then immediately run `del model.model.visual; model.model.visual = None; torch.cuda.empty_cache()` before `get_peft_model(...)`.

### 1.3 Tokenizer, Chat Template, and `248046` vs `248044` EOS Discrepancy

- **Vocab:** Embedding table `config.text_config.vocab_size = 248,320` (128-aligned; active `len(tok) = 248,077`, shared Qwen3.5 BPE). All native symbolic tokens and halting tokens live cleanly in pretrained vocab (`' FINAL'=[64697]`, `' TRUE'=[7957]`, `' CONTRA:'=[11237, 32, 25]`, `'CHECK:'=[33371, 25]`, `'STEP:'=[48694, 25]`, `'=>'=[2110]`, `'->'=[397]`, `':='=[13803]`).
- **Exact Resolution of the `248046` vs `248044` Discrepancy** (verified in cached `config.json` & `tokenizer_config.json`):
  - **`248046` = `<|im_end|>`** → chat-turn stop token (`config.eos_token_id = 248046`, `tokenizer_config.eos_token = "<|im_end|>"`).
  - **`248044` = `<|endoftext|>`** → document-end & padding token (`config.pad_token_id = 248044`, `text_config.pad_token_id = 248044`, AND **`text_config.eos_token_id = 248044`** inherited from base pretraining).
  - **Hazard:** Any loader reading `text_config.eos_token_id` defaults `eos_token_id` to `248044` only — causing chat rollouts to blow past `<|im_end|>` (`248046`) until `max_new_tokens`! Conversely, setting `pad_token_id = tok.eos_token_id` (`248046`) collides with chat EOS in batched padding.
  - **Canonical Fix:**
    1. Keep `tok.pad_token_id = 248044` (`<|endoftext|>`) and `tok.eos_token_id = 248046` (`<|im_end|>`).
    2. Set `model.generation_config.eos_token_id = [248046, 248044]` and `model.generation_config.pad_token_id = 248044`.
    3. In `rollout()`, pass `eos_token_id=[248046, 248044], pad_token_id=248044` and trim trailing `stop_ids = {248044, 248046}` before `is_degenerate()`.
    4. In `encode_sft()`, append `tok.eos_token` (`"<|im_end|>"`, id `248046`) — never `248044`.
- **Critical `<think>` Chat-Template Guard (Verified on Qwen3.5-4B):**
  - Both Qwen3.5 and SenseNova-Loop-9B ship Jinja chat templates supporting `enable_thinking`. When `enable_thinking` is omitted, `apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)` appends **`<|im_start|>assistant\n<think>\n`**.
  - Inspecting [results/qwen35_mg_transfer.jsonl](file:///C:/Users/Iphone/logidense-fr/results/qwen35_mg_transfer.jsonl) confirmed this forced base Qwen3.5-4B into `"Here's a thinking process that leads to the solution..."` inside `<think>`, truncating `math_bench` to **`2.0%`** and `mmlu_pro` to **`24.0%`** at `max_new=1024` — and during Mode-2 SFT, it wraps our symbolic traces inside an unclosed `<think>\n`!
  - **Fix:** Pass **`enable_thinking=False`** in `prompt_string()` (emits `<|im_start|>assistant\n<think>\n\n</think>\n\n` on Qwen3.5; verify exact rendered string on SenseNova in Phase 0 benchmark!) for **all** Mode-2 symbolic training/rollout AND for fair `max_new=1024` Big-5 evals.

### 1.4 Kernel Fix (No `fla`), mHC / Sinkhorn Precision, and `text_config.use_cache` Bug

- **GDN linear attention (same proven kernel fix as Qwen3.5-4B):** **OMIT `flash-linear-attention` (`fla`) and `causal_conv1d`** from the Modal image. `Qwen3_5GatedDeltaNet` ([modeling_qwen3_5.py:495-497](file:///C:/Users/Iphone/AppData/Local/Programs/Python/Python312/Lib/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L495-L497)) automatically selects the pure-PyTorch reference path (`torch_chunk_gated_delta_rule`, `torch_recurrent_gated_delta_rule`, `torch_causal_conv1d_update`, `Qwen3_5RMSNormGated`), which internally upcasts `q, k, v, beta, g` and `A_log` decay to FP32 and eliminates FLA NaNs.
- **mHC / Sinkhorn (`sensenova_modeling.py:77-144`):**
  - `MHCRouter` defines `_apply()` to preserve FP32 weights/biases when the parent model is cast to BF16, sets `_keep_in_fp32_modules = ["mhc_attn", "mhc_ffn"]`, disables autocast (`torch.autocast(..., enabled=False)`), and executes 20 log-space Sinkhorn iterations (`logsumexp`) on `(B, L, 2, 2)` FP32 routing logits.
  - **Verified live on CUDA:** After `.to(dtype=torch.bfloat16)` + PEFT wrapping + `gradient_checkpointing_enable(use_reentrant=False)`, `mhc_attn.weight.dtype == torch.float32`, `mhc_ffn.bias.dtype == torch.float32`, `requires_grad == False`, and forward/backward remain finite (`loss_diff=0.00e+00`, `max_grad_diff=0.00e+00` vs non-checkpointed).
  - **Requirements:** (1) Never bypass `_apply` by directly mutating `.weight.data = .to(bf16)`; (2) if using 4-bit `BitsAndBytesConfig`, set `llm_int8_skip_modules=["lm_head", "mhc_attn", "mhc_ffn"]` as extra safety (BnB already skips non-`nn.Linear` modules).
- **Empirically Caught `use_cache` Crash Bug (`sensenova_modeling.py:221,232-233`):**
  - On `SenseNovaLoopForConditionalGeneration`, `model.config` (`SenseNovaLoopConfig`) and `model.model.language_model.config` (`Qwen3_5TextConfig`) are **separate config objects**. Setting only `model.config.use_cache = False` (as in [train_native_rlvr.py:62,117](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L62)) leaves `text_config.use_cache == True`, which crashes immediately on the first training forward (`ValueError: Disable use_cache when training with gradient checkpointing`) — and symmetrically, setting only `model.config.use_cache = True` in `train_mode(model, False)` leaves `text_config.use_cache == False`, silently disabling KV-cache during rollouts!
  - **Fix:** Add `set_use_cache(model, flag)` toggling BOTH `model.config.use_cache` AND `model.config.text_config.use_cache` (plus `base.model.language_model.config.use_cache`), AND pass `use_cache=False` explicitly on all training/KL forward calls.

---

## 2. LoRA Targets, `MHCRouter` Freezing, and Loop Weight-Sharing Mechanics

### 2.1 Exact Text-Backbone Linear Modules vs. the `all-linear` VLM Trap

Auditing `get_peft_model(..., target_modules=...)` on full `SenseNovaLoopForConditionalGeneration` revealed a hidden trap:

| `target_modules` Setting | Wrapped Text Linears | Wrapped Vision Linears | Wrapped `MHCRouter` | `lm_head` | Trainable (`r=8`) | Trainable (`r=16`) |
|---|---:|---:|---:|---:|---:|---:|
| `"all-linear"` on full VLM *(TRAP!)* | `248` | **`110` (DEAD!)** | `0` | `0` | `25.63M` | `51.27M` (`+7.99M` waste) |
| **Explicit 12 text linears (or `"all-linear"` after dropping `visual`)** *(RECOMMENDED)* | **`248`** | **`0`** | **`0`** | **`0`** | **`21.64M` (0.24%)** | **`43.28M` (0.48%)** |
| Explicit 10 text linears (excluding `in_proj_a/b`) | `200` | `0` | `0` | `0` | `20.05M` (0.22%) | `40.11M` (0.45%) |

**Exact 12 text-backbone linear leaf names (`SENSENOVA_TEXT_LINEAR`):**
- **Full-attention layers** (`8` physical: `3, 7, 11, 15, 19, 23, 27, 31`; `6` looped ×2):  
  `q_proj` (`4096→8192`, doubled for `attn_output_gate=true`), `k_proj` (`4096→1024`), `v_proj` (`4096→1024`), `o_proj` (`4096→4096`)
- **Linear-attention GDN layers** (`24` physical; `18` looped ×2):  
  `in_proj_qkv` (`4096→8192`), `in_proj_z` (`4096→4096`), `in_proj_a` (`4096→32`), `in_proj_b` (`4096→32`), `out_proj` (`4096→4096`)
- **MLP** (all `32` physical; `24` looped ×2):  
  `gate_proj` (`4096→12288`), `up_proj` (`4096→12288`), `down_proj` (`12288→4096`)
- **Why keep `in_proj_a` and `in_proj_b`:** Together they add only `1.58M` (`r=8`) / `3.17M` (`r=16`) trainable params, yet directly control GDN's state-decay gate `g = -exp(A_log) * softplus(a + dt_bias)` and delta-rule write gate `beta = sigmoid(b)` — essential for holding multi-step symbolic bindings (`r1 := ...`, `pos 4 = ...`) in recurrent memory without premature decay.

### 2.2 `MHCRouter` (`mhc_attn`, `mhc_ffn`): **FREEZE**

Keep all 48 `MHCRouter` modules (`3.15M` FP32 params across `layers[4..27]`) **100% frozen**:
1. **Structural:** `MHCRouter` stores raw `nn.Parameter` (`weight: (8, 8192)`, `bias: (8,)`) + `F.linear`, not `nn.Linear`, so standard PEFT `LoraConfig` skips them automatically (`mhc_mods=0`).
2. **Numerical / Loop Stability:** `MHCRouter` runs 20-step log-space Sinkhorn projections onto the Birkhoff polytope to prevent cross-visit representation collapse. Perturbing these sensitive FP32 routing weights under small-batch noisy RLVR gradients (`K=4`) risks destabilizing loop convergence for negligible parameter gain.
3. **Architectural Zero-Bleed & Exact Base-KL:** Unfreezing raw `nn.Parameter`s outside PEFT means **`model.disable_adapter()` would NOT restore the base routers** — corrupting `ref_logps()` KL and breaking `0.0pp` general-NL isolation! Freezing `MHCRouter` guarantees exact `0.0` base restoration on `disable_adapter()`.

### 2.3 Loop Weight-Sharing (`[4, 28)` × 2): Gradient & Expressivity Implications

In `SenseNovaLoopTextModel.forward` ([L300-L313](file:///C:/Users/Iphone/logidense-fr/sensenova_modeling.py#L300-L313)), `self._loop_plan` has length `56`: `(0..3) + (4..27) + (4..27) + (28..31)`. Every LoRA `(A_L, B_L)` on physical layer `L ∈ [4, 28)` is applied on **both** Visit 1 (virtual depth `4–27`) and Visit 2 (virtual depth `28–51`):

$$\nabla_{\theta_L}\mathcal{L} = \left.\frac{\partial \mathcal{L}}{\partial W_L}\right|_{\text{visit 1}} + \left.\frac{\partial \mathcal{L}}{\partial W_L}\right|_{\text{visit 2}}, \qquad \text{where } \left.\frac{\partial \mathcal{L}}{\partial W_L}\right|_{\text{visit 1}} \text{ flows through } \frac{\partial h_{\text{visit 2}}}{\partial h_{\text{visit 1}}}.$$

- **Gradient accumulation & LR scaling:** Verified on our live CUDA parity test: looped layer `L2` received **`~1.49×`** the gradient norm of unlooped `L0` (`0.2479` vs `0.1667`), with **exact `0.00e+00` gradient parity** between `gradient_checkpointing(use_reentrant=False)` and non-checkpointed backward. Because looped weights accumulate two visits' gradients plus second-order cross-visit coupling, step slightly more gently than on non-looped 4B models: **`lr_s0 = 3e-5`** (down from `5e-5`), **`lr_lora_rl = 3e-6`** (down from `5e-6`), and keep `clip_grad_norm_(..., 0.3)` in Stage 2.
- **Shared-subspace expressivity — why `r=16` + 2-stream mHC works:** Visit 1 (premise parsing / draft construction) and Visit 2 (verification / refinement) share the same rank-$r$ adapter delta $\Delta W_L$. SenseNova's frozen two-stream mHC (`streams=2`) already projects Visit 1 and Visit 2 into distinct learned stream combinations, and unlooped entry layers `[0, 4)` + exit layers `[28, 32)` absorb visit-specific syntax parsing (`GIVEN:`/`STEP:`) and readout/halting (`=> ANS: ... QED` / `FINAL`). Using **`r=16`** (`43.28M` params) provides comfortable subspace bandwidth (~rank 8 effective per visit) without needing invasive visit-indexed adapter swaps.

### 2.4 `tie_word_embeddings=False`

`embed_tokens` (`1.017B`) and `lm_head` (`1.017B`) are separate matrices. Because our native ASCII/Unicode recipe adds **zero new embedding rows**, **both remain completely frozen** (`requires_grad=False`, excluded by PEFT). None of the tied-weight autograd workarounds from `modal_qwen35.py` (`torch.cat` logit hooks) are needed.

---

## 3. Loop × RLVR Interaction: Compute, Cache, Faithfulness, and Exact VRAM Budget

### 3.1 Compute & `s/step` Scaling vs. Qwen3.5-4B (`9.3 s/step` on A10G)

Direct geometry comparison (computed in scratch verification script against exact configs):

| Metric | Qwen3.5-4B (Text-Only) | SenseNova-Loop-9B (Text-Only) | Ratio |
|---|---:|---:|---:|
| Physical / Virtual decoder layers | `32` / `32` (`24` GDN, `8` Full) | `32` / **`56`** (`42` GDN, `14` Full) | `1.75×` depth |
| Hidden / MLP width (`d` / `ff`) | `2560` / `9216` | `4096` / `12288` | `1.60×` / `1.33×` |
| GDN head geometry (`k_h/v_h × hd`) | `16 / 32 × 128` | **`16 / 32 × 128` (IDENTICAL!)** | **`1.00×` per layer** |
| Forward linear FLOPs / token | `8.410 GFLOPs` | **`26.249 GFLOPs`** | **`3.12×`** |
| Pure-PyTorch GDN chunk loop calls | `24` / forward | **`42` / forward** | **`1.75×`** |
| mHC Sinkhorn calls (20 iters each) | `0` | **`96` / forward** (`48` routers × 2 visits) | `+1.2–2.0 s/step` |
| Decode HBM weight read / token (BF16) | `9.68 GB` | **`28.30 GB`** (`[4,28)` read twice; >> L2!) | **`2.92×`** |
| `DynamicCache` per sequence (`L=1024`) | `85.46 MB` (`33.6` KV + `50.3` Rec + `1.6` Conv) | **`149.55 MB`** (`58.7` KV + `88.1` Rec + `2.8` Conv) | **`1.75×`** |

**Resulting wall-clock & throughput estimates (`grad_accum=8`, `max_len=1024–1280`, pure-PyTorch reference GDN, base-KL `disable_adapter()` ON):**
- **Training `s/step`:** On Qwen3.5-4B A10G (`9.3 s/step`), runtime is ~55% pure-PyTorch GDN loop overhead (scales `1.75×` because GDN head dims are identical!) + ~45% BF16 GEMMs (scales `3.12×`). Weighted ratio `≈ 2.37×` + mHC small-kernel overhead:
  - **Modal A10G (24 GB, `$1.10/hr`):** **`~22–26 s/step`** (Stage 0 SFT+KL) and **`~28–34 s/step`** (Stage 2 RLVR with SimPO pairs = 3 forwards: policy pos + ref pos `no_grad` + policy neg, plus 2 backwards).
  - **Modal L40S (48 GB, `$1.95/hr`, `~2.9×` BF16 TFLOPS & `1.44×` HBM BW vs A10G):** **`~12–15 s/step`** (Stage 0) and **`~15–19 s/step`** (Stage 2 SimPO).
  - **Key economic insight:** L40S costs `1.77×` A10G's hourly rate (`$1.95` vs `$1.10`) while running `~1.75×–1.85×` faster on 9B-looped BF16 — **roughly the SAME `$/step` as A10G**, with **zero OOM risk** and nearly **half the wall-clock wait**!
- **Rollout generation throughput (`max_new=512`, `K=4`):**
  - `bs=1` decode reads `28.30 GB` of BF16 weights per token (loop block `[4,28)` = `10.39 GB`, far exceeding A10G's 6 MB L2 and L40S's 96 MB L2, so zero L2 reuse across visits) + 42 pure-PyTorch recurrent GDN steps + 96 Sinkhorn calls → `~4–7 tok/s` (`bs=1` A10G) / `~7–11 tok/s` (`bs=1` L40S).
  - **Batched `rollout_bs=12` on L40S** (`1.79 GB` DynamicCache at `L=1024`; `2.39 GB` at `bs=16`) amortizes weight reads across 12 sequences → **`~45–75 tok/s` aggregate** (`~3.5–6.0 s` per 300-tok completion). One `500 tasks × K=4 = 2,000` rollout round takes **`~40–65 min`** on L40S (`~$1.30–$2.10`).

### 3.2 Exact Byte-Level VRAM Budget (Why Naive BF16 OOMs A10G 24 GB)

Two subtle memory multipliers hit SenseNova-Loop-9B hard during Stage-2 SimPO training at `L=1024`:
1. **2-stream mHC doubles checkpointed activation width:** Between layers `4` and `26`, `leave()` ([L157](file:///C:/Users/Iphone/logidense-fr/sensenova_modeling.py#L157)) carries `residual.flatten(-2)` of width **`2 × 4096 = 8192`** across `46` interior virtual layers → **`~0.82 GB`** of saved layer inputs per live autograd graph (vs `~0.38 GB` for 1-stream).
2. **`train_native_rlvr.py` keeps BOTH `pos` and `neg` graphs + FP32 `log_softmax` live simultaneously ([L129, L451-L471](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py#L451-L471)):** Each `(1, 1024, 248320)` logits tensor costs `0.51 GB` (BF16) + **`1.02 GB` (FP32 `log_softmax`)** = `1.53 GB` × 2 = **`3.05 GB`** + `1.64 GB` double checkpointed inputs!

| VRAM Component (`L=1024`, grad-ckpt ON) | Full MM BF16 (Naive) | Text-Only BF16 (Naive) | **Text-Only BF16 + Chunked LogP + Decoupled SimPO (`r=8` / `r=16`)** | Text-Only 4-bit NF4 QLoRA (A10G Fallback) |
|---|---:|---:|---:|---:|
| Base model weights | `18.83 GB` | `17.91 GB` | **`17.91 GB`** | `~7.60 GB` (`4.07` bf16 emb/head + `3.52` NF4 + `0.01` fp32 mHC) |
| LoRA + grads + AdamW FP32 | `1.03 GB` (`r=16`+vis) | `0.87 GB` (`r=16`) | **`0.43 GB` (`r=8`) / `0.87 GB` (`r=16`)** | `0.87 GB` (`r=16`) |
| Checkpointed layer inputs (`56` virtual, 2-stream mHC) | `1.64 GB` (pos+neg) | `1.64 GB` (pos+neg) | **`0.82 GB`** (1 graph live!) | `0.82 GB` (decoupled) |
| Logits + FP32 `log_softmax` (`248K` vocab) | `3.05 GB` (pos+neg) | `3.05 GB` (pos+neg) | **`~0.64 GB`** (128-tok chunked CE!) | `~0.64 GB` (chunked CE) |
| Transient (`ref_logps`, GDN FP32 chunk, CUDA ctx) | `~2.00 GB` | `~2.00 GB` | **`~1.80 GB`** | `~1.80 GB` |
| **Peak Training VRAM (`L=1024` SimPO)** | **`~26.5 GB` (OOM)** | **`~25.5 GB` (OOM)** | **`~21.6 GB` (`r=8`) / `~22.0 GB` (`r=16`)** | **`~11.7 GB`** |
| **Peak Rollout VRAM (`bs=8` / `bs=12`, `L=1024`)** | `21.0 / 21.6 GB` | `20.1 / 20.7 GB` | **`19.8 / 20.4 GB`** | `9.8 / 10.4 GB` |
| **A10G 24 GB (~22.5 GB usable)?** | **NO (OOM)** | **NO (OOM)** | **Borderline (`L=1024` tight; OOMs at `L=1536` halting)** | **YES (ample headroom, ~1.3× slower dequant)** |
| **L40S 48 GB (`$1.95/hr`)?** | YES | YES | **YES — `~26 GB` free; `L=1536` & `bs=12–16` safe!** | N/A (use BF16) |

**Exact Two-Pass Decoupled SimPO Math (Saves `~2.4 GB`, Zero Gradient Approximation):**  
For $\mathcal{L}_{\text{SimPO}} = -\lambda\,\log\sigma(\beta(\ell^+ - \ell^- - \gamma))$, let $w = \lambda\beta\,\sigma(-\beta(\ell^+ - \ell^- - \gamma))$. Then $\nabla_\theta \mathcal{L}_{\text{SimPO}} = -w\nabla_\theta\ell^+ + w\nabla_\theta\ell^-$.  
Computing scalar `lp_neg_val` under `torch.no_grad()` first, backpropagating `(-lp_pos + kl_beta * kl - w * lp_pos) / grad_accum` (freeing the entire `pos` graph!), and then forwarding/backpropagating `(+w * lp_neg) / grad_accum` produces **mathematically identical gradients** while cutting peak activation VRAM in half (for `<7%` extra compute since only ~35% of items have SimPO pairs).

### 3.3 Does the Internal Loop Help or Hurt Symbolic Faithfulness?

- **Why it HELPS (3 structural advantages):**
  1. **56-layer effective depth for constraint propagation:** In `ordering_rank` (7–8 entities, 6–10 clues) and `graph_weighted_path` (Dijkstra relaxation) — our hardest bottlenecks on Qwen3-4B ([val512_v2final_val.txt](file:///C:/Users/Iphone/logidense-fr/results/val512_v2final_val.txt): `30.3%` and `45.5%`) — double-pass execution gives `14` full-attention layers and `42` GDN layers per generated step, sharply reducing mid-chain clue violations and hallucinated edges.
  2. **Two-stream mHC as parallel working registers:** One residual stream can persist parsed constraints/SSA variable states while the second computes the current derivation step, attacking `arith_composite` (`16.7%`) and `set_multi_op_card` (`27.3%`) tracking errors.
  3. **Independent per-visit KV + recurrent caches (`_VisitCache`):** Visit 2 maintains its own 24-slot memory bank over refined hidden states without clobbering Visit 1's premise-level cache.
- **Where it CAN HURT (2 risks & exact guardrails):**
  1. **Latent shortcutting ("right answer, sloppy proof"):** Higher internal capacity increases the chance of solving easy/medium items silently in latent space and emitting incomplete/hallucinated intermediate lines (`ans_correct` high, `process_valid` low). *Guardrail:* strict Z3/AST `process_score` + `hallucination_penalty` on stepwise v2 traces (`rlvr_tasks_native_v2.jsonl`) + existing `train_native_rlvr.py` L696–701 shortcut alarms.
  2. **Shared-weight cross-visit drift:** Aggressive RLVR updates on `[4,28)` can break Visit-1→Visit-2 fixed-point alignment and induce repetition loops faster than on dense 4B models. *Guardrail:* frozen FP32 `MHCRouter`, clamped `kl_k3` (`β=0.04`) ON in both Stage 0 (`s0_extra > 0`) and Stage 2, gentler LRs (`3e-5` / `3e-6`), and DfPO degeneration negatives.

---

## 4. Concrete Recipe Port (`train_native_rlvr.py` Edits + `modal_sensenova_native.py`)

### 4.1 Token-Length Verification on 248K Vocab (`data/rlvr_tasks_native_v2.jsonl`)

Measured directly with the Qwen3.5/SenseNova 248K tokenizer (`n=2,400`, `enable_thinking=False`):
- **Gold trace length:** `p50=190`, `p90=333`, `p99=486`, **`max=737`**; **`21.6%` (`519/2,400`) exceed `256` tokens**, while only **`0.5%` (`12/2,400`) exceed `512` tokens**.
- **`prompt + gold + eos` length:** `p50=561`, `p90=814`, `p99=957`, **`max=1,086`** (`7` items exceed `1,024`).
- **Mandatory caps for SenseNova (and Qwen3.5 continuations):** **`--max-new 512`**, **`--max-new-nl 512`**, **`--max-len 1280`** (never `256`!).

### 4.2 Exact Surgical Edits to [train_native_rlvr.py](file:///C:/Users/Iphone/logidense-fr/train_native_rlvr.py)

All changes are 100% backward-compatible with `Qwen/Qwen3-4B-Instruct-2507` and `Qwen/Qwen3.5-4B`:

1. **Add explicit text-linear preset & CLI flags (`L40`, `L500-L549`):**
   ```python
   SENSENOVA_TEXT_LINEAR = [
       "q_proj", "k_proj", "v_proj", "o_proj",
       "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
       "gate_proj", "up_proj", "down_proj",
   ]
   # In main() argparse:
   ap.add_argument("--trust-remote-code", action="store_true")
   ap.add_argument("--drop-vision", action="store_true",
                   help="Skip/delete model.visual for text-only RLVR (saves 0.91 GB on SenseNova)")
   ap.add_argument("--disable-thinking", action="store_true",
                   help="Pass enable_thinking=False to apply_chat_template (mandatory on SenseNova/Qwen3.5)")
   ap.add_argument("--lr-s0", type=float, default=5e-5)
   ap.add_argument("--decouple-simpo", action="store_true",
                   help="2-pass exact-gradient SimPO + chunked token_logps (~3.5 GB VRAM savings)")
   ```
2. **Add `set_use_cache(model, flag)` and fix `train_mode()` (`L114-L124`):**
   ```python
   def set_use_cache(model, flag: bool):
       targets = [model]
       if hasattr(model, "get_base_model"):
           targets.append(model.get_base_model())
       for m in targets:
           cfg = getattr(m, "config", None)
           if cfg is not None:
               cfg.use_cache = flag
               tcfg = getattr(cfg, "text_config", None)
               if tcfg is not None:
                   tcfg.use_cache = flag
           lm = getattr(getattr(m, "model", None), "language_model", None)
           if lm is not None and hasattr(lm, "config"):
               lm.config.use_cache = flag

   def train_mode(model, on):
       if on:
           model.train()
           set_use_cache(model, False)
           model.gradient_checkpointing_enable(
               gradient_checkpointing_kwargs={"use_reentrant": False})
       else:
           model.gradient_checkpointing_disable()
           model.eval()
           set_use_cache(model, True)
   ```
3. **Update `load_native_model()` (`L51-L75`):**
   - Pass `trust_remote_code=trust_remote_code` to `AutoTokenizer.from_pretrained` and `AutoModelForCausalLM.from_pretrained`.
   - When `drop_vision` is True and `AutoConfig.from_pretrained(base_model, trust_remote_code=trust_remote_code).model_type == "sensenova_loop"`, load via `load_sensenova_text_only(base_model, **kw)` (Section 1.2) — never allocates `model.visual` and preserves `model.language_model.*` adapter keys.
   - Canonicalize EOS/PAD: if `tok.eos_token_id == 248046 and tok.pad_token_id == 248044`, set `model.generation_config.eos_token_id = [248046, 248044]` and `model.generation_config.pad_token_id = 248044`.
   - Call `set_use_cache(model, False)`.
   - After `get_peft_model(...)`, assert any `mhc_attn`/`mhc_ffn` parameters remain `dtype == torch.float32` and `requires_grad == False`, and log vision-LoRA count (`assert vis_lora == 0`).
4. **Update `prompt_string()` (`L94-L95`):**
   ```python
   _DISABLE_THINKING = False  # set from args.disable_thinking in main()

   def prompt_string(tok, messages):
       kw = dict(tokenize=False, add_generation_prompt=True)
       if _DISABLE_THINKING:
           try:
               return tok.apply_chat_template(messages, enable_thinking=False, **kw)
           except TypeError:
               pass
       return tok.apply_chat_template(messages, **kw)
   ```
5. **Chunked `token_logps()` (`L126-L131`), explicit `use_cache=False` (`L152, L173, L181, L451, L465`), and Decoupled SimPO (`L451-L471`):**
   ```python
   def token_logps(logits, input_ids, chunk_size=128):
       logits = logits[:, :-1, :]
       targets = input_ids[:, 1:]
       B, T, V = logits.shape
       out = []
       for s in range(0, T, chunk_size):
           e = min(s + chunk_size, T)
           # -cross_entropy == gather(log_softmax(x.float()), y) without (B, T, 248320) FP32 alloc!
           ce = F.cross_entropy(
               logits[:, s:e, :].reshape(-1, V).float(),
               targets[:, s:e].reshape(-1),
               reduction="none",
           ).view(B, e - s)
           out.append(-ce)
       return torch.cat(out, dim=1), targets
   ```
   - In `ref_logps()` (`L152`), `sft_stage()` (`L173, L181`), and `restem_round()` (`L451, L465`), pass `use_cache=False` explicitly.
   - In `restem_round()` (`L450-L471`), when `args.decouple_simpo and p_str in pair_map`: compute `lp_ref` (`ref_logps`) and scalar `lp_neg_val` under `torch.no_grad()` first → forward `pos_t`, compute exact scalar weight `w = args.lam_pref * args.beta_sim * torch.sigmoid(-args.beta_sim * (lp_pos.detach() - lp_neg_val - args.gamma))`, call `((-lp_pos + kl_term - w * lp_pos) / args.grad_accum).backward()` → forward `neg_t`, call `((w * lp_neg) / args.grad_accum).backward()`.
   - In `sft_stage` caller (`L627`), use `make_opt(model, args.lr_s0)` instead of hardcoded `5e-5`.
6. **Multi-EOS safe `rollout()` (`L244-L258`):**
   ```python
   gen_eos = getattr(model.generation_config, "eos_token_id", tok.eos_token_id)
   eos_list = list(gen_eos) if isinstance(gen_eos, (list, tuple)) else [gen_eos]
   if tok.eos_token_id is not None and tok.eos_token_id not in eos_list:
       eos_list.append(tok.eos_token_id)
   gkw = dict(max_new_tokens=max_new, do_sample=not greedy,
              pad_token_id=tok.pad_token_id, eos_token_id=eos_list)
   ...
   stop_ids = set(eos_list) | {tok.pad_token_id}
   ```

### 4.3 How `disable_adapter()` Base-KL Works on the Looped Model

Verified live on CUDA with `0.0` max logit diff against the raw base model:
- `PeftModel.disable_adapter()` toggles the `active_adapters` bypass on all `248` wrapped `nn.Linear` projections inside `model.language_model.layers[0..31]`.
- When `ref_logps(model, pos_t)` runs `model(input_ids=pos_t, use_cache=False)` inside `with model.disable_adapter():`, `SenseNovaLoopTextModel.forward()` executes the **identical 56-step `_loop_plan`**, frozen `embed_tokens`/`lm_head`, and frozen FP32 `MHCRouter` Sinkhorn routing using pure base weights — zero extra model weights in VRAM.
- Running `ref_logps()` while `train_mode(model, True)` (`model.training == True`, `gradient_checkpointing == True`) is completely safe because (1) `@torch.no_grad()` skips saving checkpointed activations, (2) `use_cache=False` satisfies `SenseNovaLoopTextModel` L232–233, and (3) `attention_dropout = 0.0` in SenseNova's `text_config` (plus `lora_dropout = 0.0`), so `train()` and `eval()` produce bitwise-identical base reference log-probs.

### 4.4 `modal_sensenova_native.py` Launcher Spec

```python
app = modal.App("sensenova-loop-native-mg")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    # transformers>=5.12 REQUIRED for SenseNova _VisitCache(DynamicCache.layers) & GDN **kwargs.
    # OMIT fla + causal_conv1d -> numerically stable pure-PyTorch reference GDN path!
    .pip_install("transformers>=5.12,<6.0", "peft", "accelerate", "z3-solver",
                 "requests", "einops", "huggingface_hub")
    # ... same local files as modal_rlvr_qwen35_native.py ...
)

@app.function(gpu="L40S", image=image, timeout=28800, volumes={"/ckpts": ckpts})
def run_curriculum(rounds: int = 2, benchmark: bool = False, tier_cap: int = 500,
                   val_subset: int = 100, stage: str = "all", resume: str = "",
                   s0_extra: int = 1000, s0_stop_loss: float = 0.25, kl_beta: float = 0.04,
                   lora_r: int = 16, rollout_bs: int = 12, out_name: str = "sensenova_mg"):
    # CMD:
    # python -u train_native_rlvr.py
    #   --model sensenova/SenseNova-Loop-9B --trust-remote-code --drop-vision --disable-thinking
    #   --lora-target q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj,gate_proj,up_proj,down_proj
    #   --lora-r 16 --lr-s0 3e-5 --lr-lora-rl 3e-6 --kl-beta 0.04 --decouple-simpo
    #   --stage <stage> --skip-gates --mode-gated --no-4bit
    #   --tasks /root/data/rlvr_tasks_native_v2.jsonl
    #   --K 4 --rollout-bs 12 --max-new 512 --max-new-nl 512 --max-len 1280
    #   --rounds 2 --tier-cap 500 --val-subset 100 --s0-extra 1000 --s0-stop-loss 0.25 --s0-min-steps 120
```

---

## 5. Halting Synergy: Internal Latent Loop × External Symbolic Verify-Refine Loop

SenseNova-Loop-9B + our trained halting loop ([HALTING_IMPL_PLAN.md](file:///C:/Users/Iphone/logidense-fr/HALTING_IMPL_PLAN.md)) compose **two complementary, non-redundant axes of iterative compute**:

| Property | Level 2: SenseNova Internal Loop (`[4,28)×2` + mHC) | Level 1: External Symbolic Halting Loop (`T=1..4`) |
|---|---|---|
| Granularity | **Per-token** continuous latent refinement | **Per-derivation** discrete backtracking (`CHECK:` → `CONTRA:` → `STEP:`) |
| Compute Adaptivity | **Fixed** (`counts=[2]` hardcoded; `execution_plan()` L38 rejects variable counts) | **Adaptive** (`T=1` fast exit on easy; `T=2..4` deep search on hard/extreme) |
| Auditability / Verification | Opaque continuous vectors (cannot be Z3-checked) | **100% inspectable** native ASCII steps (`1.4 ms` gold-free Z3/AST witness) |
| Error Reversibility | **Irreversible** once an autoregressive token is emitted | **Reversible** — detects hallucinated edge/sum at `CHECK:` and re-derives cleanly |

### 5.1 Three-Level Composition Architecture (Zero Bleed + Zero-Truncation Cache)

```text
Level 0 — OUTER ATMOSPHERE [with model.disable_adapter():]
  • Frozen SenseNova-Loop-9B (already benefits from 2x internal loop + mHC + multimodal!).
  • Handles general NL / code / MMLU-Pro / MATH / ARC -> 0.0pp bleed by construction.
  • Formal sub-problem detected (frozen-feature router or explicit Mode-2 trigger) -> dispatch.
         │
         ▼
Level 1 — EXTERNAL SYMBOLIC HALTING LOOP [enable_adapter("logic"), SYS_MODE2_HALTING, enable_thinking=False]
  • Isolated 56-slot DynamicCache (KV_inner: 14 full-attn KV + 42 GDN recurrent/conv states).
  • For round t = 1 .. T_max (T_max=4; r1_max=384/512; rev_max=256):
      ┌─────────────────────────────────────────────────────────────────────────┐
      │ Level 2 — INTERNAL LATENT LOOP (runs on EVERY token in Round t)        │
      │   Layers [0..3] -> [4..27] (Visit 1, 2-stream mHC)                      │
      │                 -> [4..27] (Visit 2, 2-stream mHC) -> [28..31]          │
      └─────────────────────────────────────────────────────────────────────────┘
      • Stop incremental decode at post-ANS: 'CHECK:' BEFORE advancing past_key_values!
      • Read 1-token halt fork q_t = sigmoid(logit[7957 ' TRUE'] - logit[11237 ' CONTR']):
          - NOTE: Zero-truncation pre-step design from HALTING_IMPL_PLAN.md §4.2 is
            ESSENTIAL here because SenseNova's 42 virtual GDN recurrent states in
            DynamicCache CANNOT be cropped/rolled back after emitting a vetoed FINAL!
      • Joint stop decision (gold-free verify_soundness() if available, else q_t >= tau_halt):
          - COMMIT: append [7957 ' TRUE', 64697 ' FINAL'] + <=48-tok NL readout -> exit!
          - REVISE / VETO: append ' CONTRA: <diag>\nSTEP:' (masked train_mask=0 if harness) -> t+1.
  • Free KV_inner; return compact verified <logic_result> to Level 0.
```

### 5.2 Does the Internal Loop Reduce the External Halting Burden?

**Yes — via two concrete, testable mechanisms (plus one failure mode to monitor):**
1. **Lower external `mean_T` (fewer backtracking rounds needed):** Stronger 14.15B-effective single-pass depth solves a larger share of `medium` and `hard` tasks cleanly at `T=1`, shifting expected `mean_T` from `~1.8–2.2` (on 4B) toward **`~1.2–1.4`** — saving ~30–45% of external multi-round decode tokens and directly offsetting SenseNova's slower per-token decode speed.
2. **Sharper blind `CHECK:` self-verification calibration:** At the single `CHECK:` token immediately after `=> ANS: <cand>`, SenseNova attends back across the entire Round-1 proof through **two full 24-layer passes (`14` full-attn + `42` GDN layers)** before outputting ` TRUE` vs ` CONTR`. Checking a completed proof is strictly easier than generating it forward, and double-pass latent depth amplifies self-checking — targeting **blind `ECE <= 0.08`** (vs `0.10` on 4B) and higher blind `loop_blind@4 - pass@1` recovery.
3. **Failure mode to watch in Stage H0 Kill Gate 1:** Stronger internal looping can occasionally create *calibrated-overconfidence* on latent shortcuts (`P(TRUE | subtly flawed R1)` too high). Kill Gate 1 explicitly tests `P(CONTR | corrupted R1) >= 0.70` on the synthetic-corrupted val prefix set before spending RLVR compute.

---

## 6. First Experiment, Critique/Fix of `modal_sensenova_bench.py`, Budget & Go/No-Go

### 6.1 Forensic Critique & Required Fixes for Drafted [modal_sensenova_bench.py](file:///C:/Users/Iphone/logidense-fr/modal_sensenova_bench.py)

Eight concrete defects/gaps found in the 71-line draft:

| # | Line(s) | Defect in Current Draft | Exact Fix |
|---|---|---|---|
| 1 | `L28, L35` | **CRASH:** `from transformers import AutoModelForConditionalGeneration` does **not exist** (`ImportError`)! | Use `AutoModelForCausalLM` (or `load_sensenova_text_only` from §1.2). |
| 2 | `L16` | **VERSION TRAP:** `transformers>=5.9` allows `5.9–5.11`, breaking `_VisitCache` and `MHCDecoderLayer` (`use_cache` `TypeError`). | Pin **`transformers>=5.12,<6.0`** (keep `fla` + `causal_conv1d` omitted!). |
| 3 | `L51` | **`<think>` BUG:** `apply_chat_template(..., add_generation_prompt=True)` omits `enable_thinking=False`, burning `max_new=256` inside `<think>`. | Test **both** `enable_thinking=False` and `enable_thinking=True`; print exact rendered prompt tail & `tok.chat_template` check. |
| 4 | `L33, L58` | **EOS DISCREPANCY IGNORED:** Never inspects `config.eos_token_id` (`248046`) vs `text_config.eos_token_id` (`248044`) or passes multi-EOS `eos_token_id=[248046, 248044]`. | Print all 4 EOS/PAD IDs, assert `pad=248044`, `eos=248046`, pass `eos_token_id=[248046, 248044]`, `pad_token_id=248044`, and verify halting token IDs (`' FINAL'`, `' TRUE'`, `' CONTRA:'`). |
| 5 | `L36` | Deprecated `torch_dtype=torch.bfloat16` kwarg in Transformers 5.x. | Change to `dtype=torch.bfloat16`. |
| 6 | `L35-L41` | Loads unused `0.912 GB` ViT (`model.visual`) on A10G without testing text-only drop or logging peak VRAM. | Use `load_sensenova_text_only()` (or drop `model.visual`) and print `torch.cuda.memory_allocated()` / `max_memory_allocated()`. |
| 7 | `L43-L65` | **No training-readiness probe:** Only runs 3 `bs=1` `no_grad` calls. Never tests FP32 `MHCRouter`, text-only PEFT LoRA, `set_use_cache(False)` + `gradient_checkpointing(use_reentrant=False)`, `disable_adapter()` KL parity, decoupled SimPO backward (`L=1024`), batched `bs=8/12` decode `tok/s`, or zero-shot Mode-2 `rlvr_val` / `bbh` base score! | Add a 5-step training micro-bench (`L=1024`, `r=16`, KL + decoupled SimPO → exact peak VRAM & `s/step`), `bs=8`/`bs=12` rollout speed (`max_new=512`), and 20-item `rlvr_val` + `bbh` zero-shot baseline. |
| 8 | `L21` | Runs on `A10G` (24 GB), which will OOM on the `r=16` training micro-bench if peak hits `>22.5 GB`. | Run the 10-min diagnostic on **`gpu="L40S"` (`~$0.33`)** so it **measures exact peak VRAM without crashing** and tells us immediately whether A10G (`<21.5 GB`) is viable or L40S is mandatory! |

### 6.2 Staged Experiment Plan & Budget

| Phase | Script & GPU | Scope | Est. Wall Time | Est. Modal Cost |
|---|---|---|---:|---:|
| **Phase 0 (Benchmark-First)** | Fixed `modal_sensenova_bench.py` on **1× L40S (`$1.95/hr`)** | Text-only load (`17.91 GB`), tokenizer/EOS/`enable_thinking=False` check, FP32 mHC + `disable_adapter()` `0.0`-diff check, 5-step `L=1024` KL+SimPO VRAM & `s/step` bench, `bs=8/12` `max_new=512` rollout speed, 20-item `rlvr_val` + `bbh` base probe. | `~10 min` | **`~$0.33`** |
| **Phase 1 (Small Mode-Gated Pilot)** | `modal_sensenova_native.py` on **1× L40S (`$1.95/hr`)** | `rlvr_tasks_native_v2.jsonl`, `--mode-gated --disable-thinking --drop-vision --decouple-simpo`, `r=16`, `max_new=512`, `max_len=1280`, `lr_s0=3e-5`, `lr_rl=3e-6`, `kl_beta=0.04`: **Stage 0** (`299 + 1,000` extra, ~160 steps) + **2 RLVR rounds** (`tier_cap=500, K=4, rollout_bs=12`). | `~2.2–3.0 hr` | **`~$4.30–$5.85`** |
| **Phase 1 Eval (Paired Transfer)** | `modal_eval_sensenova.py` on **1× L40S (`$1.95/hr`)** | Big-5 + `disjunctive` (`n=50`, `max_new=1024`, `enable_thinking=False`), paired base (`disable_adapter()`) vs adapter, plus full `n=200` Mode-2 `rlvr_val` (`@512`). *(Note: local 8 GB RTX 4070 cannot fit 9B even in 4-bit due to `4.07 GB` untied BF16 emb/head + `3.52 GB` NF4 layers → eval on Modal.)* | `~22 min` | **`~$0.72`** |
| **Phase 0 + Phase 1 Total** | **L40S 48 GB** *(A10G NF4/r=8 alt: `~$3.60–$4.80`, ~4.5 hr)* | Complete single-pass go/no-go validation | `~2.7–3.5 hr` | **`~$5.35–$6.90`** |
| **Phase 2 (Only After Phase 1 GO)** | `train_halting.py` on **1× L40S (`$1.95/hr`)** | Resume Phase 1 adapter → Stage H0 (`65/35` 1r/2r SCoRe-masked, `max_len=1536`) + 2–3 rounds Stage H1 (`T_max=4`, `50/50` verifier dropout, `lam_cal=0.20`). | `~2.5–3.2 hr` | **`~$4.90–$6.25`** |

### 6.3 Hard Kill Criteria & Go / No-Go Matrix

| Gate | Exact Trigger / Threshold | GO Action | KILL / Pivot Action |
|---|---|---|---|
| **Kill 0 — Phase 0 Bench** *(`$0.33`)* | Any NaN/Inf in reference GDN or Sinkhorn; `disable_adapter()` logit diff `> 0`; `MHCRouter` dtype `!= fp32`; `s/step > 35s` on L40S; or `bs=12` rollout `< 20 tok/s` aggregate. | Launch Phase 1 pilot | **KILL immediately.** Debug `transformers` version / GDN / Sinkhorn before spending `>$0.35`. |
| **Kill 1 — Stage 0 Gate** *(`~$1.60` cum.)* | Mode-2 `rlvr_val` (`@512`): `process_valid_rate < 0.55` OR `halluc_rate > 0.35` OR `degen > 10%` OR `adoption < 0.90`. | Proceed to RLVR R1 | **KILL.** Inspect rendered `<think>` prompt / EOS `248046` / `lr_s0` before paying for rollouts. |
| **Kill 2 — Round 1 Gate** *(`~$3.50` cum.)* | `process_valid_rate <= s0_gate` OR `mean_kl > 4.0` OR `ans_correct > 0.65` with `process_valid < 0.30` (latent shortcutting!) OR `bbh_probe < base - 5pp`. | Run R2 + Transfer Eval | **KILL.** Drop `lr_lora_rl` (`3e-6 → 1.5e-6`) or raise `kl_beta` (`0.04 → 0.08`) if loop drift hit. |
| **Phase 1 GO Gate** *(`~$5.35–$6.90`)* | **(1)** `rlvr_val` (`n=200, @512`): **`process_valid_rate >= 0.75`** AND **`ans_correct_rate >= 0.84`** (must clearly exceed Qwen3-4B's `0.615` bf16 / `0.44` local-4bit ceiling, with `ordering_rank >= 0.60` & `graph_weighted_path >= 0.70`).<br>**(2)** `bypass_rate <= 0.02`, `degen <= 0.03`.<br>**(3)** Big-5 + `disjunctive` (`enable_thinking=False`): `0.0pp` bleed under `disable_adapter()` routing AND active-adapter Big-5 `>= base - 2pp` (zero catastrophic leakage). | **GO to Phase 2** (Halting-Loop RLVR on SenseNova-Loop-9B) | If `process_valid` plateaus `< 0.70` (no clear lift over 4B models despite `3×` compute and loss of local 8 GB RTX 4070 eval), **stay on Qwen3-4B / Qwen3.5-4B** for halting! |

### 6.4 Expected Ceiling Comparison: Qwen3-4B vs. Qwen3.5-4B vs. SenseNova-Loop-9B

| Dimension | Qwen3-4B (`native_mg_v2_final`, Verified) | Qwen3.5-4B (`qwen35_mg`, Verified) | **SenseNova-Loop-9B (Projected)** |
|---|---|---|---|
| Architecture & Effective Size | 36L dense, `4.0B` stored/eff, 151K tied | 32L 3:1 GDN+Full, `4.84B` text stored/eff, 248K tied | 32L/56V looped + 2-stream FP32 mHC, `8.96B` text / **`14.15B` eff**, 248K untied |
| Single-Pass `rlvr_val` Process Validity | `0.615` (bf16 Modal `@256`) / `0.44` (4-bit local `@512`; `ordering` `30.3%`, `graph_w` `45.5%`) | In-flight (`@256` cap; needs `@512` + `enable_thinking=False` re-eval) | **`0.75–0.85`** (`@512`, `enable_thinking=False`; strong lift on `ordering`/`graph_w`/`arith`) |
| With External Halting (`loop_verif@4`) | Target `~0.70–0.78` (`mean_T ≈ 1.8–2.1`) | Target `~0.72–0.80` (`mean_T ≈ 1.7–2.0`) | **`0.85–0.92`** (`mean_T ≈ 1.2–1.4`, tighter blind `ECE <= 0.08`) |
| General Big-5 Transfer (`max_new=1024`) | `67.6% → 73.6% (+6.0pp)`, `disj` `100%` | `47.2% → 62.8% (+15.6pp)` *(confounded by default `<think>` truncation!)*; `disj` `-26pp` active | Base **`~75–85%`** (`enable_thinking=False`); **`0.0pp` bleed** via `disable_adapter()` |
| Training Speed & GPU | `~4–5 s/step` (A10G `$1.10/hr`) | `~9.3 s/step` (A10G `$1.10/hr`, ref GDN) | **`~12–16 s/step` (L40S `$1.95/hr`, ref GDN)** |
| Local 8 GB RTX 4070 Support | **YES** (4-bit `<6 GB`) | Marginal (4-bit slow `~222s/item`) | **NO** (even 4-bit text-only is `~7.6 GB` weights + cache; Modal / quantized GGUF only) |
