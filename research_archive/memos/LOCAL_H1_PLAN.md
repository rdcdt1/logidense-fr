# Local 8 GB Stage-H1 Halting-Loop Pilot Plan (`Qwen3-4B-Instruct-2507`)

**Status:** Design Only (no `.py` or data files modified) · **Date:** 2026-11-25  
**Target Hardware:** NVIDIA RTX 4070 Laptop (**8.00 GiB / 8,188 MiB VRAM**), Windows 11, CUDA 12.1  
**Verified Local Stack:** `torch 2.5.1+cu121`, `transformers 5.4.0`, `peft 0.21.3`, `bitsandbytes 0.50.2`, `NumPy 1.26.4`  
**Starting Checkpoint:** `adapters/native_mg_halt_stage_h0/stage_h0/` (verified: `r=16`, `lora_alpha=32`, 7 linear targets, 504 `float32` tensors = **33,030,144 trainable params**, saved by Modal PEFT `0.22.0`)  
**Overnight GPU Budget:** **6–9 hours** (queued after active `n=150` eval finishes; AC sleep disabled)

> **Executive Verdict (TL;DR)**
> 1. **`transformers 5.4.0` Compatibility:** **PASS — zero hard blockers.** End-to-end CPU `--tiny-smoke` (`train_halting.py`) exited `0`, and `DynamicCache` + `sdpa` multi-chunk KV-cache parity passed to `<= 2e-7` max abs logit error. Four non-blocking environment quirks are documented in §2 (PEFT `0.22.0→0.21.3` `astra_config` warning, `transformers 5.4.0` `_patch_mistral_regex` offline trap, Windows `expandable_segments` unsupported, cp1252 UTF-8).
> 2. **8 GB VRAM Verdict:** **UNMODIFIED `train_halting.py` at `--max-len 1536` WILL OOM (or thrash Windows shared GPU memory)** during the SimPO joint backward pass (`train_halting.py:1065-1077`), which holds **both** `pos` and `neg` autograd graphs (including two `[1, L-1, 151936]` fp32 `log_softmax` saved tensors + `LogSoftmaxBackward0` fp32 grads) simultaneously: **~8.7–9.6 GiB** incl. Windows WDDM/DWM.
> 3. **Recommended Path:** Apply the **minimal ~35-line VRAM+safety shim** (§1.4 / §2.3: decoupled 2-pass SimPO backward + chunked `token_logps` + `empty_cache` + NaN/KL guard), which cuts peak VRAM to **~4.7–5.2 GiB** (incl. DWM) and runs full SimPO at **`--max-len 1280`** (100% of 1R & 2R golds unclipped). A **zero-edit config-only fallback** (`--max-len 1024`) is also provided in §1.3 & §3.2, with its tighter margin and truncation tradeoffs explicitly quantified.
> 4. **Recommended Pilot Scale:** `--rounds 2 --tier-cap-r1 100 --tier-cap 100 --K 4 --grad-accum 4 --val-subset 60 --lr-lora-rl 3e-6` → **~4.0–5.5 h expected** (`~6.9 h` at conservative 20 tok/s floor; `round1` saved at ~2.2–3.0 h).

---

## 1. VRAM Budget Per Phase (8 GB RTX 4070 Laptop, Windows 11)

### 1.1 Exact Static Footprint (`Qwen/Qwen3-4B-Instruct-2507`, 4-bit NF4 + LoRA `r=16`)

Verified directly from the cached model `config.json` (`hidden_size=2560`, `intermediate_size=9728`, `num_hidden_layers=36`, `num_attention_heads=32`, `num_key_value_heads=8`, `head_dim=128`, `vocab_size=151936`, `tie_word_embeddings=True`, `dtype=bfloat16`) and `adapters/native_mg_halt_stage_h0/stage_h0/adapter_model.safetensors`:

| Component | Exact Calculation | Memory (MiB) | Memory (GiB) | Source |
|---|---|---:|---:|---|
| 36-layer quantized linear weights (NF4 + double quant) | `3,633,315,840` params × `(0.5 + 1/64 + 4/(64·256))` B | 1,787.5 | 1.746 | `train_native_rlvr.py:57-61` |
| Unquantized `embed_tokens` (tied with `lm_head`, bf16) | `151,936 × 2,560 × 2` B | 741.9 | 0.725 | `modeling_qwen3.py:443` |
| Unquantized RMSNorms (`input`, `post_attn`, `q_norm`, `k_norm`, `norm`, bf16) | `196,096 × 2` B | 0.4 | 0.000 | `modeling_qwen3.py:248-303, 367` |
| **Base 4-bit Model Subtotal** | | **2,529.7** | **2.470** | |
| LoRA `r=16` weights (`stage_h0`, **fp32**, 504 tensors) | `33,030,144 × 4` B | 126.0 | 0.123 | `stage_h0/adapter_model.safetensors` |
| LoRA `r=16` gradients (fp32, allocated during `.backward()`) | `33,030,144 × 4` B | 126.0 | 0.123 | `train_halting.py:1077` |
| `torch.optim.AdamW` states `m, v` (fp32, allocated lazily on step 1) | `2 × 33,030,144 × 4` B | 252.0 | 0.246 | `train_native_rlvr.py:109-111` |
| **Total Static Training State** | | **3,033.7** | **2.963** | |

> **Windows 11 Usable VRAM Caveat:** Physical VRAM is `8,188 MiB` (`8.00 GiB`). Windows 11 WDDM + Desktop Window Manager (DWM) + desktop apps typically hold `0.4–0.7 GiB` on an RTX 4070 Laptop (and Windows WDDM will silently page overflow into system RAM over PCIe at 10×–30× slowdown rather than throwing clean OOM!). Plan for **~7.3 GiB usable GPU budget** (target peak **`<= 6.5 GiB`** for unattended safety).

### 1.2 Dynamic Memory Per Phase (Verified via `saved_tensors_hooks` on Local `torch 2.5.1` + `transformers 5.4.0`)

Key per-sequence tensor sizes for Qwen3-4B (`V=151,936`, `H=2,560`, `L_layers=36`, `n_kv=8`, `d_head=128`):

| Sequence Length `L` | `DynamicCache` KV (bf16, bs=1) | `logits` (bf16, `[1, L, V]`) | `log_softmax` (fp32, `[1, L-1, V]`) | 36 GC Layer Inputs (bf16, `36·L·H·2B`) |
|---:|---:|---:|---:|---:|
| `512` | 72.0 MiB | 148.4 MiB | 296.2 MiB | 90.0 MiB |
| `1024` | 144.0 MiB | 296.8 MiB | 592.9 MiB | 180.0 MiB |
| `1280` | 180.0 MiB | 370.9 MiB | 741.3 MiB | 225.0 MiB |
| `1536` | 216.0 MiB | 445.1 MiB | 889.7 MiB | 270.0 MiB |

Now trace every phase of `train_halting.py` (`--stage h1`):

1. **Phase 1 — Model Load (`load_native_model`, `train_native_rlvr.py:51-75`):**  
   Base 4-bit (`2.47 GiB`) + LoRA (`0.12 GiB`) + CUDA context / bnb quantization buffer (`~0.45 GiB`) = **`~3.05 GiB`**. Fits easily.

2. **Phase 2 — Multi-Round KV-Cached Rollout (`run_h1_round`, `train_halting.py:895-928` → `run_halting_episode`, `train_halting.py:305-534`):**  
   - **Batch size is strictly 1** (`train_halting.py` has **no** `--rollout-bs` flag; it loops `for task in pool: for k in range(args.K): run_halting_episode(...)` at `lines 903-928`).
   - Runs under `@torch.no_grad()` (`line 304`) with `train_mode(model, False)` (`line 895`: GC off, `eval()`, `use_cache=True`). During Round 1 rollout, `opt` has not been created yet; on Round 2, Round 1's local `opt` is out of scope and GC'd (`line 1023`).
   - Peak dynamic memory during rollout = `DynamicCache` (`216 MiB` at `L=1536`) + transient prefill logits (`train_halting.py:341` omits `logits_to_keep=1`, so max prompt 951 tokens allocates `[1, 951, 151936]` bf16 = `275.6 MiB`, immediately freed after `out.logits[:, -1, :]`).
   - **Phase 2 Peak:** `2.47 + 0.12 + 0.22 + 0.28 + 0.45 (CUDA/bnb)` ≈ **`3.55 GiB`**. Very comfortable.

3. **Phase 3 — H1 Update Pass (`run_h1_round`, `train_halting.py:1022-1100`) — THE PEAK PHASE:**  
   Empirical inspection with `torch.autograd.graph.saved_tensors_hooks` (bf16 base + fp32 LoRA, `train_mode(model, True)`) proves why **unmodified `train_halting.py` explodes VRAM during SimPO**:
   - **Line 1041 (`logits = model(input_ids=pos_t).logits`):** holds `logits` (`445.1 MiB` bf16 at `L=1536`) in local variable `logits` (still referenced through `cal_pos` at `line 1052`, and **never `del`'d before `line 1065`**!) plus 36 gradient-checkpointed layer inputs (`270.0 MiB`).
   - **Line 1042 (`token_logps(logits, pos_t)`, `train_native_rlvr.py:126-131`):** executes `F.log_softmax(logits[:, :-1, :].float(), dim=-1)`. `LogSoftmaxBackward0` **saves the full `[1, L_pos-1, 151936]` fp32 log-softmax tensor on the autograd graph** (`889.7 MiB` at `L=1536`).
   - **Line 1047 (`ref_logps(model, pos_t)`, `train_native_rlvr.py:149-154`):** under `@torch.no_grad()` + `disable_adapter()`, recomputes full `logits_ref` (`445.1 MiB`) + `float()` (`889.7 MiB`) + `log_softmax` (`889.7 MiB`) **while `pos`'s autograd graph (`1,605 MiB`) is still alive** → **`3,830 MiB` (`3.74 GiB`)** activation spike!
   - **Lines 1065–1077 (SimPO Negative Forward + Joint `.backward()` — ABSOLUTE PEAK):** Because `simpo = -F.logsigmoid(args.beta_sim * (lp_pos - lp_neg - args.gamma))` (`line 1068`) fuses `lp_pos` and `lp_neg` into a single `loss` before `(loss / args.grad_accum).backward()` at `line 1077`:
     - At `line 1066`, `pos` graph (`1,605 MiB`) + `neg` forward + `nlogits.float()` + `log_softmax` (`2,495 MiB`) = **`4,100 MiB` (`4.00 GiB`)** live activations.
     - At `line 1077` (`.backward()` entering `GatherBackward0` → `LogSoftmaxBackward0` on `neg` while `pos` is untouched): `pos` (`1,605 MiB`) + `neg` (`1,605 MiB`) + `grad_log_softmax` fp32 (`889.7 MiB`) + `grad_logits_fp32` (`889.7 MiB`) = **`4,989 MiB` (`4.87 GiB`)** pure logit/GC tensors alone!

   **Exact Peak Phase 3 VRAM Table (worst-case pair `L_pos = L_neg = max_len`):**

   | Memory Component (MiB) | Unmodified `max_len=1536` | Unmodified `max_len=1280` | Unmodified `max_len=1024` | **With Shim (§1.4) `max_len=1280`** | **With Shim (§1.4) `max_len=1536`** |
   |---|---:|---:|---:|---:|---:|
   | Base 4-bit + LoRA fp32 + grads + AdamW fp32 | 3,034 | 3,034 | 3,034 | 3,034 | 3,034 |
   | `pos` live graph (`logits` + `log_softmax` + 36 GC in) | 1,605 | 1,337 | 1,070 | **0** *(freed before `neg`)* | **0** |
   | `neg` live graph (`nlogits` + `log_softmax` + 36 GC in) | 1,605 | 1,337 | 1,070 | 225 (GC in) + 371 (`logits`) | 270 + 445 |
   | Peak `LogSoftmaxBackward0` / chunked CE (`chunk=128`) | 1,779 | 1,483 | 1,186 | **148** *(2×74 MiB)* | **148** |
   | 1-layer GC recompute + bnb dequant scratch | ~200 | ~175 | ~150 | ~175 | ~200 |
   | CUDA context + cuBLAS + caching allocator frag (no `expandable_segments`) | ~700 | ~650 | ~600 | ~550 | ~600 |
   | **Estimated Peak Process VRAM** | **~8,923 MiB (8.71 GiB)** | **~8,016 MiB (7.83 GiB)** | **~7,110 MiB (6.94 GiB)** | **~4,503 MiB (4.40 GiB)** | **~4,697 MiB (4.59 GiB)** |
   | **+ Windows 11 DWM (`~0.5 GiB`)** | **~9.2 GiB → OOM!** | **~8.3 GiB → OOM / Spill!** | **~7.4 GiB → TIGHT!** | **~4.9 GiB → SAFE** | **~5.1 GiB → SAFE** |

4. **Phase 4 — Per-Round Val Eval (`evaluate_halting`, `train_halting.py:808-882, 1235-1236`):**  
   Runs batch-1 `run_halting_episode` sequentially for blind then verifier mode under `@torch.no_grad()`. Peak matches Phase 2 (**`~3.55 GiB`**), assuming PyTorch allocator cache is cleared after Phase 3.

### 1.3 Does It Fit 8 GB Without Code Changes?

- **At `--max-len 1536` (Modal default):** **NO.** Will OOM or silently spill to Windows shared system RAM as soon as a multi-round SimPO pair hits `L_pos, L_neg ~ 1,200–1,536`.
- **Smallest Config-Only Changes (Zero Code Edits):**
  1. **Option C1 — Config-only with SimPO preserved (tight):** `--max-len 1024 --round1-max-new 320 --round1-max-new-long 448 --rev-max-new 192 --nl-max-new 32`. Drops worst-case process peak to `~6.94 GiB` (`~6.1–6.5 GiB` on typical 650–850 tok pairs). **Two real drawbacks:** (a) on `data/rlvr_tasks_halting.jsonl`, `max_len=1024` leaves `max_gen_total < 384` on **208/1,424 (14.6%)** of R1 `medium+hard` tasks and **262/1,332 (19.7%)** of R2 `hard+extreme` tasks (worst prompt is 951 tokens → clipped to 32 gen tokens at `train_halting.py:345`!), and (b) still has `< 0.6 GiB` margin on Windows 11 if DWM/allocator fragments on a `1024×1024` pair.
  2. **Option C2 — Config-only disabling SimPO (`--max-len 1280 --lam-pref 0.0`):** Skips `train_halting.py:1058-1075` entirely, bringing peak at `max_len=1280` down to `~6.1 GiB` (+ 0.5 DWM = `6.6 GiB`). **Not recommended** because SimPO is the primary mechanism penalizing premature-wrong `FINAL` (`prio=1`) and degeneration (`prio=2`, `train_halting.py:752-756`).

### 1.4 Recommended Minimal Code Shim (~35 Lines — **Not Applied**; Proposal Only)

Two exact mathematical rewrites cut Phase 3 activation peak by **>3.5 GiB** with **zero change to the mathematical objective or gradients**:

1. **Decoupled 2-Pass SimPO Backward (`train_halting.py:1032-1080`):**  
   Since $L_{\text{simpo}} = -\log\sigma(\beta(\ell_+ - \ell_- - \gamma))$ depends on two scalars $(\ell_+, \ell_-)$, its exact partial derivatives are:
   $$g = \beta\,\sigma\!\big(-\beta(\ell_+ - \ell_- - \gamma)\big), \qquad \frac{\partial L_{\text{simpo}}}{\partial \ell_+} = -g, \qquad \frac{\partial L_{\text{simpo}}}{\partial \ell_-} = +g.$$
   Computing scalar `lp_neg_val` first under `@torch.no_grad()`, running `pos` fwd + `kl` + `cal_pos` + `-lam_pref * g * lp_pos` → `.backward()` → freeing the entire `pos` graph (`del logits, logp, loss_pos`), and *then* running `neg` fwd + `+lam_pref * g * lp_neg` + `cal_neg` → `.backward()` → freeing `neg`, gives **bit-equivalent gradients** while never holding two autograd graphs in VRAM. (Extra cost: one `no_grad` forward per SimPO pair ≈ +0.4 s/microbatch, <1 min/round total.)
2. **Chunked Sequence `token_logps` (`train_native_rlvr.py:126-131` or local helper in `train_halting.py`):**  
   Compute `-F.cross_entropy(logits[:, s:e, :].float().reshape(-1, V), targets[:, s:e].reshape(-1), reduction="none")` in `chunk=128`-token slices (with `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` per chunk so the `fp32` softmax buffer is never saved across chunks). Drops peak vocab-logit tensor from `890 MiB` (`L=1536`) to **`74 MiB`**, freeing ~1.5–1.8 GiB!
3. **`torch.cuda.empty_cache()`** after rollout (`train_halting.py:1022`) and after update (`train_halting.py:1112`), plus **NaN/KL abort guard** (shown in exact unified diff in §2.3).
   *(Note: We intentionally **keep** fp32 `torch.optim.AdamW` rather than switching to `bnb.optim.PagedAdamW8bit`, because Shims 1+2 already give >2.5 GiB headroom and fp32 AdamW avoids 8-bit second-moment quantization jitter at `lr=3e-6`; see §8.)*

---

## 2. `transformers 5.4.0` (and Local Stack) Compatibility Verdict

### 2.1 Overall Verdict: **COMPATIBLE — Zero Hard Blockers**

Empirically verified on CPU (`CUDA_VISIBLE_DEVICES=""`) against the exact local installation (`torch 2.5.1+cu121`, `transformers 5.4.0`, `peft 0.21.3`, `bitsandbytes 0.50.2`):
- `python train_halting.py --tiny-smoke --stage all --max-steps 2 --skip-gates` ran end-to-end (H0 SFT + H1 KV-cached rollout + `score_halting_group` + SimPO + KL + `compute_fork_bce_loss` + `save_ckpt`) and exited **`0`**.
- `DynamicCache` + `sdpa` multi-chunk parity test (prefill 10 tok → 1-tok → 1-tok → 3-tok `chk_ids` → 6-tok `fb_ids` → 1-tok → 2-tok `commit_ids` → 1-tok → 5-tok chunk) matched uncached full-sequence `Qwen3ForCausalLM.forward` to **`<= 2.0e-7` max abs logit diff** across every chunk.
- `train_mode(True)` → `ref_logps` (`disable_adapter()`) → `.backward()` → `train_mode(False)` → cached rollout verified clean with zero errors or warnings.

### 2.2 API-by-API Audit (`transformers 5.4.0` vs Modal `>=5.9`, `peft 0.21.3` vs `0.22.0`, `torch 2.5.1` vs `2.10`)

| API / Path in H1 | Repo `file:line` | Local `transformers 5.4.0` / Stack Behavior (Verified) | Diff vs Modal `>=5.9` / `2.10` | Status |
|---|---|---|---|---|
| `DynamicCache` & `past_key_values` | `train_halting.py:254-257, 293-296, 341-342, 403-406, 438-441, 454-457, 469-472, 480-486, 502-505` | `Qwen3Model.forward` (`modeling_qwen3.py:394-395`) instantiates `DynamicCache(config=self.config)` (`cache_utils.py:889-992`); layer list `DynamicLayer.update()` (`cache_utils.py:102-121`). H1 never indexes legacy tuples and never calls `.crop()`. | Same `CacheLayerMixin`/`DynamicCache` API in 5.4 and 5.9+. | **OK** |
| `cache_position` / `position_ids` / `create_causal_mask` | `modeling_qwen3.py:378-415`, `masking_utils.py:240-274, 843-850` | `cache_position` is **already removed** from `Qwen3Model.forward` in 5.4.0 (`masking_utils.py:886` keeps it only as unused BC kwarg). Positions are auto-derived via `past_key_values.get_seq_length()`; `sdpa_mask` builds exact `[1, 1, q_len, kv_len]` offset causal mask for multi-token chunks (`chk_ids`, `fb_ids`, `commit_ids`, `c_ids`). Parity `<= 2e-7`. | Identical behavior. | **OK** |
| `Qwen3ForCausalLM.forward` & `logits_to_keep` | `modeling_qwen3.py:458-517` | Exact signature `(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, labels, use_cache, logits_to_keep=0, **kwargs)`. Note: `run_halting_episode` (`train_halting.py:341`) doesn't pass `logits_to_keep=1` (harmless ~120–275 MiB transient prefill spike). | Identical. | **OK** |
| `use_cache` + `gradient_checkpointing_enable/disable` | `train_native_rlvr.py:114-124` (`train_mode`) | `modeling_utils.py:3077-3150`: `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` and `gradient_checkpointing_disable()` are native non-deprecated methods in 5.4.0. `model.config.use_cache` mutates the shared config on both `PeftModel` and `Qwen3Model` (verified). Minor quirk: repeated `train_mode(True)` stacks `enable_input_require_grads` hooks (`modeling_utils.py:2126-2168, 3117`) — harmless over 2–3 rounds. | Modal `>=5.9` deprecated these with `FutureWarning` (`results/native_v2.log:62,70`); 5.4.0 does not have `activation_checkpointing_*` yet, so current code works natively on 5.4.0. | **OK** |
| `from_pretrained(..., dtype=torch.bfloat16)` | `train_native_rlvr.py:56-61` | `PreTrainedModel.from_pretrained` pops `dtype = kwargs.pop("dtype", None)` in 5.4.0 (`torch_dtype` is already deprecated in 5.4.0). | Identical. | **OK** |
| `BitsAndBytesConfig` 4-bit + `PeftModel.disable_adapter()` | `train_native_rlvr.py:57-64, 149-154` | `quantizer_bnb_4bit.py:45-187` + `peft/tuners/lora/bnb.py:513-565` (`Linear4bit.forward`): `disable_adapter()` bypasses LoRA cleanly. Note: inside `ref_logps` (`@torch.no_grad()` while `model.training=True`), `GradientCheckpointingLayer.__call__` (`modeling_layers.py:59-93`) invokes `checkpoint(..., use_reentrant=False)` under `no_grad`, which is safe (minor Python overhead). | Modal used `--no-4bit` bf16; local 4-bit path already proven in `_mg_smoke`, `val_eval.py`, `loop_probe.py`. | **OK** |
| SDPA `enable_gqa=True` | `integrations/sdpa_attention.py:28-37, 92-100` | `use_gqa_in_sdpa` enables `enable_gqa=True` when `torch >= 2.5` and `attention_mask is None`. Verified `enable_gqa=True` accepted in `torch 2.5.1` on CPU. **Flagged unverified:** live CUDA `sm_89` backward pass not probed today (GPU busy), though local `_mg_smoke` already trained Qwen3-4B with `sdpa` on this exact machine. | Identical. | **OK (flag)** |
| **Quirk 1:** PEFT `0.22.0 → 0.21.3` `adapter_config.json` | `stage_h0/adapter_config.json:9,30` | Saved by PEFT `0.22.0` with extra key `"astra_config": null`. Local PEFT `0.21.3` (`peft/config.py:220`) prints a harmless `UserWarning: Unexpected keyword arguments ['astra_config'] ... ignored` and loads `r=16, alpha=32`, 7 targets, 504 keys cleanly (verified). | Version skew only; non-breaking. | **WARN (safe)** |
| **Quirk 2:** `transformers 5.4.0` `_patch_mistral_regex` offline bug | `transformers/tokenization_utils_tokenizers.py:1286-1298` | Calling `AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", local_files_only=True)` **still performs a live Hub HTTP call** (`is_base_mistral` → `model_info`) unless `is_local=True` or `HF_HUB_OFFLINE=1`. **H1 is safe** because `train_native_rlvr.py:53` loads tokenizer from local `adapter_dir` (`stage_h0/tokenizer_config.json:23` has `"is_local": true`), and chat template / token IDs match cached base 100% (verified). Still set `$env:HF_HUB_OFFLINE="1"` overnight! | Fixed/changed in later 5.x releases. | **GOTCHA (mitigated)** |
| **Quirk 3:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | `halting_kit/run.sh:16` | Unsupported on Windows 11 + `torch 2.5.1+cu121` (emits warning & ignores). Use `max_split_size_mb:64,garbage_collection_threshold:0.8` instead. *(Not runtime-probed on CUDA today because GPU is busy.)* | Linux-only CUDA VMM feature. | **WIN GOTCHA** |
| **Quirk 4:** Windows console cp1252 + Unicode symbols | `native_symbolic.py:34-42` | Operators `∪ ∩ ∖ ⊆ ∈ ∅ −` can fail on cp1252 stdout unless `$env:PYTHONUTF8="1"` and `$env:PYTHONIOENCODING="utf-8"` are set. | Linux defaults UTF-8. | **WIN GOTCHA** |

### 2.3 Proposed Minimal Shims (For 8 GB VRAM + Overnight Safety — **DO NOT APPLY YET**)

No shims are needed for `transformers 5.4.0` compatibility. The following **two surgical shims** (total ~40 lines) are proposed **strictly to make `--max-len 1280` + full SimPO fit cleanly inside 8 GB (~4.9 GiB peak incl. DWM) and fail safe overnight on NaN / KL blowup**:

```diff
--- a/train_native_rlvr.py
+++ b/train_native_rlvr.py
@@ -126,9 +126,17 @@
-def token_logps(logits, input_ids):
+def token_logps(logits, input_ids, chunk_size: int = 128):
     logits = logits[:, :-1, :]
     targets = input_ids[:, 1:]
-    logp = F.log_softmax(logits.float(), dim=-1).gather(
-        -1, targets.unsqueeze(-1)).squeeze(-1)
+    seq_len = logits.shape[1]
+    if chunk_size <= 0 or seq_len <= chunk_size:
+        logp = -F.cross_entropy(
+            logits.float().reshape(-1, logits.size(-1)),
+            targets.reshape(-1), reduction="none",
+        ).view_as(targets)
+        return logp, targets
+    def _ce_chunk(lg, tg):
+        return -F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), tg.reshape(-1), reduction="none").view_as(tg)
+    parts = []
+    for s in range(0, seq_len, chunk_size):
+        e = min(s + chunk_size, seq_len)
+        lg, tg = logits[:, s:e, :], targets[:, s:e]
+        parts.append(torch.utils.checkpoint.checkpoint(_ce_chunk, lg, tg, use_reentrant=False) if lg.requires_grad else _ce_chunk(lg, tg))
+    logp = torch.cat(parts, dim=1)
     return logp, targets
```

```diff
--- a/train_halting.py
+++ b/train_halting.py
@@ -1018,6 +1018,8 @@
     if not winners:
         log(f"[{tag}] NO winners — skipping update")
         return 0
+    if torch.cuda.is_available():
+        torch.cuda.empty_cache()
 
     train_mode(model, True)
     opt = make_opt(model, args.lr_lora_rl)
@@ -1038,46 +1040,68 @@
         pos_t = torch.tensor([pos_ids], dtype=torch.long, device=dev)
         pos_mask = torch.tensor([pos_mask_list[1:]], dtype=torch.float32, device=dev)
 
+        # Pre-compute scalar neg logp under no_grad so pos and neg autograd graphs never coexist (saves ~2.5 GiB)
+        neg = w["neg"]
+        neg_t = neg_mask = None
+        lp_neg_val = None
+        if neg is not None and args.lam_pref > 0:
+            neg_ids, neg_mask_list = _pack_episode_tensors(
+                w["prefix_ids"], neg["gen_ids"], neg["train_mask"], htoks["eos"], neg["halted"], args.max_len
+            )
+            if len(neg_ids) >= 2 and sum(neg_mask_list[1:]) > 0:
+                neg_t = torch.tensor([neg_ids], dtype=torch.long, device=dev)
+                neg_mask = torch.tensor([neg_mask_list[1:]], dtype=torch.float32, device=dev)
+                with torch.no_grad():
+                    _nl = model(input_ids=neg_t).logits
+                    _nlp, _ = token_logps(_nl, neg_t)
+                    lp_neg_val = float(masked_mean(_nlp, neg_mask).item())
+                    del _nl, _nlp
+
         logits = model(input_ids=pos_t).logits
         logp, _ = token_logps(logits, pos_t)
         lp_pos = masked_mean(logp, pos_mask)
         loss = -lp_pos
+        sim_g = 0.0
+        if lp_neg_val is not None:
+            margin_val = args.beta_sim * (float(lp_pos.detach().item()) - lp_neg_val - args.gamma)
+            sim_val = float(-F.logsigmoid(torch.tensor(margin_val)).item())
+            sim_g = args.lam_pref * args.beta_sim * float(torch.sigmoid(torch.tensor(-margin_val)).item())
+            loss = loss - sim_g * lp_pos
+            sim_sum += sim_val
 
         if args.kl_beta > 0:
+            ref_lp = ref_logps(model, pos_t)
-            kl = kl_k3(logp, ref_logps(model, pos_t), pos_mask)
+            kl = kl_k3(logp, ref_lp, pos_mask)
             loss = loss + args.kl_beta * kl
             kl_sum += float(kl.item())
 
         if args.lam_cal > 0:
             cal_pos = compute_fork_bce_loss(logits, w["forks"], w["task"], htoks)
             if cal_pos is not None:
                 loss = loss + args.lam_cal * cal_pos
                 cal_sum += float(cal_pos.item())
 
-        neg = w["neg"]
-        if neg is not None and args.lam_pref > 0:
-            ...
-        (loss / args.grad_accum).backward()
+        loss_val = float(loss.item())
+        if not math.isfinite(loss_val):
+            log(f"[{tag}] ABORT: non-finite pos loss ({loss_val})")
+            raise SystemExit(2)
+        (loss / args.grad_accum).backward()
+        del logits, logp, loss
+
+        if neg_t is not None:
+            nlogits = model(input_ids=neg_t).logits
+            nlogp, _ = token_logps(nlogits, neg_t)
+            lp_neg = masked_mean(nlogp, neg_mask)
+            loss_neg = sim_g * lp_neg
+            if args.lam_cal > 0:
+                cal_neg = compute_fork_bce_loss(nlogits, neg["forks"], w["task"], htoks)
+                if cal_neg is not None:
+                    loss_neg = loss_neg + args.lam_cal * cal_neg
+                    cal_sum += float(cal_neg.item())
+            if not math.isfinite(float(loss_neg.item())):
+                log(f"[{tag}] ABORT: non-finite neg loss")
+                raise SystemExit(2)
+            (loss_neg / args.grad_accum).backward()
+            loss_val += float(loss_neg.item())
+            del nlogits, nlogp, loss_neg
```
*(Also update `loss.item()` at `train_halting.py:1088` → `loss_val`, add `torch.cuda.empty_cache()` before `return step` at `line 1112`, and optionally add `if step >= 5 and (kl_sum / max(upd_n, 1)) > 6.0: raise SystemExit(2)` for hard KL-blowup abort.)*

---

## 3. Recommended Pilot CLI (8 GB Overnight)

### 3.1 Primary Recommended Command (With §2.3 VRAM+Safety Shim Applied)

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:64,garbage_collection_threshold:0.8"

python -u train_halting.py `
  --stage h1 `
  --resume adapters/native_mg_halt_stage_h0/stage_h0 `
  --tasks data/rlvr_tasks_halting.jsonl `
  --out adapters/native_mg_halt_local_v1 `
  --mode-gated `
  --skip-gates `
  --rounds 2 `
  --tier-cap-r1 100 `
  --tier-cap 100 `
  --K 4 `
  --blind-frac 0.5 `
  --tmax 4 `
  --round1-max-new 384 `
  --round1-max-new-long 512 `
  --rev-max-new 224 `
  --nl-max-new 48 `
  --max-len 1280 `
  --grad-accum 4 `
  --lr-lora-rl 3e-6 `
  --kl-beta 0.04 `
  --lam-cal 0.20 `
  --lam-pref 0.5 `
  --val-subset 60 `
  2>&1 | Tee-Object -FilePath results/local_h1_v1.log
```
*(Omit `--no-4bit` so `load_in_4bit=True` is active at `train_halting.py:1210`. Note: `--lora-r` is ignored on `--resume` because `PeftModel.from_pretrained` reads `r=16` from `stage_h0/adapter_config.json`, `train_native_rlvr.py:63-64`.)*

### 3.2 Zero-Edit Config-Only Fallback (If You Strictly Refuse to Edit `.py` Files)

Replace the length flags above with:
```powershell
  --max-len 1024 --round1-max-new 320 --round1-max-new-long 448 --rev-max-new 192 --nl-max-new 32
```
*(Close all browsers/GPU-accelerated apps before launching to keep Windows DWM VRAM `< 0.4 GiB`, and pass the worst-case 1024×1024 smoke test in §5.2 first! If that OOMs, either apply §2.3 or fall back to `--max-len 960`.)*

### 3.3 Justification of Every Knob

| Flag | Value | Justification (Grounded in Code & Dataset Stats) |
|---|---|---|
| `--stage h1 --resume .../stage_h0` | `h1` from `stage_h0` | H0 is complete and verified (`504` fp32 tensors, `r=16`). Skips H0 and avoids `eval_fork_calibration` Kill-1 block (`train_halting.py:730-738`). |
| `--rounds 2` | `2` | Minimum needed to test both **Round 1** (`medium+hard` pool, `train_halting.py:792-795`) and **Round 2** (`70% hard/extreme + 30% medium`, `lines 796-804`), matching `halting_kit/README.md:34`. |
| `--tier-cap-r1 100 --tier-cap 100` | `100` / `100` | **Critical:** default `--tier-cap-r1` is `500` (`train_halting.py:1163`), which would take ~10–14 h for Round 1 alone at batch-1! `100` tasks/round (`400` episodes/round) yields ~70–80 winners in R1 + ~65–75 in R2 (~145 winners, ~105 SimPO pairs) — matching `halting_kit`'s pilot scale while fitting cleanly inside 6–9 h. *(If GPU smoke measures `<20 tok/s`, dial down to `72 / 72`.)* |
| `--K 4 --blind-frac 0.5` | `4` (`2` blind + `2` verif) | Preserves 50/50 verifier dropout (`train_halting.py:888, 908`) AND enables `score_halting_group` group-relative `T_star` (`reward_symbolic.py:2622`) + within-task SimPO pairing (premature-wrong blind vs verifier-repaired win). Dropping to `K=2` collapses SimPO pair yield (~35% vs ~70%) and loses `T_star` contrast. |
| `--tmax 4` | `4` | Matches H1 stopping reward `P_halt` denominator (`T_max - 1 = 3`, `reward_symbolic.py:2623, 2641`) and `loop_probe.py --tmax 4` baseline. |
| `--max-len 1280` *(with shim)* | `1280` | Verified on `data/rlvr_tasks_halting.jsonl`: **100% (1900/1900) of 1-round golds** (`max=1112`) and **100% (665/665) of 2-round golds** (`max=1229`, `p95=1068`) fit inside `1280`, and only `2/1424` R1 tasks have `max_gen_total < 384` (min 362 tok). Saves ~17% activation memory vs `1536` with virtually zero truncation loss! |
| `--round1-max-new 384 --round1-max-new-long 512 --rev-max-new 224 --nl-max-new 48` | `384/512/224/48` | Keeps full `512` budget for `ordering_rank` and `graph_weighted_path` (`LONG_SUBFAMILIES`, `train_halting.py:68, 346-347`; avoids the v2 256-tok truncation bug documented in `HALTING_IMPL_PLAN.md:7`), trims `rev_max` slightly `256→224` to curb timeout rambling (~12% rollout speedup on failed episodes). |
| `--grad-accum 4` | `4` | With `tier_cap=100` (~70–75 winners/round), default `grad_accum=8` gives only **8–9 steps/round** (under-trained). `grad_accum=4` yields **~17–19 steps/round (~36 total updates)** — enough for measurable calibration & stopping shift while retaining smooth gradients. |
| `--lr-lora-rl 3e-6` | `3e-6` | Square-root batch scaling from Modal's `5e-6 @ accum=8` (`5e-6 / √2 ≈ 3.5e-6`) rounded conservatively to `3e-6` for 4-bit NF4 gradient variance (§8). |
| `--kl-beta 0.04 --lam-cal 0.20 --lam-pref 0.5` | defaults | Proven anchor weights from `HALTING_IMPL_PLAN.md §4.3` & `modal_halting.py:56`. |
| `--val-subset 60` | `60` | Verified `val_full[:60]` (`train_halting.py:1189`) is **well-shuffled across all 6 families** (`disj=11, ord=9, logic=11, graph=10, set=7, arith=12`) and difficulties (`22 med, 26 hard, 12 extreme`). Runs both blind + verif (`120` episodes ≈ 25–35 min/round vs ~90–115 min for full 200!). |
| `--skip-gates` | enabled | Matches `modal_halting.py:52` & `halting_kit/run.sh:19`. Prevents statistical noise on `n=60` (~18 wrong p1 items; 1 item = 5.6pp!) from triggering Kill-2 `SystemExit(1)` after Round 1 (`train_halting.py:1242-1245`), while still logging all Kill-2/Kill-3 metrics to `telemetry.jsonl`. |

---

## 4. Throughput Estimate & ETA

### 4.1 Local Empirical Anchors
- **Generation speed (batch-1, 4-bit Qwen3-4B):** Prompt reports `30–40 tok/s` batch-1. Cross-check against local logs: `results/loop_probe_fix_v2final_verdict.txt` took `4,521 s` for `60` hard/extreme tasks (`131` uncached multi-turn passes = `34.5 s/pass`, including multi-turn re-prefill, Z3 verification, and thermal soak), and `results/loop_probe_v2.log` took `2,091 s` for `164` passes (`12.8 s/pass` at `max_new=256`). Because `run_halting_episode` is **KV-cached across rounds** (prefills prompt once per episode) but uses a Python per-token loop (`train_halting.py:240-266`) + laptop thermal soak overnight, we budget across three sustained rates: **35 tok/s** (optimistic), **28 tok/s** (expected sustained), and **20 tok/s** (conservative thermal floor).
- **Update step time (4-bit Qwen3-4B, `r=16`):** Local `_mg_smoke/telemetry.jsonl` measured `6–8 s/step` (`grad_accum=8`, SFT without KL); `results/native_smoke.log` measured `18–20 s/step` (with KL + longer NL anchors). An H1 microbatch runs `pos` fwd+bwd (GC) + `ref_logps` + `~0.7×` `neg` fwd+bwd (plus 1 `no_grad` fwd with Shim 1) at mean `L ≈ 700–850` tok → **`~3.0–4.5 s/microbatch` (`~12–18 s/step` at `grad_accum=4`)**. **Training is <4% of total wall time; 94%+ is batch-1 rollout + val eval.**

### 4.2 Token & Wall-Time Breakdown (`--rounds 2 --tier-cap-r1 100 --tier-cap 100 --K 4 --val-subset 60`)

Expected token counts per episode (grounded in `rlvr_train` `gold1r` mean `215` tok, `val512_v2final_val.txt` mean `194` tok, and `loop_probe_fix` `avg_passes=2.18` on hard/extreme):
- **Round 1 (`medium+hard`):** expected `mean_T ≈ 1.80` → `250 (R1) + 0.80 × 190 (revisions) + 20 (NL)` ≈ **`422` → budgeted conservatively as `450` tok/ep**.
- **Round 2 (`70% hard/extreme + 30% medium`):** expected `mean_T ≈ 2.05` → `260 + 1.05 × 190 + 20` ≈ **`480` → budgeted as `500` tok/ep**.
- **Val Eval (`val[:60]`, greedy):** `mean_T ≈ 1.75` (blind) / `1.95` (verif) → **`440` tok/ep** across `120` episodes/round.

| Phase | Episodes | Est. Gen Tokens | @ 35 tok/s (Opt.) | @ 28 tok/s (Expected) | @ 20 tok/s (Conserv.) |
|---|---:|---:|---:|---:|---:|
| Model load + init | — | — | 0.5 min | 0.5 min | 1.0 min |
| **R1 Rollout + Z3 grading** (`100 × K=4`) | 400 | 180,000 | 86 min | 107 min | 150 min |
| **R1 Update** (`~75` winners, `~19` steps @ `accum=4`) | — | — | 4 min | 5 min | 7 min |
| **R1 Save + Val Eval** (`60 × 2` modes) | 120 | 52,800 | 25 min | 31 min | 44 min |
| *→ Checkpoint `round1` on disk at:* | | | ***~1.9 h*** | ***~2.4 h*** | ***~3.4 h*** |
| **R2 Rollout + Z3 grading** (`100 × K=4`) | 400 | 200,000 | 95 min | 119 min | 167 min |
| **R2 Update** (`~70` winners, `~18` steps @ `accum=4`) | — | — | 4 min | 5 min | 7 min |
| **R2 Save + Val Eval** (`60 × 2` modes) + `final` save | 120 | 52,800 | 25 min | 31 min | 44 min |
| **TOTAL WALL TIME** | **1,040** | **485,600** | **~4.0 h** | **~5.0 h** | **~7.0 h** |

- **Worst-Case Stress Bound** (if H1 under-halts and averages `mean_T = 2.6` → `~600 tok/ep` at `20 tok/s`): `~8.7 h` — still within the **9 h** ceiling.
- **Scaling Rule from GPU Smoke (§5.2):** If GPU smoke measures `< 20 tok/s` effective rollout speed, reduce `--tier-cap-r1 72 --tier-cap 72 --val-subset 40` (`~332k` tokens → **~4.7 h** even at `20 tok/s`).

---

## 5. Smoke Procedure (Run Before Overnight Launch)

### 5.1 Step 1 — CPU `--tiny-smoke` (Can Run NOW While GPU Is Busy, ~25 s)

Verifies end-to-end Python control flow, tokenizer resolution, KV-cache stepping, `score_halting_group`, SimPO, KL, BCE, and checkpoint saving with zero GPU usage:

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
python -u train_halting.py --tiny-smoke --stage h1 --max-steps 2 --skip-gates --out adapters/_smoke_halt_cpu
```

**Expected output (already verified in local environment):**
- `halting model ready: trainable=0.01M, vocab=151669, FINAL=66959, TRUE=8214, CONTR0=11570, eos=151645, pad=151643, tiny_smoke=True`
- `[h1-r1] rollout 4 tasks x K=2 (blind=1, verif=1), T_max=2, r1_max=24/24, rev_max=16`
- `winners=4/4, pairs=4, degen=0` (via tiny-smoke gold fallback at `train_halting.py:982-1004`), `upd 1` & `upd 2` with finite `loss/kl/cal/simpo`, saves `round1` & `final`, prints `train_halting.py done`.
- *(Clean up `adapters/_smoke_halt_cpu` afterward.)*

### 5.2 Step 2 — Tiny GPU Smoke (Run AFTER Active `n=150` Eval Completes, ~5–8 min)

> **CRITICAL CODE GOTCHA (`train_halting.py:789-791`):** When `--max-steps > 0`, `_build_h1_pool` **ignores `--tier-cap-r1`** and sets `n_smoke = max(4, args.grad_accum * args.max_steps)`. Passing `--max-steps 3 --tier-cap-r1 8` with default `--grad-accum 8` would silently roll out **24 tasks × K=4 = 96 episodes (~30 min)**! Set **`--grad-accum 2 --max-steps 2`** so `n_smoke = 4` tasks (`16` episodes).

```powershell
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:64,garbage_collection_threshold:0.8"

python -u train_halting.py `
  --stage h1 --skip-gates --mode-gated `
  --tasks data/rlvr_tasks_halting.jsonl `
  --resume adapters/native_mg_halt_stage_h0/stage_h0 `
  --out adapters/_h1_smoke_gpu `
  --rounds 1 --K 4 --grad-accum 2 --max-steps 2 `
  --max-len 1280 --round1-max-new 384 --round1-max-new-long 512 --rev-max-new 224 --nl-max-new 48 `
  --lr-lora-rl 3e-6 --kl-beta 0.04 --lam-cal 0.20 --lam-pref 0.5
```
*(Use `--max-len 1024 --round1-max-new 320 --round1-max-new-long 448 --rev-max-new 192 --nl-max-new 32` if testing unmodified config-only mode.)*

**Expected outputs & mandatory pass criteria before launching overnight:**
1. **Load & vocab check:** Harmless PEFT `astra_config` warning only; prints `trainable=33.03M, vocab=151669, FINAL=66959, TRUE=8214, CONTR0=11570, eos=151645, pad=151643, tiny_smoke=False`.
2. **Rollout health & speed calibration:** `[h1-r1] rollout 4 tasks x K=4 (blind=2, verif=2)` completes in `~3–6 min` (`winners >= 2/4`, `degen == 0`, `mean_T` in `1.1–2.8`). Compute rough effective throughput `7200 / rollout_secs`; if `< 20 tok/s`, switch overnight to `--tier-cap-r1 72 --tier-cap 72 --val-subset 40`.
3. **Update health:** `upd 1` / `upd 2` print finite `loss` (`0.2–3.0`), `kl` (`0.2–3.0`), `cal` (`0.1–1.5`), `simpo` (`0.05–2.0`), step time `<= 25 s/step` (`grad_accum=2`).
4. **Peak VRAM & Zero WDDM Spillover Check:** Watch `nvidia-smi` (and Windows Task Manager → GPU → **Shared GPU Memory**) during `upd 1` / `upd 2`. Dedicated VRAM must stay **`<= 7.0 GiB`** and Shared GPU Memory delta must stay **`~0.0 GiB`**.
5. **Recommended 20-Second Worst-Case VRAM Torture Test (Catches Hidden 3 AM OOM!):** Four random smoke tasks may all be short (`L ≈ 600`), hiding a `1280×1280` OOM! Before launching overnight, run one synthetic `L_pos = L_neg = max_len` update microbatch via a quick Python one-liner loading `stage_h0` and calling the exact loss + `.backward()`, verifying `torch.cuda.max_memory_allocated() < 6.8 * 1024**3`.
6. **Optional 2-Min 4-bit H0 Fork Calibration Check:** Run `eval_fork_calibration(model, tok, htoks, val[:50])` (`train_halting.py:558-595`) in 4-bit to confirm `stage_h0` retains `p_true_clean >= 0.75` and `p_contra_flawed >= 0.60` under NF4 quantization before starting H1.

---

## 6. Failure Modes, Telemetry Watchlist & Abort Criteria

### 6.1 Exact `telemetry.jsonl` Schema & Critical Observability Gap

During Stage H1, `train_halting.py` appends **four** JSONL record types per round to `<out>/telemetry.jsonl`:
- `tag="h1-r{rd}"` (`train_halting.py:1011-1015`): `winners`, `pairs`, `degenerate`, `vetoes`, `mean_T`, `tasks`, `t`
- `tag="h1-r{rd}_upd"` (`train_halting.py:1105-1110`): `steps`, `mean_kl`, `mean_cal`, `t`
- `tag="h1_r{rd}_blind"` (`train_halting.py:1239`, fields `867-882`): `n`, `use_verifier`, `pass1_acc`, `loop_acc`, `loop_valid`, `delta_pp`, `mean_T`, `c_to_w`, `w_to_c`, `c_to_w_rate`, `prem_wrong_halt_rate`, `degen_rate`, `ece`, `brier`, `t`
- `tag="h1_r{rd}_verif"` (`train_halting.py:1240`): identical schema with `use_verifier=True`.

> **CRITICAL GAP:** Per-step `loss`, `simpo`, `kl`, `cal`, and `s/step` (`train_halting.py:1086-1091`) are printed **only to stdout** — NOT written to `telemetry.jsonl`! And `train_halting.py` has **no built-in NaN or KL-blowup abort** (only Kill-2/Kill-3 after val eval, which are bypassed by `--skip-gates`). Always pipe `2>&1 | Tee-Object -FilePath results/local_h1_v1.log`, and include the NaN/KL guard from §2.3 if applying the shim.

### 6.2 Failure-Mode Matrix & Safe Recovery

| Failure Mode | Where It Occurs (`file:line`) | Watch Fields (Telemetry / Log) | Healthy Range | Warning / Abort Threshold | Safe Recovery Action |
|---|---|---|---|---|---|
| **1. VRAM OOM / WDDM Spillover** | SimPO backward (`train_halting.py:1065-1077`), secondary `ref_logps` (`1047`) | Stdout `s/step`, `nvidia-smi` mem, TaskMgr Shared GPU | `< 6.5 GiB` ded., `0 GiB` shared, `12–25 s/step` | **Abort** on `OutOfMemoryError` OR `s/step > 60s` (WDDM PCIe spillover) | Apply §2.3 shim or cut `--max-len` (`1280→1024`); resume from `round1` if R2 crashed (`--resume <out>/round1 --rounds 1`). |
| **2. NaN / Inf Loss or Grad Explosion** | Update loop (`train_halting.py:1041-1085`), `kl_k3` or `compute_fork_bce_loss` | Stdout `upd ... loss / kl / cal / simpo` | `loss 0.2–2.5`, finite | **Immediate abort** on ANY `nan` / `inf` or `loss > 20` | Do NOT use corrupted checkpoint; restart from last clean `stage_h0` or `round1` with `--lr-lora-rl 1.5e-6`. |
| **3. KL Blowup** | `kl_k3` (`train_native_rlvr.py:138-146`; clamped `d ∈ [-10,10]`, max `22,015`) | `h1-r{rd}_upd.mean_kl`, stdout `kl` | `1.0–2.5` (anchor: `results/native_v2.log:129-168` = `1.5–2.0`) | **Warn:** `mean_kl > 3.5` · **Abort:** `mean_kl > 6.0` or 2× single-round spike | Discard round; raise `--kl-beta 0.04→0.08` and halve `--lr-lora-rl`. |
| **4. `<\|im_end\|>` / Degeneration Spam** | `is_degenerate` (`train_native_rlvr.py:208-231`, `train_halting.py:390, 944`) | `h1-r{rd}.degenerate / (tasks*K)`, `h1_r{rd}_{blind,verif}.degen_rate` | `<= 0.02` (`2%`) | **Warn:** `> 0.04` · **Abort:** `degen_rate > 0.08` (or `> 0.05` on R2) | Confirm `lam_pref >= 0.5` & KL healthy; lower `--temp 0.75→0.65` and `--lr-lora-rl`. |
| **5. Reward Hacking: Premature Wrong `FINAL` / Verifier Reliance** | Rollout stopping (`train_halting.py:412-458`, `1243`) | `h1_r{rd}_blind.prem_wrong_halt_rate`, `h1_r{rd}_blind.mean_T`, `h1-r{rd}.vetoes` | `mean_T >= 1.20`, `prem_wrong <= 0.60` | **Warn/Kill-2:** `blind.mean_T < 1.15` OR `prem_wrong_halt_rate > 0.65` (OR stalling hack: `mean_T > 3.2` with flat `loop_valid`) | Do not scale unchanged; next run raise `--blind-frac 0.5→0.7` and `--lam-cal 0.20→0.40`. |
| **6. Calibration Collapse / Self-Doubt (`C→W`)** | `compute_fork_bce_loss` (`train_halting.py:606-626`) | `h1-r{rd}_upd.mean_cal`, `h1_r{rd}_blind.{ece,brier,c_to_w_rate}` | `mean_cal < 0.65`, `ece <= 0.15`, `brier <= 0.20`, `c_to_w_rate <= 0.03` | **Abort / discard:** `ece > 0.25` OR `brier > 0.25` OR `mean_cal > 1.2` OR `c_to_w_rate > 0.06` | Inspect `q_t` histogram; check if 4-bit shift biased `tau_halt` (`0.65`); tune `tau_halt` or increase `lam_cal`. |
| **7. Zero-Winner / Signal Starvation** | `run_h1_round` (`train_halting.py:948, 1018-1020`) | `h1-r{rd}.winners / tasks`, `pairs / tasks` | `winners >= 55%`, `pairs >= 35%` | **Abort / inspect:** `winners < 25%` or `pairs == 0` | Check prompt template & H0 checkpoint integrity in 4-bit (§5.2 step 6). |

### 6.3 Checkpointing & Resume Safety
- `train_halting.py:1231` saves `<out>/round{rd}` **immediately after each round's update and BEFORE val eval / Kill gates**, and `<out>/final` at `line 1250`. So even if R2 fails or crashes during R1 val eval, `round1` is already safe on disk.
- **Resume Caveat (`train_halting.py:787-804`):** Resuming from `round1` via `--stage h1 --resume adapters/native_mg_halt_local_v1/round1 --rounds 1` runs `round_idx=1` (`medium+hard` pool) rather than the `round_idx=2` (`70% hard/extreme`) pool, and re-initializes AdamW fresh (matching normal round boundaries, `train_halting.py:1023`). If resuming specifically to finish Round 2, pass `--rounds 2` only if you want two more rounds, or accept `round1` as the pilot artifact.

---

## 7. Success Criteria & Morning Evaluation Plan

### 7.1 Exact Morning Eval Sequence (~90–130 min Local RTX 4070)

Run in order (all with `$env:PYTHONUTF8="1"; $env:HF_HUB_OFFLINE="1"`):

1. **Eval 1 — Single-Pass `val_eval.py @512` on Halting Tasks (~15 min, `n=200`):**
   ```powershell
   python -u val_eval.py --adapter adapters/native_mg_halt_local_v1/final --tasks data/rlvr_tasks_halting.jsonl --max-new 512 --bs 4 --label h1_local_val512
   python -u val_eval.py --adapter adapters/native_mg_halt_stage_h0/stage_h0 --tasks data/rlvr_tasks_halting.jsonl --max-new 512 --bs 4 --label h0_val512
   ```
   - **Important script note:** Pass `--tasks data/rlvr_tasks_halting.jsonl` (NOT `val_eval.py`'s default `rlvr_tasks_native_v2.jsonl`, `val_eval.py:18`) so `messages_mode2` uses `SYS_MODE2_HALTING`. `native_symbolic.to_meta` maps `FINAL → <|s_qed|>` (`native_symbolic.py:100`) and `score_completion` strips post-ANS `CHECK: TRUE FINAL` (`reward_symbolic.py:2245`).
   - **Caveat:** If the H1 model emits an intrinsic 2-round trace (`R1 → CHECK: CONTRA: ... → R2 → CHECK: TRUE FINAL`) in single-pass `val_eval.py`, `val_eval.py` grades the raw concatenation without `extract_round_text`, which can under-report `process_valid_rate` on self-correcting items! Always read Eval 1 alongside Eval 2b below.
   - Baseline reference (`native_mg_v2_final` on v2 tasks): `results/val512_v2final_val.txt` (`ans_correct=66.5%`, `process_valid=44.0%`, `halluc=45.5%`).

2. **Eval 2a — External Multi-Turn `loop_probe.py` (`n=60` hard/extreme, ~60–75 min):**
   ```powershell
   python -u loop_probe.py --adapter adapters/native_mg_halt_local_v1/final --tasks data/rlvr_tasks_halting.jsonl --hard --n 60 --tmax 4 --max-new 512 --label loop_probe_h1_local
   ```
   - Direct apples-to-apples comparison vs zero-training baseline `results/loop_probe_fix_v2final_verdict.txt` (`pass@1 70.0%`, `loop@4 71.7%`, `+1.7pp`).
   - **Caveat:** `loop_probe.py:95-101` feeds **multi-turn user critique**, not the in-turn KV-cached `CHECK: CONTRA:` protocol trained by H1.

3. **Eval 2b — Native In-Turn Halting Eval (`evaluate_halting` from `train_halting.py:808-882`, `hard+extreme` slice `n=60` or full `n=200`, ~30–80 min):**  
   Run a zero-edit Python one-liner invoking `train_halting.evaluate_halting` (both `use_verifier=False` and `use_verifier=True`) on **`stage_h0`** vs **`native_mg_halt_local_v1/final`** over the exact same `rlvr_val` `hard+extreme` subset (`140` tasks total in `rlvr_val`, or `val_full[:100]` / `60` stratified hard+extreme) to measure true paired **H0 → H1** deltas on `pass1_acc`, `loop_acc`, `loop_valid`, `delta_pp`, `mean_T` (broken down by `medium` vs `extreme`), `c_to_w`, `w_to_c`, `prem_wrong_halt_rate`, `ece`, `brier`, and `degen_rate`.

4. **Eval 3 — Fast Transfer / Zero-Bleed Sanity Check (`eval_rlvr_transfer.py`, ~25–45 min):**
   ```powershell
   python -u eval_rlvr_transfer.py --adapter adapters/native_mg_halt_local_v1/final --plain --n 50 --cats bbh,code_creation,math_bench --label h1_local_sanity
   ```
   - **Fast because base is cached:** `results/base_cache_n50_mn1024.jsonl` already exists on disk (`eval_rlvr_transfer.py:106-122`), so only adapter rollouts run (~40–45 min for 3 cats, or ~25 min for `bbh,code_creation`).
   - Reference (`results/native_mg_v2_final_transfer_verdict.txt`): `bbh 82.0% (+6.0pp)`, `code_creation 94.0% (+14.0pp)`, `math_bench 38.0% (+8.0pp)`. Production general inputs still use `disable_adapter()` (0pp bleed by construction), so this checks worst-case active-adapter retention and 0% symbolic leakage.

### 7.2 Decision Criteria to Justify Scaling Up on the New GPU Server (`rounds=3, tier_cap=500/650/650, bf16`)

Because this local pilot is ~1/6 the task volume of full H1 (`200` vs `1,800` tasks, ~36 updates in 4-bit), require **clear directional proof-of-life** (not yet the full `+6.0pp` final SHIP bar from `HALTING_IMPL_PLAN.md:388`):

| Outcome | Required Metrics (on Native `evaluate_halting` `hard+extreme` + `val_eval@512` + Transfer) | Action on New GPU Server |
|---|---|---|
| **STRONG GO (Scale Immediately)** | • `verif delta_pp >= +3.0 pp` (clearly beating `+1.7pp` zero-training probe) & `loop_valid` lifts `>= +3.0 pp` over `stage_h0`<br>• `blind delta_pp >= +1.5 pp` (intrinsic self-correction works without verifier)<br>• `c_to_w_rate <= 0.03` (`W→C / C→W >= 3.0`) and `degen_rate <= 0.03`<br>• Calibration improves vs `stage_h0`: `blind ECE <= 0.14`, `Brier <= 0.18`, `prem_wrong_halt_rate <= 0.55`, adaptive `mean_T(extreme) > mean_T(medium) + 0.25`<br>• `val_eval@512` `pass@1` within `-2.0 pp` of `stage_h0` & transfer (`bbh`, `code_creation`) within `-2.0 pp` of base (0% symbolic bleed) | Launch full bf16 3-round H1 (`--no-4bit --rounds 3 --tier-cap-r1 500 --tier-cap 650 --max-len 1536 --grad-accum 8 --lr-lora-rl 5e-6`) from **bf16 `stage_h0`** (clean precision chain!) targeting the `+6.0pp` SHIP gate. |
| **CONDITIONAL GO (Tune First)** | • `verif delta_pp >= +2.0 pp`, `c_to_w_rate <= 0.04`, `degen_rate <= 0.05`, **but** `blind delta_pp < +1.0 pp` or `prem_wrong_halt_rate > 0.65` (verifier reliance) | Scale on server with `--blind-frac 0.7 --lam-cal 0.40` (per `HALTING_IMPL_PLAN.md:386`) from bf16 `stage_h0`. |
| **NO-GO / PIVOT** | • `verif delta_pp <= +1.0 pp` (no better than zero-training probe), **OR** `c_to_w_rate > 0.06`, **OR** `degen_rate > 0.08`, **OR** `pass@1` drops `> 5 pp` | Do **not** blindly scale unchanged H1. Audit per-family `W→C` / `C→W` traces and H0 Kill-1 fork calibration; if blind halting still fails after dropout tuning, pivot to zero-train Best-of-N + gold-free witness reranking (`HALTING_IMPL_PLAN.md:388`). |

---

## 8. 4-Bit RL Risks (`bf16` Modal H0 → `4-bit NF4` Local H1)

1. **Is resuming a `bf16`-trained H0 adapter into `4-bit NF4` RL sound?**  
   **Yes, with one calibration caveat.** Verified in `adapters/native_mg_halt_stage_h0/stage_h0/adapter_model.safetensors`: all 504 LoRA matrices ($A, B$) are stored in **`float32`** (`mean_L2=1.3026`, `max_abs=0.0275`; mean L2 shift from `native_mg_v2_final` is only `0.0907`). In `peft/tuners/lora/bnb.py:527-553` (`Linear4bit.forward`), the adapter branch executes in **fp32** (`lora_B(lora_A(x_fp32)) * scaling`) and adds onto the NF4-dequantized bf16 base output — so **zero precision is lost on the H0 adapter weights themselves**. Only the frozen base weight shifts by static NF4 quantization error $\Delta W_{\text{NF4}} = Q_{\text{NF4}}(W_{\text{bf16}}) - W_{\text{bf16}}$. Prior local 4-bit evals of bf16-trained `native_mg_v2_final` (`70.0%` hard/extreme `pass@1`, `73.6%` Big-5) confirm Qwen3-4B adapters survive this transition cleanly.  
   *Caveat:* Because `q_t = sigmoid(logit[' TRUE'] - logit[' CONTR'])` is a single-token logit margin, $\Delta W_{\text{NF4}}$ may slightly bias initial `q_t` before Round-1 BCE updates re-center it (hence the optional 2-min 4-bit `eval_fork_calibration` check in §5.2).

2. **KL Anchor Consistency (`ref_logps`, `train_native_rlvr.py:149-154`):**  
   Because `ref_logps` calls `model.disable_adapter()` on the **same 4-bit base**, `KL(π_4bit || ref_4bit)` is self-consistent and does **not** suffer a spurious bf16-vs-NF4 baseline offset.

3. **Precision & Stability Differences vs `bf16` Modal:**
   - **Backward quantization noise:** During `.backward()`, `bnb` dequantizes 4-bit base weights on the fly (`dX = dY @ dequant(W_NF4)`), introducing small quantization noise into LoRA gradients across 36 layers. Combined with sharp single-token BCE gradients (`compute_fork_bce_loss`) and SimPO contrastive margins (`beta_sim=2.0`), this increases step-to-step gradient variance compared to bf16 A10G.
   - **LR & optimizer mitigation:** Use **`--lr-lora-rl 3e-6`** (reduced from Modal's `5e-6`, accounting for both `grad_accum 8→4` and 4-bit gradient variance), keep the existing tight gradient clip **`clip_grad_norm_(..., 0.3)`** (`train_halting.py:1082`) and **`kl_beta=0.04`**, and keep **fp32 `torch.optim.AdamW`** (`make_opt`, `train_native_rlvr.py:109-111`) rather than 8-bit AdamW so tiny second moments at `lr=3e-6` aren't quantized.

4. **Do NOT Blindly Resume the 4-bit H1 Adapter Into `bf16` Server Scale-Up:**  
   During 4-bit RL, LoRA updates partially adapt to the static quantization residual $\Delta W_{\text{NF4}}$ of the 4-bit base. Loading a 4-bit-trained adapter back onto a `bf16` base can induce a small `~0.5–2 pp` logit/calibration shift (most visible on `tau_halt`). Treat this local 4-bit run as a **proof-of-signal pilot**; once it passes the §7.2 GO gate, launch the full 3-round `bf16` server run fresh from the clean `bf16` **`stage_h0`** checkpoint (or re-sweep `tau_halt` on `rlvr_val` if deploying the local H1 adapter directly in bf16).

---

## Appendix: Explicitly Flagged Unverified Items (GPU Busy During Design)

Because the local RTX 4070 was occupied by the active `n=150` eval during this design pass, the following items were verified by code inspection / CPU execution only and **must be confirmed in the §5.2 GPU smoke** before starting the overnight run:
1. Exact live CUDA peak VRAM (including Windows 11 DWM + `torch 2.5.1+cu121` caching allocator fragmentation without `expandable_segments`) at `max_len=1280` (with shim) or `max_len=1024` (without shim).
2. Exact sustained `tok/s` of `decode_round_incremental`'s Python token loop (`train_halting.py:240-266`) vs `model.generate()` under 4-bit Qwen3-4B on CUDA `sm_89`.
3. `stage_h0` 4-bit Kill-1 fork calibration (`p_true_clean` / `p_contra_flawed`) immediately prior to Round 1.
4. Confirmation that `PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64,garbage_collection_threshold:0.8"` parses cleanly on Windows `torch 2.5.1+cu121` without warnings, and that `F.scaled_dot_product_attention(..., enable_gqa=True)` runs cleanly on CUDA `sm_89` during training backward.
