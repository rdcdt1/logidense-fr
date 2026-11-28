"""SenseNova-Loop-9B native-vocab mode-gated symbolic RLVR trainer.

Implements SENSENOVA_PORT_PLAN.md as a standalone trainer without mutating
train_native_rlvr.py / reward_symbolic.py / native_symbolic.py:
  - AutoModelForCausalLM(trust_remote_code=True), transformers>=5.12, bf16,
    device_map="auto", attn_implementation="sdpa"; drops model.model.visual
    before PEFT wrapping (text-only 8.96B / 17.91 GB; kernel fix = image omits
    fla & causal_conv1d so GDN runs pure-PyTorch FP32-upcast reference path).
  - LoRA r=16 targeting the 12 text-backbone linears; all 48 FP32 MHCRouter
    modules (mhc_attn/mhc_ffn) stay strictly frozen and FP32.
  - set_use_cache(model, flag) toggles model.config, model.config.text_config,
    base language_model.config, and _loop_cache_config; training/KL forwards
    also pass use_cache=False explicitly.
  - Canonical tokenizer/EOS handling: pad=248044 (<|endoftext|>),
    eos=248046 (<|im_end|>), generation_config.eos_token_id=[248046, 248044],
    stop_ids={248044, 248046} right-pad trimming before is_degenerate().
  - prompt_string() passes enable_thinking=False to avoid the <think> trap.
  - Mode-gated training (Mode-2 trigger only; general prompts route to frozen
    base via disable_adapter()), clamped k3 base-KL (beta=0.04), chunked FP32
    token_logps, exact 2-pass decoupled SimPO with strict + degeneration
    negatives, LR s0=3e-5 / rl=3e-6, grad clip 0.3, max_new=512, max_len=1280.

  python train_sensenova.py --stage all --mode-gated --no-4bit --skip-gates --max-steps 5
"""
import argparse
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval.extract import extract_choice
from train_native_rlvr import (
    CHAT_STRIP,
    SYS_MODE1,
    framing_messages,
    grade,
    is_degenerate,
    kl_k3,
    load_tasks,
    log,
    make_opt,
    masked_mean,
    mix_anchor,
    pass_at_k,
    save_ckpt,
    summarize,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "sensenova/SenseNova-Loop-9B"
PAD_ID_CANON = 248044  # <|endoftext|>
EOS_ID_CANON = 248046  # <|im_end|>
SENSENOVA_TEXT_LINEAR = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]

_DISABLE_THINKING = True


def _check_transformers_version():
    ver = transformers.__version__
    m = re.match(r"^(\d+)\.(\d+)", ver)
    if m:
        maj, minor = int(m.group(1)), int(m.group(2))
        if (maj, minor) < (5, 12):
            raise RuntimeError(
                f"SenseNova-Loop-9B requires transformers>=5.12 (got {ver}); "
                "older 5.x breaks _VisitCache(DynamicCache.layers) and MHCDecoderLayer"
            )
    return ver


def _cuda_gb(peak=False):
    if not torch.cuda.is_available():
        return 0.0
    fn = torch.cuda.max_memory_allocated if peak else torch.cuda.memory_allocated
    return fn() / (1024 ** 3)


def _iter_cache_configs(model):
    """Yield (label, config_obj) pairs covering outer, text, and loop configs."""
    seen = set()
    roots = [("model", model)]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not model:
                roots.append(("base", base))
        except Exception:
            pass

    def _emit(label, cfg):
        if cfg is not None and id(cfg) not in seen:
            seen.add(id(cfg))
            yield label, cfg

    for prefix, m in roots:
        cfg = getattr(m, "config", None)
        yield from _emit(f"{prefix}.config", cfg)
        if cfg is not None:
            yield from _emit(f"{prefix}.config.text_config", getattr(cfg, "text_config", None))
        inner = getattr(m, "model", None)
        if inner is not None:
            icfg = getattr(inner, "config", None)
            yield from _emit(f"{prefix}.model.config", icfg)
            if icfg is not None:
                yield from _emit(
                    f"{prefix}.model.config.text_config",
                    getattr(icfg, "text_config", None),
                )
            lm = getattr(inner, "language_model", None)
            if lm is not None:
                yield from _emit(f"{prefix}.language_model.config", getattr(lm, "config", None))
                yield from _emit(
                    f"{prefix}.language_model._loop_cache_config",
                    getattr(lm, "_loop_cache_config", None),
                )


def set_use_cache(model, flag: bool):
    """Toggle use_cache across outer VLM config, text_config, and language_model config."""
    for _, cfg in _iter_cache_configs(model):
        cfg.use_cache = flag


def get_use_cache_states(model) -> dict:
    return {label: getattr(cfg, "use_cache", None) for label, cfg in _iter_cache_configs(model)}


def train_mode(model, on: bool):
    if on:
        model.train()
        set_use_cache(model, False)
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_disable()
        model.eval()
        set_use_cache(model, True)


def canonicalize_tokenizer_and_gen_config(tok, model):
    """Enforce pad=248044 (<|endoftext|>), eos=248046 (<|im_end|>), multi-EOS gen config."""
    eot_id = tok.convert_tokens_to_ids("<|endoftext|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if eot_id == PAD_ID_CANON:
        tok.pad_token = "<|endoftext|>"
        tok.pad_token_id = PAD_ID_CANON
    elif tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if im_end_id == EOS_ID_CANON:
        tok.eos_token = "<|im_end|>"
        tok.eos_token_id = EOS_ID_CANON

    eos_ids = []
    for tid in (tok.eos_token_id, tok.pad_token_id):
        if tid is not None and tid not in eos_ids:
            eos_ids.append(int(tid))

    targets = [model]
    if hasattr(model, "get_base_model"):
        try:
            targets.append(model.get_base_model())
        except Exception:
            pass
    for m in targets:
        gcfg = getattr(m, "generation_config", None)
        if gcfg is not None:
            gcfg.eos_token_id = eos_ids
            gcfg.pad_token_id = tok.pad_token_id


def load_sensenova_model(base_model, adapter_dir=None, lora_r=16, load_in_4bit=False,
                         target_modules=None, drop_vision=True):
    ver = _check_transformers_version()
    log(f"loading SenseNova model={base_model} (transformers {ver}, 4bit={load_in_4bit}, "
        f"drop_vision={drop_vision}, lora_r={lora_r})")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(adapter_dir or base_model, trust_remote_code=True)
    kw = dict(
        trust_remote_code=True,
        device_map="auto",
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    if load_in_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["lm_head", "mhc_attn", "mhc_ffn"],
        )
    model = AutoModelForCausalLM.from_pretrained(base_model, **kw)

    # Drop vision tower before PEFT wrapping so zero vision params/LoRAs exist.
    dropped_vis = 0
    if drop_vision and hasattr(model, "model") and getattr(model.model, "visual", None) is not None:
        dropped_vis = sum(p.numel() for p in model.model.visual.parameters())
        del model.model.visual
        model.model.visual = None
        hmap = getattr(model, "hf_device_map", None)
        if isinstance(hmap, dict):
            for k in [k for k in list(hmap.keys()) if k == "model.visual" or k.startswith("model.visual.")]:
                del hmap[k]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"dropped model.model.visual ({dropped_vis/1e6:.1f}M params) -> text-only VRAM {_cuda_gb():.2f} GB")

    set_use_cache(model, False)
    canonicalize_tokenizer_and_gen_config(tok, model)

    if adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        for p in model.parameters():
            p.requires_grad = False
        tm = target_modules or SENSENOVA_TEXT_LINEAR
        model = get_peft_model(model, LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=tm,
        ))

    set_use_cache(model, False)
    canonicalize_tokenizer_and_gen_config(tok, model)
    model.enable_input_require_grads()

    # Structural safety checks: text-only, zero vision LoRA, frozen FP32 mHC routers.
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if drop_vision:
        assert getattr(getattr(base, "model", None), "visual", None) is None, \
            "model.model.visual was not stripped!"
    vis_lora = 0
    mhc_count = 0
    lora_count = 0
    for name, p in model.named_parameters():
        if "visual" in name:
            if p.requires_grad:
                vis_lora += 1
        if "mhc_attn" in name or "mhc_ffn" in name:
            mhc_count += 1
            assert p.dtype == torch.float32, f"mHC param {name} is {p.dtype}, expected float32"
            assert not p.requires_grad, f"mHC param {name} must stay frozen!"
        if "lora_" in name and p.requires_grad:
            lora_count += 1
    assert vis_lora == 0, f"found {vis_lora} trainable vision LoRA params!"
    if getattr(base.config, "model_type", "") == "sensenova_loop":
        assert mhc_count > 0, "expected frozen FP32 MHCRouter params on sensenova_loop!"

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"SenseNova loaded in {time.time()-t0:.1f}s: {type(base).__name__}, "
        f"total {n_total/1e9:.3f}B, trainable {n_train/1e6:.2f}M ({lora_count} LoRA tensors), "
        f"mHC_fp32_frozen={mhc_count}, vis_lora={vis_lora}, VRAM={_cuda_gb():.2f} GB")
    return model, tok


def prompt_string(tok, messages, disable_thinking=None):
    use_no_think = _DISABLE_THINKING if disable_thinking is None else disable_thinking
    kw = dict(tokenize=False, add_generation_prompt=True)
    if use_no_think:
        try:
            return tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            pass
    return tok.apply_chat_template(messages, **kw)


def encode_sft(tok, messages, target, max_len):
    p_str = prompt_string(tok, messages)
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    if len(p_ids) >= max_len - 8:
        return None
    full = tok(p_str + target + tok.eos_token, add_special_tokens=False,
               truncation=True, max_length=max_len)["input_ids"]
    if len(full) <= len(p_ids):
        return None
    labels = [-100] * len(p_ids) + full[len(p_ids):]
    return {"input_ids": torch.tensor(full), "labels": torch.tensor(labels)}


def token_logps(logits, input_ids, chunk_size=128):
    """Exact FP32 per-token log-probs without allocating full (B, T, 248320) FP32 softmax."""
    logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    B, T, V = logits.shape
    out = []
    for s in range(0, T, chunk_size):
        e = min(s + chunk_size, T)
        ce = F.cross_entropy(
            logits[:, s:e, :].reshape(-1, V).float(),
            targets[:, s:e].reshape(-1),
            reduction="none",
        ).view(B, e - s)
        out.append(-ce)
    return torch.cat(out, dim=1), targets


@torch.no_grad()
def ref_logps(model, input_ids):
    with model.disable_adapter():
        logits = model(input_ids=input_ids, use_cache=False).logits
        lp, _ = token_logps(logits, input_ids)
        return lp


@torch.no_grad()
def preflight_verify(model, tok, sample_task, is_resume=False):
    """Fast sanity check: GPU, EOS/PAD, enable_thinking=False, use_cache toggle, disable_adapter."""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    tcfg = getattr(base.config, "text_config", None)
    gcfg = getattr(model, "generation_config", None)
    log("=== PREFLIGHT VERIFY ===")
    log(f"GPU: {gpu_name} | alloc={_cuda_gb():.2f} GB | peak={_cuda_gb(True):.2f} GB")
    log(f"EOS/PAD: tok.eos={tok.eos_token!r}({tok.eos_token_id}) "
        f"tok.pad={tok.pad_token!r}({tok.pad_token_id}) | "
        f"cfg.eos={getattr(base.config, 'eos_token_id', None)} "
        f"text_cfg.eos={getattr(tcfg, 'eos_token_id', None)} | "
        f"gen.eos={getattr(gcfg, 'eos_token_id', None)} "
        f"gen.pad={getattr(gcfg, 'pad_token_id', None)}")

    # Verify enable_thinking=False vs True rendering
    msgs = framing_messages(sample_task, "mode2")
    p_no_think = prompt_string(tok, msgs, disable_thinking=True)
    try:
        p_think = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
    except TypeError:
        p_think = "<unsupported>"
    log(f"prompt(enable_thinking=False) tail: {p_no_think[-100:]!r}")
    log(f"prompt(enable_thinking=True)  tail: {p_think[-100:]!r}")
    assert not p_no_think.endswith("<think>\n"), \
        f"enable_thinking=False still ended with open <think>\\n: {p_no_think[-80:]!r}"

    # Verify halting / symbolic tokens exist cleanly in vocab
    tok_probe = {s: tok.encode(s, add_special_tokens=False)
                 for s in (" FINAL", " TRUE", " CONTRA:", "CHECK:", "STEP:", "=>")}
    log(f"symbolic/halting token IDs: {tok_probe}")

    # Verify use_cache toggle across every config object
    train_mode(model, True)
    st_on = get_use_cache_states(model)
    assert all(v is False for v in st_on.values()), f"train_mode(True) use_cache mismatch: {st_on}"
    train_mode(model, False)
    st_off = get_use_cache_states(model)
    assert all(v is True for v in st_off.values()), f"train_mode(False) use_cache mismatch: {st_off}"
    log(f"use_cache toggle verified: train={st_on} | eval={st_off}")

    # Verify finite logits + disable_adapter() parity
    probe_ids = tok(p_no_think[:400], return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    logits_act = model(input_ids=probe_ids, use_cache=False).logits
    with model.disable_adapter():
        logits_ref = model(input_ids=probe_ids, use_cache=False).logits
    finite_act = bool(torch.isfinite(logits_act).all().item())
    finite_ref = bool(torch.isfinite(logits_ref).all().item())
    max_diff = float((logits_act - logits_ref).abs().max().item())
    log(f"logits parity: finite_act={finite_act}, finite_ref={finite_ref}, "
        f"disable_adapter_max_diff={max_diff:.3e} (resume={is_resume})")
    assert finite_act and finite_ref, "NON-FINITE LOGITS IN PREFLIGHT!"
    if not is_resume:
        assert max_diff == 0.0, f"expected 0.0 fresh-LoRA parity diff, got {max_diff}"
    del logits_act, logits_ref, probe_ids
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "gpu": gpu_name,
        "prompt_tail_no_think": p_no_think[-100:],
        "prompt_tail_think": p_think[-100:],
        "disable_adapter_max_diff": max_diff,
        "use_cache_train_all_false": all(v is False for v in st_on.values()),
        "use_cache_eval_all_true": all(v is True for v in st_off.values()),
    }


def sft_stage(model, tok, items, opt, accum, max_len, max_steps, stop_loss, tag,
              telf, min_steps=30, kl_beta=0.0, grad_clip=0.3):
    train_mode(model, True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rng = random.Random(999)
    order = items[:]
    rng.shuffle(order)
    step, micro, smoothed, t0 = 0, 0, None, time.time()
    kl_sum, kl_n = 0.0, 0
    all_finite = True
    opt.zero_grad()
    for it in order:
        enc = encode_sft(tok, it["messages"], it["target"], max_len)
        if enc is None:
            continue
        ids = enc["input_ids"].unsqueeze(0).to(model.device)
        labs = enc["labels"].unsqueeze(0).to(model.device)
        lp_ref = ref_logps(model, ids) if kl_beta > 0 else None
        logits = model(input_ids=ids, use_cache=False).logits
        logp, _ = token_logps(logits, ids)
        mask = labs[:, 1:] != -100
        loss = -masked_mean(logp, mask)
        if kl_beta > 0:
            kl = kl_k3(logp, lp_ref, mask)
            loss = loss + kl_beta * kl
            kl_sum += kl.item()
            kl_n += 1
        lv = float(loss.item())
        if not math.isfinite(lv):
            all_finite = False
            raise RuntimeError(f"[{tag}] NON-FINITE LOSS at step {step} micro {micro}: {lv}")
        (loss / accum).backward()
        del logits, logp, loss, lp_ref
        micro += 1
        smoothed = lv if smoothed is None else 0.9 * smoothed + 0.1 * lv
        if micro % accum == 0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            if not math.isfinite(gnorm):
                all_finite = False
                raise RuntimeError(f"[{tag}] NON-FINITE GRAD NORM at step {step + 1}: {gnorm}")
            opt.step()
            opt.zero_grad()
            step += 1
            s_per_step = (time.time() - t0) / max(step, 1)
            if (max_steps and max_steps <= 10) or step % 5 == 0 or step <= 3:
                log(f"[{tag}] step {step} loss {lv:.4f} smooth {smoothed:.4f} "
                    f"kl {kl_sum/max(kl_n,1):.4f} gnorm {gnorm:.3f} "
                    f"({s_per_step:.2f}s/step, peak {_cuda_gb(True):.2f} GB)")
                telf.write(json.dumps({
                    "tag": tag, "step": step, "loss": lv, "smooth": smoothed,
                    "kl": kl_sum / max(kl_n, 1), "gnorm": gnorm,
                    "s_per_step": s_per_step, "peak_gb": _cuda_gb(True),
                    "t": time.time(),
                }) + "\n")
                telf.flush()
            if max_steps and step >= max_steps:
                log(f"[{tag}] --max-steps {max_steps} reached "
                    f"({s_per_step:.2f}s/step, peak {_cuda_gb(True):.2f} GB)")
                return {
                    "steps": step, "smooth": smoothed, "mean_kl": kl_sum / max(kl_n, 1),
                    "s_per_step": s_per_step, "peak_gb": _cuda_gb(True), "finite": all_finite,
                }
            if stop_loss and smoothed <= stop_loss and step >= min_steps:
                log(f"[{tag}] stop-loss {stop_loss} reached (smooth {smoothed:.4f})")
                return {
                    "steps": step, "smooth": smoothed, "mean_kl": kl_sum / max(kl_n, 1),
                    "s_per_step": s_per_step, "peak_gb": _cuda_gb(True), "finite": all_finite,
                }
    s_per_step = (time.time() - t0) / max(step, 1)
    log(f"[{tag}] epoch done: {step} steps, smooth {smoothed:.4f} ({s_per_step:.2f}s/step)")
    return {
        "steps": step, "smooth": smoothed, "mean_kl": kl_sum / max(kl_n, 1),
        "s_per_step": s_per_step, "peak_gb": _cuda_gb(True), "finite": all_finite,
    }


@torch.no_grad()
def rollout(model, tok, prompts, k, max_new, bs, temp=0.8, greedy=False,
            return_raw=False, stats_out=None):
    train_mode(model, False)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tok.padding_side = "left"
    gcfg = getattr(model, "generation_config", None)
    gen_eos = getattr(gcfg, "eos_token_id", tok.eos_token_id) if gcfg is not None else tok.eos_token_id
    eos_list = list(gen_eos) if isinstance(gen_eos, (list, tuple)) else [gen_eos]
    for tid in (tok.eos_token_id, tok.pad_token_id):
        if tid is not None and tid not in eos_list:
            eos_list.append(int(tid))
    stop_ids = set(eos_list)
    if tok.pad_token_id is not None:
        stop_ids.add(int(tok.pad_token_id))
    if tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))

    out = []
    flat = [p for p in prompts for _ in range(k)]
    t0 = time.time()
    total_gen_tokens = 0
    for i in range(0, len(flat), bs):
        chunk = flat[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gkw = dict(
            max_new_tokens=max_new,
            do_sample=not greedy,
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos_list,
            use_cache=True,
        )
        if not greedy:
            gkw.update(temperature=temp, top_p=0.95)
        gen = model.generate(**enc, **gkw)
        plen = enc["input_ids"].shape[1]
        for row in gen:
            gen_ids = row[plen:].tolist()
            orig_len = len(gen_ids)
            while gen_ids and gen_ids[-1] in stop_ids:
                gen_ids.pop()
            # Count actual non-pad generated tokens (+1 if stopped on EOS/stop token).
            total_gen_tokens += len(gen_ids) + (1 if len(gen_ids) < orig_len else 0)
            raw = tok.decode(gen_ids, skip_special_tokens=False)
            text = raw
            for ctl in CHAT_STRIP:
                text = text.replace(ctl, "")
            text = text.strip()
            out.append((text, raw) if return_raw else text)
    elapsed = max(time.time() - t0, 1e-6)
    if stats_out is not None:
        stats_out.update({
            "n_seqs": len(flat),
            "gen_tokens": total_gen_tokens,
            "elapsed_s": elapsed,
            "tok_per_s": total_gen_tokens / elapsed,
            "mean_tokens": total_gen_tokens / max(1, len(flat)),
            "peak_gb": _cuda_gb(True),
        })
    return [out[i * k:(i + 1) * k] for i in range(len(prompts))]


def evaluate(model, tok, tasks, framing, k, max_new, bs, greedy=False, temp=0.8):
    prompts = [prompt_string(tok, framing_messages(t, framing)) for t in tasks]
    rstats = {}
    comps = rollout(model, tok, prompts, k, max_new, bs, temp=temp, greedy=greedy, stats_out=rstats)
    details = grade(tasks, comps)
    for ds, cs in zip(details, comps):
        for d, c in zip(ds, cs):
            d["_comp"] = c
    m = summarize(details, tok)
    m["rollout_tok_per_s"] = round(rstats.get("tok_per_s", 0.0), 2)
    return m, details


def bbh_probe(model, tok, n=50, seed=999, max_new=1024, bs=8):
    from eval.datasets import load_bbh
    items = load_bbh(limit=n, seed=seed)
    msgs = [[{"role": "system", "content": SYS_MODE1},
             {"role": "user", "content": it["question"] +
              "\nThink step by step, then end with 'Answer: (X)' where X is the option letter."}]
            for it in items]
    prompts = [prompt_string(tok, m) for m in msgs]
    comps = rollout(model, tok, prompts, 1, max_new, bs, greedy=True)
    ok, samples = 0, []
    for it, cs in zip(items, comps):
        text = cs[0]
        paren = re.findall(r"\(([A-Ea-e])\)", text)
        if paren:
            pred = paren[-1].upper()
        else:
            m2 = re.findall(r"Answer:\s*\(?([A-Ea-e])\)?", text)
            pred = m2[-1].upper() if m2 else None
        gold = re.sub(r"[^A-E]", "", str(it["gold"]).upper())
        ok += pred == gold
        if len(samples) < 3:
            samples.append({"id": it["id"], "gold": gold, "pred": pred, "tail": text[-200:]})
    return ok / max(1, len(items)), samples


def measure_base_bbh(model, tok, bs=8):
    with model.disable_adapter():
        return bbh_probe(model, tok, bs=bs)


def distill_routing_cot(model, tok, routing, max_new, bs, n_distill, cache_path):
    if os.path.exists(cache_path):
        kept = load_tasks(cache_path)
        log(f"routing CoT cache: {len(kept)} items <- {cache_path}")
        return kept
    pool = random.Random(999).sample(routing, min(n_distill, len(routing)))
    sysmsg = (SYS_MODE1 + " Briefly explain your reasoning in 1-3 sentences, then "
              "end with 'Answer: (X)' where X is the option letter.")
    prompts = [prompt_string(tok, [{"role": "system", "content": sysmsg},
                                   {"role": "user", "content": t["prompt"]}]) for t in pool]
    log(f"distilling routing CoT from TRUE base: {len(pool)} tasks (greedy, max_new {max_new})")
    t0 = time.time()
    with model.disable_adapter():
        comps = rollout(model, tok, prompts, 1, max_new, bs, greedy=True)
    kept = []
    for t, cs in zip(pool, comps):
        text = cs[0]
        pred = extract_choice(text, valid=t.get("valid_choices", "ABCD"))
        if pred is None:
            m = re.findall(r"\(([A-Da-d])\)", text)
            pred = m[-1].upper() if m else None
        if pred is not None and str(pred).upper() == str(t["gold"]).upper():
            kept.append({
                **t,
                "messages": [{"role": "system", "content": SYS_MODE1},
                             {"role": "user", "content": t["prompt"]}],
                "target": text,
            })
    with open(cache_path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"routing CoT distilled: {len(kept)}/{len(pool)} correct ({time.time()-t0:.0f}s)")
    return kept


def _rlvr_microbatch(model, tok, p_str, y_pos, y_neg, args):
    """Run one Stage-2 RLVR microbatch (NLL + clamped k3 base-KL + optional SimPO).

    When args.decouple_simpo is True, computes exact SimPO gradients in two
    separate backward passes (pos then neg) so only one 56-layer autograd graph
    is live in VRAM at any time (~2.4 GB savings vs coupled).
    """
    p_len = len(tok(p_str, add_special_tokens=False)["input_ids"])
    pos = tok(p_str + y_pos + tok.eos_token, add_special_tokens=False,
              truncation=True, max_length=args.max_len)["input_ids"]
    if len(pos) <= p_len:
        return None, None
    pos_t = torch.tensor(pos).unsqueeze(0).to(model.device)

    neg_t = None
    if y_neg is not None:
        neg = tok(p_str + y_neg + tok.eos_token, add_special_tokens=False,
                  truncation=True, max_length=args.max_len)["input_ids"]
        if len(neg) > p_len:
            neg_t = torch.tensor(neg).unsqueeze(0).to(model.device)

    # Pass 0 (no_grad): reference log-probs + decoupled negative scalar log-prob
    lp_ref = ref_logps(model, pos_t) if args.kl_beta > 0 else None
    lp_neg_val = None
    if neg_t is not None and args.decouple_simpo:
        with torch.no_grad():
            nlogits_ng = model(input_ids=neg_t, use_cache=False).logits
            nlogp_ng, _ = token_logps(nlogits_ng, neg_t)
            nmask_ng = torch.arange(nlogp_ng.shape[1], device=nlogp_ng.device) >= (p_len - 1)
            lp_neg_val = masked_mean(nlogp_ng, nmask_ng).detach()
            del nlogits_ng, nlogp_ng

    # Pass 1 (with grad): positive trace + KL (+ SimPO pos weight if decoupled)
    logits = model(input_ids=pos_t, use_cache=False).logits
    logp, _ = token_logps(logits, pos_t)
    mask = torch.arange(logp.shape[1], device=logp.device) >= (p_len - 1)
    lp_pos = masked_mean(logp, mask)
    loss_pos = -lp_pos
    kl_val = None
    if args.kl_beta > 0:
        kl = kl_k3(logp, lp_ref, mask)
        loss_pos = loss_pos + args.kl_beta * kl
        kl_val = float(kl.item())

    if neg_t is not None and args.decouple_simpo:
        z = args.beta_sim * (lp_pos.detach() - lp_neg_val - args.gamma)
        w = args.lam_pref * args.beta_sim * torch.sigmoid(-z)
        simpo_val = float((args.lam_pref * (-F.logsigmoid(z))).item())
        total_loss_val = float(loss_pos.item()) + simpo_val
        if not math.isfinite(total_loss_val):
            raise RuntimeError(f"NON-FINITE DECOUPLED SIMPO LOSS: {total_loss_val}")
        ((loss_pos - w * lp_pos) / args.grad_accum).backward()
        del logits, logp, lp_pos, loss_pos, lp_ref

        # Pass 2 (with grad): negative trace weighted by exact scalar +w
        nlogits = model(input_ids=neg_t, use_cache=False).logits
        nlogp, _ = token_logps(nlogits, neg_t)
        nmask = torch.arange(nlogp.shape[1], device=nlogp.device) >= (p_len - 1)
        lp_neg = masked_mean(nlogp, nmask)
        ((w * lp_neg) / args.grad_accum).backward()
        del nlogits, nlogp, lp_neg
        return total_loss_val, kl_val

    loss = loss_pos
    if neg_t is not None:
        nlogits = model(input_ids=neg_t, use_cache=False).logits
        nlogp, _ = token_logps(nlogits, neg_t)
        nmask = torch.arange(nlogp.shape[1], device=nlogp.device) >= (p_len - 1)
        lp_neg = masked_mean(nlogp, nmask)
        loss = loss + args.lam_pref * (-F.logsigmoid(
            args.beta_sim * (lp_pos - lp_neg - args.gamma)))
    total_loss_val = float(loss.item())
    if not math.isfinite(total_loss_val):
        raise RuntimeError(f"NON-FINITE RLVR LOSS: {total_loss_val}")
    (loss / args.grad_accum).backward()
    return total_loss_val, kl_val


def restem_round(model, tok, tasks, anchors, args, round_idx, telf, routing_tasks=None,
                 framing="mode2"):
    tag = f"rlvr-r{round_idx}"
    if args.max_steps:
        tasks = tasks[:args.bench_tasks]
    if routing_tasks and args.routing_frac > 0:
        n_r = int(len(tasks) * args.routing_frac)
        tasks = tasks + random.Random(999 + round_idx).sample(
            routing_tasks, min(n_r, len(routing_tasks)))
    sym = [t for t in tasks if t.get("family") != "routing"]
    rte = [t for t in tasks if t.get("family") == "routing"]
    log(f"[{tag}] rollout {len(sym)} symbolic (max_new {args.max_new}) "
        f"+ {len(rte)} routing (max_new {args.max_new_nl}) x K={args.K} "
        f"bs={args.rollout_bs} framing={framing} ...")
    t0 = time.time()
    raw_comps = []
    rstats_sym, rstats_rte = {}, {}
    if sym:
        raw_comps += rollout(
            model, tok, [prompt_string(tok, framing_messages(t, framing)) for t in sym],
            args.K, args.max_new, args.rollout_bs, temp=0.8, return_raw=True,
            stats_out=rstats_sym,
        )
    if rte:
        raw_comps += rollout(
            model, tok, [prompt_string(tok, framing_messages(t, framing)) for t in rte],
            args.K, args.max_new_nl, args.rollout_bs, temp=0.8, return_raw=True,
            stats_out=rstats_rte,
        )
    gen_tokens = rstats_sym.get("gen_tokens", 0) + rstats_rte.get("gen_tokens", 0)
    gen_elapsed = max(rstats_sym.get("elapsed_s", 0.0) + rstats_rte.get("elapsed_s", 0.0), 1e-6)
    n_seqs = rstats_sym.get("n_seqs", 0) + rstats_rte.get("n_seqs", 0)
    rstats = {
        "n_tasks": len(sym) + len(rte),
        "n_seqs": n_seqs,
        "gen_tokens": gen_tokens,
        "elapsed_s": gen_elapsed,
        "tok_per_s": gen_tokens / gen_elapsed,
        "mean_tokens": gen_tokens / max(1, n_seqs),
        "peak_gb": max(rstats_sym.get("peak_gb", 0.0), rstats_rte.get("peak_gb", 0.0)),
    }

    tasks = sym + rte
    prompts = [prompt_string(tok, framing_messages(t, framing)) for t in tasks]
    comps = [[c[0] for c in cs] for cs in raw_comps]
    raws = [[c[1] for c in cs] for cs in raw_comps]
    details = grade(tasks, comps)
    winners, pairs = [], []
    n_deg = 0
    for t, p_str, ds, cs, rs in zip(tasks, prompts, details, comps, raws):
        deg = [is_degenerate(r) for r in rs]
        n_deg += sum(deg)
        order = sorted(range(len(ds)), key=lambda i: ds[i]["reward"], reverse=True)
        best = next((i for i in order if not deg[i]), order[0])
        if ds[best]["reward"] >= args.r_win and not deg[best]:
            winners.append({"messages": framing_messages(t, framing), "target": cs[best]})
            negs = [i for i in order if deg[i] or (
                    ds[i]["reward"] <= args.r_lose
                    and ds[i]["bypass_penalty"] == 0
                    and (ds[i]["hallucination_penalty"] > 0 or ds[i]["spam_penalty"] > 0
                         or not ds[i]["ans_correct"]))]
            if negs:
                y_neg = cs[negs[0]] or rs[negs[0]]
                pairs.append((p_str, cs[best], y_neg))

    m_roll = summarize(details)
    log(f"[{tag}] rollout+grade {time.time()-t0:.1f}s: "
        f"{gen_tokens} tok in {gen_elapsed:.1f}s ({rstats['tok_per_s']:.1f} tok/s, "
        f"mean {rstats['mean_tokens']:.0f} tok/seq, peak {rstats['peak_gb']:.2f} GB) | "
        f"winners {len(winners)}/{len(tasks)}, pairs {len(pairs)}, degen {n_deg} | "
        f"ans {m_roll['ans_correct_rate']:.3f}, proc {m_roll['process_valid_rate']:.3f}, "
        f"adopt {m_roll['adoption_rate']:.3f}")
    if args.max_steps and comps:
        for si in range(min(2, len(tasks))):
            log(f"[{tag}] sample[{si}] ({tasks[si]['subfamily']} r={details[si][0]['reward']:.2f}): "
                f"{comps[si][0][:220]!r}")

    telf.write(json.dumps({
        "tag": tag, "winners": len(winners), "pairs": len(pairs),
        "degenerate": n_deg, "tasks": len(tasks), **rstats,
        "ans_correct_rate": m_roll["ans_correct_rate"],
        "process_valid_rate": m_roll["process_valid_rate"],
        "t": time.time(),
    }) + "\n")
    telf.flush()

    rstats.update({
        "winners": len(winners), "pairs": len(pairs), "degenerate": n_deg,
        "ans_correct_rate": m_roll["ans_correct_rate"],
        "process_valid_rate": m_roll["process_valid_rate"],
        "adoption_rate": m_roll["adoption_rate"],
    })

    if not winners:
        log(f"[{tag}] NO winners — reward signal zero; skipping RL update")
        return 0, rstats, {"steps": 0, "micros": 0, "simpo_used": 0, "finite": True}

    train_mode(model, True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    opt = make_opt(model, args.lr_lora_rl)
    pair_map = {p: (w, l) for p, w, l in pairs}
    rng = random.Random(999 + round_idx)
    buf = winners[:]
    if args.anchor_frac > 0 and anchors:
        n_anchor = max(1, int(len(buf) * args.anchor_frac))
        buf += rng.sample(anchors, min(n_anchor, len(anchors)))
    rng.shuffle(buf)

    step, micro, simpo_used, t0 = 0, 0, 0, time.time()
    kl_sum, kl_n = 0.0, 0
    last_loss = 0.0
    opt.zero_grad()
    for it in buf:
        p_str = prompt_string(tok, it["messages"])
        y_neg = pair_map[p_str][1] if p_str in pair_map else None
        if y_neg is not None:
            simpo_used += 1
        lv, klv = _rlvr_microbatch(model, tok, p_str, it["target"], y_neg, args)
        if lv is None:
            continue
        last_loss = lv
        if klv is not None:
            kl_sum += klv
            kl_n += 1
        micro += 1
        if micro % args.grad_accum == 0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
            if not math.isfinite(gnorm):
                raise RuntimeError(f"[{tag}] NON-FINITE GRAD NORM at upd {step + 1}: {gnorm}")
            opt.step()
            opt.zero_grad()
            step += 1
            s_per_step = (time.time() - t0) / max(step, 1)
            if (args.max_steps and args.max_steps <= 10) or step % 10 == 0 or step <= 2:
                log(f"[{tag}] upd {step} loss {last_loss:.4f} kl {kl_sum/max(kl_n,1):.4f} "
                    f"gnorm {gnorm:.3f} ({s_per_step:.2f}s/step, peak {_cuda_gb(True):.2f} GB)")
            if args.max_steps and step >= args.max_steps:
                break

    # In small benchmark rounds (< grad_accum winners), flush the partial batch so
    # Stage-2 backward + optimizer step + use_cache re-toggle are actually verified.
    if args.max_steps and step == 0 and micro > 0:
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
        if not math.isfinite(gnorm):
            raise RuntimeError(f"[{tag}] NON-FINITE GRAD NORM on partial flush: {gnorm}")
        opt.step()
        opt.zero_grad()
        step = 1
        log(f"[{tag}] partial flush upd 1 ({micro} micros) loss {last_loss:.4f} "
            f"kl {kl_sum/max(kl_n,1):.4f} gnorm {gnorm:.3f} (peak {_cuda_gb(True):.2f} GB)")

    elapsed = time.time() - t0
    s_per_micro = elapsed / max(micro, 1)
    est_s_per_step = s_per_micro * args.grad_accum
    log(f"[{tag}] update done: {step} steps ({micro} micros, {simpo_used} SimPO pairs), "
        f"mean KL {kl_sum/max(kl_n,1):.4f}, {s_per_micro:.2f}s/micro "
        f"(~{est_s_per_step:.2f}s/full-step, peak {_cuda_gb(True):.2f} GB)")
    telf.write(json.dumps({
        "tag": f"{tag}_upd", "steps": step, "micros": micro, "simpo_used": simpo_used,
        "mean_kl": kl_sum / max(kl_n, 1), "s_per_micro": s_per_micro,
        "est_s_per_step": est_s_per_step, "peak_gb": _cuda_gb(True), "t": time.time(),
    }) + "\n")
    telf.flush()
    return step, rstats, {
        "steps": step, "micros": micro, "simpo_used": simpo_used,
        "mean_kl": kl_sum / max(kl_n, 1), "s_per_micro": s_per_micro,
        "est_s_per_step": est_s_per_step, "peak_gb": _cuda_gb(True), "finite": True,
    }


def _bench_verify_simpo_backward(model, tok, sample_task, args):
    """Guarantee decoupled SimPO+KL backward + train_mode re-toggle are verified in benchmark."""
    train_mode(model, True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    opt = make_opt(model, args.lr_lora_rl)
    opt.zero_grad()
    p_str = prompt_string(tok, framing_messages(sample_task, "mode2"))
    y_pos = sample_task["gold_trace"]
    y_neg = "STEP: x := 0 = 1\n=> ANS: 0 QED\nAnswer: 0"
    t0 = time.time()
    lv, klv = _rlvr_microbatch(model, tok, p_str, y_pos, y_neg, args)
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
    if not math.isfinite(gnorm):
        raise RuntimeError(f"[bench-simpo] NON-FINITE GRAD NORM: {gnorm}")
    opt.step()
    opt.zero_grad()
    dt = time.time() - t0
    log(f"[bench-simpo] decoupled SimPO+KL check OK: loss {lv:.4f} kl {klv:.4f} "
        f"gnorm {gnorm:.3f} ({dt:.2f}s/pair-micro, peak {_cuda_gb(True):.2f} GB)")
    return {"loss": lv, "kl": klv, "gnorm": gnorm, "s_per_micro": dt, "peak_gb": _cuda_gb(True)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tasks", default=str(ROOT / "data/rlvr_tasks_native_v2.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "adapters/sensenova_mg"))
    ap.add_argument("--stage", default="all", choices=["0", "1", "2", "all"])
    ap.add_argument("--resume")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--bench-tasks", type=int, default=20,
                    help="rollout task count when --max-steps > 0 (benchmark mode)")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=512, help="symbolic rollout cap")
    ap.add_argument("--max-new-nl", type=int, default=512, help="NL/routing rollout cap")
    ap.add_argument("--rollout-bs", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1280)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--r-win", type=float, default=0.85)
    ap.add_argument("--r-lose", type=float, default=0.30)
    ap.add_argument("--lam-pref", type=float, default=0.5)
    ap.add_argument("--beta-sim", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--no-kl-sft", action="store_true", help="disable KL on Stage-1 SFT")
    ap.add_argument("--anchor-frac", type=float, default=0.30)
    ap.add_argument("--anchor-sft", type=float, default=0.25)
    ap.add_argument("--lr-s0", type=float, default=3e-5)
    ap.add_argument("--lr-lora-rl", type=float, default=3e-6)
    ap.add_argument("--grad-clip", type=float, default=0.3)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-target", default=None,
                    help="comma-separated module names (default = 12 SenseNova text linears)")
    ap.add_argument("--no-4bit", action="store_true", help="load BF16 (default on SenseNova L40S)")
    ap.add_argument("--load-in-4bit", action="store_true", help="optional NF4 4-bit QLoRA fallback")
    ap.add_argument("--keep-vision", action="store_true", help="do not drop model.model.visual")
    ap.add_argument("--allow-thinking", action="store_true",
                    help="do not pass enable_thinking=False in apply_chat_template")
    ap.add_argument("--decouple-simpo", action=argparse.BooleanOptionalAction, default=True,
                    help="2-pass exact-gradient SimPO (saves ~2.4 GB peak VRAM)")
    ap.add_argument("--val-subset", type=int, default=100,
                    help="per-round val subset (final gate always uses full 200)")
    ap.add_argument("--tier-cap", type=int, default=500,
                    help="cap round-2+ task pools (stratified subsample; budget control)")
    ap.add_argument("--s0-stop-loss", type=float, default=0.25)
    ap.add_argument("--s0-min-steps", type=int, default=120)
    ap.add_argument("--s0-extra", type=int, default=1000,
                    help="stratified mode-2 gold traces from rlvr_train added to Stage 0")
    ap.add_argument("--routing", default=str(ROOT / "data/routing_tasks.jsonl"))
    ap.add_argument("--routing-frac", type=float, default=0.30)
    ap.add_argument("--distill-routing", action="store_true")
    ap.add_argument("--distill-n", type=int, default=1200)
    ap.add_argument("--skip-gates", action="store_true")
    ap.add_argument("--mode-gated", action="store_true",
                    help="EXPLICIT MODE-GATING: train symbolic adapter ONLY under Mode-2 trigger; "
                         "general inputs route to frozen base via disable_adapter().")
    args = ap.parse_args()

    global _DISABLE_THINKING
    _DISABLE_THINKING = not args.allow_thinking

    if args.mode_gated:
        args.anchor_sft = 0.0
        args.anchor_frac = 0.0
        args.routing_frac = 0.0
        args.distill_routing = False

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    telf = open(out / "telemetry.jsonl", "a", encoding="utf-8")

    tasks = load_tasks(args.tasks)
    cold = [t for t in tasks if t["split"] == "coldstart"]
    train = [t for t in tasks if t["split"] == "rlvr_train"]
    val_full = [t for t in tasks if t["split"] == "rlvr_val"]
    val = val_full[:args.val_subset] if args.val_subset else val_full

    tm = args.lora_target
    if tm and tm != "all-linear":
        tm = [x.strip() for x in tm.split(",") if x.strip()]
    use_4bit = args.load_in_4bit and not args.no_4bit
    model, tok = load_sensenova_model(
        args.model,
        adapter_dir=args.resume,
        lora_r=args.lora_r,
        load_in_4bit=use_4bit,
        target_modules=tm,
        drop_vision=not args.keep_vision,
    )

    preflight = preflight_verify(model, tok, (cold or train)[0], is_resume=bool(args.resume))
    telf.write(json.dumps({"tag": "preflight", **preflight, "t": time.time()}) + "\n")
    telf.flush()

    anchors = []
    if args.anchor_sft > 0 or args.anchor_frac > 0:
        auth_path = ROOT / "data/authentic_mix.jsonl"
        if auth_path.exists():
            for r in load_tasks(auth_path):
                cat = r.get("category")
                if cat not in ("codeforces", "authentic_math", "authentic_science") or len(r["messages"]) < 3:
                    continue
                tgt = r["messages"][-1]["content"]
                if cat == "authentic_math" and ("\\boxed" not in tgt or len(tgt) > 2200):
                    continue
                anchors.append({"messages": r["messages"][:-1], "target": tgt})
            random.Random(999).shuffle(anchors)
            anchors = anchors[:800]
    log(f"anchors: {len(anchors)} general-NL items (mode_gated={args.mode_gated})")

    routing = []
    if args.routing_frac > 0 and args.routing and os.path.exists(args.routing):
        routing = load_tasks(args.routing)
        if routing and args.distill_routing:
            routing = distill_routing_cot(model, tok, routing, args.max_new_nl,
                                          args.rollout_bs, args.distill_n,
                                          str(out / "routing_cot.jsonl"))
    log(f"routing tasks: {len(routing)} (CoT-preserving: {args.distill_routing})")

    base_bbh = None
    stages = ["0", "1", "2"] if args.stage == "all" else [args.stage]
    if args.mode_gated and "1" in stages:
        stages = [s for s in stages if s != "1"]
    roll_framing = "mode2" if args.mode_gated else "bare"

    bench_report = {"preflight": preflight}

    if "0" in stages:
        items = [{"messages": framing_messages(t, "mode2"), "target": t["gold_trace"]}
                 for t in cold]
        if args.s0_extra:
            rng = random.Random(999)
            by_fam = {}
            for t in train:
                by_fam.setdefault(t["family"], []).append(t)
            per = args.s0_extra // max(1, len(by_fam))
            for fam, ts in sorted(by_fam.items()):
                for t in rng.sample(ts, min(per, len(ts))):
                    items.append({"messages": framing_messages(t, "mode2"),
                                  "target": t["gold_trace"]})
        items = mix_anchor(items, anchors, args.anchor_sft, 7)
        kl_s0 = args.kl_beta if args.s0_extra else 0.0
        log(f"STAGE 0: {len(items)} items ({len(cold)} coldstart + {args.s0_extra} stratified "
            f"train gold + {args.anchor_sft:.0%} NL anchor), lr={args.lr_s0}, kl={kl_s0}, "
            f"clip={args.grad_clip}")
        if base_bbh is None and not args.max_steps:
            base_bbh, samples = measure_base_bbh(model, tok, bs=min(args.rollout_bs, 8))
            log(f"TRUE base BBH probe (n=50): {base_bbh:.3f}")
            telf.write(json.dumps({"tag": "base_bbh", "acc": base_bbh, "samples": samples}) + "\n")
            telf.flush()
        opt = make_opt(model, args.lr_s0)
        s0_stats = sft_stage(
            model, tok, items, opt, args.grad_accum, args.max_len,
            args.max_steps, args.s0_stop_loss or None, "s0", telf,
            min_steps=args.s0_min_steps, kl_beta=kl_s0, grad_clip=args.grad_clip,
        )
        bench_report["stage0"] = s0_stats
        save_ckpt(model, tok, str(out / "stage0"))
        if not args.max_steps:
            m, _ = evaluate(model, tok, val, "mode2", 1, args.max_new, args.rollout_bs, greedy=True)
            log(f"STAGE 0 gate (mode-2 val): {json.dumps(m)}")
            telf.write(json.dumps({"tag": "s0_gate", **m}) + "\n")
            telf.flush()
            if m["process_valid_rate"] < 0.55:
                log("GATE note: mode-2 validity < 55%")
                if not args.skip_gates:
                    raise SystemExit(1)

    if "1" in stages:
        rng = random.Random(999)
        items = []
        for t in cold:
            u = rng.random()
            fr = "mode2" if u < 0.3 else ("hint" if u < 0.6 else "bare")
            items.append({"messages": framing_messages(t, fr), "target": t["gold_trace"]})
        items = mix_anchor(items, anchors, args.anchor_sft, 8)
        if routing and args.routing_frac > 0:
            n_r = int(len(cold) * args.routing_frac)
            items += random.Random(7).sample(routing, min(n_r, len(routing)))
        kl_sft = 0.0 if args.no_kl_sft else args.kl_beta
        log(f"STAGE 1: {len(items)} items (annealed + {args.anchor_sft:.0%} anchor "
            f"+ {args.routing_frac:.0%} routing-CoT), KL {kl_sft}")
        opt = make_opt(model, 2e-5)
        sft_stage(model, tok, items, opt, args.grad_accum, args.max_len,
                  args.max_steps, None, "s1", telf, kl_beta=kl_sft, grad_clip=args.grad_clip)
        save_ckpt(model, tok, str(out / "stage1"))
        if not args.max_steps:
            m, det = evaluate(model, tok, val, "bare", 6, args.max_new, args.rollout_bs, temp=0.8)
            p6 = pass_at_k(det)
            log(f"STAGE 1 gate (bare pass@6): {p6:.3f} | {json.dumps(m)}")
            telf.write(json.dumps({"tag": "s1_gate", "pass_at_6": p6, **m}) + "\n")
            telf.flush()
            if p6 < 0.35:
                log("GATE FAILED: bare pass@6 < 35% — RLVR would get zero signal; inspect")
                if not args.skip_gates:
                    raise SystemExit(1)

    if "2" in stages:
        if base_bbh is None and not args.max_steps:
            base_bbh, samples = measure_base_bbh(model, tok, bs=min(args.rollout_bs, 8))
            log(f"TRUE base BBH probe (n=50): {base_bbh:.3f}")
            telf.write(json.dumps({"tag": "base_bbh", "acc": base_bbh, "samples": samples}) + "\n")
            telf.flush()
        med_hard = [t for t in train if t["difficulty"] in ("medium", "hard")]
        medium = [t for t in train if t["difficulty"] == "medium"]
        tiers = {1: medium}
        for rd in range(2, args.rounds + 1):
            pool = med_hard
            if args.tier_cap and len(pool) > args.tier_cap:
                pool = random.Random(999 + rd).sample(pool, args.tier_cap)
            tiers[rd] = pool
        for rd in range(1, args.rounds + 1):
            subset = tiers.get(rd, med_hard)
            _, rstats, upd_stats = restem_round(
                model, tok, subset, anchors, args, rd, telf,
                routing_tasks=routing, framing=roll_framing,
            )
            bench_report["rollout"] = rstats
            bench_report["stage2_upd"] = upd_stats
            if args.max_steps and upd_stats.get("simpo_used", 0) == 0:
                bench_report["simpo_check"] = _bench_verify_simpo_backward(
                    model, tok, subset[0], args
                )
            save_ckpt(model, tok, str(out / f"round{rd}"))
            if args.max_steps:
                log("benchmark mode: skipping round eval/probes")
                break
            m, _ = evaluate(model, tok, val, roll_framing, 1, args.max_new, args.rollout_bs, greedy=True)
            bbh, _ = bbh_probe(model, tok, bs=min(args.rollout_bs, 8))
            log(f"ROUND {rd} val: {json.dumps(m)} | BBH {bbh:.3f} (base {base_bbh:.3f})")
            telf.write(json.dumps({"tag": f"r{rd}_val", "bbh": bbh, "base_bbh": base_bbh, **m}) + "\n")
            telf.flush()
            if m["ans_correct_rate"] > 0.5 and m["process_valid_rate"] < 0.2:
                log("ALARM: answers rising without valid process — NL shortcut; halt")
                return
            if m["mean_format"] >= 0.7 and m["process_valid_rate"] < 0.2:
                log("ALARM: decorative symbols (format high, process low); halt")
                return
            if bbh < 0.25:
                log("ALARM: BBH catastrophic collapse (<0.25) — degenerate symbolic; halt")
                return
        if not args.max_steps:
            m, _ = evaluate(model, tok, val_full, roll_framing, 1, args.max_new, args.rollout_bs, greedy=True)
            gates = {
                "adoption>=85%": m["adoption_rate"] >= 0.85,
                "process>=75%": m["process_valid_rate"] >= 0.75,
                "bypass<=5%": m["bypass_rate"] <= 0.05,
            }
            log(f"FINAL gates: {json.dumps(gates)} | metrics {json.dumps(m)}")
            telf.write(json.dumps({"tag": "final_gates", "gates": gates, **m}) + "\n")
            telf.flush()
            save_ckpt(model, tok, str(out / "final"))

    if args.max_steps:
        log("=== BENCHMARK SUMMARY ===")
        log(json.dumps(bench_report, indent=2, default=str))
        telf.write(json.dumps({"tag": "bench_summary", **bench_report}, default=str) + "\n")
        telf.flush()
    telf.close()
    log("done")


if __name__ == "__main__":
    main()
