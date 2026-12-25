"""Offline Qwen3.5-4B Monday Step-Up Compatibility Dry-Run (8 GB RTX 4070).

Tests EVERY component of the LogiDense-FR halting + ALU + Stopper pipeline on the
locally cached `Qwen/Qwen3.5-4B` checkpoint (`HF_HUB_OFFLINE=1`):
  1. Tokenizer & `resolve_halting_tokens` (`' FINAL'`, `' TRUE'`, `' CONTRA:'`, `'CHECK:'`, `'STEP:'`)
  2. 4-bit NF4 load on RTX 4070 8 GB + exact model config (layer count, hybrid Gated DeltaNet
     vs full attention layers, hidden size, vocab size, `text_config` path)
  3. Cache compatibility: tests BOTH default HF cache (`past_key_values=None` / `Qwen3_5DynamicCache`)
     AND `_make_prealloc_cache` so Monday knows immediately whether hybrid GDN needs a cache shim
  4. `LoRA (target_modules='all-linear')` + `_chunked_lm_logps` + `HALTING_GC_REENTRANT=1`
     1-step forward+backward pass peak VRAM & speed
  5. Inline hidden-state tap hooks (`resolve_tap_layers`) + `symbolic_alu` live decode check
  6. Writes `results/qwen35_compat_report.md` and `results/qwen35_compat.json`

Usage:
  python -u test_qwen35_compat.py
  python -u test_qwen35_compat.py --tiny-smoke
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import SYS_MODE2_HALTING
from train_halting import (
    _chunked_lm_logps,
    _make_prealloc_cache,
    _train_mode,
    load_tiny_smoke_model,
    resolve_halting_tokens,
)
from train_native_rlvr import load_native_model, prompt_string
from stopper_lab.extract_rollouts import resolve_tap_layers


def _vram_mib() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_mib": 0.0, "reserved_mib": 0.0, "peak_mib": 0.0}
    return {
        "alloc_mib": round(torch.cuda.memory_allocated() / 1024**2, 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / 1024**2, 1),
        "peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Qwen3.5-4B Monday Step-Up Compatibility Dry-Run")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out-json", default=os.path.join(ROOT, "results", "qwen35_compat.json"))
    ap.add_argument("--out-md", default=os.path.join(ROOT, "results", "qwen35_compat_report.md"))
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HALTING_GC_REENTRANT"] = "1"
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    rep: dict[str, Any] = {
        "model": "tiny_smoke" if args.tiny_smoke else args.model,
        "checks": {},
        "notes": [],
    }
    t0 = time.time()

    # 1. Load model + tokenizer
    try:
        if args.tiny_smoke:
            model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
            dev = torch.device("cpu")
        else:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model, tok = load_native_model(
                args.model,
                adapter_dir=None,
                lora_r=16,
                load_in_4bit=True,
                target_modules="all-linear",
            )
            dev = next(model.parameters()).device
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        cfg = base.config
        tcfg = cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg
        layer_types = getattr(tcfg, "layer_types", None)
        rep["checks"]["load_4bit_lora"] = {
            "ok": True,
            "model_type": getattr(cfg, "model_type", type(base).__name__),
            "base_class": type(base).__name__,
            "has_model_layers": hasattr(base, "model") and hasattr(base.model, "layers"),
            "has_language_model": hasattr(base, "model") and hasattr(base.model, "language_model"),
            "hidden_size": int(getattr(tcfg, "hidden_size", -1)),
            "num_hidden_layers": int(getattr(tcfg, "num_hidden_layers", -1)),
            "vocab_size": int(len(tok)),
            "layer_types_summary": (
                {k: layer_types.count(k) for k in sorted(set(layer_types))} if isinstance(layer_types, list) else None
            ),
            "trainable_params_m": round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 2),
            "vram": _vram_mib(),
        }
        print("[q35] 1. Load 4-bit + LoRA OK:", json.dumps(rep["checks"]["load_4bit_lora"]), flush=True)
    except Exception as e:
        rep["checks"]["load_4bit_lora"] = {"ok": False, "error": str(e), "trace": traceback.format_exc()[-1000:]}
        print("[q35] 1. Load FAILED:", e, flush=True)
        _save_reports(rep, args.out_json, args.out_md)
        return

    # 2. Halting token resolution
    try:
        htoks = resolve_halting_tokens(tok)
        rep["checks"]["resolve_halting_tokens"] = {"ok": True, "htoks": htoks}
        print("[q35] 2. Halting tokens OK:", htoks, flush=True)
    except Exception as e:
        rep["checks"]["resolve_halting_tokens"] = {"ok": False, "error": str(e)}
        print("[q35] 2. Halting tokens FAILED:", e, flush=True)
        htoks = {"eos": tok.eos_token_id, "pad": tok.pad_token_id or tok.eos_token_id}

    # 3. Tap layer discovery + hook compatibility
    try:
        taps = resolve_tap_layers(model)
        # Find actual decoder layers container
        lm = base.model.language_model if hasattr(base.model, "language_model") else base.model
        layers = lm.layers
        norm_mod = lm.norm
        fired: dict[str, tuple[int, ...]] = {}
        hdls = []
        for idx in taps:
            def _mk(k):
                def _fn(_m, _i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    fired[f"L{k}"] = tuple(h.shape)
                return _fn
            hdls.append(layers[idx].register_forward_hook(_mk(idx)))
        hdls.append(norm_mod.register_forward_hook(lambda _m, _i, o: fired.__setitem__("norm", tuple((o[0] if isinstance(o, tuple) else o).shape))))

        p_str = prompt_string(
            tok,
            [
                {"role": "system", "content": SYS_MODE2_HALTING},
                {"role": "user", "content": "Start with 12, add 7, multiply by 3. What is the final value?"},
            ],
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        inp = torch.tensor([p_ids], dtype=torch.long, device=dev)

        model.eval()
        with torch.no_grad():
            out_def = model(input_ids=inp, use_cache=True, logits_to_keep=1)
        for hdl in hdls:
            hdl.remove()

        cache_cls = type(out_def.past_key_values).__name__ if out_def.past_key_values is not None else "None"
        has_bsi = hasattr(out_def.past_key_values, "batch_select_indices")
        has_crop = hasattr(out_def.past_key_values, "crop")

        # Test 2-step incremental decode with HF's native cache
        with torch.no_grad():
            nxt = torch.argmax(out_def.logits[:, -1, :], dim=-1, keepdim=True)
            out_s1 = model(input_ids=nxt, past_key_values=out_def.past_key_values, use_cache=True, logits_to_keep=1)
            nxt2 = torch.argmax(out_s1.logits[:, -1, :], dim=-1, keepdim=True)
            out_s2 = model(input_ids=nxt2, past_key_values=out_s1.past_key_values, use_cache=True, logits_to_keep=1)
        del out_def, out_s1, out_s2

        rep["checks"]["hooks_and_native_cache"] = {
            "ok": True,
            "tap_layers": taps,
            "hook_shapes": fired,
            "native_cache_class": cache_cls,
            "native_cache_has_batch_select_indices": has_bsi,
            "native_cache_has_crop": has_crop,
            "lm_attr_path": "base.model.language_model" if hasattr(base.model, "language_model") else "base.model",
            "vram": _vram_mib(),
        }
        print("[q35] 3. Hooks & native cache OK:", json.dumps(rep["checks"]["hooks_and_native_cache"]), flush=True)
    except Exception as e:
        rep["checks"]["hooks_and_native_cache"] = {"ok": False, "error": str(e), "trace": traceback.format_exc()[-1000:]}
        print("[q35] 3. Hooks & native cache FAILED:", e, flush=True)

    # 4. Prealloc cache compatibility check (critical for hybrid GDN!)
    try:
        model.eval()
        pre_kv = _make_prealloc_cache(model, init_cap=len(p_ids) + 32)
        with torch.no_grad():
            o1 = model(input_ids=inp, past_key_values=pre_kv, use_cache=True, logits_to_keep=1)
            t1 = torch.argmax(o1.logits[:, -1, :], dim=-1, keepdim=True)
            o2 = model(input_ids=t1, past_key_values=o1.past_key_values, use_cache=True, logits_to_keep=1)
        del pre_kv, o1, o2
        rep["checks"]["prealloc_dynamic_cache"] = {"ok": True}
        print("[q35] 4. _make_prealloc_cache OK!", flush=True)
    except Exception as e:
        rep["checks"]["prealloc_dynamic_cache"] = {
            "ok": False,
            "error": str(e),
            "action_for_monday": "Use native Qwen3_5DynamicCache (pass past_key_values=None on prefill) instead of _PreallocDynamicLayer for hybrid Gated DeltaNet layers!",
        }
        print("[q35] 4. _make_prealloc_cache incompatible (expected for hybrid GDN):", e, flush=True)

    # 5. Chunked forward + backward training pass (512-tok synthetic sequence)
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        _train_mode(model, True)
        seq_len = 64 if args.tiny_smoke else 512
        train_ids = (p_ids + [htoks["eos"]] * max(0, seq_len - len(p_ids)))[:seq_len]
        t_inp = torch.tensor([train_ids], dtype=torch.long, device=dev)
        t_b0 = time.time()
        # Check if base.model(input_ids=...) works directly or needs language_model
        logp, h_pos, lm_head = _chunked_lm_logps(model, t_inp)
        loss = -logp.mean()
        loss.backward()
        model.zero_grad(set_to_none=True)
        dt_b = time.time() - t_b0
        del logp, h_pos, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rep["checks"]["chunked_rlvr_backward"] = {
            "ok": True,
            "seq_len": seq_len,
            "loss_step_sec": round(dt_b, 2),
            "vram": _vram_mib(),
        }
        print("[q35] 5. Chunked RLVR backward OK:", json.dumps(rep["checks"]["chunked_rlvr_backward"]), flush=True)
    except Exception as e:
        rep["checks"]["chunked_rlvr_backward"] = {"ok": False, "error": str(e), "trace": traceback.format_exc()[-1000:]}
        print("[q35] 5. Chunked RLVR backward FAILED:", e, flush=True)

    # 6. Symbolic ALU live decode sanity check (24 tokens using native cache)
    try:
        from symbolic_alu import check_alu_trigger
        model.eval()
        test_prefix = p_str + "GIVEN: x := 12\nSTEP: y := x + 7 ="
        inj = check_alu_trigger("GIVEN: x := 12\nSTEP: y := x + 7 =")
        assert inj == " 19", f"unexpected ALU inj: {inj!r}"
        gen_ids = tok(test_prefix + inj, add_special_tokens=False)["input_ids"]
        g_in = torch.tensor([gen_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            g_out = model.generate(
                input_ids=g_in,
                max_new_tokens=16 if args.tiny_smoke else 32,
                do_sample=False,
                pad_token_id=htoks["pad"],
            )
        cont = tok.decode(g_out[0][len(gen_ids):], skip_special_tokens=False)
        rep["checks"]["alu_and_generate"] = {
            "ok": True,
            "alu_injection": inj,
            "continuation_preview": cont[:160],
            "vram": _vram_mib(),
        }
        print("[q35] 6. ALU + generate OK:", repr(cont[:80]), flush=True)
    except Exception as e:
        rep["checks"]["alu_and_generate"] = {"ok": False, "error": str(e)}
        print("[q35] 6. ALU + generate FAILED:", e, flush=True)

    rep["elapsed_sec"] = round(time.time() - t0, 1)
    _save_reports(rep, args.out_json, args.out_md)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_reports(rep: dict[str, Any], out_json: str, out_md: str) -> None:
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    lines = [
        f"# Qwen3.5-4B Monday Step-Up Compatibility Report",
        "",
        f"- **Model:** `{rep['model']}`",
        f"- **Elapsed:** `{rep.get('elapsed_sec', 0)}s`",
        "",
        "| Check | Status | Details |",
        "|---|---|---|",
    ]
    for name, info in rep["checks"].items():
        st = "PASS" if info.get("ok") else "NEEDS SHIM / FAIL"
        det = {k: v for k, v in info.items() if k not in ("ok", "trace")}
        lines.append(f"| `{name}` | **{st}** | `{json.dumps(det, ensure_ascii=False)[:220]}` |")
    lines.append("")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[q35] Saved report -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
