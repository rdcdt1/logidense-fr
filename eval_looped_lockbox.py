"""Paired Depth x LoopCD-Hidden Lockbox Evaluator for `LoopedQwen3` (`eval_looped_lockbox.py`).

Evaluates a trained `LoopedQwen3` overlay (`loop_adapter.safetensors` + `loop_config.json`) on top of
a frozen base / PEFT adapter (`Super-V4` or `Lever 2`) across runtime-switchable depths `T` and
training-free `LoopCD-Hidden` weights `omega` on our strictly SHA-256 zero-overlap Lockbox (`seed=99999`):

  Example grid: `--configs T1_w0,T2_w0,T2_w0.15,T3_w0.15`
    - `T1_w0`   : Bit-exact frozen base / Super-V4 / Lever 2 control (`T=1`, `omega=0.0`)
    - `T2_w0`   : 2-pass recurrent depth (`46` effective layers, unguided)
    - `T2_w0.15`: 2-pass recurrent depth + `LoopCD-Hidden` (`omega=0.15`, `0` extra FLOPs)
    - `T3_w0.15`: 3-pass recurrent depth (`56` effective layers) + `LoopCD-Hidden` (`omega=0.15`)

Uses left-padded batched `LoopedQwen3.generate(..., use_cache=True)` with per-(config, suite) `--resume`.

Usage:
  # 0-GPU CPU end-to-end verification:
  python -u eval_looped_lockbox.py --tiny-smoke

  # RTX 4070 Lockbox evaluation after Lever 3 training:
  python -u eval_looped_lockbox.py --base-adapter adapters/native_mg_halt_v4_super/final \
      --loop-adapter adapters/looped_qwen3_v1/final --configs T1_w0,T2_w0,T2_w0.15,T3_w0.15 \
      --suites frontier_v2,math_l5,mmlu_pro_stem,physics_hard,code_live,code_hard --n 25 --bs 4 --resume
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from eval_frontier_hard import ALL_SUITES, _format_chat, _grade_suite_item, _item_messages, load_suite_items
from eval_lockbox_holdout import load_strictly_disjoint_lockbox
from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
from train_native_rlvr import load_native_model
from win_nommap_loader import windows_nommap_safetensors


def parse_config_tag(tag: str) -> tuple[int, float]:
    """Parse tags like `T2_w0.15` or `T1_w0` -> `(num_passes, omega)`."""
    m = re.fullmatch(r"T(\d+)_w([0-9]+(?:\.[0-9]+)?)", tag.strip())
    if not m:
        raise ValueError(f"Invalid config tag {tag!r}; expected format like T2_w0.15")
    return int(m.group(1)), float(m.group(2))


@torch.no_grad()
def evaluate_looped_suite(
    model: LoopedQwen3,
    tok: Any,
    suite: str,
    items: list[dict[str, Any]],
    num_passes: int,
    omega: float,
    bs: int,
    max_new: int,
) -> dict[str, Any]:
    t0 = time.time()
    dev = next(model.workspace_entry.parameters()).device
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    p_strs = [_format_chat(tok, _item_messages(it, suite, mode2_symbolic=False), disable_thinking=False) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(p_strs[i]))
    outs: list[str] = [""] * len(items)
    gen_toks = 0

    for b0 in range(0, len(order), max(1, bs)):
        idxs = order[b0 : b0 + max(1, bs)]
        enc = tok(
            [p_strs[i] for i in idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2560,
            add_special_tokens=False,
        ).to(dev)
        in_len = int(enc["input_ids"].shape[1])
        out_ids = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new,
            num_passes=num_passes,
            loop_cd_omega=omega,
            temperature=0.0,
            eos_token_id=tok.eos_token_id,
            pad_token_id=pad_id,
        )
        for row_i, orig_i in enumerate(idxs):
            new_ids = out_ids[row_i, in_len:]
            gen_toks += int((new_ids != pad_id).sum().item())
            outs[orig_i] = tok.decode(new_ids, skip_special_tokens=True).strip()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_ok = 0
    for it, raw in zip(items, outs):
        ok, _ = _grade_suite_item(it, suite, raw)
        n_ok += int(bool(ok))

    n = max(1, len(items))
    return {
        "suite": suite,
        "n": len(items),
        "ok": n_ok,
        "pass1": round(n_ok / n, 4),
        "avg_toks": round(gen_toks / n, 1),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired T x LoopCD-Hidden Lockbox Evaluator for LoopedQwen3")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--base-adapter", default=None, help="Frozen PEFT adapter underneath the loop overlay")
    ap.add_argument("--loop-adapter", default=None, help="Directory containing loop_adapter.safetensors + loop_config.json")
    ap.add_argument("--configs", default="T1_w0,T2_w0,T2_w0.15,T3_w0.15")
    ap.add_argument("--suites", default=",".join(ALL_SUITES))
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=99999)
    ap.add_argument("--lockbox", action="store_true", default=True)
    ap.add_argument("--no-lockbox", dest="lockbox", action="store_false")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "looped_lockbox99999"))
    ap.add_argument("--label", default="looped_qwen3_v1_lockbox99999")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, f"{args.label}_summary.json")
    out_md = os.path.join(args.out_dir, f"{args.label}_REPORT.md")
    config_tags = [c.strip() for c in args.configs.split(",") if c.strip()]
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base_m = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=256,
        ))
        lcfg = LoopConfig(
            core_start=2, core_end=4, num_passes=2, max_passes=4, t_max=3,
            entry_rank=8, mixer_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
            grad_checkpoint=False,
        )
        model = LoopedQwen3(base_m, lcfg)
        config_tags = ["T1_w0", "T2_w0.15"]
        suites = ["math_l5", "physics_hard"]
        args.n = 2
        args.bs = 2
        args.max_new = 16
    else:
        base_adp = None if (not args.base_adapter or str(args.base_adapter).lower() == "none") else args.base_adapter
        with windows_nommap_safetensors():
            if base_adp is None:
                base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
            else:
                base_m, tok = load_native_model(
                    args.base_model, adapter_dir=base_adp, lora_r=16, load_in_4bit=True
                )
        lcfg = None
        if args.loop_adapter:
            meta_p = os.path.join(args.loop_adapter, "loop_config.json")
            if os.path.exists(meta_p):
                meta = json.load(open(meta_p, encoding="utf-8"))
                lcfg = LoopConfig.from_dict(meta.get("loop_config", meta))
        model = LoopedQwen3(base_m, lcfg)
        if args.loop_adapter:
            model.load_loop_adapter(args.loop_adapter)
            print(f"[looped-eval] Loaded loop adapter from {args.loop_adapter}", flush=True)

    model.eval()

    results: dict[str, Any] = {
        "label": args.label,
        "base_model": "tiny_smoke" if args.tiny_smoke else args.base_model,
        "base_adapter": args.base_adapter,
        "loop_adapter": args.loop_adapter,
        "seed": args.seed,
        "lockbox": bool(args.lockbox),
        "configs": {},
    }
    if args.resume and os.path.exists(out_json):
        results["configs"].update(json.load(open(out_json, encoding="utf-8")).get("configs", {}))

    def _flush() -> None:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        hdr = ["Suite", "n"] + [f"**{c}**" for c in config_tags]
        lines = [
            f"# LoopedQwen3 Lockbox Depth x LoopCD-Hidden Report: `{args.label}`",
            "",
            f"- **Base Adapter:** `{args.base_adapter}` | **Loop Adapter:** `{args.loop_adapter}` | **Lockbox:** `{args.lockbox}` (`seed={args.seed}`)",
            "",
            "| " + " | ".join(hdr) + " |",
            "|---|---:" + "|---:" * len(config_tags) + "|",
        ]
        for s in suites:
            row = [f"`{s}`"]
            n_val = "—"
            vals = []
            for c in config_tags:
                rec = results["configs"].get(c, {}).get(s)
                if rec:
                    n_val = str(rec["n"])
                    vals.append(f"**{100*rec['pass1']:.1f}%** ({rec['avg_toks']:.0f}t)")
                else:
                    vals.append("—")
            row.append(n_val)
            row.extend(vals)
            lines.append("| " + " | ".join(row) + " |")
        # Macro mean row
        m_row = ["**Macro Mean**", "—"]
        for c in config_tags:
            c_recs = [results["configs"].get(c, {}).get(s) for s in suites]
            if all(r is not None for r in c_recs):
                mean_p = sum(float(r["pass1"]) for r in c_recs) / len(c_recs)
                m_row.append(f"**{100*mean_p:.1f}%**")
            else:
                m_row.append("—")
        lines.append("| " + " | ".join(m_row) + " |")
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    # Preload suites once so every depth/LoopCD config sees the EXACT same items!
    suite_items: dict[str, list[dict[str, Any]]] = {}
    for s in suites:
        suite_items[s] = (
            load_strictly_disjoint_lockbox(s, limit=args.n, dev_limit=30, dev_seed=2026, lock_seed=args.seed)
            if args.lockbox
            else load_suite_items(s, limit=args.n, seed=args.seed)
        )

    for ctag in config_tags:
        T, omega = parse_config_tag(ctag)
        results["configs"].setdefault(ctag, {})
        for s in suites:
            if args.resume and s in results["configs"][ctag]:
                print(f"[looped-eval] Skipping completed {ctag}/{s}", flush=True)
                continue
            rep = evaluate_looped_suite(
                model=model, tok=tok, suite=s, items=suite_items[s],
                num_passes=T, omega=omega, bs=args.bs, max_new=args.max_new,
            )
            results["configs"][ctag][s] = rep
            _flush()
            print(
                f"[looped-eval] {ctag:10s} | {s:14s} (n={rep['n']}): "
                f"pass@1={100*rep['pass1']:5.1f}% avg_toks={rep['avg_toks']:.1f} ({rep['elapsed_min']}m)",
                flush=True,
            )

    _flush()
    print(f"[looped-eval] Saved {out_md} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
