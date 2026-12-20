"""Sealed Virgin Lockbox V2 Evaluator (`eval_lockbox_v2.py`, `seed=77777`, `n=360`, 7 Unsaturated Suites).

Evaluates any model (`Qwen3-4B Base`, `Super-V4`, `Looped-Qwen3` with runtime `T` & `omega=auto/0.0/0.15`,
or `Qwen3.5-4B`) on our cryptographically sealed, SHA-256 zero-overlap **Virgin Lockbox V2**
(`data/lockbox_v2_77777.jsonl`, 0 overlap with `dev_2026`, `lockbox_99999`, and ALL SFT/RLVR training rows):

  1. `aime_24_25`       (`n=60`): AIME 2024 + AIME 2025 Olympiad math (exact integer `0..999`)
  2. `olympiad_physics` (`n=50`): OlympiadBench Competition Physics (stratified, official error + unit)
  3. `frontier_v2`      (`n=50`): Strictly stratified `10 x 5` across all 5 adversarial symbolic families
  4. `math_l5`          (`n=50`): MATH Competition Level-5 (virgin slice)
  5. `mmlu_pro_stem`    (`n=50`): MMLU-Pro STEM-Hard (`10 x 5` STEM domains, 10-choice A-J)
  6. `code_live`        (`n=50`): LiveCodeBench (virgin slice, real Python execution)
  7. `code_hard`        (`n=50`): APPS / Codeforces `stdin/stdout` (virgin slice, real Python execution)

Usage:
  # 0-GPU CPU verification:
  python -u eval_lockbox_v2.py --tiny-smoke

  # Paired Lever 3B/3C evaluation on full Virgin Lockbox V2 (360 tasks, 1024-tok budget):
  python -u eval_lockbox_v2.py --adapter adapters/native_mg_halt_v4_super/final \
      --loop-adapter adapters/looped_qwen3_v2_rlvr/final --num-passes 2 --loop-cd-omega auto \
      --max-new 1024 --bs 4 --out-dir results/lockbox_v2_77777 --label lever3b_t2_auto_v2 --resume
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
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

from build_lockbox_v2 import LOCKBOX_V2_SUITES
from eval_frontier_hard import _format_chat, _grade_suite_item, _item_messages, _parse_physics_scalar
from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base, resolve_loop_cd_omega, wrap_with_loop_adapter
from train_native_rlvr import is_degenerate, load_native_model
from win_nommap_loader import windows_nommap_safetensors

CODE_V2_SUITES = frozenset({"code_live", "code_hard"})
EXTERNAL_V2_SUITES = frozenset({"aime_24_25", "olympiad_physics", "math_l5", "mmlu_pro_stem", "code_live", "code_hard"})


def load_sealed_lockbox_v2(
    jsonl_path: str | None = None,
    manifest_path: str | None = None,
    verify_seal: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Load `data/lockbox_v2_77777.jsonl` and cryptographically verify its SHA-256 seal."""
    jp = jsonl_path or os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
    mp = manifest_path or os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")
    if verify_seal and os.path.exists(mp):
        manifest = json.load(open(mp, encoding="utf-8"))
        actual_sha = hashlib.sha256(open(jp, "rb").read()).hexdigest()
        expected_sha = str(manifest.get("file_sha256", ""))
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"Lockbox V2 SHA-256 seal mismatch: expected {expected_sha}, got {actual_sha}")
    by_suite: dict[str, list[dict[str, Any]]] = {s: [] for s in LOCKBOX_V2_SUITES}
    with open(jp, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            s = str(r["suite"])
            if s in by_suite:
                by_suite[s].append(r)
    return by_suite


def grade_aime_exact(pred_text: str, gold_int_str: str) -> tuple[bool, str]:
    """Deterministic exact integer (`0..999`) grader for AIME 2024/2025."""
    from eval.datasets import _extract_boxed

    text = pred_text or ""
    if is_degenerate(text):
        return False, ""
    gold_i = int(str(gold_int_str).strip())

    def _parse_int_0_999(s: str) -> int | None:
        s_clean = s.strip().replace("$", "").replace(",", "").replace(" ", "")
        m = re.fullmatch(r"0*(\d{1,3})(?:\.0+)?", s_clean)
        if m:
            v = int(m.group(1))
            if 0 <= v <= 999:
                return v
        # Fallback: extract single 0..999 integer inside short string (e.g. "x = 204")
        ms = re.findall(r"(?<![\d.])(\d{1,3})(?![\d.])", s_clean)
        if ms:
            v = int(ms[-1])
            if 0 <= v <= 999:
                return v
        return None

    boxed = _extract_boxed(text)
    pred_i: int | None = None
    if boxed is not None:
        pred_i = _parse_int_0_999(boxed)
    if pred_i is None:
        m_ans = re.search(r"(?:final\s+answer(?:\s+is)?|=>\s*ANS:|answer\s*[:=])\s*\$?0*(\d{1,3})\$?", text, re.IGNORECASE)
        if m_ans:
            v = int(m_ans.group(1))
            if 0 <= v <= 999:
                pred_i = v
    if pred_i is None:
        tail = "\n".join(text.strip().splitlines()[-3:])
        ms = re.findall(r"(?<![\d.])(\d{1,3})(?![\d.])", tail)
        if ms:
            v = int(ms[-1])
            if 0 <= v <= 999:
                pred_i = v
    if pred_i is None:
        return False, ""
    return bool(pred_i == gold_i), str(pred_i)


def _parse_olympiad_num(raw: str) -> float | None:
    """Parse scalar / scientific-notation / fraction numeric answer cleanly (fixes 4+ digit regex greediness)."""
    s = str(raw or "").strip().replace("$", "").strip()
    if not s or len(s) > 64 or "\n" in s:
        return None
    if "=" in s:
        s = s.split("=")[-1].strip()
    # Normalize thousand separators only when formatted as `1,234`
    s_nc = re.sub(r"(?<=\d),(?=\d{3}(?:\b|\.|,))", "", s)
    # 1. Pure power of 10: `10^{-3}`, `-10^14`
    m10 = re.match(r"^([-+]?)\s*10\^\{?([-+]?\d+)\}?(?![\d.])", s_nc)
    if m10:
        sign = -1.0 if m10.group(1) == "-" else 1.0
        val = sign * (10.0 ** int(m10.group(2)))
        return val if math.isfinite(val) else None
    # 2. Fraction: `\frac{a}{b}` or `a/b`
    mf = re.match(r"^([-+]?)\s*\\(?:d?frac)\{([-+]?\d+(?:\.\d+)?)\}\{([-+]?\d+(?:\.\d+)?)\}", s_nc)
    if mf:
        den = float(mf.group(3))
        if den == 0.0:
            return None
        sign = -1.0 if mf.group(1) == "-" else 1.0
        val = sign * float(mf.group(2)) / den
        return val if math.isfinite(val) else None
    # 3. Decimal / integer + optional `x 10^b` or `eB` (full multi-digit match first!)
    mn = re.match(
        r"^([-+]?\d+(?:\.\d+)?)"
        r"(?:\s*(?:\\times|\\cdot|×|x|\*)\s*10\^\{?([-+]?\d+)\}?|[eE]([-+]?\d+))?(?![\d.])",
        s_nc,
    )
    if mn:
        base = float(mn.group(1))
        exp = mn.group(2) if mn.group(2) is not None else mn.group(3)
        val = base * (10.0 ** int(exp)) if exp is not None else base
        return val if math.isfinite(val) else None
    return None


def grade_olympiad_physics(pred_text: str, gold_val: float, abs_tol: float = 0.0) -> tuple[bool, str]:
    """Deterministic numeric grader for OlympiadBench Competition Physics (official `error` + 1.5% rel)."""
    from eval.datasets import _extract_boxed
    from eval.extract import extract_last_number

    text = pred_text or ""
    if is_degenerate(text):
        return False, ""
    boxed = _extract_boxed(text)
    cand = boxed if boxed is not None else text

    val: float | None = None
    if boxed is not None:
        val = _parse_olympiad_num(cand)
    if val is None:
        lines = [ln.strip() for ln in cand.strip().splitlines() if ln.strip()]
        if lines:
            val = _parse_olympiad_num(lines[-1])
    if val is None:
        val = extract_last_number(cand)
    if val is None and boxed is not None:
        val = extract_last_number(text)
    if val is None or not math.isfinite(val):
        return False, ""

    eff_tol = max(float(abs_tol), 0.015 * abs(float(gold_val)), 1e-6 if gold_val == 0.0 else 0.0)
    ok = abs(val - float(gold_val)) <= eff_tol
    return bool(ok), f"{val:.5g}"


def item_messages_v2(item: dict[str, Any], suite: str) -> list[dict[str, str]]:
    if suite == "aime_24_25":
        return [
            {"role": "system", "content": "You are an expert competition mathematician. Solve carefully step by step and put your final integer answer (0 to 999) inside \\boxed{...}."},
            {"role": "user", "content": item["question"]},
        ]
    if suite == "olympiad_physics":
        return [
            {"role": "system", "content": "You are an expert Olympiad physicist. Solve carefully step by step and put your final numerical answer in the requested units inside \\boxed{...}."},
            {"role": "user", "content": item["question"]},
        ]
    return _item_messages(item, suite, mode2_symbolic=False)


def grade_item_v2(item: dict[str, Any], suite: str, raw_text: str) -> tuple[bool, str]:
    if suite == "aime_24_25":
        return grade_aime_exact(raw_text, str(item["gold"]))
    if suite == "olympiad_physics":
        return grade_olympiad_physics(raw_text, float(item["gold_scalar"]), float(item.get("abs_tol", 0.0)))
    return _grade_suite_item(item, suite, raw_text)


@torch.no_grad()
def evaluate_v2_suite(
    model: Any,
    tok: Any,
    suite: str,
    items: list[dict[str, Any]],
    is_looped: bool,
    num_passes: int,
    omega: float,
    bs: int,
    max_new: int,
    disable_thinking: bool,
    preds_jsonl: str,
    kv_dtype: str = "bf16",
    kv_reuse: str = "none",
) -> dict[str, Any]:
    t0 = time.time()
    dev = next(model.workspace_entry.parameters()).device if is_looped else next(model.parameters()).device
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    p_strs = [_format_chat(tok, item_messages_v2(it, suite), disable_thinking=disable_thinking) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(p_strs[i]))
    outs: list[str] = [""] * len(items)
    tok_lens: list[int] = [0] * len(items)

    done_cnt = 0
    for b0 in range(0, len(order), max(1, bs)):
        t_b = time.time()
        idxs = order[b0 : b0 + max(1, bs)]
        enc = tok(
            [p_strs[i] for i in idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2800,
            add_special_tokens=False,
        ).to(dev)
        in_len = int(enc["input_ids"].shape[1])
        if is_looped:
            if kv_dtype != "bf16" or kv_reuse != "none":
                from kv_v41_compress import generate_with_compressed_kv
                out_ids, _kv_stats = generate_with_compressed_kv(
                    model,
                    enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=max_new,
                    num_passes=num_passes,
                    loop_cd_omega=omega,
                    kv_dtype=kv_dtype,
                    kv_reuse_mode=kv_reuse,
                    use_cudagraph=True,
                    use_triton=True,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=pad_id,
                )
            else:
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
        else:
            out_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new,
                do_sample=False,
                use_cache=True,
                eos_token_id=tok.eos_token_id,
                pad_token_id=pad_id,
            )
        b_toks = 0
        for row_i, orig_i in enumerate(idxs):
            new_ids = out_ids[row_i, in_len:]
            nt_i = int((new_ids != pad_id).sum().item())
            tok_lens[orig_i] = nt_i
            b_toks += nt_i
            outs[orig_i] = tok.decode(new_ids, skip_special_tokens=True).strip()
        done_cnt += len(idxs)
        dt_b = max(1e-3, time.time() - t_b)
        print(
            f"  [lockbox-v2] {suite} {done_cnt:2d}/{len(items)} (+{b_toks}t in {dt_b:.1f}s = {b_toks/dt_b:.1f} tok/s)",
            flush=True,
        )
        del out_ids, enc
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    n_ok = 0
    trunc_n = 0
    by_sf: dict[str, list[int]] = {}
    with open(preds_jsonl, "w", encoding="utf-8") as pf:
        for it, raw, nt in zip(items, outs, tok_lens):
            ok, ak = grade_item_v2(it, suite, raw)
            n_ok += int(bool(ok))
            trunc_n += int(nt >= max_new - 2)
            sf = str(it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
            if sf not in by_sf:
                by_sf[sf] = [0, 0]
            by_sf[sf][0] += 1
            by_sf[sf][1] += int(bool(ok))
            pf.write(json.dumps({
                "id": it.get("id"),
                "suite": suite,
                "subfamily": sf,
                "correct": bool(ok),
                "ans_key": ak,
                "n_tokens": int(nt),
                "response": raw,
            }, ensure_ascii=False) + "\n")

    n = max(1, len(items))
    return {
        "suite": suite,
        "n": len(items),
        "ok": n_ok,
        "pass1": round(n_ok / n, 4),
        "avg_toks": round(sum(tok_lens) / n, 1),
        "trunc_rate": round(trunc_n / n, 4),
        "omega": float(omega) if is_looped else 0.0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "by_subfamily": {k: {"n": v[0], "ok": v[1], "pass1": round(v[1] / max(1, v[0]), 4)} for k, v in sorted(by_sf.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sealed Virgin Lockbox V2 Evaluator (seed=77777, 7 unsaturated suites)")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=None, help="Adapter path, or 'none' for base model")
    ap.add_argument("--loop-adapter", default=None, help="Optional LoopedQwen3 adapter dir")
    ap.add_argument("--num-passes", type=int, default=1)
    ap.add_argument("--loop-cd-omega", default="auto", help="Float or 'auto' (0.0 code / 0.15 non-code)")
    ap.add_argument("--suites", default=",".join(LOCKBOX_V2_SUITES))
    ap.add_argument("--n-per-suite", type=int, default=0, help="0 = full sealed suite (50-60/suite); >0 = deterministic prefix slice")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "lockbox_v2_77777"))
    ap.add_argument("--label", default="lockbox_v2_eval")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--kv-dtype", default="bf16", choices=["bf16", "int8", "int4", "fp4_e2m1"], help="Track V4.1-KV static cache precision")
    ap.add_argument("--kv-reuse", default="none", choices=["none", "coda", "fwd_coda", "all"], help="Track V4.1-KV CSA2 cross-pass reuse mode")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    use_loop = bool(args.loop_adapter) or (args.tiny_smoke and args.num_passes > 1)
    adapter_arg = None if (not args.adapter or str(args.adapter).lower() == "none") else args.adapter

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base_m = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=3072,
        )).eval()
        if use_loop:
            lcfg = LoopConfig(core_start=2, core_end=4, coda_lora_layers=1, entry_rank=4, mixer_rank=4, lora_rank=4, coda_lora_rank=4, num_passes=args.num_passes)
            model: Any = LoopedQwen3(base_m, cfg=lcfg).eval()
        else:
            model = base_m
        args.n_per_suite = 2
        args.bs = 2
        args.max_new = 16
        suites = ["aime_24_25", "olympiad_physics", "frontier_v2"]
    else:
        tm = "all-linear" if ("3.5" in args.base_model or "3_5" in args.base_model) else None
        with windows_nommap_safetensors():
            if adapter_arg is None:
                base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
            else:
                base_m, tok = load_native_model(
                    args.base_model, adapter_dir=adapter_arg, lora_r=16, load_in_4bit=True, target_modules=tm
                )
        if use_loop:
            cfg_p = os.path.join(args.loop_adapter, "loop_config.json") if args.loop_adapter else ""
            arch_str = json.load(open(cfg_p, encoding="utf-8")).get("arch", "") if (cfg_p and os.path.exists(cfg_p)) else ""
            if arch_str == "soft_boundary_pingpong":
                from soft_boundary_pingpong import wrap_with_soft_boundary_adapter
                model = wrap_with_soft_boundary_adapter(
                    base_m,
                    loop_adapter_dir=args.loop_adapter,
                    num_passes=args.num_passes,
                    loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
                )
            elif arch_str == "layer_walker_qwen3":
                from layer_walker_qwen3 import wrap_with_layer_walker_adapter
                model = wrap_with_layer_walker_adapter(
                    base_m,
                    loop_adapter_dir=args.loop_adapter,
                    num_passes=args.num_passes,
                    loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
                )
            elif arch_str == "multi_loop_qwen3":
                from multi_loop_qwen3 import wrap_with_multiloop_adapter
                model = wrap_with_multiloop_adapter(
                    base_m,
                    loop_adapter_dir=args.loop_adapter,
                    num_passes=args.num_passes,
                    loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
                )
            elif arch_str == "pingpong_looped_qwen3":
                from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
                model = wrap_with_pingpong_adapter(
                    base_m,
                    loop_adapter_dir=args.loop_adapter,
                    num_passes=args.num_passes,
                    loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
                )
            else:
                model = wrap_with_loop_adapter(
                    base_m,
                    loop_adapter_dir=args.loop_adapter,
                    num_passes=args.num_passes,
                    loop_cd_omega=resolve_loop_cd_omega(args.loop_cd_omega, is_code=False),
                )
        else:
            model = base_m
            if hasattr(model, "config"):
                model.config.use_cache = True
            if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
                model.base_model.config.use_cache = True
            if hasattr(model, "generation_config") and model.generation_config is not None:
                model.generation_config.do_sample = False
                model.generation_config.temperature = None
                model.generation_config.top_p = None
                model.generation_config.top_k = None

    model.eval()
    out_json = os.path.join(args.out_dir, f"{args.label}_summary.json")
    out_md = os.path.join(args.out_dir, f"{args.label}_REPORT.md")
    results: dict[str, Any] = {
        "label": args.label,
        "lockbox_version": "v2_77777",
        "base_model": "tiny_smoke" if args.tiny_smoke else args.base_model,
        "adapter": adapter_arg,
        "loop_adapter": args.loop_adapter,
        "num_passes": args.num_passes if use_loop else 1,
        "loop_cd_omega": str(args.loop_cd_omega) if use_loop else "0.0",
        "max_new": args.max_new,
        "kv_dtype": args.kv_dtype,
        "kv_reuse": args.kv_reuse,
        "suites": {},
    }
    if args.resume and os.path.exists(out_json):
        results["suites"].update(json.load(open(out_json, encoding="utf-8")).get("suites", {}))

    def _flush() -> None:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        lines = [
            f"# Sealed Virgin Lockbox V2 (`seed=77777`) Report: `{args.label}`",
            "",
            f"- **Model:** `{results['base_model']}` | **Adapter:** `{adapter_arg}` | **Loop:** `{args.loop_adapter}` (`T={results['num_passes']}`, `omega={results['loop_cd_omega']}`) | **max_new:** `{args.max_new}`",
            "",
            "| Suite | n | **pass@1** | Avg Toks | Trunc@Cap | Omega | Min |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        vals, ext_vals = [], []
        for s in suites:
            r = results["suites"].get(s)
            if not r:
                continue
            vals.append(float(r["pass1"]))
            if s in EXTERNAL_V2_SUITES:
                ext_vals.append(float(r["pass1"]))
            lines.append(
                f"| `{s}` | {r['n']} | **{100*r['pass1']:.1f}%** ({r['ok']}/{r['n']}) | {r['avg_toks']:.0f}t | "
                f"{100*r['trunc_rate']:.1f}% | {r['omega']:.2f} | {r['elapsed_min']} |"
            )
        if ext_vals:
            lines.append(f"| **External Suites Mean ({len(ext_vals)})** | — | **{100*sum(ext_vals)/len(ext_vals):.1f}%** | — | — | — | — |")
        if vals:
            lines.append(f"| **All Suites Macro Mean ({len(vals)})** | — | **{100*sum(vals)/len(vals):.1f}%** | — | — | — | — |")
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    for s in suites:
        if args.resume and s in results["suites"]:
            print(f"[lockbox-v2] Skipping completed suite: {s}", flush=True)
            continue
        items = by_suite[s]
        if args.n_per_suite > 0:
            items = items[: args.n_per_suite]
        omega_s = resolve_loop_cd_omega(args.loop_cd_omega, is_code=(s in CODE_V2_SUITES)) if use_loop else 0.0
        preds_p = os.path.join(args.out_dir, f"{args.label}_{s}_preds.jsonl")
        rep = evaluate_v2_suite(
            model=model, tok=tok, suite=s, items=items, is_looped=use_loop,
            num_passes=args.num_passes, omega=omega_s, bs=args.bs,
            max_new=args.max_new, disable_thinking=args.disable_thinking,
            preds_jsonl=preds_p,
            kv_dtype=args.kv_dtype,
            kv_reuse=args.kv_reuse,
        )
        results["suites"][s] = rep
        _flush()
        print(
            f"[lockbox-v2] {s:18s} (n={rep['n']:2d}, w={omega_s:.2f}): "
            f"pass@1={100*rep['pass1']:5.1f}% ({rep['ok']}/{rep['n']}) avg_toks={rep['avg_toks']:.1f} ({rep['elapsed_min']}m)",
            flush=True,
        )

    _flush()
    print(f"[lockbox-v2] Saved {out_md} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
