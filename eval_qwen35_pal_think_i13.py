"""Track I-13: Externalized Python/SymPy PAL (with 1-Shot Error Repair) + Native `<think>` Deep Probe
on `Qwen3.5-4B` (`math_l5 n=50` + `AIME 24/25 n=20`)!

Builds directly on Track I-12 (`results/intelligence/qwen35_deep_landing_i12.json`) and Track R-4b/Q35-PP:
  - **Part 1 — Fast CUDAGraph Standalone Python/SymPy PAL (`max_new=768t`, `bs=4`, + 1-shot stderr repair):**
    Runs on ALL `50` `math_l5` + ALL `20` `AIME 24/25` items in `~4–6 min`!
    Computes exact paired metrics (with McNemar p-values) for:
      1. Pure PAL (`<= 768t`) standalone pass@1 & execution rate,
      2. Zero-Oracle **CoT(`4,096t`)-Trunc -> PAL** cascade (fast low-cost production regime!),
      3. Zero-Oracle **CoT(`12,288t`)-Trunc -> PAL** cascade (maximum single-model accuracy!),
      4. Zero-Oracle **PAL-First -> CoT(`4k`/`12k`)** cascade,
      5. **CoT <-> PAL Agreement Precision** + **Oracle `Union(CoT 12k, PAL)`**!
  - **Part 2 — Native `<think>` Mode (`enable_thinking=True`) at `12,288t` Full-KV:**
    Tests up to `6` hardest remaining unsolved items (prioritizing still-truncated `AIME 24/25` and `math_l5`
    items that survived BOTH `12,288t` concise CoT AND Python/SymPy PAL!) to verify whether native `<think>`
    closes `</think>` cleanly and solves Olympiad problems once given `12,288t` instead of `4,096t`.

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_pal_think_i13.py \\
      --i12 results/intelligence/qwen35_deep_landing_i12.json \\
      --out results/intelligence/qwen35_pal_think_i13.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_autonomous_self_growth import _extract_code_block, run_python_repl_auto_print
from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, load_sealed_lockbox_v2
from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
from fast_qwen35_engine import generate_qwen35_cudagraph, load_fast_qwen35_marlin


def _pal_prompt(tok: Any, question: str, suite: str) -> str:
    if suite == "aime_24_25":
        fmt_hint = "Print ONLY the final integer answer (0 to 999) on the last line."
    else:
        fmt_hint = (
            "Print ONLY the exact final simplified answer on the last line "
            "(exact integer, reduced fraction `p/q`, or simplified SymPy/LaTeX expression — no extra words)."
        )
    msgs = [
        {
            "role": "system",
            "content": (
                "You are an expert competition mathematician and Python/SymPy programmer. "
                "Write a clean, fast, self-contained Python 3 script using `sympy`, `fractions`, `math`, or `itertools` "
                "to compute the exact answer to the problem. Avoid infinite loops or huge brute-force grids (>10^6). "
                + fmt_hint
            ),
        },
        {"role": "user", "content": str(question)},
    ]
    return _format_chat(tok, msgs, disable_thinking=True) + "```python\n"


def _pal_repair_prompt(tok: Any, question: str, bad_code: str, err_msg: str, suite: str) -> str:
    fmt_hint = (
        "Print ONLY the final integer answer (0 to 999) on the last line."
        if suite == "aime_24_25"
        else "Print ONLY the exact final simplified answer on the last line."
    )
    msgs = [
        {
            "role": "system",
            "content": (
                "Fix the Python 3 / SymPy script below so it runs cleanly within 5 seconds and solves the problem accurately. "
                + fmt_hint
            ),
        },
        {
            "role": "user",
            "content": (
                f"Problem:\n{question}\n\n"
                f"Previous script (failed):\n```python\n{bad_code[:1200]}\n```\n\n"
                f"Error / output:\n{err_msg[:400]}\n\n"
                "Write the corrected self-contained Python 3 script:"
            ),
        },
    ]
    return _format_chat(tok, msgs, disable_thinking=True) + "```python\n"


def _think_prompt(tok: Any, question: str, suite: str) -> str:
    sys_msg = (
        "Solve the AIME competition math problem carefully and put your final integer answer in \\boxed{...}."
        if suite == "aime_24_25"
        else "Solve the competition math problem carefully and put your final exact answer in \\boxed{...}."
    )
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": str(question)}]
    # Native <think> mode: disable_thinking=False!
    return _format_chat(tok, msgs, disable_thinking=False)


@torch.no_grad()
def _batch_gen_strings(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    max_new: int,
    bs: int,
    eos_list: list[int],
    label: str,
) -> list[tuple[str, int, bool]]:
    """Fast left-padded CUDAGraph generation returning `[(text, n_toks, hit_eos), ...]` in original order."""
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out_map: dict[int, tuple[str, int, bool]] = {}
    t0 = time.perf_counter()
    done = 0

    for s0 in range(0, len(order), int(bs)):
        idxs = order[s0 : s0 + int(bs)]
        b_prompts = [prompts[i] for i in idxs]
        enc = tok(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"]
        amask = enc["attention_mask"] if len(idxs) > 1 else None
        in_len = int(inp.shape[1])
        cap = in_len + int(max_new) + 32

        r = generate_qwen35_cudagraph(
            model,
            inp,
            attention_mask=amask,
            max_new_tokens=int(max_new),
            eos_token_id=eos_list,
            pad_token_id=int(tok.pad_token_id),
            max_cache_cap=cap,
        )
        seqs = r["sequences"].cpu()
        spd = float(r["decode_tok_s"])
        dec_s = float(r["decode_s"])
        del r
        gc.collect()
        torch.cuda.empty_cache()

        for bi, orig_i in enumerate(idxs):
            gen_ids = seqs[bi, in_len:].tolist()
            trimmed: list[int] = []
            hit_eos = False
            for tid in gen_ids:
                if tid in eos_list or tid == int(tok.pad_token_id):
                    hit_eos = True
                    break
                trimmed.append(tid)
            txt = tok.decode(trimmed, skip_special_tokens=True).strip()
            out_map[orig_i] = (txt, len(trimmed), hit_eos)
            done += 1

        el_m = (time.perf_counter() - t0) / 60.0
        print(
            f"  [{label:22s} {done:2d}/{len(prompts)}] batch_spd={spd:5.1f} agg tok/s ({dec_s:4.1f}s) | "
            f"el={el_m:.1f}m | vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )

    return [out_map[i] for i in range(len(prompts))]


def _exec_and_grade_pal(it: dict[str, Any], suite: str, raw_gen: str, timeout_s: float = 8.0) -> dict[str, Any]:
    code = _extract_code_block(raw_gen, prefilled=True)
    ok_exec, out_str = run_python_repl_auto_print(code, timeout_s=timeout_s)
    ans = out_str.splitlines()[-1].strip() if (ok_exec and out_str and out_str.strip()) else ""
    valid_exec = bool(ok_exec and ans and len(ans) <= 120 and ("Traceback" not in ans))
    ok_grade = False
    graded_key = ""
    if valid_exec:
        ok_grade, graded_key = grade_item_v2(it, suite, f"\\boxed{{{ans}}}")
        if not ok_grade:
            try:
                import re
                import sympy as sp
                gold = str(it.get("answer", it.get("gold", ""))).strip()
                g_clean = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", gold)
                g_clean = g_clean.replace("\\pi", "pi").replace("\\sqrt", "sqrt")
                if sp.simplify(sp.sympify(ans) - sp.sympify(g_clean)) == 0:
                    ok_grade = True
                    graded_key = f"sympy_eq:{ans}"
            except Exception:
                pass
    return {
        "valid_exec": valid_exec,
        "ok": bool(ok_grade),
        "ans": ans[:64],
        "graded_key": str(graded_key)[:64],
        "err_or_out": ("" if valid_exec else (out_str or "empty stdout"))[:300],
        "code": code[:1400],
    }


def _run_pal_suite(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    suite: str,
    *,
    max_new: int,
    repair_max_new: int,
    bs: int,
    eos_list: list[int],
    timeout_s: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompts1 = [_pal_prompt(tok, str(it["question"]), suite) for it in items]
    gens1 = _batch_gen_strings(model, tok, prompts1, max_new=max_new, bs=bs, eos_list=eos_list, label=f"PAL-1 {suite}")

    rows: list[dict[str, Any]] = []
    need_repair_idx: list[int] = []
    for i, (it, (txt, nt, hit_eos)) in enumerate(zip(items, gens1)):
        res1 = _exec_and_grade_pal(it, suite, txt, timeout_s=timeout_s)
        row = {
            "id": str(it["id"]),
            "toks_a1": nt,
            "toks_total": nt,
            "repaired": False,
            "a1_valid": res1["valid_exec"],
            "a1_ok": res1["ok"],
            "valid_exec": res1["valid_exec"],
            "ok": res1["ok"],
            "ans": res1["ans"],
            "graded_key": res1["graded_key"],
            "err": res1["err_or_out"],
            "code": res1["code"],
        }
        rows.append(row)
        if not res1["valid_exec"]:
            need_repair_idx.append(i)

    a1_exec = sum(1 for r in rows if r["a1_valid"])
    a1_ok = sum(1 for r in rows if r["a1_ok"])
    print(
        f"  [PAL-1 {suite}] exec={a1_exec}/{len(items)} ({100*a1_exec/len(items):.1f}%) | "
        f"pass@1={a1_ok}/{len(items)} ({100*a1_ok/len(items):.1f}%) | repairing {len(need_repair_idx)} failed scripts...",
        flush=True,
    )

    if need_repair_idx:
        rep_prompts = [
            _pal_repair_prompt(tok, str(items[i]["question"]), rows[i]["code"], rows[i]["err"], suite)
            for i in need_repair_idx
        ]
        gens2 = _batch_gen_strings(
            model, tok, rep_prompts, max_new=repair_max_new, bs=bs, eos_list=eos_list, label=f"PAL-2 {suite}"
        )
        for idx_r, (txt2, nt2, _) in zip(need_repair_idx, gens2):
            res2 = _exec_and_grade_pal(items[idx_r], suite, txt2, timeout_s=timeout_s)
            rows[idx_r]["repaired"] = True
            rows[idx_r]["toks_total"] += nt2
            if res2["valid_exec"]:
                rows[idx_r]["valid_exec"] = True
                rows[idx_r]["ok"] = res2["ok"]
                rows[idx_r]["ans"] = res2["ans"]
                rows[idx_r]["graded_key"] = res2["graded_key"]
                rows[idx_r]["err"] = ""
                rows[idx_r]["code"] = res2["code"]

    fin_exec = sum(1 for r in rows if r["valid_exec"])
    fin_ok = sum(1 for r in rows if r["ok"])
    avg_toks = round(sum(r["toks_total"] for r in rows) / max(1, len(rows)), 1)
    print(
        f"  ==> [PAL+Repair {suite}] exec={fin_exec}/{len(items)} ({100*fin_exec/len(items):.1f}%) | "
        f"pass@1={fin_ok}/{len(items)} ({100*fin_ok/len(items):.1f}%) | exec_prec={100*fin_ok/max(1,fin_exec):.1f}% | avg_t={avg_toks}",
        flush=True,
    )
    return {
        "n": len(items),
        "a1_exec": a1_exec,
        "a1_ok": a1_ok,
        "a1_pass1": round(a1_ok / len(items), 4),
        "exec_n": fin_exec,
        "ok": fin_ok,
        "pass1": round(fin_ok / len(items), 4),
        "exec_prec": round(fin_ok / max(1, fin_exec), 4),
        "avg_toks": avg_toks,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "rows": rows,
        "by_id": {r["id"]: r for r in rows},
    }


def _combine_cot_and_pal(
    cot_map: dict[str, dict[str, Any]],
    pal_by_id: dict[str, dict[str, Any]],
    ids: list[str],
    *,
    cot_label: str,
) -> dict[str, Any]:
    n = len(ids)
    cot_ok = sum(1 for i in ids if cot_map[i]["ok"])
    pal_ok = sum(1 for i in ids if pal_by_id[i]["ok"])
    union_ok = sum(1 for i in ids if cot_map[i]["ok"] or pal_by_id[i]["ok"])

    # 1. Zero-Oracle CoT-Trunc -> PAL Fallback (only uses PAL when CoT truncated!)
    c2p_ok = 0
    c2p_trig = 0
    c2p_w = 0
    c2p_l = 0
    for i in ids:
        if cot_map[i]["trunc"]:
            c2p_trig += 1
            pred_ok = pal_by_id[i]["ok"] if pal_by_id[i]["valid_exec"] else cot_map[i]["ok"]
        else:
            pred_ok = cot_map[i]["ok"]
        c2p_ok += int(pred_ok)
        if pred_ok and not cot_map[i]["ok"]:
            c2p_w += 1
        elif cot_map[i]["ok"] and not pred_ok:
            c2p_l += 1

    # 2. Zero-Oracle PAL-First -> CoT Fallback (run cheap ~400t PAL first; escalate to CoT only if PAL fails to execute!)
    p2c_ok = 0
    p2c_esc = 0
    for i in ids:
        if pal_by_id[i]["valid_exec"]:
            p2c_ok += int(pal_by_id[i]["ok"])
        else:
            p2c_esc += 1
            p2c_ok += int(cot_map[i]["ok"])

    # 3. Finished CoT vs PAL complementarity
    both_ok = sum(1 for i in ids if cot_map[i]["ok"] and pal_by_id[i]["ok"])
    cot_only = sum(1 for i in ids if cot_map[i]["ok"] and not pal_by_id[i]["ok"])
    pal_only = sum(1 for i in ids if pal_by_id[i]["ok"] and not cot_map[i]["ok"])

    return {
        "cot_label": cot_label,
        "n": n,
        "cot_ok": cot_ok,
        "cot_pass1": round(cot_ok / n, 4),
        "pal_ok": pal_ok,
        "pal_pass1": round(pal_ok / n, 4),
        "cot_trunc_to_pal_triggers": c2p_trig,
        "cot_trunc_to_pal_ok": c2p_ok,
        "cot_trunc_to_pal_pass1": round(c2p_ok / n, 4),
        "cot_trunc_to_pal_wins": c2p_w,
        "cot_trunc_to_pal_losses": c2p_l,
        "cot_trunc_to_pal_mcnemar_p": round(_exact_mcnemar_p(c2p_w, c2p_l), 4),
        "pal_first_escalations": p2c_esc,
        "pal_first_to_cot_ok": p2c_ok,
        "pal_first_to_cot_pass1": round(p2c_ok / n, 4),
        "both_ok": both_ok,
        "cot_only": cot_only,
        "pal_only": pal_only,
        "oracle_union_ok": union_ok,
        "oracle_union_pass1": round(union_ok / n, 4),
    }


def _save_json(path: str, obj: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--i12", default="results/intelligence/qwen35_deep_landing_i12.json")
    ap.add_argument("--i11", default="results/intelligence/qwen35_4096_o1_intelligence_i11.json")
    ap.add_argument("--pal-max-new", type=int, default=768)
    ap.add_argument("--repair-max-new", type=int, default=512)
    ap.add_argument("--think-max-new", type=int, default=12288)
    ap.add_argument("--think-cap", type=int, default=6)
    ap.add_argument("--bs-pal", type=int, default=4)
    ap.add_argument("--bs-think", type=int, default=3)
    ap.add_argument("--out", default="results/intelligence/qwen35_pal_think_i13.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    with open(os.path.join(ROOT, args.i12), "r", encoding="utf-8") as f:
        d_i12 = json.load(f)
    with open(os.path.join(ROOT, args.i11), "r", encoding="utf-8") as f:
        d_i11 = json.load(f)

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    eos_list = _get_eos_list(tok)

    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs_pal = int(args.bs_pal) if left_pad_ok else 1
    bs_think = int(args.bs_think) if left_pad_ok else 1

    by_suite = load_sealed_lockbox_v2()
    math_items = by_suite["math_l5"][:50]
    aime_items = by_suite["aime_24_25"][:20]

    out_obj: dict[str, Any] = {
        "benchmark": "Track I-13: Qwen3.5-4B Standalone Python/SymPy PAL (+1-Shot Repair) & Native <think> 12k Probe",
        "left_pad_cudagraph_parity": left_pad_ok,
    }

    # =========================================================================
    # Part 1: Full Standalone Python/SymPy PAL on math_l5 (n=50) & AIME 24/25 (n=20)
    # =========================================================================
    print(f"\n=== [Part 1a: Qwen3.5-4B PAL (+Repair) on math_l5 n=50 (max_new={args.pal_max_new}t, bs={bs_pal})] ===", flush=True)
    pal_math = _run_pal_suite(
        model, tok, math_items, "math_l5",
        max_new=int(args.pal_max_new), repair_max_new=int(args.repair_max_new),
        bs=bs_pal, eos_list=eos_list, timeout_s=8.0,
    )
    print(f"\n=== [Part 1b: Qwen3.5-4B PAL (+Repair) on AIME 24/25 n=20 (max_new={args.pal_max_new}t, bs={bs_pal})] ===", flush=True)
    pal_aime = _run_pal_suite(
        model, tok, aime_items, "aime_24_25",
        max_new=int(args.pal_max_new), repair_max_new=int(args.repair_max_new),
        bs=bs_pal, eos_list=eos_list, timeout_s=8.0,
    )

    # Reconstruct 4,096t math_l5 map from I-11 + dedup-boxed 12k maps from Track I-12 Law #21 audit
    m4k_trunc_ids = {str(r["id"]) for r in d_i11["math_l5_n50_4096t"]["full_kv_OL"]["truncated_rows"] if r["trunc"]}
    m4k_per = d_i11["math_l5_n50_4096t"]["full_kv_OL"]["per_id_50"]
    math_4k_map = {str(it["id"]): {"ok": bool(m4k_per[str(it["id"])]), "trunc": (str(it["id"]) in m4k_trunc_ids)} for it in math_items}
    law21 = d_i12.get("law21_post_box_eos_collapse_audit", {})
    math_12k_map = law21.get("math_l5", {}).get("per_id_dedup", d_i12["math_l5_n50"]["per_id_50"])
    aime_12k_map = law21.get("aime_24_25", {}).get("per_id_dedup", d_i12["aime_24_25_n20"]["per_id_20"])

    cascades = {
        "math_l5_4k_cot_plus_pal": _combine_cot_and_pal(
            math_4k_map, pal_math["by_id"], [str(it["id"]) for it in math_items], cot_label="Qwen3.5 CoT 4,096t"
        ),
        "math_l5_12k_dedup_cot_plus_pal": _combine_cot_and_pal(
            math_12k_map, pal_math["by_id"], [str(it["id"]) for it in math_items], cot_label="Qwen3.5 CoT 12k (Law21-dedup)"
        ),
        "aime_12k_dedup_cot_plus_pal": _combine_cot_and_pal(
            aime_12k_map, pal_aime["by_id"], [str(it["id"]) for it in aime_items], cot_label="Qwen3.5 CoT 12k (Law21-dedup)"
        ),
    }

    out_obj["pal_math_l5_n50"] = {k: v for k, v in pal_math.items() if k != "by_id"}
    out_obj["pal_aime_24_25_n20"] = {k: v for k, v in pal_aime.items() if k != "by_id"}
    out_obj["cot_pal_cascades"] = cascades
    _save_json(args.out, out_obj)

    print("\n=== [Part 1 Summary: Zero-Oracle CoT + PAL Cascades] ===", flush=True)
    for k, v in cascades.items():
        print(
            f"  {k:26s}: CoT={100*v['cot_pass1']:.1f}% | PAL={100*v['pal_pass1']:.1f}% | "
            f"Zero-Oracle CoT-Trunc->PAL={100*v['cot_trunc_to_pal_pass1']:.1f}% (+{v['cot_trunc_to_pal_wins']}/-{v['cot_trunc_to_pal_losses']}, p={v['cot_trunc_to_pal_mcnemar_p']}) | "
            f"PAL-First->CoT={100*v['pal_first_to_cot_pass1']:.1f}% | Oracle Union={100*v['oracle_union_pass1']:.1f}%",
            flush=True,
        )

    # =========================================================================
    # Part 2: Native <think> Mode (`enable_thinking=True`) @ 12,288t on Hardest Still-Truncated Items!
    # =========================================================================
    hard_targets: list[tuple[str, dict[str, Any]]] = []
    # Prioritize still-truncated items that PAL ALSO failed to solve (true zero-oracle escalation targets!)
    for it in math_items:
        iid = str(it["id"])
        if math_12k_map[iid]["trunc"] and not pal_math["by_id"][iid]["ok"]:
            hard_targets.append(("math_l5", it))
    for it in aime_items:
        iid = str(it["id"])
        if aime_12k_map[iid]["trunc"] and not pal_aime["by_id"][iid]["ok"]:
            hard_targets.append(("aime_24_25", it))
    # Cap to args.think_cap to keep GPU budget crisp (~15-25 min max)
    hard_targets = hard_targets[: int(args.think_cap)]

    think_rows: list[dict[str, Any]] = []
    if hard_targets:
        print(f"\n=== [Part 2: Native <think> 12,288t Probe on {len(hard_targets)} Hardest CoT-Trunc+PAL-Miss Items (bs={bs_think})] ===", flush=True)
        t_th = time.perf_counter()
        th_prompts = [_think_prompt(tok, str(it["question"]), sw) for sw, it in hard_targets]
        th_gens = _batch_gen_strings(
            model, tok, th_prompts, max_new=int(args.think_max_new), bs=bs_think, eos_list=eos_list, label="Native <think> 12k"
        )
        th_ok = 0
        th_closed = 0
        for (sw, it), (txt, nt, hit_eos) in zip(hard_targets, th_gens):
            closed = "</think>" in txt
            tr = (not hit_eos) and (nt >= int(args.think_max_new) - 2)
            ok, ans = grade_item_v2(it, sw, txt)
            th_ok += int(ok)
            th_closed += int(closed)
            think_rows.append({
                "suite": sw, "id": str(it["id"]), "ok": bool(ok), "ans": str(ans)[:48],
                "toks": nt, "closed_think": bool(closed), "trunc": bool(tr),
                "tail_text": txt[-1000:] if len(txt) > 1000 else txt,
            })
        out_obj["native_think_12k_probe"] = {
            "n_tested": len(hard_targets),
            "closed_think_n": th_closed,
            "rescued_ok": th_ok,
            "elapsed_min": round((time.perf_counter() - t_th) / 60.0, 2),
            "rows": think_rows,
        }
        print(
            f"  ==> [Part 2 DONE] Native <think> @ {args.think_max_new}t: closed </think>={th_closed}/{len(hard_targets)} | "
            f"rescued={th_ok}/{len(hard_targets)}!",
            flush=True,
        )
    else:
        out_obj["native_think_12k_probe"] = {"n_tested": 0, "note": "Zero remaining CoT-truncated + PAL-missed items!"}

    out_obj["peak_vram_mb"] = _peak_vram_mb()
    out_obj["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    _save_json(args.out, out_obj)
    print(f"\n[Track I-13] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Elapsed={out_obj['elapsed_s']}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
