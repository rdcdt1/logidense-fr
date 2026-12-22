"""Track I-14: Shattering Law #21 & Law #22 on `Qwen3.5-4B` via Official Sampling (`T=0.6, top_p=0.95, top_k=20,
presence_penalty=1.2`) + Law #21 `\\boxed{}`-Repeat Early-Stop + CoT-Guided Stage-2 Python Verification!

Scientific Hypothesis (Directly Testing Causal Mechanism of Law #21 & Law #22):
  - In Track I-12 & Track I-13, greedy decoding (`T=0.0, presence_penalty=0.0`) caused:
      * **Law #21:** `14/25` long `disable_thinking=True` traces looped `\\boxed{ANS}` `53–109x`.
      * **Law #22:** `6/6 (100%)` native `<think>` traces at `12,288t` got trapped in cyclical self-repetition
        loops and closed `</think>` on `0/6 (0.0%)`.
  - Track I-14 tests whether **official Qwen3.5 thinking sampling (`T=0.6, top_p=0.95, top_k=20, presence_penalty=1.2`)**
    + **zero-oracle `\\boxed{}`-repeat early-stop** breaks greedy repetition collapse and shatters our all-time
    4B single-model ceilings (`82.0%` `math_l5`, `50.0%` `AIME 24/25`)!

Structure:
  - **Part 1 — CoT-Guided Stage-2 Python/SymPy Verification (`max_new=768t` + 1-shot repair, `bs=4`, ~3 min):**
    Runs on ALL `10` unsolved `math_l5` + ALL `12` unsolved `AIME 24/25` items from Track I-12 (feeding cleaned
    Stage-1 CoT drafts — stripped of `\\boxed{}` loop noise — directly into Python/SymPy verification, contrasting
    with Track I-13's blind PAL!).
  - **Part 2a — Controlled Law #22 A/B (`exact 6 items` that closed `0/6` under greedy `<think>` in Track I-13):**
    Tests sampled Native `<think>` (`T=0.6, top_p=0.95, top_k=20, presence_penalty=1.2, max_new=12,288t`).
  - **Part 2b — All Remaining Unsolved `AIME 24/25` Items (`7` more items -> full `n=20` coverage!):**
    Measures full `AIME 24/25` ceiling (both Zero-Oracle Truncation-Escalated and full sampled `<think>` rescue!).
  - **Part 2c — All Remaining Unsolved `math_l5` Items (`9` more items -> full `n=50` coverage!):**
    Measures full `math_l5` ceiling (targeting `> 82.0%` all-time 4B record!).

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_sampling_breakthrough_i14.py \\
      --out results/intelligence/qwen35_sampling_breakthrough_i14.json
"""
from __future__ import annotations

import argparse
import gc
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

from eval_autonomous_self_growth import _extract_code_block, run_python_repl_auto_print
from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, load_sealed_lockbox_v2
from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
from eval_qwen35_pal_think_i13 import _exec_and_grade_pal, _pal_repair_prompt, _think_prompt
from fast_qwen35_engine import generate_qwen35_cudagraph, load_fast_qwen35_marlin


def _strip_boxed_loop_noise(text: str) -> str:
    """Remove trailing repeated `\\boxed{...}` spam so Stage-2 Python sees actual mathematical reasoning."""
    cleaned = re.sub(r"(\\boxed\{[^{}]*\}\s*){3,}.*$", "", text, flags=re.DOTALL).strip()
    return cleaned[-900:] if len(cleaned) > 900 else cleaned


def _extract_closed_boxes(text: str) -> list[str]:
    res: list[str] = []
    i = 0
    while True:
        idx = text.find("\\boxed{", i)
        if idx == -1:
            break
        depth = 0
        j = idx + 7
        start = j
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    res.append(text[start:j].strip())
                    break
                depth -= 1
            j += 1
        i = idx + 7
    return res


def _grade_robust(it: dict[str, Any], suite: str, text: str) -> tuple[bool, str]:
    """Grade full output with Law #21 closed-box fallback + exact SymPy equivalence."""
    ok, ans = grade_item_v2(it, suite, text)
    if ok:
        return True, str(ans)
    boxes = _extract_closed_boxes(text)
    if boxes:
        last_box = boxes[-1]
        ok2, ans2 = grade_item_v2(it, suite, f"\\boxed{{{last_box}}}")
        if ok2:
            return True, str(ans2)
        try:
            import sympy as sp
            gold = str(it.get("answer", it.get("gold", ""))).strip().replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
            g_clean = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", gold)
            g_clean = g_clean.replace("\\pi", "pi").replace("\\sqrt", "sqrt")
            b_clean = last_box.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
            b_clean = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", b_clean)
            b_clean = b_clean.replace("\\pi", "pi").replace("\\sqrt", "sqrt")
            if sp.simplify(sp.sympify(b_clean) - sp.sympify(g_clean)) == 0:
                return True, f"sympy_eq:{last_box}"
        except Exception:
            pass
        return False, last_box
    return False, str(ans)


def _guided_pal_prompt(tok: Any, question: str, draft_cot: str, suite: str) -> str:
    fmt_hint = (
        "Print ONLY the final integer answer (0 to 999) on the last line."
        if suite == "aime_24_25"
        else "Print ONLY the exact final simplified answer on the last line (integer, reduced fraction p/q, or exact SymPy expr)."
    )
    hint_block = f"\n\nDraft reasoning excerpt (may contain arithmetic or setup errors — verify independently in Python!):\n{draft_cot}" if draft_cot else ""
    msgs = [
        {
            "role": "system",
            "content": (
                "You are an expert competition mathematician and Python/SymPy programmer. "
                "Write a concise, fast, self-contained Python 3 script using `sympy`/`fractions`/`math`/`itertools` "
                "to independently verify and compute the exact answer. " + fmt_hint
            ),
        },
        {"role": "user", "content": f"Problem:\n{question}{hint_block}"},
    ]
    return _format_chat(tok, msgs, disable_thinking=True) + "```python\n"


@torch.no_grad()
def _batch_gen_flex(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    max_new: int,
    bs: int,
    eos_list: list[int],
    label: str,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
    seed: int = 42,
    stop_on_boxed_repeat: int = 0,
) -> list[tuple[str, int, bool]]:
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out_map: dict[int, tuple[str, int, bool]] = {}
    t0 = time.perf_counter()
    done = 0

    for b_idx, s0 in enumerate(range(0, len(order), int(bs))):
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
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            presence_penalty=float(presence_penalty),
            seed=int(seed) + b_idx * 1009,
            stop_on_boxed_repeat=int(stop_on_boxed_repeat),
            tokenizer=(tok if int(stop_on_boxed_repeat) > 0 else None),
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
            f"  [{label:24s} {done:2d}/{len(prompts)}] spd={spd:5.1f} agg tok/s ({dec_s:5.1f}s) | "
            f"el={el_m:.1f}m | vram={_peak_vram_mb():.0f}MB",
            flush=True,
        )

    return [out_map[i] for i in range(len(prompts))]


def _save_json(path: str, obj: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--i12", default="results/intelligence/qwen35_deep_landing_i12.json")
    ap.add_argument("--i13", default="results/intelligence/qwen35_pal_think_i13.json")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=1.2)
    ap.add_argument("--think-max-new", type=int, default=12288)
    ap.add_argument("--bs-pal", type=int, default=4)
    ap.add_argument("--bs-think", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/intelligence/qwen35_sampling_breakthrough_i14.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    with open(os.path.join(ROOT, args.i12), "r", encoding="utf-8") as f:
        d_i12 = json.load(f)
    with open(os.path.join(ROOT, args.i13), "r", encoding="utf-8") as f:
        d_i13 = json.load(f)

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
    math_by_id = {str(it["id"]): it for it in math_items}
    aime_by_id = {str(it["id"]): it for it in aime_items}

    law21 = d_i12["law21_post_box_eos_collapse_audit"]
    math_base_map = law21["math_l5"]["per_id_dedup"]
    aime_base_map = law21["aime_24_25"]["per_id_dedup"]

    # Collect cleaned draft excerpts from Track I-12 landed_rows where available
    draft_by_id: dict[str, str] = {}
    for r in d_i12["math_l5_n50"]["landed_rows"] + d_i12["aime_24_25_n20"]["landed_rows"]:
        draft_by_id[str(r["id"])] = _strip_boxed_loop_noise(str(r.get("tail_text", "")))

    unsolved_math = [it for it in math_items if not math_base_map[str(it["id"])]["ok"]]
    unsolved_aime = [it for it in aime_items if not aime_base_map[str(it["id"])]["ok"]]
    print(
        f"\n[Track I-14] Starting baselines (Law #21 dedup): math_l5={50-len(unsolved_math)}/50 ({2*(50-len(unsolved_math)):.1f}%), "
        f"AIME={20-len(unsolved_aime)}/20 ({5*(20-len(unsolved_aime)):.1f}%) | "
        f"Unsolved targets: {len(unsolved_math)} math_l5 + {len(unsolved_aime)} AIME!",
        flush=True,
    )

    out_obj: dict[str, Any] = {
        "benchmark": "Track I-14: Breaking Law #21 & Law #22 via Official Sampling (T=0.6, top_p=0.95, top_k=20, presence_penalty=1.2) + CoT-Guided PAL",
        "sampling_cfg": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
            "stop_on_boxed_repeat": 2,
            "seed": args.seed,
        },
        "left_pad_cudagraph_parity": left_pad_ok,
    }

    # =========================================================================
    # Part 1: CoT-Guided Stage-2 Python/SymPy Verification on ALL 10 math_l5 + 12 AIME Unsolved!
    # =========================================================================
    guided_targets = [("math_l5", it) for it in unsolved_math] + [("aime_24_25", it) for it in unsolved_aime]
    print(f"\n=== [Part 1: CoT-Guided Stage-2 Python Verification on {len(guided_targets)} Unsolved Items (bs={bs_pal})] ===", flush=True)
    t_p1 = time.perf_counter()
    g_prompts = [_guided_pal_prompt(tok, str(it["question"]), draft_by_id.get(str(it["id"]), ""), sw) for sw, it in guided_targets]
    g_gens1 = _batch_gen_flex(model, tok, g_prompts, max_new=768, bs=bs_pal, eos_list=eos_list, label="Guided-PAL-1")

    g_rows: list[dict[str, Any]] = []
    need_rep: list[int] = []
    for i, ((sw, it), (txt, nt, _)) in enumerate(zip(guided_targets, g_gens1)):
        res1 = _exec_and_grade_pal(it, sw, txt, timeout_s=8.0)
        row = {
            "suite": sw, "id": str(it["id"]), "was_true_trunc": bool((math_base_map if sw == "math_l5" else aime_base_map)[str(it["id"])]["trunc"]),
            "toks_total": nt, "repaired": False, "valid_exec": res1["valid_exec"],
            "ok": res1["ok"], "ans": res1["ans"], "err": res1["err_or_out"], "code": res1["code"],
        }
        g_rows.append(row)
        if not res1["valid_exec"]:
            need_rep.append(i)

    if need_rep:
        rep_p = [_pal_repair_prompt(tok, str(guided_targets[i][1]["question"]), g_rows[i]["code"], g_rows[i]["err"], guided_targets[i][0]) for i in need_rep]
        g_gens2 = _batch_gen_flex(model, tok, rep_p, max_new=512, bs=bs_pal, eos_list=eos_list, label="Guided-PAL-2")
        for idx_r, (txt2, nt2, _) in zip(need_rep, g_gens2):
            sw, it = guided_targets[idx_r]
            res2 = _exec_and_grade_pal(it, sw, txt2, timeout_s=8.0)
            g_rows[idx_r]["repaired"] = True
            g_rows[idx_r]["toks_total"] += nt2
            if res2["valid_exec"]:
                g_rows[idx_r]["valid_exec"] = True
                g_rows[idx_r]["ok"] = res2["ok"]
                g_rows[idx_r]["ans"] = res2["ans"]
                g_rows[idx_r]["err"] = ""
                g_rows[idx_r]["code"] = res2["code"]

    g_math_ok = [r["id"] for r in g_rows if r["suite"] == "math_l5" and r["ok"]]
    g_aime_ok = [r["id"] for r in g_rows if r["suite"] == "aime_24_25" and r["ok"]]
    g_math_trunc_ok = [r["id"] for r in g_rows if r["suite"] == "math_l5" and r["ok"] and r["was_true_trunc"]]
    g_aime_trunc_ok = [r["id"] for r in g_rows if r["suite"] == "aime_24_25" and r["ok"] and r["was_true_trunc"]]
    out_obj["part1_cot_guided_pal"] = {
        "n_math_tested": len(unsolved_math),
        "math_rescued": len(g_math_ok),
        "math_rescued_ids": g_math_ok,
        "math_trunc_only_rescued": len(g_math_trunc_ok),
        "n_aime_tested": len(unsolved_aime),
        "aime_rescued": len(g_aime_ok),
        "aime_rescued_ids": g_aime_ok,
        "aime_trunc_only_rescued": len(g_aime_trunc_ok),
        "elapsed_min": round((time.perf_counter() - t_p1) / 60.0, 2),
        "rows": g_rows,
    }
    print(
        f"  ==> [Part 1 DONE] CoT-Guided PAL rescued: math_l5=+{len(g_math_ok)}/{len(unsolved_math)} {g_math_ok} "
        f"| AIME=+{len(g_aime_ok)}/{len(unsolved_aime)} {g_aime_ok}!",
        flush=True,
    )
    _save_json(args.out, out_obj)

    # =========================================================================
    # Part 2: Sampled Native <think> (`T=0.6, top_p=0.95, top_k=20, presence_penalty=1.2`) @ 12,288t!
    # Ordered so exact Track I-13 6-item Law #22 A/B runs FIRST, then remaining AIME, then remaining math_l5!
    # =========================================================================
    i13_6_ids = [(r["suite"], str(r["id"])) for r in d_i13["native_think_12k_probe"]["rows"]]
    i13_6_set = set(i13_6_ids)

    part2a_targets = [(sw, math_by_id[iid] if sw == "math_l5" else aime_by_id[iid]) for sw, iid in i13_6_ids]
    part2b_targets = [("aime_24_25", it) for it in unsolved_aime if ("aime_24_25", str(it["id"])) not in i13_6_set]
    part2c_targets = [("math_l5", it) for it in unsolved_math if ("math_l5", str(it["id"])) not in i13_6_set]

    def _run_think_group(group_targets: list[tuple[str, dict[str, Any]]], tag: str) -> dict[str, Any]:
        if not group_targets:
            return {"n": 0, "closed_think": 0, "ok": 0, "rows": []}
        t_g = time.perf_counter()
        prompts = [_think_prompt(tok, str(it["question"]), sw) for sw, it in group_targets]
        gens = _batch_gen_flex(
            model, tok, prompts,
            max_new=int(args.think_max_new),
            bs=bs_think,
            eos_list=eos_list,
            label=tag,
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            top_k=int(args.top_k),
            presence_penalty=float(args.presence_penalty),
            seed=int(args.seed),
            stop_on_boxed_repeat=2,
        )
        rows_out: list[dict[str, Any]] = []
        n_closed = 0
        n_ok = 0
        n_tr = 0
        for (sw, it), (txt, nt, hit_eos) in zip(group_targets, gens):
            closed = "</think>" in txt
            tr = (not hit_eos) and (nt >= int(args.think_max_new) - 2)
            # Grade post-</think> cleanly if closed, else full text
            grade_src = txt.split("</think>", 1)[1] if closed else txt
            ok, ans = _grade_robust(it, sw, grade_src)
            n_closed += int(closed)
            n_ok += int(ok)
            n_tr += int(tr)
            rows_out.append({
                "suite": sw, "id": str(it["id"]), "ok": bool(ok), "ans": str(ans)[:48],
                "gold": str(it.get("answer", it.get("gold", "")))[:48],
                "toks": nt, "closed_think": bool(closed), "trunc": bool(tr), "hit_eos": bool(hit_eos),
                "was_true_trunc_in_i12": bool((math_base_map if sw == "math_l5" else aime_base_map)[str(it["id"])]["trunc"]),
                "tail_text": txt[-1000:] if len(txt) > 1000 else txt,
            })
        print(
            f"  ==> [{tag} DONE] closed </think>={n_closed}/{len(group_targets)} ({100*n_closed/len(group_targets):.1f}%) | "
            f"RESCUED={n_ok}/{len(group_targets)} ({100*n_ok/len(group_targets):.1f}%) | trunc={n_tr}/{len(group_targets)}",
            flush=True,
        )
        return {
            "n": len(group_targets),
            "closed_think": n_closed,
            "closed_rate": round(n_closed / len(group_targets), 4),
            "ok": n_ok,
            "rescue_rate": round(n_ok / len(group_targets), 4),
            "trunc": n_tr,
            "elapsed_min": round((time.perf_counter() - t_g) / 60.0, 2),
            "rows": rows_out,
        }

    print(f"\n=== [Part 2a: Controlled Law #22 A/B — Exact 6 Greedy-0/6 Items under Sampled <think> (bs={bs_think})] ===", flush=True)
    res_2a = _run_think_group(part2a_targets, "Think-2a Law22-AB")
    out_obj["part2a_law22_controlled_ab_6"] = {
        "greedy_i13_closed": 0,
        "greedy_i13_ok": 0,
        "sampled_i14_closed": res_2a["closed_think"],
        "sampled_i14_ok": res_2a["ok"],
        "closed_mcnemar_p": round(_exact_mcnemar_p(res_2a["closed_think"], 0), 4),
        "ok_mcnemar_p": round(_exact_mcnemar_p(res_2a["ok"], 0), 4),
        **res_2a,
    }
    _save_json(args.out, out_obj)

    print(f"\n=== [Part 2b: Remaining {len(part2b_targets)} Unsolved AIME 24/25 Items under Sampled <think> (bs={bs_think})] ===", flush=True)
    res_2b = _run_think_group(part2b_targets, "Think-2b AIME-Rem")
    out_obj["part2b_aime_remaining"] = res_2b
    _save_json(args.out, out_obj)

    print(f"\n=== [Part 2c: Remaining {len(part2c_targets)} Unsolved math_l5 Items under Sampled <think> (bs={bs_think})] ===", flush=True)
    res_2c = _run_think_group(part2c_targets, "Think-2c Math-Rem")
    out_obj["part2c_math_remaining"] = res_2c

    # =========================================================================
    # Final Combined Single-Model Qwen3.5-4B Ceiling Audit (Zero-Oracle vs Oracle!)
    # =========================================================================
    all_think_by_id = {r["id"]: r for r in (res_2a["rows"] + res_2b["rows"] + res_2c["rows"])}
    all_gpal_by_id = {r["id"]: r for r in g_rows}

    summary = {}
    for sw, items, bmap in [("math_l5", math_items, math_base_map), ("aime_24_25", aime_items, aime_base_map)]:
        n = len(items)
        base_ok = sum(1 for it in items if bmap[str(it["id"])]["ok"])
        # Zero-Oracle Trunc-Escalated: run concise CoT (+Law #21 dedup); ONLY if still true-truncated, run Sampled <think>!
        zo_trunc_think_ok = 0
        zo_trunc_triggers = 0
        # Full Complementarity Union(Concise CoT, Sampled <think>) & Union(Concise CoT, Sampled <think>, Guided PAL)
        u_cot_think = 0
        u_all3 = 0
        for it in items:
            iid = str(it["id"])
            c_ok = bool(bmap[iid]["ok"])
            c_tr = bool(bmap[iid]["trunc"])
            t_ok = bool(all_think_by_id[iid]["ok"]) if iid in all_think_by_id else False
            p_ok = bool(all_gpal_by_id[iid]["ok"]) if iid in all_gpal_by_id else False
            if c_tr:
                zo_trunc_triggers += 1
                zo_trunc_think_ok += int(t_ok)
            else:
                zo_trunc_think_ok += int(c_ok)
            u_cot_think += int(c_ok or t_ok)
            u_all3 += int(c_ok or t_ok or p_ok)
        summary[sw] = {
            "n": n,
            "base_concise_dedup_ok": base_ok,
            "base_concise_dedup_pass1": round(base_ok / n, 4),
            "zero_oracle_trunc_to_sampled_think_triggers": zo_trunc_triggers,
            "zero_oracle_trunc_to_sampled_think_ok": zo_trunc_think_ok,
            "zero_oracle_trunc_to_sampled_think_pass1": round(zo_trunc_think_ok / n, 4),
            "union_concise_plus_sampled_think_ok": u_cot_think,
            "union_concise_plus_sampled_think_pass1": round(u_cot_think / n, 4),
            "union_concise_think_gpal_ok": u_all3,
            "union_concise_think_gpal_pass1": round(u_all3 / n, 4),
        }

    out_obj["final_single_model_ceiling_summary"] = summary
    out_obj["peak_vram_mb"] = _peak_vram_mb()
    out_obj["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    _save_json(args.out, out_obj)

    print("\n=== [TRACK I-14 FINAL SINGLE-MODEL QWEN3.5-4B SUMMARY] ===", flush=True)
    for sw, s in summary.items():
        print(
            f"  {sw:12s}: Concise-Dedup={100*s['base_concise_dedup_pass1']:.1f}% ({s['base_concise_dedup_ok']}/{s['n']}) | "
            f"Zero-Oracle Trunc->Sampled<think>={100*s['zero_oracle_trunc_to_sampled_think_pass1']:.1f}% ({s['zero_oracle_trunc_to_sampled_think_ok']}/{s['n']}, trig={s['zero_oracle_trunc_to_sampled_think_triggers']}) | "
            f"Union(CoT+<think>)={100*s['union_concise_plus_sampled_think_pass1']:.1f}% ({s['union_concise_plus_sampled_think_ok']}/{s['n']}) | "
            f"Union(+GuidedPAL)={100*s['union_concise_think_gpal_pass1']:.1f}% ({s['union_concise_think_gpal_ok']}/{s['n']})",
            flush=True,
        )
    print(f"\n[Track I-14] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Elapsed={out_obj['elapsed_s']}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
