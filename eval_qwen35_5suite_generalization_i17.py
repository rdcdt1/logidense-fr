"""Track I-17: Full 5-Suite Sealed Lockbox V2 Generalization (`n = 220`!) on `Qwen3.5-4B` (`<3.8 GB` VRAM):
  - **Part 1 — `code_live` (`n=50`, LiveCodeBench, `max_new=1,536t`, `bs=4` CUDAGraph):**
    Zero-Oracle Execution-Filtered `K=6` Diverse Search + 1-Shot Public-Sample Repair (`grounded_exec_loop`,
    strictly prompt-only public examples — ZERO hidden test access!).
    Direct head-to-head vs `Qwen3-4B`: Base T=1 (`12%` w0 / `22%` exec-K8) & Coda-PP-v1 (`10%` w0 / `24%` exec-K8).
  - **Part 2 — `olympiad_physics` (`n=50`, `max_new=3,072t`, `bs=4` CUDAGraph):**
    Zero-Oracle `Adaptive-2Agree Maj@3` (Greedy + Sample 1; ONLY run Sample 2 + CoT-Guided Stage-2 Python
    Numerical Tie-Breaker when Greedy & Sample 1 disagree or truncate!) with Law #21 `stop_on_boxed_repeat=2`.
    Direct head-to-head vs `Qwen3-4B`: Base T=1 (`12.0%`, `6/50`) & Coda-PP-v1 (`10.0%`, `5/50`).
  - **Part 3 — Grand 5-Suite Sealed Lockbox V2 Scorecard (`n = 220`):**
    Combines Tracks I-15, I-16, and I-17 (`math_l5` + `mmlu_pro_stem` + `AIME 24/25` + `code_live` + `olympiad_physics`).

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_qwen35_5suite_generalization_i17.py \\
      --out results/intelligence/qwen35_5suite_generalization_i17.json
"""
from __future__ import annotations

import argparse
import collections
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

from code_prose_guard import generate_code_with_prose_cap
from eval.code_tasks import extract_code
from eval_grow_before_loop import _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, _parse_olympiad_num, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_lockbox_v2_verified import build_compact_messages
from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
from eval_qwen35_pal_think_i13 import _exec_and_grade_pal, _pal_repair_prompt
from eval_qwen35_sampling_breakthrough_i14 import (
    _batch_gen_flex,
    _extract_closed_boxes,
    _guided_pal_prompt,
    _save_json,
    _strip_boxed_loop_noise,
)
from fast_qwen35_engine import load_fast_qwen35_marlin
from grounded_exec_loop import execute_code_against_public_samples, extract_public_samples_from_prompt


def _code_rank_key(ev: dict[str, Any], code: str) -> tuple[int, int, int, int]:
    return (int(ev["all_passed"]), int(ev["passed"]), int(ev["syntax_ok"]), min(len(code), 4000))


def _canon_phys(raw_box: str) -> str:
    """Zero-oracle canonical numerical bucket for Olympiad Physics majority voting."""
    if not raw_box:
        return ""
    val = _parse_olympiad_num(raw_box)
    if val is not None:
        return f"{val:.4g}"
    return raw_box.strip().replace(" ", "")


def _extract_phys_cand(it: dict[str, Any], text: str, hit_eos: bool, toks: int, max_new: int) -> dict[str, Any]:
    boxes = _extract_closed_boxes(text)
    raw_box = boxes[-1] if boxes else ""
    canon = _canon_phys(raw_box) if raw_box else ""
    is_loop = len(boxes) >= 2 and len(set(boxes[-2:])) == 1
    tr = (not hit_eos) and (not is_loop) and (toks >= int(max_new) - 2)
    ok, graded = grade_item_v2(it, "olympiad_physics", f"\\boxed{{{raw_box}}}" if raw_box else text)
    return {
        "raw_ans": raw_box[:64],
        "canon": canon[:48],
        "has_box": bool(raw_box),
        "true_trunc": bool(tr),
        "toks": int(toks),
        "ok": bool(ok),
        "graded": str(graded)[:48],
        "draft_excerpt": _strip_boxed_loop_noise(text),
    }


def _load_jsonl_ok_map(path: str, key: str) -> dict[str, bool]:
    if not os.path.exists(path):
        return {}
    out: dict[str, bool] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r["id"])] = bool(r.get(key, r.get("correct", r.get("ok", False))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--code-k", type=int, default=6)
    ap.add_argument("--code-max-new", type=int, default=1792)
    ap.add_argument("--code-prose-cap", type=int, default=640)
    ap.add_argument("--phys-max-new", type=int, default=3072)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", default="results/intelligence/qwen35_5suite_generalization_i17.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    eos_list = _get_eos_list(tok)

    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs = int(args.bs) if left_pad_ok else 1

    by_suite = load_sealed_lockbox_v2()
    code_items = by_suite["code_live"][:50]
    phys_items = by_suite["olympiad_physics"][:50]

    out_obj: dict[str, Any] = {
        "benchmark": "Track I-17: Full 5-Suite Sealed Lockbox V2 Generalization (code_live n=50 + olympiad_physics n=50) on Qwen3.5-4B",
        "left_pad_cudagraph_parity": left_pad_ok,
        "bs": bs,
    }

    # =========================================================================
    # Part 1: code_live (n=50, LiveCodeBench) — CodeNow-640 Prose Guard + Zero-Oracle Public-Test Exec K=6 + Repair!
    # =========================================================================
    print(f"\n=== [Part 1: code_live n=50 @ {args.code_max_new}t (CodeNow-{args.code_prose_cap}) — Zero-Oracle Exec-Filtered K={args.code_k} + Repair (bs={bs})] ===", flush=True)
    t_c = time.perf_counter()
    N_c = len(code_items)
    code_prompts = [_format_chat(tok, build_compact_messages(it, "code_live", use_python=True), disable_thinking=True) for it in code_items]
    specs = [extract_public_samples_from_prompt(str(it["question"])) for it in code_items]

    best_c: list[dict[str, Any] | None] = [None] * N_c
    all_cands_c: list[list[dict[str, Any]]] = [[] for _ in range(N_c)]
    n_calls_c = [0] * N_c

    for wave in range(int(args.code_k)):
        active = [i for i in range(N_c) if best_c[i] is None or not (best_c[i]["eval"]["all_passed"] and specs[i]["samples"])]
        if not active:
            break
        temp = 0.0 if wave == 0 else 0.65
        pp = 0.0 if wave == 0 else 0.5
        def _gen_code_fn(ps_sub: list[str], cap_sub: int) -> tuple[list[str], list[int]]:
            gs = _batch_gen_flex(
                model, tok, ps_sub,
                max_new=int(cap_sub), bs=bs, eos_list=eos_list,
                label=f"CodeLive W{wave+1}/{args.code_k}",
                temperature=temp, top_p=(0.95 if temp > 0 else 1.0), top_k=(20 if temp > 0 else 0),
                presence_penalty=pp, seed=7001 + wave * 1009,
            )
            return [g[0] for g in gs], [g[1] for g in gs]

        outs_w, lens_w, cg_st = generate_code_with_prose_cap(
            _gen_code_fn,
            [code_prompts[i] for i in active],
            max_new=int(args.code_max_new),
            prose_cap=int(args.code_prose_cap),
        )
        for i, raw, nt in zip(active, outs_w, lens_w):
            n_calls_c[i] += 1
            code = extract_code(raw)
            ev = execute_code_against_public_samples(code, specs[i], timeout=2.5)
            cand = {"raw_text": raw, "code": code, "eval": ev, "wave": wave, "repaired": False, "toks": nt}
            all_cands_c[i].append(cand)
            if best_c[i] is None or _code_rank_key(ev, code) > _code_rank_key(best_c[i]["eval"], best_c[i]["code"]):
                best_c[i] = cand
        n_pub = sum(1 for i in range(N_c) if best_c[i] and best_c[i]["eval"]["all_passed"] and specs[i]["samples"])
        print(
            f"  [code_live Wave {wave+1}/{args.code_k}] active={len(active)} -> public_all_passed={n_pub}/{N_c} "
            f"(bridged={cg_st['bridged_prose']} cont={cg_st['continued_code']}) | el={(time.perf_counter()-t_c)/60:.1f}m",
            flush=True,
        )

    # 1-Shot Public-Sample Repair ONLY on items still failing public samples (zero hidden test access!)
    need_rep_c = [i for i in range(N_c) if best_c[i] and specs[i]["samples"] and not best_c[i]["eval"]["all_passed"]]
    if need_rep_c:
        rep_prompts_c = []
        for i in need_rep_c:
            cb = best_c[i]
            assert cb is not None
            rp_msgs = [
                {"role": "system", "content": "Fix the bug in this Python solution based on the public test feedback and return ONLY the complete corrected Python code in a ```python code block."},
                {"role": "user", "content": (
                    f"{code_items[i]['question']}\n\nPrevious attempt failed public tests:\n"
                    f"```python\n{cb['code'][:3000]}\n```\nFeedback:\n{str(cb['eval'].get('feedback', ''))[:600]}\n\n"
                    "Return the complete corrected Python code in a ```python code block."
                )},
            ]
            rep_prompts_c.append(_format_chat(tok, rp_msgs, disable_thinking=True))
        rep_gens_c = _batch_gen_flex(
            model, tok, rep_prompts_c, max_new=1024, bs=bs, eos_list=eos_list,
            label="CodeLive Repair", temperature=0.25, top_p=0.95, top_k=20, presence_penalty=0.3, seed=9991,
        )
        for i, (raw_r, nt_r, _) in zip(need_rep_c, rep_gens_c):
            n_calls_c[i] += 1
            code_r = extract_code(raw_r)
            ev_r = execute_code_against_public_samples(code_r, specs[i], timeout=2.5)
            cand_r = {"raw_text": raw_r, "code": code_r, "eval": ev_r, "wave": int(args.code_k), "repaired": True, "toks": nt_r}
            all_cands_c[i].append(cand_r)
            if _code_rank_key(ev_r, code_r) > _code_rank_key(best_c[i]["eval"], best_c[i]["code"]):
                best_c[i] = cand_r

    # Grade against hidden tests cleanly (strictly post-selection!)
    c_w0_ok = 0
    c_exec_ok = 0
    c_ora_ok = 0
    c_pub_all = 0
    c_pub_true = 0
    c_rows = []
    for i, it in enumerate(code_items):
        b = best_c[i]
        assert b is not None
        ok_b, _ = grade_item_v2(it, "code_live", b["raw_text"])
        ok_w0, _ = grade_item_v2(it, "code_live", all_cands_c[i][0]["raw_text"])
        ok_ora = ok_b or ok_w0
        if not ok_ora:
            for c in all_cands_c[i][1:]:
                if c is not b:
                    ok_tmp, _ = grade_item_v2(it, "code_live", c["raw_text"])
                    if ok_tmp:
                        ok_ora = True
                        break
        c_w0_ok += int(ok_w0)
        c_exec_ok += int(ok_b)
        c_ora_ok += int(ok_ora)
        if b["eval"]["all_passed"]:
            c_pub_all += 1
            c_pub_true += int(ok_b)
        c_rows.append({
            "id": str(it["id"]), "w0_ok": bool(ok_w0), "exec_ok": bool(ok_b), "oracle_ok": bool(ok_ora),
            "pub_all": bool(b["eval"]["all_passed"]), "win_wave": int(b["wave"]), "repaired": bool(b["repaired"]),
            "n_calls": int(n_calls_c[i]),
        })

    q3_code_map = _load_jsonl_ok_map(
        os.path.join(ROOT, "results/lockbox_v2_n50/coda_pp_rlvr_v1_marlin_t3_codenow640_exec_k8_2048_n50_code_live_code_live_preds.jsonl"),
        "ok_exec",
    )
    wc_q3 = sum(1 for r in c_rows if r["exec_ok"] and not q3_code_map.get(r["id"], False))
    lc_q3 = sum(1 for r in c_rows if q3_code_map.get(r["id"], False) and not r["exec_ok"])
    uc_q3 = sum(1 for r in c_rows if r["exec_ok"] or q3_code_map.get(r["id"], False))

    out_obj["code_live_n50"] = {
        "n": N_c,
        "w0_greedy_ok": c_w0_ok,
        "w0_greedy_pass1": round(c_w0_ok / N_c, 4),
        "zero_oracle_exec_ok": c_exec_ok,
        "zero_oracle_exec_pass1": round(c_exec_ok / N_c, 4),
        "oracle_k6_ok": c_ora_ok,
        "oracle_k6_pass1": round(c_ora_ok / N_c, 4),
        "public_all_passed": c_pub_all,
        "true_given_public_all": f"{c_pub_true}/{c_pub_all}",
        "avg_calls": round(sum(n_calls_c) / N_c, 2),
        "vs_qwen3_coda_exec_k8": {
            "q3_exec_k8_pass1": 0.24, "wins": wc_q3, "losses": lc_q3,
            "mcnemar_p": round(_exact_mcnemar_p(wc_q3, lc_q3), 4),
            "oracle_union_ok": uc_q3, "oracle_union_pass1": round(uc_q3 / N_c, 4),
        },
        "elapsed_min": round((time.perf_counter() - t_c) / 60.0, 2),
        "rows": c_rows,
    }
    print(
        f"  ==> [Part 1 DONE] code_live n=50: W0 Greedy={c_w0_ok}/50 ({2*c_w0_ok:.1f}%) | "
        f"Zero-Oracle Exec-K{args.code_k}+Rep={c_exec_ok}/50 ({2*c_exec_ok:.1f}%, pub_prec={c_pub_true}/{c_pub_all}, avg_calls={out_obj['code_live_n50']['avg_calls']}) | "
        f"Oracle={c_ora_ok}/50 ({2*c_ora_ok:.1f}%) | vs Q3 Coda Exec-K8 (24%): +{wc_q3}/-{lc_q3}, p={out_obj['code_live_n50']['vs_qwen3_coda_exec_k8']['mcnemar_p']}!",
        flush=True,
    )
    _save_json(args.out, out_obj)

    # =========================================================================
    # Part 2: olympiad_physics (n=50 @ 3,072t) — Zero-Oracle Adaptive-2Agree Maj@3 + CoT-Guided PAL Tie-Breaker!
    # =========================================================================
    print(f"\n=== [Part 2: olympiad_physics n=50 @ {args.phys_max_new}t — Zero-Oracle Adaptive-2Agree Maj@3 + PAL (bs={bs})] ===", flush=True)
    t_p = time.perf_counter()
    N_p = len(phys_items)
    phys_prompts = [_format_chat(tok, item_messages_v2(it, "olympiad_physics"), disable_thinking=True) for it in phys_items]
    phys_cands: dict[str, list[dict[str, Any]]] = {str(it["id"]): [] for it in phys_items}

    # Wave 0: Greedy
    gens_p0 = _batch_gen_flex(
        model, tok, phys_prompts, max_new=int(args.phys_max_new), bs=bs, eos_list=eos_list,
        label="OlyPhys Greedy", temperature=0.0, stop_on_boxed_repeat=2,
    )
    p0_ok = 0
    for it, (txt, nt, hit_eos) in zip(phys_items, gens_p0):
        c = _extract_phys_cand(it, txt, hit_eos, nt, int(args.phys_max_new))
        p0_ok += int(c["ok"])
        phys_cands[str(it["id"])].append(c)
    print(f"  [olympiad_physics Greedy] pass@1={p0_ok}/{N_p} ({2*p0_ok:.1f}%)", flush=True)

    # Wave 1: Sample 1
    gens_p1 = _batch_gen_flex(
        model, tok, phys_prompts, max_new=int(args.phys_max_new), bs=bs, eos_list=eos_list,
        label="OlyPhys S1", temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.0, seed=101, stop_on_boxed_repeat=2,
    )
    p1_ok = 0
    for it, (txt, nt, hit_eos) in zip(phys_items, gens_p1):
        c = _extract_phys_cand(it, txt, hit_eos, nt, int(args.phys_max_new))
        p1_ok += int(c["ok"])
        phys_cands[str(it["id"])].append(c)
    print(f"  [olympiad_physics Sample 1] pass@1={p1_ok}/{N_p} ({2*p1_ok:.1f}%)", flush=True)

    # Zero-Oracle Adaptive-2Agree Gate: ONLY run Sample 2 on items where Greedy & S1 DISAGREE or lack a number!
    need_p2 = [
        i for i, it in enumerate(phys_items)
        if not (
            phys_cands[str(it["id"])][0]["canon"]
            and phys_cands[str(it["id"])][1]["canon"]
            and phys_cands[str(it["id"])][0]["canon"] == phys_cands[str(it["id"])][1]["canon"]
        )
    ]
    print(f"  [Adaptive-2Agree] {N_p - len(need_p2)}/{N_p} agreed immediately -> running Sample 2 on {len(need_p2)} disputed items...", flush=True)
    if need_p2:
        gens_p2 = _batch_gen_flex(
            model, tok, [phys_prompts[i] for i in need_p2], max_new=int(args.phys_max_new), bs=bs, eos_list=eos_list,
            label="OlyPhys S2", temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.0, seed=202, stop_on_boxed_repeat=2,
        )
        for i, (txt, nt, hit_eos) in zip(need_p2, gens_p2):
            it = phys_items[i]
            c = _extract_phys_cand(it, txt, hit_eos, nt, int(args.phys_max_new))
            phys_cands[str(it["id"])].append(c)

    # CoT-Guided Stage-2 Python Numerical Tie-Breaker ONLY on items STILL lacking >=2 agreement!
    phys_votes: dict[str, dict[str, Any]] = {}
    phys_disputed: list[tuple[dict[str, Any], str]] = []
    for it in phys_items:
        iid = str(it["id"])
        valid = [c for c in phys_cands[iid] if c["canon"]]
        if not valid:
            vote = {"has_majority": False, "winner_raw": "", "winner_canon": "", "top_count": 0}
        else:
            cnt = collections.Counter(c["canon"] for c in valid)
            best_c_key, best_cnt = sorted(
                cnt.items(),
                key=lambda kv: (-kv[1], min(0 if not c["true_trunc"] else 1 for c in valid if c["canon"] == kv[0]), min(c["toks"] for c in valid if c["canon"] == kv[0])),
            )[0]
            rep_raw = next(c["raw_ans"] for c in valid if c["canon"] == best_c_key)
            vote = {"has_majority": bool(best_cnt >= 2), "winner_raw": rep_raw, "winner_canon": best_c_key, "top_count": int(best_cnt)}
        phys_votes[iid] = vote
        if not vote["has_majority"]:
            best_draft = max(phys_cands[iid], key=lambda c: (int(c["has_box"]), len(c["draft_excerpt"])))["draft_excerpt"]
            phys_disputed.append((it, best_draft))

    phys_pal: dict[str, dict[str, Any]] = {}
    if phys_disputed:
        print(f"  [Part 2b] Running Zero-Oracle CoT-Guided Python Numerical Tie-Breaker on {len(phys_disputed)}/50 disputed physics items...", flush=True)
        gp1 = [_guided_pal_prompt(tok, str(it["question"]), draft, "olympiad_physics") for it, draft in phys_disputed]
        gg1 = _batch_gen_flex(model, tok, gp1, max_new=768, bs=bs, eos_list=eos_list, label="Phys-TiePAL-1")
        need_rep_p = []
        for idx_i, ((it, _), (txt, nt, _)) in enumerate(zip(phys_disputed, gg1)):
            res = _exec_and_grade_pal(it, "olympiad_physics", txt, timeout_s=8.0)
            phys_pal[str(it["id"])] = {
                "valid_exec": res["valid_exec"], "raw_ans": res["ans"],
                "canon": _canon_phys(res["ans"]) if res["valid_exec"] else "",
                "ok": res["ok"], "err": res["err_or_out"], "code": res["code"],
            }
            if not res["valid_exec"]:
                need_rep_p.append(idx_i)
        if need_rep_p:
            gp2 = [_pal_repair_prompt(tok, str(phys_disputed[i][0]["question"]), phys_pal[str(phys_disputed[i][0]["id"])]["code"], phys_pal[str(phys_disputed[i][0]["id"])]["err"], "olympiad_physics") for i in need_rep_p]
            gg2 = _batch_gen_flex(model, tok, gp2, max_new=512, bs=bs, eos_list=eos_list, label="Phys-TiePAL-2")
            for idx_i, (txt2, _, _) in zip(need_rep_p, gg2):
                it = phys_disputed[idx_i][0]
                res2 = _exec_and_grade_pal(it, "olympiad_physics", txt2, timeout_s=8.0)
                if res2["valid_exec"]:
                    phys_pal[str(it["id"])].update({"valid_exec": True, "raw_ans": res2["ans"], "canon": _canon_phys(res2["ans"]), "ok": res2["ok"], "err": ""})

    p_maj_ok = 0
    p_full_ok = 0
    p_ora_ok = 0
    p_rows = []
    for it in phys_items:
        iid = str(it["id"])
        cands = phys_cands[iid]
        vote = phys_votes[iid]
        maj_ok = False
        if vote["winner_raw"]:
            maj_ok, _ = grade_item_v2(it, "olympiad_physics", f"\\boxed{{{vote['winner_raw']}}}")
        pal_r = phys_pal.get(iid)
        if vote["has_majority"]:
            chosen_raw = vote["winner_raw"]
            src = f"cot_maj({vote['top_count']}/{len(cands)})"
        elif pal_r and pal_r["valid_exec"] and pal_r["raw_ans"]:
            chosen_raw = pal_r["raw_ans"]
            src = "pal_tiebreak"
        else:
            chosen_raw = vote["winner_raw"]
            src = "cot_fallback"
        full_ok = False
        if chosen_raw:
            full_ok, _ = grade_item_v2(it, "olympiad_physics", f"\\boxed{{{chosen_raw}}}")
        ora_ok = any(c["ok"] for c in cands) or bool(pal_r and pal_r["ok"])
        p_maj_ok += int(maj_ok)
        p_full_ok += int(full_ok)
        p_ora_ok += int(ora_ok)
        p_rows.append({
            "id": iid, "gold": str(it.get("gold_scalar", "")),
            "sample_ans": [c["raw_ans"] for c in cands],
            "sample_ok": [c["ok"] for c in cands],
            "maj_winner": vote["winner_raw"], "maj_ok": bool(maj_ok),
            "pal_ans": pal_r["raw_ans"] if pal_r else None, "pal_ok": pal_r["ok"] if pal_r else None,
            "zero_oracle_ans": chosen_raw[:48], "zero_oracle_source": src, "zero_oracle_ok": bool(full_ok),
            "oracle_ok": bool(ora_ok),
        })

    q3_phys_base = _load_jsonl_ok_map(os.path.join(ROOT, "results/lockbox_v2_n50/base_marlin_t1_2048_n50_olyphys_olympiad_physics_preds.jsonl"), "correct")
    q3_phys_coda = _load_jsonl_ok_map(os.path.join(ROOT, "results/lockbox_v2_n50/coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_olyphys_olympiad_physics_preds.jsonl"), "correct")
    wp_q3 = sum(1 for r in p_rows if r["zero_oracle_ok"] and not q3_phys_base.get(r["id"], False))
    lp_q3 = sum(1 for r in p_rows if q3_phys_base.get(r["id"], False) and not r["zero_oracle_ok"])
    up_q3 = sum(1 for r in p_rows if r["zero_oracle_ok"] or q3_phys_base.get(r["id"], False))

    out_obj["olympiad_physics_n50"] = {
        "n": N_p,
        "greedy_ok": p0_ok, "greedy_pass1": round(p0_ok / N_p, 4),
        "sample1_ok": p1_ok, "sample1_pass1": round(p1_ok / N_p, 4),
        "adaptive_2agree_skipped_s2": N_p - len(need_p2),
        "pal_tiebreaker_calls": len(phys_disputed),
        "zero_oracle_maj_ok": p_maj_ok, "zero_oracle_maj_pass1": round(p_maj_ok / N_p, 4),
        "zero_oracle_maj_plus_pal_ok": p_full_ok, "zero_oracle_maj_plus_pal_pass1": round(p_full_ok / N_p, 4),
        "oracle_ok": p_ora_ok, "oracle_pass1": round(p_ora_ok / N_p, 4),
        "vs_qwen3_base_t1": {
            "q3_base_pass1": round(sum(q3_phys_base.values()) / max(1, N_p), 4),
            "q3_coda_pass1": round(sum(q3_phys_coda.values()) / max(1, N_p), 4),
            "wins": wp_q3, "losses": lp_q3,
            "mcnemar_p": round(_exact_mcnemar_p(wp_q3, lp_q3), 4),
            "oracle_union_ok": up_q3, "oracle_union_pass1": round(up_q3 / N_p, 4),
        },
        "elapsed_min": round((time.perf_counter() - t_p) / 60.0, 2),
        "rows": p_rows,
    }

    # Grand 5-Suite Sealed Lockbox V2 Scorecard (n = 220!)
    # Q3.5: math=43/50 (I-15), mmlu=38/50 (I-16), aime=9/20 (I-15/16), code_live=c_exec_ok/50, olyphys=p_full_ok/50
    # Q3 best-per-suite: math=41/50, mmlu=34/50, aime=10/20, code_live=12/50, olyphys=6/50 -> 103/220 (46.8%)
    q35_tot220 = 43 + 38 + 9 + c_exec_ok + p_full_ok
    q3_tot220 = 41 + 34 + 10 + 12 + 6
    out_obj["grand_5suite_lockbox_v2_n220"] = {
        "math_l5_n50": "43/50 (86.0%) vs Q3 41/50 (82.0%)",
        "mmlu_pro_stem_n50": "38/50 (76.0%) vs Q3 34/50 (68.0%)",
        "aime_24_25_n20": "9/20 (45.0%) vs Q3 10/20 (50.0%)",
        "code_live_n50": f"{c_exec_ok}/50 ({2*c_exec_ok:.1f}%) vs Q3 12/50 (24.0%)",
        "olympiad_physics_n50": f"{p_full_ok}/50 ({2*p_full_ok:.1f}%) vs Q3 6/50 (12.0%)",
        "qwen35_zero_oracle_n220": f"{q35_tot220}/220 ({100*q35_tot220/220:.1f}%)",
        "qwen3_best_n220": f"{q3_tot220}/220 ({100*q3_tot220/220:.1f}%)",
        "delta_pp": round(100.0 * (q35_tot220 - q3_tot220) / 220.0, 2),
    }
    out_obj["peak_vram_mb"] = _peak_vram_mb()
    out_obj["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    _save_json(args.out, out_obj)

    print(
        f"  ==> [Part 2 DONE] olympiad_physics n=50: Greedy={p0_ok}/50 ({2*p0_ok:.1f}%) | S1={p1_ok}/50 ({2*p1_ok:.1f}%) | "
        f"Zero-Oracle Maj={p_maj_ok}/50 ({2*p_maj_ok:.1f}%) | Zero-Oracle Maj+PAL={p_full_ok}/50 ({2*p_full_ok:.1f}%) | "
        f"Oracle={p_ora_ok}/50 ({2*p_ora_ok:.1f}%) | vs Q3 Base (12%): +{wp_q3}/-{lp_q3}, p={out_obj['olympiad_physics_n50']['vs_qwen3_base_t1']['mcnemar_p']}!",
        flush=True,
    )
    print(f"\n=== [GRAND 5-SUITE SEALED LOCKBOX V2 SCORECARD (n=220)] ===", flush=True)
    for k, v in out_obj["grand_5suite_lockbox_v2_n220"].items():
        print(f"  {k:26s}: {v}", flush=True)
    print(f"\n[Track I-17] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Elapsed={out_obj['elapsed_s']}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
