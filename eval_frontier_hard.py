"""Unified Frontier-Hard Evaluation Harness (`eval_frontier_hard.py`).

Replaces saturated benchmarks (`arithmetic/set/logic 100%`, HumanEval `94%`, `disjoint_he 88.75%`)
with 6 genuinely unsaturated, 100% offline-cached hard benchmarks (expected 4B baseline ~15-55%):

  External Hard OOD (zero overlap with rlvr_train):
    1. `code_live`     : LiveCodeBench hard/medium (real Python stdin+functional execution)
    2. `code_hard`     : APPS interview/competition (real Python stdin/stdout execution)
    3. `math_l5`       : MATH Competition Level-5 (exact boxed/normalized math grading)
    4. `mmlu_pro_stem` : MMLU-Pro STEM-Hard (`math`, `physics`, `computer science`, `engineering`,
                         `chemistry`; 10-choice A-J)
    5. `physics_hard`  : TOFI Physics `difficulty >= 6` (filtered to strictly numeric-gradable
                         problems; tolerance 1.5% relative)

  Adversarial Symbolic Frontier-Hard v2 (`data/frontier_v2_hard.jsonl`, 100% Z3/exact-verified):
    6. `frontier_v2`   : 5 ALU-proof symbolic families (`ordering_csp_hard`, `graph_waypoint_wsp`,
                         `arith_inverse_crt`, `set_inclusion_exclusion`, `disjunctive_nested_sat`)

Supports BOTH `Qwen3-4B` (v2/v3 adapters) and `Qwen3.5-4B` (`--disable-thinking`, `--bs 1`),
optional Native Symbolic ALU v2 (`--use-alu`), and optional Stopper v3 `wMV2@K` reranking
(`--K 4 --stopper-dir stopper_lab/outputs/v3_alu`).

Usage:
  python -u eval_frontier_hard.py --tiny-smoke
  python -u eval_frontier_hard.py --adapter adapters/native_mg_halt_v3/final --suites frontier_v2,math_l5,mmlu_pro_stem,physics_hard,code_live,code_hard --n 50 --K 1 --use-alu
  python -u eval_frontier_hard.py --model Qwen/Qwen3.5-4B --disable-thinking --bs 1 --suites frontier_v2,math_l5,code_live --n 50 --use-alu
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from build_frontier_v2_tasks import grade_frontier_v2
from native_symbolic import SYS_MODE2_HALTING
from train_halting import load_tiny_smoke_model, resolve_halting_tokens
from train_native_rlvr import is_degenerate, load_native_model
from win_nommap_loader import windows_nommap_safetensors

from stopper_lab.blind_trace_audit import audit_symbolic_draft_blind
from stopper_lab.run_post_phase2_enhancements import PromptXAttnEnsemble
from stopper_lab.stopper_v2 import InlineBatchedExtractor
from stopper_lab.train_eval_stoppers import compute_auroc
from stopper_lab.train_stopper_v2 import StopperV2Ensemble

STEM_DOMAINS = frozenset({"math", "physics", "computer science", "engineering", "chemistry"})
ALL_SUITES = ("frontier_v2", "math_l5", "mmlu_pro_stem", "physics_hard", "code_live", "code_hard")

_KNOWN_PHYS_UNITS = frozenset({
    "v", "mv", "kv", "a", "ma", "w", "kw", "mw", "j", "kj", "mj", "n", "kn",
    "m", "cm", "mm", "km", "um", "nm", "s", "ms", "us", "ns", "min", "hr", "hrs",
    "hour", "hours", "day", "days", "yr", "yrs", "year", "years",
    "hz", "khz", "mhz", "ghz", "ev", "kev", "mev", "gev", "g", "kg", "mg",
    "pa", "kpa", "mpa", "atm", "bar", "k", "c", "f", "t", "mt", "ut", "ohm", "ohms",
    "uf", "pf", "nf", "h", "mh", "uh", "rad", "deg", "degrees", "degree", "rpm",
    "m/s", "km/h", "km/s", "cm/s", "m/s^2", "m/s2", "n/m", "n/c", "v/m", "j/k",
    "j/kg", "kg/m^3", "g/cm^3", "rad/s", "joules", "joule", "watts", "watt",
    "volts", "volt", "meters", "meter", "metres", "metre", "seconds", "second",
    "newtons", "newton", "amps", "amperes", "grams", "gram", "kilograms",
    "kilogram", "liters", "liter", "percent", "%",
})


def _clean_phys_unit(rest: str) -> str:
    u = rest.strip().rstrip(".").strip()
    u = re.sub(r"\\[,; !]+", " ", u)
    u = re.sub(r"\\(?:text|mathrm)\{([^}]*)\}", r"\1", u)
    u = (
        u.replace(r"\Omega", "ohm")
        .replace(r"\mu", "u")
        .replace(r"^\circ", "deg")
        .replace("°", "deg")
        .replace(r"\%", "%")
        .replace("$", "")
        .strip()
    )
    return re.sub(r"\s+", " ", u)


def _parse_physics_scalar(ans: str, allow_bare_unit: bool = True) -> tuple[float, str] | None:
    """Parse a clean scalar physical quantity (`a`, `10,000 eV`, `10^{-3}`, `a \\times 10^b`, `\\frac{a}{b}`)."""
    s = str(ans or "").strip()
    if not s or len(s) > 48 or "=" in s or "\n" in s:
        return None
    s_no_dlr = s.replace("$", "").strip()
    m10 = re.match(r"^([-+]?)10\^\{?([-+]?\d+)\}?(.*)$", s_no_dlr)
    if m10:
        sign = -1.0 if m10.group(1) == "-" else 1.0
        val = sign * (10.0 ** int(m10.group(2)))
        rest = m10.group(3)
    else:
        mf = re.match(r"^([-+]?)\\frac\{([-+]?\d+(?:\.\d+)?)\}\{([-+]?\d+(?:\.\d+)?)\}(.*)$", s_no_dlr)
        if mf:
            sign = -1.0 if mf.group(1) == "-" else 1.0
            den = float(mf.group(3))
            if den == 0.0:
                return None
            val = sign * float(mf.group(2)) / den
            rest = mf.group(4)
        else:
            mn = re.match(
                r"^([-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+(?:\.\d+)?)"
                r"(?:\s*(?:\\times|x|\*)\s*10\^\{?([-+]?\d+)\}?|[eE]([-+]?\d+))?(.*)$",
                s_no_dlr,
            )
            if not mn:
                return None
            base = float(mn.group(1).replace(",", ""))
            exp = mn.group(2) if mn.group(2) is not None else mn.group(3)
            val = base * (10.0 ** int(exp)) if exp is not None else base
            rest = mn.group(4)
    if not math.isfinite(val):
        return None
    # Reject algebraic terms glued to number like "$2v$" or "$2d$" (lowercase letter with zero separation)
    if re.match(r"^[a-z](?:\b|$)", rest):
        return None
    u = _clean_phys_unit(rest)
    if u and allow_bare_unit:
        u_low = u.lower()
        if u_low not in _KNOWN_PHYS_UNITS and not all(
            tok in _KNOWN_PHYS_UNITS for tok in re.split(r"[\s/·]+", u_low) if tok
        ):
            return None
    return val, u


def grade_physics_hard(pred_text: str, gold_val: float, raw_gold: str) -> tuple[bool, str]:
    """Grade numeric Olympiad physics answer within 1.5% relative tolerance (strict at tiny scales)."""
    from eval.datasets import _extract_boxed
    from eval.extract import extract_last_number

    text = pred_text or ""
    boxed = _extract_boxed(text)
    cand = boxed if boxed is not None else text
    val: float | None = None
    if boxed is not None:
        parsed = _parse_physics_scalar(cand, allow_bare_unit=False)
        if parsed is not None:
            val = parsed[0]
    if val is None:
        parsed = _parse_physics_scalar(cand.strip().splitlines()[-1] if cand.strip() else "", allow_bare_unit=False)
        if parsed is not None:
            val = parsed[0]
    if val is None:
        val = extract_last_number(cand)
    if val is None and boxed is not None:
        val = extract_last_number(text)
    if val is None or not math.isfinite(val):
        return False, ""
    if gold_val == 0.0:
        ok = abs(val) < 1e-6
    else:
        ok = math.isclose(val, gold_val, rel_tol=0.015, abs_tol=0.0)
    return bool(ok), f"{val:.4g}"


def load_mmlu_pro_stem(limit: int = 100, seed: int = 2026) -> list[dict[str, Any]]:
    from eval import datasets as D
    from huggingface_hub import hf_hub_download
    import pandas as pd

    path = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path, engine="fastparquet")
    rows = [r for r in df.to_dict("records") if str(r.get("category", "")).lower() in STEM_DOMAINS]
    picked = D._stratified_sample(rows, limit, seed, key="category")
    out = []
    for i, r in enumerate(picked):
        opts = list(r.get("options", []))
        out.append({
            "id": f"mmlupro-stem-{i:03d}",
            "category": "mmlu_pro",
            "suite": "mmlu_pro_stem",
            "question": r["question"],
            "choices": opts,
            "valid": "ABCDEFGHIJ"[: len(opts)],
            "gold": r.get("answer", ""),
            "meta": {"source": "MMLU-Pro-STEM", "domain": r.get("category", "?")},
        })
    return out


def load_physics_hard(limit: int = 50, seed: int = 2026, min_diff: int = 3) -> list[dict[str, Any]]:
    """Load the hardest strictly numeric-scalar TOFI Olympiad physics problems (sorted hardest-first)."""
    path = os.path.join(ROOT, "data", "tofi_physics.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    cand: list[tuple[dict[str, Any], float, str]] = []
    for r in rows:
        if int(r.get("difficulty", 0)) < min_diff:
            continue
        parsed = _parse_physics_scalar(str(r.get("answer", "")))
        if parsed is None:
            continue
        val, unit = parsed
        cand.append((r, val, unit))
    # Shuffle within each difficulty tier, then pick hardest difficulties first
    rng = random.Random(seed)
    rng.shuffle(cand)
    cand.sort(key=lambda x: int(x[0].get("difficulty", 0)), reverse=True)
    picked = cand[: min(limit, len(cand))]
    out = []
    for r, val, unit in picked:
        if unit == "c":
            unit_hint = " Express the numerical coefficient as a multiple of c (the speed of light) inside \\boxed{...}."
        elif unit:
            unit_hint = f" Give the numerical answer in {unit} inside \\boxed{{...}}."
        else:
            unit_hint = " Put your final numerical answer inside \\boxed{...}."
        out.append({
            "id": str(r["id"]),
            "category": "physics_hard",
            "suite": "physics_hard",
            "question": r["question"].strip() + "\nSolve step by step." + unit_hint,
            "gold": str(r["answer"]),
            "gold_scalar": val,
            "meta": {"source": "TOFI-Physics", "difficulty": r.get("difficulty"), "unit": unit},
        })
    return out


def load_frontier_v2(limit: int | None = None, seed: int = 2026) -> list[dict[str, Any]]:
    from eval import datasets as D
    path = os.path.join(ROOT, "data", "frontier_v2_hard.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if limit is not None and limit < len(rows):
        rows = D._stratified_sample(rows, limit, seed, key="subfamily")
    for r in rows:
        r["suite"] = "frontier_v2"
    return rows


def load_suite_items(suite: str, limit: int, seed: int) -> list[dict[str, Any]]:
    from eval import datasets as D
    if suite == "frontier_v2":
        return load_frontier_v2(limit=limit, seed=seed)
    if suite == "math_l5":
        items = D.load_category("math_bench", limit=limit, seed=seed, difficulty="hard")
        for it in items:
            it["suite"] = "math_l5"
        return items
    if suite == "mmlu_pro_stem":
        return load_mmlu_pro_stem(limit=limit, seed=seed)
    if suite == "physics_hard":
        return load_physics_hard(limit=limit, seed=seed, min_diff=3)
    if suite == "code_live":
        items = D.load_category("code_live", limit=limit, seed=seed, difficulty="hard")
        for it in items:
            it["suite"] = "code_live"
        return items
    if suite == "code_hard":
        items = D.load_category("code_hard", limit=limit, seed=seed, difficulty="hard")
        for it in items:
            it["suite"] = "code_hard"
        return items
    raise ValueError(f"Unknown frontier suite: {suite!r}; expected one of {ALL_SUITES}")


def _format_chat(tok, messages: list[dict[str, str]], disable_thinking: bool = False) -> str:
    if disable_thinking:
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            pass
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _item_messages(item: dict[str, Any], suite: str, mode2_symbolic: bool) -> list[dict[str, str]]:
    if suite == "frontier_v2":
        if mode2_symbolic:
            return item["messages_mode2"]
        return [
            {"role": "system", "content": "You are a careful, precise reasoning assistant. Think step by step and end with => ANS: <answer>."},
            {"role": "user", "content": item["prompt"]},
        ]
    if suite == "physics_hard":
        return [
            {"role": "system", "content": "You are an expert physicist. Solve step by step and put the final numerical value in \\boxed{...}."},
            {"role": "user", "content": item["question"]},
        ]
    from eval.prompts import build_messages
    return build_messages(item, mode="cot")


def _grade_suite_item(item: dict[str, Any], suite: str, raw_text: str) -> tuple[bool, str]:
    if is_degenerate(raw_text):
        return False, ""
    if suite == "frontier_v2":
        g = grade_frontier_v2(item, raw_text)
        return bool(g["ans_correct"]), str(g["ans_key"])
    if suite == "physics_hard":
        return grade_physics_hard(raw_text, float(item["gold_scalar"]), str(item["gold"]))
    from eval.score import _norm_math, score_item
    ok = bool(score_item(item, raw_text))
    # Extract answer key for consensus voting on K>1
    ak = ""
    if suite == "mmlu_pro_stem":
        from eval.extract import extract_choice
        ch = extract_choice(raw_text, valid=item.get("valid", "ABCDEFGHIJ"))
        ak = ch.upper() if ch else ""
    elif suite == "math_l5":
        from eval.datasets import _extract_boxed
        b = _extract_boxed(raw_text)
        if b is None:
            m = re.search(r"(?:ANS:|answer\s*(?:is|:|=))\s*(.+)$", raw_text, re.IGNORECASE | re.MULTILINE)
            b = m.group(1).strip() if m else (raw_text.strip().splitlines()[-1] if raw_text.strip() else "")
        ak = _norm_math(b)
    return ok, ak


def _select_wmv2(cands: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    by_k: dict[str, float] = collections.defaultdict(float)
    for c in cands:
        ak = c.get("ans_key", "")
        if ak:
            by_k[ak] += max(1e-4, float(c.get(score_key, 0.5))) ** 2.0
    if by_k:
        top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
        return max([c for c in cands if c.get("ans_key", "") == top_ak], key=lambda x: float(x.get(score_key, 0.5)))
    return max(cands, key=lambda x: float(x.get(score_key, 0.5)))


@torch.no_grad()
def evaluate_suite(
    suite: str,
    items: list[dict[str, Any]],
    tok,
    htoks: dict[str, Any],
    inl_ext: InlineBatchedExtractor,
    step_ens: StopperV2Ensemble | None,
    px_ens: PromptXAttnEnsemble | None,
    alpha_px: float,
    K: int,
    temp: float,
    bs: int,
    max_new: int,
    use_alu: bool,
    mode2_symbolic: bool,
    disable_thinking: bool,
) -> dict[str, Any]:
    t0 = time.time()
    p_strs = [_format_chat(tok, _item_messages(it, suite, mode2_symbolic), disable_thinking=disable_thinking) for it in items]
    raw_ps = [it.get("prompt", it.get("question", "")) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(p_strs[i]))
    use_alu_here = bool(use_alu and suite == "frontier_v2" and mode2_symbolic)

    records: list[dict[str, Any] | None] = [None] * len(items)
    cached_ph: list[torch.Tensor | None] = [None] * len(items)
    alu_hits_tot = 0

    def _score_c(feats: dict[str, Any], fam: str, h1_q: float, degen: bool) -> dict[str, float]:
        if degen:
            return {"p_st": 0.0, "p_px": 0.0, "p_hyb": 0.0}
        if step_ens is None and px_ens is None:
            return {"p_st": 0.5, "p_px": 0.5, "p_hyb": 0.5}
        s = step_ens.score_feats(feats, fam, h1_q, feats["prompt_h"])["p_ans_noq"] if step_ens else 0.5
        p = px_ens.score_feats(feats, fam, h1_q)["p_ans_noq"] if px_ens else s
        return {"p_st": round(float(s), 5), "p_px": round(float(p), 5), "p_hyb": round(float(alpha_px * p + (1.0 - alpha_px) * s), 5)}

    # Pass 1: Greedy R1
    for bi in range(0, len(order), max(1, bs)):
        idxs = order[bi : bi + max(1, bs)]
        res_b = inl_ext.generate_fresh_batch_with_features(
            [p_strs[i] for i in idxs], [raw_ps[i] for i in idxs], [max_new] * len(idxs),
            htoks, temp=0.0, use_alu=use_alu_here,
        )
        for idx, r in zip(idxs, res_b):
            it = items[idx]
            cached_ph[idx] = r["feats"]["prompt_h"]
            degen = bool(is_degenerate(r["raw_text"]))
            ok, ak = _grade_suite_item(it, suite, r["raw_text"])
            fam = it.get("family", suite)
            sc = _score_c(r["feats"], fam, r["h1_q_t"], degen)
            ah = int(r.get("alu_hits", 0))
            alu_hits_tot += ah
            aud = audit_symbolic_draft_blind(r["clean_draft"]) if suite == "frontier_v2" else {"n_violations": 0}
            records[idx] = {
                "id": it["id"],
                "subfamily": it.get("subfamily", it.get("meta", {}).get("domain", suite)),
                "candidates": [{
                    "k": 1,
                    "ok": ok,
                    "ans_key": ak,
                    **sc,
                    "alu_hits": ah,
                    "n_gen_toks": int(r["n_gen_toks"]),
                    "audit_viols": int(aud["n_violations"]),
                }],
            }

        if ((bi // max(1, bs)) + 1) % 4 == 0 or bi + max(1, bs) >= len(order):
            done_r1 = min(len(order), bi + max(1, bs))
            ok_r1 = sum(int(records[i]["candidates"][0]["ok"]) for i in order[:done_r1] if records[i] is not None)
            print(f"  [{suite}] R1 {done_r1}/{len(order)} pass@1={100*ok_r1/max(1,done_r1):.1f}% alu_hits={alu_hits_tot} ({(time.time()-t0)/60:.1f}m)", flush=True)

    # Pass 2: K-1 Fresh-KV samples (if K > 1)
    if K > 1:
        jobs = [(idx, k) for idx in order for k in range(2, K + 1)]
        for bi in range(0, len(jobs), max(1, bs)):
            ch = jobs[bi : bi + max(1, bs)]
            res_b = inl_ext.generate_fresh_batch_with_features(
                [p_strs[i] for i, _ in ch], [raw_ps[i] for i, _ in ch], [max_new] * len(ch),
                htoks, temp=temp, cached_prompt_h=[cached_ph[i] for i, _ in ch], use_alu=use_alu_here,
            )
            for (idx, k), r in zip(ch, res_b):
                it = items[idx]
                degen = bool(is_degenerate(r["raw_text"]))
                ok, ak = _grade_suite_item(it, suite, r["raw_text"])
                sc = _score_c(r["feats"], it.get("family", suite), r["h1_q_t"], degen)
                ah = int(r.get("alu_hits", 0))
                alu_hits_tot += ah
                assert records[idx] is not None
                records[idx]["candidates"].append({
                    "k": k, "ok": ok, "ans_key": ak, **sc, "alu_hits": ah, "n_gen_toks": int(r["n_gen_toks"]),
                })
            if ((bi // max(1, bs)) + 1) % 6 == 0 or bi + max(1, bs) >= len(jobs):
                done_p2 = min(len(jobs), bi + max(1, bs))
                print(f"  [{suite}] K-samples {done_p2}/{len(jobs)} alu_hits={alu_hits_tot} ({(time.time()-t0)/60:.1f}m)", flush=True)

    recs = [x for x in records if x is not None]
    n = max(1, len(recs))
    p1 = sum(int(x["candidates"][0]["ok"]) for x in recs) / n
    hyb_wmv2 = sum(int(_select_wmv2(x["candidates"], "p_hyb")["ok"]) for x in recs) / n
    px_wmv2 = sum(int(_select_wmv2(x["candidates"], "p_px")["ok"]) for x in recs) / n
    orc = sum(int(any(c["ok"] for c in x["candidates"])) for x in recs) / n

    y1 = np.array([int(x["candidates"][0]["ok"]) for x in recs], dtype=np.int64)
    au_hyb = compute_auroc(y1, np.array([float(x["candidates"][0]["p_hyb"]) for x in recs]))
    au_px = compute_auroc(y1, np.array([float(x["candidates"][0]["p_px"]) for x in recs]))

    by_sub: dict[str, dict[str, Any]] = {}
    for sf in sorted({x["subfamily"] for x in recs}):
        sub = [x for x in recs if x["subfamily"] == sf]
        by_sub[sf] = {
            "n": len(sub),
            "pass1": round(sum(int(x["candidates"][0]["ok"]) for x in sub) / len(sub), 4),
            "hyb_wmv2": round(sum(int(_select_wmv2(x["candidates"], "p_hyb")["ok"]) for x in sub) / len(sub), 4),
            "oracle": round(sum(int(any(c["ok"] for c in x["candidates"])) for x in sub) / len(sub), 4),
        }

    return {
        "suite": suite,
        "n": len(recs),
        "K": K,
        "use_alu": use_alu_here,
        "alu_hits_total": alu_hits_tot,
        "pass1": round(p1, 4),
        "hyb_wmv2": round(hyb_wmv2, 4),
        "px_wmv2": round(px_wmv2, 4),
        "oracle": round(orc, 4),
        "auroc_hyb": None if math.isnan(au_hyb) else round(float(au_hyb), 4),
        "auroc_px": None if math.isnan(au_px) else round(float(au_px), 4),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "by_subfamily": by_sub,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Frontier-Hard Benchmark Harness")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--stopper-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu"))
    ap.add_argument("--suites", default=",".join(ALL_SUITES))
    ap.add_argument("--n", type=int, default=50, help="Tasks per suite")
    ap.add_argument("--K", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.60)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--use-alu", action="store_true")
    ap.add_argument("--plain-frontier", action="store_true", help="Use plain CoT instead of Mode-2 on frontier_v2")
    ap.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False (for Qwen3.5-4B)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "frontier_hard"))
    ap.add_argument("--label", default="eval_run")
    ap.add_argument("--resume", action="store_true", help="Reuse already-completed suites in existing summary JSON")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HALTING_GC_REENTRANT"] = "1"
    os.makedirs(args.out_dir, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    out_json = os.path.join(args.out_dir, f"{args.label}_summary.json")
    out_md = os.path.join(args.out_dir, f"{args.label}_REPORT.md")

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        dev = torch.device("cpu")
        args.n = 2
        args.K = 2
        args.bs = 2
        args.max_new = 24
        step_ens = px_ens = None
        alpha_px = 0.5
    else:
        tm = "all-linear" if ("3.5" in args.base_model or "3_5" in args.base_model) else None
        with windows_nommap_safetensors():
            model, tok = load_native_model(
                args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=True, target_modules=tm
            )
        dev = next(model.parameters()).device
        st_p = os.path.join(args.stopper_dir, "stopper_v3_step_ensemble.pt")
        px_p = os.path.join(args.stopper_dir, "stopper_v3_prompt_xattn.pt")
        meta_p = os.path.join(args.stopper_dir, "stopper_v3_hybrid_meta.json")
        # Stopper v3 was trained on Qwen3-4B (d=2560); only attach when hidden dims match!
        hdim = int(getattr(getattr(model, "config", None), "hidden_size", 0) or getattr(getattr(getattr(model, "config", None), "text_config", None), "hidden_size", 0))
        attach_stopper = bool(args.stopper_dir and hdim == 2560 and "3.5" not in args.base_model)
        step_ens = StopperV2Ensemble(st_p, dev) if (attach_stopper and os.path.exists(st_p)) else None
        px_ens = PromptXAttnEnsemble(px_p, dev) if (attach_stopper and os.path.exists(px_p)) else None
        alpha_px = float(json.load(open(meta_p, encoding="utf-8")).get("alpha_px", 0.5)) if (attach_stopper and os.path.exists(meta_p)) else 0.5

    model.eval()
    htoks = resolve_halting_tokens(tok)
    inl_ext = InlineBatchedExtractor(model, tok)

    results: dict[str, Any] = {
        "label": args.label,
        "base_model": "tiny_smoke" if args.tiny_smoke else args.base_model,
        "adapter": args.adapter,
        "K": args.K,
        "use_alu": args.use_alu,
        "disable_thinking": args.disable_thinking,
        "suites": {},
    }
    if args.resume and os.path.exists(out_json):
        prev = json.load(open(out_json, encoding="utf-8"))
        results["suites"].update(prev.get("suites", {}))
        print(f"[frontier-eval] Resuming with {len(results['suites'])} completed suites: {list(results['suites'].keys())}", flush=True)

    def _flush_reports() -> None:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        lines = [
            f"# Frontier-Hard Benchmark Report: `{args.label}`",
            "",
            f"- **Model:** `{results['base_model']}` | **Adapter:** `{args.adapter}` | **K:** `{args.K}` | **ALU v2:** `{args.use_alu}`",
            "",
            "| Suite | n | pass@1 | `wMV2@K` (Hyb) | `wMV2@K` (PX) | Oracle@K | Hyb AUROC | PX AUROC | ALU Hits | Min |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sname, r in results["suites"].items():
            lines.append(
                f"| `{sname}` | {r['n']} | **{100*r['pass1']:.1f}%** | **{100*r['hyb_wmv2']:.1f}%** | "
                f"{100*r['px_wmv2']:.1f}% | {100*r['oracle']:.1f}% | {r['auroc_hyb']} | {r['auroc_px']} | "
                f"{r['alu_hits_total']} | {r['elapsed_min']} |"
            )
        if "frontier_v2" in results["suites"]:
            lines.extend(["", "## Frontier-Hard v2 Per-Subfamily Breakdown", "", "| Subfamily | n | pass@1 | wMV2@K | Oracle@K |", "|---|---:|---:|---:|---:|"])
            for sf, d in results["suites"]["frontier_v2"]["by_subfamily"].items():
                lines.append(f"| `{sf}` | {d['n']} | **{100*d['pass1']:.1f}%** | **{100*d['hyb_wmv2']:.1f}%** | {100*d['oracle']:.1f}% |")
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    for suite in suites:
        if args.resume and suite in results["suites"]:
            print(f"[frontier-eval] Skipping completed suite: {suite}", flush=True)
            continue
        items = load_suite_items(suite, limit=args.n, seed=args.seed)
        rep = evaluate_suite(
            suite=suite, items=items, tok=tok, htoks=htoks, inl_ext=inl_ext,
            step_ens=step_ens, px_ens=px_ens, alpha_px=alpha_px,
            K=args.K, temp=args.temp, bs=args.bs, max_new=args.max_new,
            use_alu=args.use_alu, mode2_symbolic=(not args.plain_frontier),
            disable_thinking=args.disable_thinking,
        )
        results["suites"][suite] = rep
        _flush_reports()
        print(f"[frontier-eval] {suite:16s}: {json.dumps({k: v for k, v in rep.items() if k != 'by_subfamily'})}", flush=True)

    _flush_reports()
    print(f"[frontier-eval] Saved {out_md} and {out_json}")


if __name__ == "__main__":
    main()
