"""Saturday Push A: Zero-Shot OOD (BBH + MATH Level-5) & Adaptive K=8 Scaling Law (ALU v2 + Stopper v3 + Blind Audit).

Evaluates our Thinker v3 (`adapters/native_mg_halt_v3/final`) + Stopper v3 (`Hybrid6`) +
ALU v2 (`symbolic_alu.py`) + Blind Trace Self-Consistency Auditor (`blind_trace_audit.py`)
in ONE single GPU model load (~55 min total on RTX 4070 8 GB):

  1. Part 1 — Zero-Shot OOD Benchmarks (K=4 fresh-KV, InlineBatchedExtractor + ALU v2):
       - OOD `BBH` (`n=40` hard, Mode-2 + ALU v2): pass@1, MV@4, Stopper v3 `wMV2@4`,
         Oracle@4, Stopper v3 vs v2 Ans-AUROC
       - OOD `MATH Level-5` (`n=50` hard, Plain-CoT `max_new=768`, K=4): greedy pass@1 vs
         MV@4 vs Stopper v3 `wMV2@4` vs Oracle@4 (tests zero-shot Olympiad CoT transfer!)
       - OOD `MATH Level-5` (`n=50` hard, Mode-2 + ALU v2 `max_new=512`, K=4): ALU hits,
         pass@1, MV@4, Stopper v3 `wMV2@4`, Oracle@4

  2. Part 2 — Adaptive K=8 Scaling Law on Strictly Unseen `disjoint_140` (`n=140`):
       - R1 greedy (`T=0.0`, ALU v2) scored by Stopper v3 Hybrid6 + `audit_symbolic_draft_blind`
       - Tasks with `p_hyb3 >= 0.85` AND `audit == clean` halt immediately at `T=1` (0.00% C->W!)
       - Only uncertain/flagged tasks draw `K-1 = 7` fresh-KV samples (`T=0.60`, ALU v2)
       - Compares `K=1` -> `Adaptive K=4` -> `Adaptive K=8` (raw `wMV2` AND blind-audit-weighted
         `wMV2`) across `disjoint_140 (n=140)` and `disjoint_he (n=80)` + per-family breakdown!

Usage:
  python -u eval_saturday_ood_and_k8.py --tiny-smoke
  python -u eval_saturday_ood_and_k8.py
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

from eval import datasets as D
from eval.prompts import build_messages
from eval.score import score_item
from native_symbolic import SYS_MODE2_HALTING
from train_halting import (
    LONG_SUBFAMILIES,
    _halting_messages,
    load_tiny_smoke_model,
    resolve_halting_tokens,
)
from train_native_rlvr import is_degenerate, load_native_model, load_tasks, prompt_string

from stopper_lab.blind_trace_audit import audit_symbolic_draft_blind
from stopper_lab.phase1_ablation import grade_draft
from stopper_lab.run_post_phase2_enhancements import PromptXAttnEnsemble
from stopper_lab.stopper_v2 import InlineBatchedExtractor, load_bbh_ood_tasks_fixed
from stopper_lab.train_eval_stoppers import compute_auroc
from stopper_lab.train_stopper_v2 import StopperV2Ensemble
from stopper_lab.train_stopper_v3_alu import _ood_ans_key


def _select_group(
    cands: list[dict[str, Any]],
    score_key: str,
    mode: str,
    tau_adapt: float = 0.85,
    use_audit_weight: bool = False,
) -> tuple[dict[str, Any], int, int]:
    """Candidate selector supporting K=1, adaptive K, wMV2, audit-penalized wMV2, MV, Oracle."""
    def _eff_score(c: dict[str, Any]) -> float:
        p = float(c[score_key])
        if not use_audit_weight:
            return p
        n_v = int(c.get("audit_n_viol", 0))
        if not c.get("audit_has_ans", True) or c.get("audit_degen", False):
            return p * 0.05
        if n_v > 0:
            return p * (0.45 ** min(n_v, 3))
        return p

    if mode == "pass1":
        return cands[0], 1, 0
    if mode == "oracle":
        ch = max(cands, key=lambda x: (int(x["grade"]["ans_correct"]), int(x["grade"]["process_valid"]), _eff_score(x)))
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode.startswith("adapt_"):
        c0 = cands[0]
        clean0 = (int(c0.get("audit_n_viol", 0)) == 0) and bool(c0.get("audit_has_ans", True)) and (not bool(c0.get("audit_degen", False)))
        if float(c0[score_key]) >= tau_adapt and (clean0 or (not use_audit_weight)):
            return c0, 1, 0
        sub_mode = mode[len("adapt_"):]
        ch, _, ex = _select_group(cands, score_key, sub_mode, tau_adapt=tau_adapt, use_audit_weight=use_audit_weight)
        return ch, len(cands), ex
    if mode == "mv":
        cnt = collections.Counter(c["grade"]["ans_key"] for c in cands if c["grade"]["ans_key"])
        if cnt:
            top_k = max(cnt.items(), key=lambda kv: (kv[1], max(_eff_score(c) for c in cands if c["grade"]["ans_key"] == kv[0])))[0]
            ch = max([c for c in cands if c["grade"]["ans_key"] == top_k], key=_eff_score)
        else:
            ch = max(cands, key=_eff_score)
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode == "wmv2":
        by_k: dict[str, float] = collections.defaultdict(float)
        for c in cands:
            ak = c["grade"]["ans_key"]
            if ak:
                by_k[ak] += max(1e-5, _eff_score(c)) ** 2.0
        if by_k:
            top_k = max(by_k.items(), key=lambda kv: kv[1])[0]
            ch = max([c for c in cands if c["grade"]["ans_key"] == top_k], key=_eff_score)
        else:
            ch = max(cands, key=_eff_score)
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode == "bo":
        return max(cands, key=_eff_score), len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    raise ValueError(mode)


def _eval_slice_k(items: list[dict], k_lim: int, score_key: str, mode: str, tau_adapt: float = 0.85, use_audit_weight: bool = False) -> dict[str, Any]:
    n = max(1, len(items))
    p1 = ok = val = c2w = w2c = sum_t = sum_ex = 0
    for it in items:
        cands = it["candidates"][:k_lim]
        g1 = cands[0]["grade"]
        ch, used_t, ex_t = _select_group(cands, score_key, mode, tau_adapt=tau_adapt, use_audit_weight=use_audit_weight)
        gf = ch["grade"]
        c1, cf, vf = bool(g1["ans_correct"]), bool(gf["ans_correct"]), bool(gf["process_valid"])
        p1 += int(c1); ok += int(cf); val += int(vf)
        c2w += int(c1 and not cf); w2c += int((not c1) and cf)
        sum_t += used_t; sum_ex += ex_t
    return {
        "n": len(items),
        "k_lim": k_lim,
        "pass1": round(p1 / n, 4),
        "ans": round(ok / n, 4),
        "delta_pp": round(100.0 * (ok - p1) / n, 2),
        "valid": round(val / n, 4),
        "c_to_w": round(c2w / n, 4),
        "w_to_c": round(w2c / n, 4),
        "mean_T": round(sum_t / n, 2),
        "mean_extra_toks": round(sum_ex / n, 1),
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Saturday Push A: OOD (BBH + MATH-L5) & Adaptive K=8 (ALU v2 + Stopper v3)")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v3", "final"))
    ap.add_argument("--v3-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu"))
    ap.add_argument("--v2-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v2"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "saturday_ood_k8"))
    ap.add_argument("--n-bbh", type=int, default=40)
    ap.add_argument("--n-math", type=int, default=50)
    ap.add_argument("--k-ood", type=int, default=4)
    ap.add_argument("--k-disjoint", type=int, default=8)
    ap.add_argument("--tau-adapt", type=float, default=0.85)
    ap.add_argument("--temp", type=float, default=0.60)
    ap.add_argument("--rollout-bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    all_tasks = load_tasks(os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    val_tasks = [t for t in all_tasks if t.get("split") == "rlvr_val"]
    v1_val_feat = os.path.join(ROOT, "stopper_lab", "outputs", "features", "val_features.pt")
    v1_val_ids: set[str] = set()
    if os.path.exists(v1_val_feat) and not args.tiny_smoke:
        va = torch.load(v1_val_feat, map_location="cpu", weights_only=False)
        v1_val_ids = {str(r["task_id"]) for r in va.get("records", [])}
        del va
    disjoint_tasks = [t for t in val_tasks if str(t.get("id")) not in v1_val_ids]

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        dev = torch.device("cpu")
        disjoint_tasks = disjoint_tasks[:4]
        args.n_bbh = 2
        args.n_math = 2
        args.k_ood = 2
        args.k_disjoint = 3
        args.rollout_bs = 2
        r1_max = r1_max_long = math_cot_max = 24
        st3 = px3 = st2 = px2 = None
        alpha_px = 0.5
    else:
        model, tok = load_native_model(args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev = next(model.parameters()).device
        r1_max, r1_max_long, math_cot_max = 384, 512, 768
        st3 = StopperV2Ensemble(os.path.join(args.v3_dir, "stopper_v3_step_ensemble.pt"), device=dev)
        px3 = PromptXAttnEnsemble(os.path.join(args.v3_dir, "stopper_v3_prompt_xattn.pt"), device=dev)
        meta = json.load(open(os.path.join(args.v3_dir, "stopper_v3_hybrid_meta.json"), encoding="utf-8"))
        alpha_px = float(meta.get("alpha_px", 0.5))
        st2_p = os.path.join(args.v2_dir, "stopper_v2_ensemble.pt")
        px2_p = os.path.join(args.v2_dir, "stopper_v2_prompt_xattn.pt")
        st2 = StopperV2Ensemble(st2_p, device=dev) if os.path.exists(st2_p) else None
        px2 = PromptXAttnEnsemble(px2_p, device=dev) if os.path.exists(px2_p) else None

    model.eval()
    htoks = resolve_halting_tokens(tok)
    inl_ext = InlineBatchedExtractor(model, tok)

    def _score_cand(feats: dict[str, Any], family: str, h1_q: float, degen: bool) -> dict[str, float]:
        if degen:
            return {"p_st3": 0.0, "p_px3": 0.0, "p_hyb3": 0.0, "p_hyb2": 0.0}
        s3 = st3.score_feats(feats, family, h1_q, feats["prompt_h"])["p_ans_noq"] if st3 else 0.5
        x3 = px3.score_feats(feats, family, h1_q)["p_ans_noq"] if px3 else s3
        h3 = alpha_px * x3 + (1.0 - alpha_px) * s3
        s2 = st2.score_feats(feats, family, h1_q, feats["prompt_h"])["p_ans_noq"] if st2 else 0.5
        x2 = px2.score_feats(feats, family, h1_q)["p_ans_noq"] if px2 else s2
        h2 = 0.5 * x2 + 0.5 * s2
        return {"p_st3": round(float(s3), 5), "p_px3": round(float(x3), 5), "p_hyb3": round(float(h3), 5), "p_hyb2": round(float(h2), 5)}

    summary: dict[str, Any] = {"adapter": args.adapter, "ood": {}, "adaptive_k8": {}}
    t_start = time.time()

    # =========================================================================
    # PART 1: Zero-Shot OOD Benchmarks (BBH Mode-2, MATH-L5 Plain-CoT, MATH-L5 Mode-2+ALU)
    # =========================================================================
    bbh_list = load_bbh_ood_tasks_fixed(limit=args.n_bbh, seed=999)
    math_raw = D.load_category("math_bench", limit=args.n_math, seed=999, difficulty="hard")

    ood_runs = [
        (
            "ood_bbh_mode2_alu",
            "bbh",
            bbh_list,
            [it["messages_mode2"] for it in bbh_list],
            r1_max,
            True,
        ),
        (
            "ood_math_l5_cot",
            "math_bench",
            math_raw,
            [build_messages(it, "cot") for it in math_raw],
            math_cot_max,
            False,
        ),
        (
            "ood_math_l5_mode2_alu",
            "math_bench",
            math_raw,
            [[{"role": "system", "content": SYS_MODE2_HALTING}, {"role": "user", "content": it["question"]}] for it in math_raw],
            r1_max_long,
            True,
        ),
    ]

    for run_name, cat_key, items_raw, msgs_list, cap_tok, use_alu_flag in ood_runs:
        t0 = time.time()
        p_all = [prompt_string(tok, m) for m in msgs_list]
        r_all = [it.get("prompt", it.get("question", "")) for it in items_raw]
        ood_items = [{"id": str(it.get("id")), "candidates": []} for it in items_raw]
        ood_ph: list[torch.Tensor | None] = [None] * len(items_raw)
        alu_hits_tot = 0

        # Greedy k=1
        for bi in range(0, len(items_raw), max(1, args.rollout_bs)):
            sl = list(range(bi, min(bi + max(1, args.rollout_bs), len(items_raw))))
            res_b = inl_ext.generate_fresh_batch_with_features(
                [p_all[i] for i in sl], [r_all[i] for i in sl], [cap_tok] * len(sl),
                htoks, temp=0.0, use_alu=use_alu_flag,
            )
            for i, r in zip(sl, res_b):
                ood_ph[i] = r["feats"]["prompt_h"]
                degen = bool(is_degenerate(r["raw_text"]))
                ok = bool(score_item(items_raw[i], r["raw_text"]) and not degen)
                ak = _ood_ans_key(cat_key, r["raw_text"])
                sc = _score_cand(r["feats"], cat_key, r["h1_q_t"], degen)
                alu_hits_tot += int(r.get("alu_hits", 0))
                ood_items[i]["candidates"].append({
                    "k": 1, **sc, "h1_q": round(float(r["h1_q_t"]), 5),
                    "alu_hits": int(r.get("alu_hits", 0)), "n_gen_toks": int(r["n_gen_toks"]),
                    "grade": {"ans_correct": ok, "process_valid": ok, "ans_key": ak},
                })

        # Sampled k=2..k_ood
        ojobs = [(i, k) for i in range(len(items_raw)) for k in range(2, args.k_ood + 1)]
        for bi in range(0, len(ojobs), max(1, args.rollout_bs)):
            ch = ojobs[bi : bi + max(1, args.rollout_bs)]
            res_b = inl_ext.generate_fresh_batch_with_features(
                [p_all[i] for i, _ in ch], [r_all[i] for i, _ in ch], [cap_tok] * len(ch),
                htoks, temp=args.temp, cached_prompt_h=[ood_ph[i] for i, _ in ch], use_alu=use_alu_flag,
            )
            for (i, k), r in zip(ch, res_b):
                degen = bool(is_degenerate(r["raw_text"]))
                ok = bool(score_item(items_raw[i], r["raw_text"]) and not degen)
                ak = _ood_ans_key(cat_key, r["raw_text"])
                sc = _score_cand(r["feats"], cat_key, r["h1_q_t"], degen)
                alu_hits_tot += int(r.get("alu_hits", 0))
                ood_items[i]["candidates"].append({
                    "k": k, **sc, "h1_q": round(float(r["h1_q_t"]), 5),
                    "alu_hits": int(r.get("alu_hits", 0)), "n_gen_toks": int(r["n_gen_toks"]),
                    "grade": {"ans_correct": ok, "process_valid": ok, "ans_key": ak},
                })

        y1 = np.array([int(x["candidates"][0]["grade"]["ans_correct"]) for x in ood_items], dtype=np.int64)
        def _oau(k):
            v = compute_auroc(y1, np.array([x["candidates"][0][k] for x in ood_items], dtype=np.float64))
            return None if math.isnan(v) else round(float(v), 4)

        summary["ood"][run_name] = {
            "n": len(ood_items),
            "K": args.k_ood,
            "alu_hits": alu_hits_tot,
            "pass1": _eval_slice_k(ood_items, args.k_ood, "p_hyb3", "pass1")["ans"],
            "mv4": _eval_slice_k(ood_items, args.k_ood, "p_hyb3", "mv")["ans"],
            "v3_step_wmv2": _eval_slice_k(ood_items, args.k_ood, "p_st3", "wmv2")["ans"],
            "v3_px_wmv2": _eval_slice_k(ood_items, args.k_ood, "p_px3", "wmv2")["ans"],
            "v3_hyb_wmv2": _eval_slice_k(ood_items, args.k_ood, "p_hyb3", "wmv2")["ans"],
            "v3_hyb_bo": _eval_slice_k(ood_items, args.k_ood, "p_hyb3", "bo")["ans"],
            "oracle": _eval_slice_k(ood_items, args.k_ood, "p_hyb3", "oracle")["ans"],
            "auroc_v3_step": _oau("p_st3"),
            "auroc_v3_px": _oau("p_px3"),
            "auroc_v3_hyb": _oau("p_hyb3"),
            "auroc_v2_hyb": _oau("p_hyb2"),
            "elapsed_min": round((time.time() - t0) / 60.0, 1),
        }
        print(f"[sat-ood] {run_name}: {json.dumps(summary['ood'][run_name])}", flush=True)

    # =========================================================================
    # PART 2: Adaptive K=8 Scaling Law on Strictly Unseen `disjoint_140` (ALU v2 + Stopper v3 + Blind Audit)
    # =========================================================================
    t_k8 = time.time()
    p_all = [prompt_string(tok, _halting_messages(t)) for t in disjoint_tasks]
    r_all = [t["prompt"] for t in disjoint_tasks]
    order = sorted(range(len(disjoint_tasks)), key=lambda i: len(p_all[i]))
    k8_items: list[dict[str, Any] | None] = [None] * len(disjoint_tasks)
    cached_ph: list[torch.Tensor | None] = [None] * len(disjoint_tasks)
    r1_alu_hits = 0

    for bi in range(0, len(order), max(1, args.rollout_bs)):
        idxs = order[bi : bi + max(1, args.rollout_bs)]
        caps = [r1_max_long if disjoint_tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i in idxs]
        res_b = inl_ext.generate_fresh_batch_with_features(
            [p_all[i] for i in idxs], [r_all[i] for i in idxs], caps, htoks, temp=0.0, use_alu=True
        )
        for idx, r in zip(idxs, res_b):
            t = disjoint_tasks[idx]
            cached_ph[idx] = r["feats"]["prompt_h"]
            degen = bool(is_degenerate(r["raw_text"]))
            g = grade_draft(t, r["raw_text"])
            aud = audit_symbolic_draft_blind(r["clean_draft"])
            sc = _score_cand(r["feats"], t["family"], r["h1_q_t"], degen)
            r1_alu_hits += int(r.get("alu_hits", 0))
            k8_items[idx] = {
                "task_id": t["id"],
                "family": t["family"],
                "subfamily": t.get("subfamily", t["family"]),
                "difficulty": t.get("difficulty", ""),
                "candidates": [{
                    "k": 1, **sc, "h1_q": round(float(r["h1_q_t"]), 5),
                    "alu_hits": int(r.get("alu_hits", 0)), "n_gen_toks": int(r["n_gen_toks"]),
                    "audit_n_viol": len(aud["violations"]),
                    "audit_has_ans": bool(aud["has_ans"]),
                    "audit_degen": bool(aud["degenerate"]),
                    "audit_violations": aud["violations"][:4],
                    "grade": g,
                }],
            }

    # Only expand tasks that do NOT pass high-confidence + clean-audit gate at R1!
    expand_idxs = []
    for idx in order:
        it = k8_items[idx]
        assert it is not None
        c0 = it["candidates"][0]
        clean0 = (c0["audit_n_viol"] == 0) and c0["audit_has_ans"] and (not c0["audit_degen"])
        if args.tiny_smoke or not (c0["p_hyb3"] >= args.tau_adapt and clean0):
            expand_idxs.append(idx)

    print(
        f"[sat-k8] R1 done in {(time.time()-t_k8)/60:.1f}m | alu_hits={r1_alu_hits} | "
        f"halted_at_R1={len(disjoint_tasks)-len(expand_idxs)}/{len(disjoint_tasks)} | "
        f"expanding {len(expand_idxs)} tasks to K={args.k_disjoint} ({len(expand_idxs)*(args.k_disjoint-1)} drafts)",
        flush=True,
    )

    jobs = [(idx, k) for idx in expand_idxs for k in range(2, args.k_disjoint + 1)]
    t_exp = time.time()
    for bi in range(0, len(jobs), max(1, args.rollout_bs)):
        ch = jobs[bi : bi + max(1, args.rollout_bs)]
        caps = [r1_max_long if disjoint_tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i, _ in ch]
        res_b = inl_ext.generate_fresh_batch_with_features(
            [p_all[i] for i, _ in ch], [r_all[i] for i, _ in ch], caps,
            htoks, temp=args.temp, cached_prompt_h=[cached_ph[i] for i, _ in ch], use_alu=True,
        )
        for (idx, k), r in zip(ch, res_b):
            t = disjoint_tasks[idx]
            degen = bool(is_degenerate(r["raw_text"]))
            g = grade_draft(t, r["raw_text"])
            aud = audit_symbolic_draft_blind(r["clean_draft"])
            sc = _score_cand(r["feats"], t["family"], r["h1_q_t"], degen)
            assert k8_items[idx] is not None
            k8_items[idx]["candidates"].append({
                "k": k, **sc, "h1_q": round(float(r["h1_q_t"]), 5),
                "alu_hits": int(r.get("alu_hits", 0)), "n_gen_toks": int(r["n_gen_toks"]),
                "audit_n_viol": len(aud["violations"]),
                "audit_has_ans": bool(aud["has_ans"]),
                "audit_degen": bool(aud["degenerate"]),
                "audit_violations": aud["violations"][:4],
                "grade": g,
            })
        if (bi // max(1, args.rollout_bs) + 1) % 15 == 0 or bi + len(ch) >= len(jobs):
            print(f"[sat-k8] expanded {min(bi+len(ch), len(jobs))}/{len(jobs)} | {(time.time()-t_exp)/60:.1f}m", flush=True)

    final_k8 = [x for x in k8_items if x is not None]
    with open(os.path.join(args.out_dir, "k8_disjoint_items.json"), "w", encoding="utf-8") as f:
        json.dump(final_k8, f, indent=2)

    slices = {
        "disjoint_140": final_k8,
        "disjoint_he_80": [x for x in final_k8 if x["difficulty"] in ("hard", "extreme")],
    }
    for sname, sub in slices.items():
        if not sub:
            continue
        res_s = {}
        for k_lim in sorted({1, min(4, args.k_disjoint), args.k_disjoint}):
            if k_lim == 1:
                res_s["K1_greedy_alu_v2"] = _eval_slice_k(sub, 1, "p_hyb3", "pass1")
            else:
                res_s[f"K{k_lim}_adapt_wmv2"] = _eval_slice_k(sub, k_lim, "p_hyb3", "adapt_wmv2", tau_adapt=args.tau_adapt, use_audit_weight=False)
                res_s[f"K{k_lim}_adapt_audit_wmv2"] = _eval_slice_k(sub, k_lim, "p_hyb3", "adapt_wmv2", tau_adapt=args.tau_adapt, use_audit_weight=True)
                res_s[f"K{k_lim}_adapt_px_audit_wmv2"] = _eval_slice_k(sub, k_lim, "p_px3", "adapt_wmv2", tau_adapt=args.tau_adapt, use_audit_weight=True)
                res_s[f"K{k_lim}_adapt_mv"] = _eval_slice_k(sub, k_lim, "p_hyb3", "adapt_mv", tau_adapt=args.tau_adapt, use_audit_weight=False)
                res_s[f"K{k_lim}_oracle"] = _eval_slice_k(sub, k_lim, "p_hyb3", "oracle")
        summary["adaptive_k8"][sname] = res_s

    per_fam = {}
    for fam in sorted({x["family"] for x in final_k8}):
        sub = [x for x in final_k8 if x["family"] == fam]
        per_fam[fam] = {
            "n": len(sub),
            "k1_p1": _eval_slice_k(sub, 1, "p_hyb3", "pass1")["ans"],
            "k4_adapt_audit": _eval_slice_k(sub, min(4, args.k_disjoint), "p_hyb3", "adapt_wmv2", tau_adapt=args.tau_adapt, use_audit_weight=True)["ans"],
            "k8_adapt_wmv2": _eval_slice_k(sub, args.k_disjoint, "p_hyb3", "adapt_wmv2", tau_adapt=args.tau_adapt, use_audit_weight=False)["ans"],
            "k8_adapt_audit": _eval_slice_k(sub, args.k_disjoint, "p_hyb3", "adapt_wmv2", tau_adapt=args.tau_adapt, use_audit_weight=True)["ans"],
            "k8_oracle": _eval_slice_k(sub, args.k_disjoint, "p_hyb3", "oracle")["ans"],
        }
    summary["per_family_disjoint"] = per_fam
    summary["elapsed_min"] = round((time.time() - t_start) / 60.0, 1)

    with open(os.path.join(args.out_dir, "saturday_ood_k8_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_md(summary, os.path.join(args.out_dir, "SATURDAY_OOD_K8_REPORT.md"))


def _write_md(s: dict[str, Any], path: str) -> None:
    lines = [
        "# Saturday Push A Report: Zero-Shot OOD (BBH & MATH-L5) + Adaptive K=8 (ALU v2 + Stopper v3 + Blind Audit)",
        "",
        f"- **Adapter:** `{s['adapter']}` | **Elapsed:** `{s['elapsed_min']} min`",
        "",
        "## 1. Zero-Shot OOD Benchmarks (`K=4` Fresh-KV + Stopper v3 + ALU v2)",
        "",
        "| Benchmark | n | ALU Hits | pass@1 | MV@4 | **Stopper v3 Hybrid wMV2@4** | PromptXAttn v3 wMV2@4 | Oracle@4 | v3 Hyb AUROC | v2 Hyb AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in s["ood"].items():
        lines.append(
            f"| `{name}` | {d['n']} | {d['alu_hits']} | {100*d['pass1']:.1f}% | {100*d['mv4']:.1f}% | "
            f"**{100*d['v3_hyb_wmv2']:.1f}%** | {100*d['v3_px_wmv2']:.1f}% | {100*d['oracle']:.1f}% | "
            f"{d['auroc_v3_hyb']} | {d['auroc_v2_hyb']} |"
        )
    lines.append("")

    for sname, rows in s["adaptive_k8"].items():
        lines.extend([
            f"## 2. Adaptive K-Scaling Law on `{sname}` (`ALU v2 + Stopper v3 + Blind Audit`)",
            "",
            "| Strategy | **Final Ans** | Δ vs p@1 | Valid | C→W | W→C | mean_T | Extra Toks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k, r in rows.items():
            lines.append(
                f"| `{k}` | **{100*r['ans']:.2f}%** | {r['delta_pp']:+.2f} | {100*r['valid']:.2f}% | "
                f"{100*r['c_to_w']:.2f}% | {100*r['w_to_c']:.2f}% | {r['mean_T']:.2f} | {r['mean_extra_toks']:.0f} |"
            )
        lines.append("")

    lines.extend([
        "## 3. Per-Family Breakdown on Strictly Unseen `disjoint_140` (Adaptive K=8 + ALU v2 + Blind Audit)",
        "",
        "| Family | n | K=1 p@1 | Adapt K=4 +Audit | Adapt K=8 wMV2 | **Adapt K=8 +Audit** | K=8 Oracle |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for fam, d in s["per_family_disjoint"].items():
        lines.append(
            f"| `{fam}` | {d['n']} | {100*d['k1_p1']:.1f}% | {100*d['k4_adapt_audit']:.1f}% | "
            f"{100*d['k8_adapt_wmv2']:.1f}% | **{100*d['k8_adapt_audit']:.1f}%** | {100*d['k8_oracle']:.1f}% |"
        )
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[sat-report] written -> {path}", flush=True)


if __name__ == "__main__":
    main()
