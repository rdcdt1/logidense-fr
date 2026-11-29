"""Stopper v4 + Listwise v4 Super-Trainer (Frontier-Hard v2 + Code RevEng & Modding + Legacy Replay).

Addresses the two gaps exposed by our pre-v4 Frontier-Hard baseline:
  1. Stopper v3 had zero training exposure to Frontier-Hard v2 (`0.860` zero-shot CoT AUROC,
     uncalibrated on Mode-2 Frontier-v2) and zero exposure to Python code (`code_live` / `code_hard` /
     `code_bug_localize_patch` / `code_mod_spec`).
  2. Listwise cross-candidate reranking (`NeuralListwiseStopper`) delivered `+18.2 pp` within-group
     pairwise lift on `train_features_v3_alu.pt` (`0.9322` vs `0.7500`, `Bo4=88.0% / 90.0% Oracle`).

Pipeline (`--stage extract|train|eval|all`, 100% leakage-free `rlvr_train` -> `rlvr_val`):
  - Stage `extract`:
      Extracts `K=4` Fresh-KV `+ALU v2` drafts from `adapters/native_mg_halt_v4_super/final` on
      `n_train=320` strictly `rlvr_train` tasks from `data/rlvr_v4_super_tasks.jsonl`
      (`45%` Frontier-Hard v2 + `35%` Code RevEng/Mod + `20%` Legacy Hard Replay = `1,280` drafts).
      Saves `stopper_lab/outputs/v4_super/train_features_v4_super.pt` in exact Stopper v3/Listwise format.
  - Stage `train`:
      Shared task-disjoint 18% internal cal split (`seed=4049`):
        1) 3-seed `DualHeadCompactStepTx` -> `stopper_v4_step_ensemble.pt`
        2) 3-seed `DualHeadPromptStepStopper` -> `stopper_v4_prompt_xattn.pt`
        3) 3-seed `NeuralListwiseStopper` (`K=4`) -> `listwise/stopper_v4_listwise_ensemble.pt`
      Calibrates `Hybrid6` (`alpha_px`) and `tau_stop` strictly on internal cal.
  - Stage `eval`:
      Evaluates strictly held-out `rlvr_val` (`frontier_v2` `n=50` + `code_reveng_mod` `n=80`)
      at `K=4` Fresh-KV `+ALU v2`, comparing `pass@1`, `Stopper v3 wMV2@4`, `Stopper v4 Hybrid wMV2@4`,
      `Stopper v4 + Listwise v4 + BlindCodeAudit`, and `Oracle@4`, with separate AUROC & Pairwise
      metrics on Frontier-Hard v2 vs Code RevEng/Mod!

Usage:
  python -u stopper_lab/train_stopper_v4_super.py --tiny-smoke --stage all
  python -u stopper_lab/train_stopper_v4_super.py --adapter adapters/native_mg_halt_v4_super/final --stage all
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Set Windows-safe single-thread weight loading before heavy model imports
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from native_symbolic import extract_round_text, score_native
from train_halting import (
    LONG_SUBFAMILIES,
    _halting_messages,
    load_tiny_smoke_model,
    resolve_halting_tokens,
)
from train_native_rlvr import is_degenerate, load_native_model, load_tasks, prompt_string

from stopper_lab.blind_code_audit import audit_super_draft_blind, blind_audit_penalty_weight
from stopper_lab.extract_rollouts import FAMILY_TO_ID
from stopper_lab.listwise_reranker import (
    ListwiseRerankerEnsemble,
    predict_listwise_groups,
    train_listwise_single,
)
from stopper_lab.run_post_phase2_enhancements import PromptXAttnEnsemble
from stopper_lab.step_parser import label_round_steps
from stopper_lab.stopper_v2 import InlineBatchedExtractor
from stopper_lab.train_eval_stoppers import (
    compute_auroc,
    compute_within_prompt_pairwise,
)
from stopper_lab.train_stopper_v2 import StopperV2Ensemble
from stopper_lab.train_stopper_v3_alu import stage_train_v3_both

TASKS_SUPER = os.path.join(ROOT, "data", "rlvr_v4_super_tasks.jsonl")
OUT_V4_DEFAULT = os.path.join(ROOT, "stopper_lab", "outputs", "v4_super")

FRONTIER_SUBS = frozenset({
    "ordering_csp_hard",
    "graph_waypoint_wsp",
    "arith_inverse_crt",
    "set_inclusion_exclusion",
    "disjunctive_nested_sat",
})
CODE_SUBS = frozenset({
    "code_invert_input",
    "code_bytecode_reveng",
    "code_bug_localize_patch",
    "code_mod_spec",
})


def _grade_super_draft(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Unified grader for Frontier-v2, Code RevEng/Mod, and Legacy tasks via `score_native`."""
    degen = bool(is_degenerate(raw_text))
    clean = extract_round_text(raw_text or "")
    sc = score_native(task.get("prompt", ""), clean, task)
    ans_ok = bool(sc.get("ans_correct", False)) and not degen
    proc_score = float(sc.get("process_score", 0.0))
    proc_valid = bool(sc.get("process_valid", proc_score >= 0.85 and ans_ok)) and not degen
    ak = str(sc.get("pred_sym") or sc.get("pred_nl") or "").strip()
    return {
        "ans_correct": ans_ok,
        "process_valid": proc_valid,
        "process_score": proc_score,
        "reward": float(sc.get("reward", 0.0)),
        "ans_key": ak,
        "degen": degen,
    }


def select_v4_super_train_tasks(train_tasks: list[dict[str, Any]], total_n: int, seed: int = 4049) -> list[dict[str, Any]]:
    """Balanced `rlvr_train` mix: 45% Frontier-v2 (5 subfams), 35% Code RevEng/Mod (4 subfams), 20% Legacy Hard."""
    assert all(t.get("split") == "rlvr_train" for t in train_tasks), "Leakage guard: non-rlvr_train task!"
    rng = random.Random(seed)
    by_sub: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    legacy: list[dict[str, Any]] = []
    for t in train_tasks:
        sf = str(t.get("subfamily", ""))
        if sf in FRONTIER_SUBS or sf in CODE_SUBS:
            by_sub[sf].append(t)
        else:
            legacy.append(t)

    n_front = max(len(FRONTIER_SUBS), int(round(0.45 * total_n)))
    n_code = max(len(CODE_SUBS), int(round(0.35 * total_n)))
    n_leg = max(0, total_n - n_front - n_code)

    picked: list[dict[str, Any]] = []
    per_f = max(1, n_front // len(FRONTIER_SUBS))
    for sf in sorted(FRONTIER_SUBS):
        grp = list(by_sub.get(sf, []))
        rng.shuffle(grp)
        picked.extend(grp[:per_f])

    per_c = max(1, n_code // len(CODE_SUBS))
    for sf in sorted(CODE_SUBS):
        grp = list(by_sub.get(sf, []))
        rng.shuffle(grp)
        picked.extend(grp[:per_c])

    if n_leg > 0 and legacy:
        rng.shuffle(legacy)
        picked.extend(legacy[:n_leg])

    rng.shuffle(picked)
    return picked[:total_n]


@torch.no_grad()
def stage_extract_v4_super(
    model,
    tok,
    htoks: dict[str, Any],
    inl_ext: InlineBatchedExtractor,
    train_tasks: list[dict[str, Any]],
    out_path: str,
    n_train: int = 320,
    K: int = 4,
    temp: float = 0.60,
    r1_max: int = 512,
    r1_max_long: int = 640,
    rollout_bs: int = 4,
    seed: int = 4049,
) -> dict[str, Any]:
    picked = select_v4_super_train_tasks(train_tasks, n_train, seed=seed)
    model.eval()
    t0 = time.time()

    p_strs = [prompt_string(tok, _halting_messages(t)) for t in picked]
    r_ps = [t["prompt"] for t in picked]
    caps = [
        r1_max_long if (t.get("subfamily") in LONG_SUBFAMILIES or t.get("subfamily") in CODE_SUBS or t.get("subfamily") in FRONTIER_SUBS) else r1_max
        for t in picked
    ]
    order = sorted(range(len(picked)), key=lambda i: len(p_strs[i]))

    records: list[dict[str, Any]] = []
    prompt_h_bank: dict[str, torch.Tensor] = {}
    cached_ph: list[torch.Tensor | None] = [None] * len(picked)
    alu_tot = 0

    def _pack_record(t: dict[str, Any], r: dict[str, Any], k: int) -> dict[str, Any]:
        tid = str(t["id"])
        fam = str(t.get("family", "other"))
        feats = r["feats"]
        if tid not in prompt_h_bank:
            prompt_h_bank[tid] = feats["prompt_h"]

        g = _grade_super_draft(t, r["raw_text"])
        cur_h = feats["step_h"]
        n_st = int(cur_h.size(0))
        sf = str(t.get("subfamily", fam))
        if sf in FRONTIER_SUBS or sf in CODE_SUBS:
            if g["process_valid"]:
                sv = [1] * n_st
                act_lbl, first_err = 0, -1
            else:
                sv = ([-1] * max(0, n_st - 1)) + ([0] if n_st > 0 else [])
                act_lbl, first_err = 1, max(0, n_st - 1)
        else:
            lbl = label_round_steps(t.get("prompt", ""), r["raw_text"], t, gold_aware=True)
            sv = [(-1 if x is None else int(x)) for x in lbl["step_valid"]]
            if len(sv) != n_st:
                sv = (sv + [-1] * n_st)[:n_st]
            act_lbl = int(lbl["action_label"])
            first_err = int(lbl["first_err_step"])

        aud = audit_super_draft_blind(r["clean_draft"], mode="mode2")
        return {
            "task_id": tid,
            "split": "rlvr_train",
            "source": "on_policy",
            "family": fam,
            "family_id": FAMILY_TO_ID.get(fam, FAMILY_TO_ID["other"]),
            "subfamily": sf,
            "difficulty": str(t.get("difficulty", "frontier_hard")),
            "episode_idx": k - 1,
            "round_idx": 0,
            "h1_q_t": round(float(r["h1_q_t"]), 5),
            "alu_hits": int(r.get("alu_hits", 0)),
            "round_valid": int(g["process_valid"]),
            "ans_correct": int(g["ans_correct"]),
            "process_score": float(g["process_score"]),
            "degenerate": int(g["degen"]),
            "action_label": act_lbl,
            "first_err_step": first_err,
            "cur_round_offset": 0,
            "n_draft_tokens": int(feats["n_draft_tokens"]),
            "n_cur_steps": int(cur_h.size(0)),
            "audit_clean": int(bool(aud["clean"])),
            "audit_n_viol": int(aud["n_violations"]),
            "step_h": cur_h,
            "step_dyn": feats["step_dyn"],
            "step_types": feats["step_types"],
            "step_rounds": torch.zeros_like(feats["step_rounds"]),
            "step_valid": torch.tensor(sv, dtype=torch.long),
            "win_h": feats["win_h"],
        }

    # Pass 1: Greedy k=1
    for bi in range(0, len(order), max(1, rollout_bs)):
        idxs = order[bi : bi + max(1, rollout_bs)]
        res_b = inl_ext.generate_fresh_batch_with_features(
            [p_strs[i] for i in idxs], [r_ps[i] for i in idxs], [caps[i] for i in idxs],
            htoks, temp=0.0, use_alu=True,
        )
        for idx, r in zip(idxs, res_b):
            cached_ph[idx] = r["feats"]["prompt_h"]
            alu_tot += int(r.get("alu_hits", 0))
            records.append(_pack_record(picked[idx], r, k=1))
        if ((bi // max(1, rollout_bs)) + 1) % 8 == 0 or bi + max(1, rollout_bs) >= len(order):
            n_ok_now = sum(int(x["ans_correct"]) for x in records)
            print(f"  [v4-extract] R1 {len(records)}/{len(order)} ans={100*n_ok_now/max(1,len(records)):.1f}% alu={alu_tot} ({(time.time()-t0)/60:.1f}m)", flush=True)

    # Pass 2: K-1 Fresh-KV samples
    if K > 1:
        jobs = [(idx, k) for idx in order for k in range(2, K + 1)]
        for bi in range(0, len(jobs), max(1, rollout_bs)):
            ch = jobs[bi : bi + max(1, rollout_bs)]
            res_b = inl_ext.generate_fresh_batch_with_features(
                [p_strs[i] for i, _ in ch], [r_ps[i] for i, _ in ch], [caps[i] for i, _ in ch],
                htoks, temp=temp, cached_prompt_h=[cached_ph[i] for i, _ in ch], use_alu=True,
            )
            for (idx, k), r in zip(ch, res_b):
                alu_tot += int(r.get("alu_hits", 0))
                records.append(_pack_record(picked[idx], r, k=k))
            if ((bi // max(1, rollout_bs)) + 1) % 12 == 0 or bi + max(1, rollout_bs) >= len(jobs):
                done_p2 = min(len(jobs), bi + max(1, rollout_bs))
                n_ok_now = sum(int(x["ans_correct"]) for x in records)
                print(f"  [v4-extract] K-samples {done_p2}/{len(jobs)} tot_ans={100*n_ok_now/max(1,len(records)):.1f}% alu={alu_tot} ({(time.time()-t0)/60:.1f}m)", flush=True)

    n_ok = sum(int(x["ans_correct"]) for x in records)
    n_val = sum(int(x["round_valid"]) for x in records)
    bundle = {
        "split": "rlvr_train_v4_super",
        "d_lm": inl_ext.d_lm,
        "tap_layers": inl_ext.tap_layers,
        "n_taps": inl_ext.n_taps,
        "prompt_h_bank": prompt_h_bank,
        "meta": {
            "n_tasks": len(picked),
            "K": K,
            "n_records": len(records),
            "ans_rate": round(n_ok / max(1, len(records)), 4),
            "valid_rate": round(n_val / max(1, len(records)), 4),
            "alu_hits_total": alu_tot,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        },
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(bundle, out_path)
    print(f"[stopper-v4] Extracted {len(records)} drafts ({len(picked)} tasks x K={K}) -> {out_path} | {bundle['meta']}", flush=True)
    return bundle


def stage_train_v4_super(feat_path: str, out_dir: str, tiny_smoke: bool = False) -> dict[str, Any]:
    """Train BOTH Stopper v4 Hybrid (StepTx + PromptXAttn) AND Listwise v4 (`NeuralListwiseStopper`)."""
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if (torch.cuda.is_available() and not tiny_smoke) else "cpu")

    # 1. Train 3-seed StepTx + 3-seed PromptXAttn via proven v3 trainer
    v3_meta = stage_train_v3_both(
        feat_path=feat_path,
        out_dir=out_dir,
        device=dev,
        seeds=(42,) if tiny_smoke else (42, 123, 777),
        epochs=2 if tiny_smoke else 28,
        batch_size=8 if tiny_smoke else 32,
        split_seed=4049,
    )
    for src_nm, dst_nm in (
        ("stopper_v3_step_ensemble.pt", "stopper_v4_step_ensemble.pt"),
        ("stopper_v3_prompt_xattn.pt", "stopper_v4_prompt_xattn.pt"),
        ("stopper_v3_hybrid_meta.json", "stopper_v4_hybrid_meta.json"),
    ):
        sp = os.path.join(out_dir, src_nm)
        dp = os.path.join(out_dir, dst_nm)
        if os.path.exists(sp):
            if os.path.exists(dp):
                os.remove(dp)
            os.replace(sp, dp)

    # 2. Train 3-seed Listwise v4 (`NeuralListwiseStopper`) on the exact same K=4 task groups
    lw_dir = os.path.join(out_dir, "listwise")
    os.makedirs(lw_dir, exist_ok=True)
    bundle = torch.load(feat_path, map_location="cpu", weights_only=False)
    p_bank = bundle["prompt_h_bank"]
    d_lm = int(bundle["d_lm"])
    n_taps = int(bundle["n_taps"])

    by_tid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bundle["records"]:
        by_tid[str(r["task_id"])].append(r)
    tids = sorted(by_tid.keys())
    rng = random.Random(4049)
    rng.shuffle(tids)
    n_cal = max(2, int(round(0.18 * len(tids))))
    cal_tids = set(tids[:n_cal])
    fit_groups = [by_tid[t] for t in tids if t not in cal_tids]
    cal_groups = [by_tid[t] for t in tids if t in cal_tids]

    lw_seeds = (42,) if tiny_smoke else (42, 137, 2026)
    lw_epochs = 2 if tiny_smoke else 30
    lw_sds: list[dict[str, Any]] = []
    cal_ans_preds = []
    for sd in lw_seeds:
        m_lw, _ = train_listwise_single(
            fit_groups=fit_groups, cal_groups=cal_groups, p_bank=p_bank,
            d_lm=d_lm, n_taps=n_taps, device=torch.device("cpu"),
            seed=sd, epochs=lw_epochs, group_batch_size=4 if tiny_smoke else 12,
        )
        lw_sds.append({k: v.cpu() for k, v in m_lw.state_dict().items()})
        pr = predict_listwise_groups(m_lw, cal_groups, p_bank, device=torch.device("cpu"))
        cal_ans_preds.append(pr["z_ans"])

    mean_cal_z = np.mean(cal_ans_preds, axis=0)
    cal_flat = [{"task_id": r["task_id"], "round_valid": int(r["ans_correct"])} for g in cal_groups for r in g]
    y_cal = np.array([r["round_valid"] for r in cal_flat], dtype=np.int64)
    au_lw = compute_auroc(y_cal, mean_cal_z)
    pw_lw, _ = compute_within_prompt_pairwise(cal_flat, mean_cal_z)

    lw_out = os.path.join(lw_dir, "stopper_v4_listwise_ensemble.pt")
    torch.save({
        "d_lm": d_lm,
        "n_taps": n_taps,
        "d_model": 128,
        "nhead": 4,
        "n_multimax_heads": 16,
        "use_prompt_xattn": True,
        "seeds": list(lw_seeds),
        "state_dicts": lw_sds,
        "cal_metrics": {
            "n_cal_groups": len(cal_groups),
            "ans_auroc": None if math.isnan(au_lw) else round(float(au_lw), 4),
            "within_pair_ans": None if math.isnan(pw_lw) else round(float(pw_lw), 4),
        },
    }, lw_out)

    summary = {
        "hybrid_v4": v3_meta,
        "listwise_v4": {
            "ckpt": lw_out,
            "n_cal_groups": len(cal_groups),
            "ans_auroc": None if math.isnan(au_lw) else round(float(au_lw), 4),
            "within_pair_ans": None if math.isnan(pw_lw) else round(float(pw_lw), 4),
        },
        "out_dir": out_dir,
    }
    with open(os.path.join(out_dir, "stopper_v4_train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[stopper-v4] Training complete -> {out_dir} | listwise_cal={summary['listwise_v4']}", flush=True)
    return summary


@torch.no_grad()
def stage_eval_v4_super(
    model,
    tok,
    htoks: dict[str, Any],
    inl_ext: InlineBatchedExtractor,
    val_tasks: list[dict[str, Any]],
    v4_dir: str,
    v3_dir: str,
    n_frontier: int = 50,
    n_code: int = 80,
    K: int = 4,
    temp: float = 0.60,
    rollout_bs: int = 4,
    max_new: int = 640,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Paired K=4 evaluation on held-out `rlvr_val` (`frontier_v2` + `code_reveng_mod`)."""
    assert all(t.get("split") == "rlvr_val" for t in val_tasks), "Leakage guard: non-rlvr_val task!"
    dev = next(model.parameters()).device

    def _strat(pool: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        by_sf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for t in pool:
            by_sf[t["subfamily"]].append(t)
        out = []
        sfs = sorted(by_sf)
        per = max(1, n // max(1, len(sfs)))
        for sf in sfs:
            grp = list(by_sf[sf])
            rng.shuffle(grp)
            out.extend(grp[:per])
        return out[:n]

    f_pool = [t for t in val_tasks if t.get("subfamily") in FRONTIER_SUBS]
    c_pool = [t for t in val_tasks if t.get("subfamily") in CODE_SUBS]
    eval_sets = {
        "frontier_v2": _strat(f_pool, n_frontier, seed=2026),
        "code_reveng_mod": _strat(c_pool, n_code, seed=2026),
    }

    st4 = StopperV2Ensemble(os.path.join(v4_dir, "stopper_v4_step_ensemble.pt"), dev)
    px4 = PromptXAttnEnsemble(os.path.join(v4_dir, "stopper_v4_prompt_xattn.pt"), dev)
    lw4 = ListwiseRerankerEnsemble(os.path.join(v4_dir, "listwise", "stopper_v4_listwise_ensemble.pt"), torch.device("cpu"))
    meta4 = json.load(open(os.path.join(v4_dir, "stopper_v4_hybrid_meta.json"), encoding="utf-8"))
    alpha4 = float(meta4.get("alpha_px", 0.5))

    st3_p = os.path.join(v3_dir, "stopper_v3_step_ensemble.pt")
    px3_p = os.path.join(v3_dir, "stopper_v3_prompt_xattn.pt")
    st3 = StopperV2Ensemble(st3_p, dev) if (not tiny_smoke and os.path.exists(st3_p)) else None
    px3 = PromptXAttnEnsemble(px3_p, dev) if (not tiny_smoke and os.path.exists(px3_p)) else None

    def _wmv2(cands: list[dict[str, Any]], key: str, use_audit: bool = False) -> dict[str, Any]:
        by_k: dict[str, float] = collections.defaultdict(float)
        def _eff(c):
            return float(c[key]) * (float(c["audit_w"]) if use_audit else 1.0)
        for c in cands:
            ak = c.get("ans_key", "")
            if ak:
                by_k[ak] += max(1e-5, _eff(c)) ** 2.0
        if by_k:
            top = max(by_k.items(), key=lambda kv: kv[1])[0]
            return max([c for c in cands if c.get("ans_key", "") == top], key=_eff)
        return max(cands, key=_eff)

    report: dict[str, Any] = {"suites": {}}
    for sname, tasks in eval_sets.items():
        if not tasks:
            continue
        p_strs = [prompt_string(tok, _halting_messages(t)) for t in tasks]
        r_ps = [t["prompt"] for t in tasks]
        order = sorted(range(len(tasks)), key=lambda i: len(p_strs[i]))
        groups: list[list[dict[str, Any]]] = [[] for _ in tasks]
        cached_ph: list[torch.Tensor | None] = [None] * len(tasks)

        def _append_cand(idx: int, k: int, r: dict[str, Any]) -> None:
            t = tasks[idx]
            g = _grade_super_draft(t, r["raw_text"])
            aud = audit_super_draft_blind(r["clean_draft"], mode="mode2")
            s4 = st4.score_feats(r["feats"], t["family"], r["h1_q_t"], r["feats"]["prompt_h"])["p_ans_noq"]
            p4 = px4.score_feats(r["feats"], t["family"], r["h1_q_t"])["p_ans_noq"]
            h4 = alpha4 * p4 + (1.0 - alpha4) * s4
            h3 = 0.5 * (
                (st3.score_feats(r["feats"], t["family"], r["h1_q_t"], r["feats"]["prompt_h"])["p_ans_noq"] if st3 else 0.5)
                + (px3.score_feats(r["feats"], t["family"], r["h1_q_t"])["p_ans_noq"] if px3 else 0.5)
            )
            groups[idx].append({
                "task_id": str(t["id"]), "k": k, **g,
                "p_v4_hyb": float(h4), "p_v3_hyb": float(h3),
                "audit_w": blind_audit_penalty_weight(aud),
                "alu_hits": int(r.get("alu_hits", 0)),
                "n_gen_toks": int(r["n_gen_toks"]),
                "feats": r["feats"],
            })

        for bi in range(0, len(order), max(1, rollout_bs)):
            idxs = order[bi : bi + max(1, rollout_bs)]
            res_b = inl_ext.generate_fresh_batch_with_features(
                [p_strs[i] for i in idxs], [r_ps[i] for i in idxs], [max_new] * len(idxs),
                htoks, temp=0.0, use_alu=True,
            )
            for idx, r in zip(idxs, res_b):
                cached_ph[idx] = r["feats"]["prompt_h"]
                _append_cand(idx, 1, r)

        if K > 1:
            jobs = [(idx, k) for idx in order for k in range(2, K + 1)]
            for bi in range(0, len(jobs), max(1, rollout_bs)):
                ch = jobs[bi : bi + max(1, rollout_bs)]
                res_b = inl_ext.generate_fresh_batch_with_features(
                    [p_strs[i] for i, _ in ch], [r_ps[i] for i, _ in ch], [max_new] * len(ch),
                    htoks, temp=temp, cached_prompt_h=[cached_ph[i] for i, _ in ch], use_alu=True,
                )
                for (idx, k), r in zip(ch, res_b):
                    _append_cand(idx, k, r)

        flat_recs, all_v3, all_v4, all_lw = [], [], [], []
        for grp in groups:
            lw_out_list = lw4.score_candidate_group(
                [c["feats"] for c in grp],
                [c["alu_hits"] for c in grp],
            )
            for c, lw_d in zip(grp, lw_out_list):
                c["p_v4_lw"] = float(lw_d["p_lw_ans"])
                c["p_v4_blend"] = 0.5 * c["p_v4_hyb"] + 0.5 * c["p_v4_lw"]
                flat_recs.append({"task_id": c["task_id"], "ans_correct": int(c["ans_correct"]), "round_valid": int(c["ans_correct"])})
                all_v3.append(c["p_v3_hyb"])
                all_v4.append(c["p_v4_hyb"])
                all_lw.append(c["p_v4_lw"])

        n = max(1, len(groups))
        y_arr = np.array([r["ans_correct"] for r in flat_recs], dtype=np.int64)
        au_v3 = compute_auroc(y_arr, np.array(all_v3))
        au_v4 = compute_auroc(y_arr, np.array(all_v4))
        au_lw = compute_auroc(y_arr, np.array(all_lw))
        pw_v4, _ = compute_within_prompt_pairwise(flat_recs, np.array(all_v4))
        pw_lw, _ = compute_within_prompt_pairwise(flat_recs, np.array(all_lw))

        report["suites"][sname] = {
            "n": n,
            "K": K,
            "pass1": round(sum(int(g[0]["ans_correct"]) for g in groups) / n, 4),
            "v3_wmv2": round(sum(int(_wmv2(g, "p_v3_hyb")["ans_correct"]) for g in groups) / n, 4),
            "v4_hyb_wmv2": round(sum(int(_wmv2(g, "p_v4_hyb")["ans_correct"]) for g in groups) / n, 4),
            "v4_lw_audit_wmv2": round(sum(int(_wmv2(g, "p_v4_blend", use_audit=True)["ans_correct"]) for g in groups) / n, 4),
            "oracle": round(sum(int(any(c["ans_correct"] for c in g)) for g in groups) / n, 4),
            "auroc_v3": None if math.isnan(au_v3) else round(float(au_v3), 4),
            "auroc_v4_hyb": None if math.isnan(au_v4) else round(float(au_v4), 4),
            "auroc_v4_lw": None if math.isnan(au_lw) else round(float(au_lw), 4),
            "pair_v4_hyb": None if math.isnan(pw_v4) else round(float(pw_v4), 4),
            "pair_v4_lw": None if math.isnan(pw_lw) else round(float(pw_lw), 4),
        }
        print(f"[stopper-v4-eval] {sname:16s}: {json.dumps(report['suites'][sname])}", flush=True)

    out_json = os.path.join(v4_dir, "STOPPER_V4_SUPER_EVAL.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stopper v4 + Listwise v4 Super-Trainer")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v4_super", "final"))
    ap.add_argument("--tasks", default=TASKS_SUPER)
    ap.add_argument("--out-dir", default=OUT_V4_DEFAULT)
    ap.add_argument("--v3-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu"))
    ap.add_argument("--stage", choices=("extract", "train", "eval", "all"), default="all")
    ap.add_argument("--n-train", type=int, default=320)
    ap.add_argument("--n-frontier-val", type=int, default=50)
    ap.add_argument("--n-code-val", type=int, default=80)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--rollout-bs", type=int, default=4)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    feat_path = os.path.join(args.out_dir, "train_features_v4_super.pt")
    all_tasks = load_tasks(args.tasks)
    train_tasks = [t for t in all_tasks if t.get("split") == "rlvr_train"]
    val_tasks = [t for t in all_tasks if t.get("split") == "rlvr_val"]

    need_lm = args.stage in ("extract", "eval", "all")
    model = tok = htoks = inl_ext = None
    if need_lm:
        if args.tiny_smoke:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
            args.n_train = 12
            args.n_frontier_val = 5
            args.n_code_val = 4
            args.K = 2
            args.rollout_bs = 2
        else:
            model, tok = load_native_model(args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=True)
        model.eval()
        htoks = resolve_halting_tokens(tok)
        inl_ext = InlineBatchedExtractor(model, tok)

    if args.stage in ("extract", "all"):
        stage_extract_v4_super(
            model=model, tok=tok, htoks=htoks, inl_ext=inl_ext,
            train_tasks=train_tasks, out_path=feat_path,
            n_train=args.n_train, K=args.K,
            r1_max=24 if args.tiny_smoke else 512,
            r1_max_long=24 if args.tiny_smoke else 640,
            rollout_bs=args.rollout_bs,
        )

    if args.stage in ("train", "all"):
        stage_train_v4_super(feat_path=feat_path, out_dir=args.out_dir, tiny_smoke=args.tiny_smoke)

    if args.stage in ("eval", "all"):
        stage_eval_v4_super(
            model=model, tok=tok, htoks=htoks, inl_ext=inl_ext,
            val_tasks=val_tasks, v4_dir=args.out_dir, v3_dir=args.v3_dir,
            n_frontier=args.n_frontier_val, n_code=args.n_code_val,
            K=args.K, rollout_bs=args.rollout_bs,
            max_new=24 if args.tiny_smoke else 640,
            tiny_smoke=args.tiny_smoke,
        )


if __name__ == "__main__":
    main()
