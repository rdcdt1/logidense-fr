"""Track-3 Stopper v3 on ALU Drafts + Paired Thinker v3 Evaluation + OOD BBH & MATH Level-5.

Eliminates Stopper v2's distribution shift on Native Symbolic ALU drafts by training
BOTH 3-seed `DualHeadCompactStepTx` AND 3-seed `DualHeadPromptStepStopper` directly on
ALU-enabled Thinker v3 rollouts using 15.2x faster `InlineBatchedExtractor(..., use_alu=True)`:

  Stage `extract`:
    - `280` strictly `rlvr_train` tasks (ZERO `rlvr_val` leakage!) x K=4 fresh-KV (`T=0.60`,
      `use_alu=True`) weighted toward the structural frontier (`ordering 30%`, `graph 30%`,
      `disjunctive 16%`, `logic 8%`, `arithmetic 8%`, `set 8%`, 75% H/E) = 1,120 ALU drafts
    - `+ 140` strictly `rlvr_train` `gold_trace_2r` synthetic corrupted/clean pairs
    - Saved to `stopper_lab/outputs/v3_alu/train_features_v3_alu.pt`

  Stage `train`:
    - Shared task-disjoint 18% internal cal split (`seed=3037`, on-policy tasks)
    - Trains 3-seed `DualHeadCompactStepTx (d=128)` -> `stopper_v3_step_ensemble.pt`
    - Trains 3-seed `DualHeadPromptStepStopper (d=128)` -> `stopper_v3_prompt_xattn.pt`
    - Calibrates `no-q` Hybrid6 blend weight `alpha_px` & `tau_stop` strictly on internal cal

  Stage `eval`:
    - Full `n=200` `rlvr_val` (`disjoint_140`, `disjoint_he_80`, `overlap_s999`, `full_val`)
      paired ALU evaluation comparing Stopper v3 vs Stopper v2 on the EXACT same Thinker v3
      + ALU drafts (`pass@1`, `Bo4`, `wMV2@4`, `Adaptive wMV2@4`, `MV@4`, `Oracle@4`)
    - Side-by-side comparison vs Thinker v2 No-ALU (`eval_items_v2.json`) and Thinker v2 +ALU
      (`results/alu_ablation/alu_eval_items.json`)
    - Zero-shot OOD BBH (`n=40` hard, K=4) + OOD MATH Level-5 (`math_bench`, `n=50` hard, K=4)
    - Writes `stopper_lab/outputs/v3_alu/TRACK3_V3_ALU_REPORT.md`

Usage:
  python -u stopper_lab/train_stopper_v3_alu.py --tiny-smoke --stage all
  python -u stopper_lab/train_stopper_v3_alu.py --adapter adapters/native_mg_halt_v3/final --stage all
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
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import SYS_MODE2_HALTING
from train_halting import (
    LONG_SUBFAMILIES,
    _halting_messages,
    load_tiny_smoke_model,
    resolve_halting_tokens,
)
from train_native_rlvr import is_degenerate, load_native_model, load_tasks, prompt_string

from stopper_lab.extract_rollouts import (
    FAMILY_TO_ID,
    HookedFeatureExtractor,
    extract_synthetic_corrupt_augment,
)
from stopper_lab.models import count_parameters
from stopper_lab.phase1_ablation import grade_draft
from stopper_lab.run_post_phase2_enhancements import PromptXAttnEnsemble
from stopper_lab.step_parser import label_round_steps
from stopper_lab.stopper_v2 import (
    InlineBatchedExtractor,
    LateFusionStack,
    evaluate_v2_predictions,
    load_bbh_ood_tasks_fixed,
    predict_stopper_v2,
    train_stopper_v2,
)
from stopper_lab.train_eval_stoppers import (
    calibrate_optimal_tau,
    compute_auroc,
    compute_within_prompt_pairwise,
)
from stopper_lab.train_stopper_v2 import (
    DualHeadCompactStepTx,
    StopperV2Ensemble,
    _apply_late_stack,
    _build_batch_v2,
    _fit_late_stack_3,
    _pairwise_rank_loss,
    _predict_dual,
    _q_to_logit,
)


# --------------------------------------------------------------------------- #
# Stage 1: Fast Inline-KV ALU Feature Extraction (100% rlvr_train ONLY!)
# --------------------------------------------------------------------------- #
def _select_v3_train_tasks(train_tasks: list[dict], total_n: int, seed: int = 3037) -> list[dict]:
    """Stratified rlvr_train mix targeting structural frontier + clean ALU replay."""
    rng = random.Random(seed)
    fam_ratios = {
        "ordering": 0.30,
        "graph": 0.30,
        "disjunctive": 0.16,
        "logic": 0.08,
        "arithmetic": 0.08,
        "set": 0.08,
    }
    prio_subfams = {"ordering_rank", "graph_weighted_path", "graph_shortest_path"}
    by_fam: dict[str, list[dict]] = collections.defaultdict(list)
    for t in train_tasks:
        by_fam[t.get("family", "other")].append(t)

    picked: list[dict] = []
    used: set[str] = set()
    for fam, ratio in fam_ratios.items():
        n_f = max(1, int(round(total_n * ratio)))
        cand = list(by_fam.get(fam, []))
        if not cand:
            continue
        he = [t for t in cand if t.get("difficulty") in ("hard", "extreme")]
        med = [t for t in cand if t.get("difficulty") == "medium"]
        rng.shuffle(he)
        rng.shuffle(med)
        he.sort(key=lambda t: (0 if t.get("subfamily") in prio_subfams else 1))
        n_he = min(len(he), int(round(0.75 * n_f)))
        n_med = min(len(med), n_f - n_he)
        sub = he[:n_he] + med[:n_med]
        if len(sub) < n_f:
            rem = [t for t in (he[n_he:] + med[n_med:]) if t["id"] not in {x["id"] for x in sub}]
            sub.extend(rem[: n_f - len(sub)])
        for t in sub:
            if t["id"] not in used:
                picked.append(t)
                used.add(t["id"])
    rng.shuffle(picked)
    return picked[:total_n]


@torch.no_grad()
def stage_extract_v3_alu(
    model,
    tok,
    htoks: dict[str, Any],
    inl_ext: InlineBatchedExtractor,
    train_tasks: list[dict],
    out_path: str,
    n_train: int = 280,
    K: int = 4,
    n_synth: int = 140,
    temp: float = 0.60,
    r1_max: int = 384,
    r1_max_long: int = 512,
    rollout_bs: int = 8,
    seed: int = 3037,
) -> dict[str, Any]:
    assert all(t.get("split") == "rlvr_train" for t in train_tasks), "Leakage guard: non-rlvr_train task passed!"
    model.eval()
    partial_path = out_path + ".partial"

    selected = _select_v3_train_tasks(train_tasks, n_train, seed=seed)
    selected.sort(key=lambda t: len(t.get("prompt", "")))

    records: list[dict[str, Any]] = []
    prompt_h_bank: dict[str, torch.Tensor] = {}
    start_ti = 0
    if os.path.exists(partial_path):
        prev = torch.load(partial_path, map_location="cpu", weights_only=False)
        records = list(prev.get("records", []))
        prompt_h_bank = dict(prev.get("prompt_h_bank", {}))
        start_ti = int(prev.get("next_ti", 0))
        print(f"[v3-extract] resumed {partial_path} at {start_ti}/{len(selected)} ({len(records)} recs)", flush=True)

    tasks_per_batch = max(1, rollout_bs // max(1, K))
    t0 = time.time()
    tot_toks = 0
    tot_alu = 0
    fam_dist = collections.Counter(t.get("family") for t in selected)
    print(
        f"[v3-extract] tasks={len(selected)} x K={K} fresh-KV INLINE+ALU "
        f"(T={temp}, bs={tasks_per_batch*K}) | fam={dict(fam_dist)}",
        flush=True,
    )

    for bi in range(start_ti, len(selected), tasks_per_batch):
        bt = selected[bi : bi + tasks_per_batch]
        p_strs: list[str] = []
        r_prompts: list[str] = []
        caps: list[int] = []
        meta_lanes: list[tuple[int, int]] = []
        for ti, t in enumerate(bt):
            ps = prompt_string(tok, _halting_messages(t))
            rp = t.get("prompt", "")
            cap = r1_max_long if t.get("subfamily") in LONG_SUBFAMILIES else r1_max
            for k in range(K):
                p_strs.append(ps)
                r_prompts.append(rp)
                caps.append(cap)
                meta_lanes.append((ti, k))

        inl_res = inl_ext.generate_fresh_batch_with_features(
            p_strs, r_prompts, caps, htoks, temp=temp, use_alu=True
        )
        for slot, (ti, k) in enumerate(meta_lanes):
            task = bt[ti]
            tid = str(task["id"])
            fam = task.get("family", "other")
            item = inl_res[slot]
            tot_toks += int(item["n_gen_toks"])
            tot_alu += int(item.get("alu_hits", 0))

            feats = item["feats"]
            if tid not in prompt_h_bank:
                prompt_h_bank[tid] = feats["prompt_h"]

            lbl = label_round_steps(task.get("prompt", ""), item["raw_text"], task, gold_aware=True)
            cur_h = feats["step_h"]
            sv = [(-1 if x is None else int(x)) for x in lbl["step_valid"]]
            if len(sv) != cur_h.size(0):
                sv = (sv + [-1] * cur_h.size(0))[: cur_h.size(0)]

            records.append({
                "task_id": tid,
                "split": "rlvr_train",
                "source": "on_policy",
                "family": fam,
                "family_id": FAMILY_TO_ID.get(fam, FAMILY_TO_ID["other"]),
                "subfamily": task.get("subfamily", fam),
                "difficulty": task.get("difficulty", "hard"),
                "episode_idx": k,
                "round_idx": 0,
                "h1_q_t": round(float(item["h1_q_t"]), 5),
                "alu_hits": int(item.get("alu_hits", 0)),
                "round_valid": int(lbl["round_valid"]),
                "ans_correct": int(bool(lbl["ans_correct"])) if lbl["ans_correct"] is not None else int(lbl["round_valid"]),
                "process_score": float(lbl["process_score"]),
                "degenerate": int(lbl["degenerate"]),
                "action_label": int(lbl["action_label"]),
                "first_err_step": int(lbl["first_err_step"]),
                "cur_round_offset": 0,
                "n_draft_tokens": int(feats["n_draft_tokens"]),
                "n_cur_steps": int(cur_h.size(0)),
                "step_h": cur_h,
                "step_dyn": feats["step_dyn"],
                "step_types": feats["step_types"],
                "step_rounds": torch.zeros_like(feats["step_rounds"]),
                "step_valid": torch.tensor(sv, dtype=torch.long),
                "win_h": feats["win_h"],
            })

        done = min(bi + len(bt), len(selected))
        if done % max(tasks_per_batch * 12, 24) == 0 or done == len(selected):
            dt = max(1e-3, time.time() - t0)
            n_v = sum(r["round_valid"] for r in records)
            n_a = sum(r["ans_correct"] for r in records)
            print(
                f"[v3-extract] {done}/{len(selected)} tasks -> {len(records)} drafts "
                f"(valid={100*n_v/max(1,len(records)):.1f}%, ans={100*n_a/max(1,len(records)):.1f}%, "
                f"alu_hits={tot_alu}) | {tot_toks/dt:.1f} tok/s | {dt/60:.1f}m",
                flush=True,
            )
            if done < len(selected):
                torch.save({"next_ti": done, "records": records, "prompt_h_bank": prompt_h_bank}, partial_path)

    if n_synth > 0:
        t_sy = time.time()
        hook_ext = HookedFeatureExtractor(model, tok, tap_layers=inl_ext.tap_layers)
        synth_recs, synth_pb = extract_synthetic_corrupt_augment(
            model, tok, hook_ext, train_tasks, limit=n_synth, seed=seed + 13
        )
        for r in synth_recs:
            off = int(r.get("cur_round_offset", 0))
            if off > 0:
                r["step_h"] = r["step_h"][off:]
                r["step_dyn"] = r["step_dyn"][off:]
                r["step_types"] = r["step_types"][off:]
                r["step_valid"] = r["step_valid"][off:]
                r["cur_round_offset"] = 0
            r["step_rounds"] = torch.zeros_like(r["step_rounds"][off:])
            r["round_idx"] = 0
            if int(r.get("ans_correct", -1)) < 0:
                r["ans_correct"] = int(r["round_valid"])
        records.extend(synth_recs)
        prompt_h_bank.update(synth_pb)
        print(f"[v3-extract] +{len(synth_recs)} synthetic gold_trace_2r records in {time.time()-t_sy:.1f}s", flush=True)

    bundle = {
        "split": "rlvr_train_v3_alu",
        "d_lm": inl_ext.d_lm,
        "tap_layers": inl_ext.tap_layers,
        "n_taps": inl_ext.n_taps,
        "prompt_h_bank": prompt_h_bank,
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(bundle, out_path)
    if os.path.exists(partial_path):
        try:
            os.remove(partial_path)
        except OSError:
            pass
    print(f"[v3-extract] saved {len(records)} records -> {out_path}", flush=True)
    return bundle


# --------------------------------------------------------------------------- #
# Stage 2: Train BOTH 3-Seed Ensembles (StepTx + PromptXAttn) + Hybrid Meta
# --------------------------------------------------------------------------- #
def stage_train_v3_both(
    feat_path: str,
    out_dir: str,
    device: torch.device,
    seeds: tuple[int, ...] = (42, 123, 777),
    epochs: int = 28,
    batch_size: int = 32,
    lr: float = 1e-3,
    split_seed: int = 3037,
) -> dict[str, Any]:
    bundle = torch.load(feat_path, map_location="cpu", weights_only=False)
    all_recs = list(bundle["records"])
    p_bank = bundle["prompt_h_bank"]
    d_lm = int(bundle["d_lm"])
    n_taps = int(bundle["n_taps"])

    onp_tids = sorted({str(r["task_id"]) for r in all_recs if r.get("source") == "on_policy"})
    rng_sp = random.Random(split_seed)
    rng_sp.shuffle(onp_tids)
    cal_tids = set(onp_tids[: max(2, int(round(0.18 * len(onp_tids))))])

    fit_recs = [r for r in all_recs if str(r["task_id"]) not in cal_tids]
    cal_recs = [r for r in all_recs if str(r["task_id"]) in cal_tids and r.get("source") == "on_policy"]
    if len(cal_recs) < 4:
        cal_recs = [r for r in all_recs if str(r["task_id"]) in cal_tids]

    by_tid: dict[str, list[dict]] = collections.defaultdict(list)
    for r in fit_recs:
        by_tid[str(r["task_id"])].append(r)
    fit_tids = list(by_tid.keys())

    y_cal_proc = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)
    y_cal_ans = np.array([int(r.get("ans_correct", r["round_valid"])) for r in cal_recs], dtype=np.int64)
    z_cal_q = np.array([_q_to_logit(r.get("h1_q_t", 0.5)) for r in cal_recs], dtype=np.float64)

    print(
        f"[v3-train] fit={len(fit_recs)} recs ({len(fit_tids)} tasks) | "
        f"cal={len(cal_recs)} on-policy ALU recs ({len(cal_tids)} tasks) | dev={device}",
        flush=True,
    )

    # --- A. 3-Seed DualHeadCompactStepTx ---
    n_vp = sum(int(r["round_valid"]) for r in fit_recs)
    pw_proc = torch.tensor(min(4.0, max(0.25, (len(fit_recs) - n_vp) / max(1, n_vp))), dtype=torch.float32, device=device)
    n_ap = sum(int(r.get("ans_correct", r["round_valid"])) for r in fit_recs)
    pw_ans = torch.tensor(min(4.0, max(0.25, (len(fit_recs) - n_ap) / max(1, n_ap))), dtype=torch.float32, device=device)

    st_sds, st_cp_all, st_ca_all = [], [], []
    for s in seeds:
        torch.manual_seed(s)
        rng = random.Random(s)
        m = DualHeadCompactStepTx(d_lm=d_lm, n_layers=n_taps, d_model=128, nhead=4, num_enc_layers=1, dropout=0.20).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_sc = -1.0
        best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        for _ in range(epochs):
            m.train()
            rng.shuffle(fit_tids)
            ordered = [r for tid in fit_tids for r in by_tid[tid]]
            for i in range(0, len(ordered), batch_size):
                b = _build_batch_v2(ordered[i : i + batch_size], p_bank, device=device, prefix_drop=0.20, rng=rng)
                opt.zero_grad(set_to_none=True)
                out = m(b)
                loss = F.binary_cross_entropy_with_logits(out["proc_logit"], b["y_stop"], pos_weight=pw_proc)
                loss = loss + F.binary_cross_entropy_with_logits(out["ans_logit"], b["y_ans"], pos_weight=pw_ans)
                vm = (b["step_valid"] >= 0) & b["step_mask"]
                if vm.any():
                    loss = loss + 0.75 * F.binary_cross_entropy_with_logits(out["step_logits"][vm], b["step_valid"][vm].float())
                loss = loss + 0.45 * _pairwise_rank_loss(out["proc_logit"], b["y_stop"], b["task_group"])
                loss = loss + 0.45 * _pairwise_rank_loss(out["ans_logit"], b["y_ans"], b["task_group"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            sched.step()
            cp, ca = _predict_dual(m, cal_recs, p_bank, device)
            au_p, au_a = compute_auroc(y_cal_proc, cp), compute_auroc(y_cal_ans, ca)
            comb = 0.4 * (0.5 if math.isnan(au_p) else au_p) + 0.6 * (0.5 if math.isnan(au_a) else au_a)
            if comb > best_sc:
                best_sc = comb
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        cp, ca = _predict_dual(m, cal_recs, p_bank, device)
        st_cp_all.append(cp)
        st_ca_all.append(ca)
        st_sds.append(best_sd)
        print(
            f"  [StepTx v3] seed={s} params={count_parameters(m)} | "
            f"cal proc_AUROC={compute_auroc(y_cal_proc, cp):.4f} ans_AUROC={compute_auroc(y_cal_ans, ca):.4f}",
            flush=True,
        )

    st_cp = np.mean(st_cp_all, axis=0)
    st_ca = np.mean(st_ca_all, axis=0)
    stack_proc = _fit_late_stack_3(st_cp, st_ca, z_cal_q, y_cal_proc, l2=0.05)
    stack_ans = _fit_late_stack_3(st_cp, st_ca, z_cal_q, y_cal_ans, l2=0.05)
    cal_st_noq = 1.0 / (1.0 + np.exp(-np.clip(st_ca, -30, 30)))
    tau_st = max(0.72, min(0.90, float(calibrate_optimal_tau(st_ca, y_cal_ans, temp_scale=1.0, beta=0.5))))

    step_ckpt = os.path.join(out_dir, "stopper_v3_step_ensemble.pt")
    torch.save({
        "d_lm": d_lm,
        "n_taps": n_taps,
        "tap_layers": bundle.get("tap_layers"),
        "d_model": 128,
        "nhead": 4,
        "num_enc_layers": 1,
        "n_multimax_heads": 16,
        "seeds": list(seeds),
        "state_dicts": st_sds,
        "stack_proc": stack_proc,
        "stack_ans": stack_ans,
        "tau_stop_ans": round(tau_st, 4),
        "cal_metrics": {
            "n_cal": len(cal_recs),
            "proc_auroc_noq": round(float(compute_auroc(y_cal_proc, st_cp)), 4),
            "ans_auroc_noq": round(float(compute_auroc(y_cal_ans, st_ca)), 4),
        },
    }, step_ckpt)
    print(
        f"[v3-train] StepTx v3 ENSEMBLE cal (no-q): proc_AUROC={compute_auroc(y_cal_proc, st_cp):.4f} "
        f"ans_AUROC={compute_auroc(y_cal_ans, st_ca):.4f} tau={tau_st:.3f} -> {step_ckpt}",
        flush=True,
    )

    # --- B. 3-Seed DualHeadPromptStepStopper ---
    px_sds, px_cp_all, px_ca_all = [], [], []
    for s in seeds:
        m, _, rep = train_stopper_v2(
            bundle, val_bundle=None, device=device,
            d_model=128, nhead=4, num_enc_layers=1, dropout=0.20,
            use_prompt_xattn=True, use_pair_loss=True,
            epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=3e-2,
            prefix_drop_prob=0.20, seed=s, fixed_cal_tids=cal_tids,
        )
        pv = predict_stopper_v2(m, cal_recs, p_bank, device=device)
        px_cp_all.append(pv["z_proc"])
        px_ca_all.append(pv["z_ans"])
        px_sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        print(
            f"  [PromptXAttn v3] seed={s} | cal proc_AUROC={compute_auroc(y_cal_proc, pv['z_proc']):.4f} "
            f"ans_AUROC={compute_auroc(y_cal_ans, pv['z_ans']):.4f} gate={rep['aux']['prompt_gate']:.4f}",
            flush=True,
        )

    px_cp = np.mean(px_cp_all, axis=0)
    px_ca = np.mean(px_ca_all, axis=0)
    px_stack = LateFusionStack.fit(px_cp, px_ca, cal_recs, l2=0.05)
    sc_px_noq = px_stack.score_arrays(px_cp, px_ca, q_t=None)
    cal_px_noq = sc_px_noq["ans_prob"]
    m_px_cal = evaluate_v2_predictions("prompt_xattn_v3_ens3", cal_recs, sc_px_noq["proc_prob"], cal_px_noq, tau_stop=px_stack.params["tau_stop"])

    px_ckpt = os.path.join(out_dir, "stopper_v3_prompt_xattn.pt")
    torch.save({
        "kind": "dual_head_prompt_step_v3_alu_ensemble",
        "d_lm": d_lm,
        "n_taps": n_taps,
        "tap_layers": bundle.get("tap_layers"),
        "d_model": 128,
        "nhead": 4,
        "num_enc_layers": 1,
        "use_prompt_xattn": True,
        "seeds": list(seeds),
        "state_dicts": px_sds,
        "stack_params": px_stack.params,
        "cal_metrics": m_px_cal,
    }, px_ckpt)
    print(
        f"[v3-train] PromptXAttn v3 ENSEMBLE cal (no-q): proc_AUROC={m_px_cal['auroc']} "
        f"ans_AUROC={m_px_cal['ans_auroc']} pair_ans={m_px_cal['within_prompt_ans_pair']} -> {px_ckpt}",
        flush=True,
    )

    # --- C. Calibrate Hybrid6 no-q blend weight alpha_px strictly on internal cal ---
    best_alpha, best_au = 0.5, -1.0
    for a in (0.0, 0.25, 0.50, 0.75, 1.0):
        blend = a * cal_px_noq + (1.0 - a) * cal_st_noq
        au = compute_auroc(y_cal_ans, blend)
        if not math.isnan(au) and au > best_au:
            best_au = au
            best_alpha = a
    hyb_cal = best_alpha * cal_px_noq + (1.0 - best_alpha) * cal_st_noq
    hyb_logits = np.log(np.clip(hyb_cal, 1e-5, 1 - 1e-5) / (1.0 - np.clip(hyb_cal, 1e-5, 1 - 1e-5)))
    tau_hyb = max(0.75, min(0.90, float(calibrate_optimal_tau(hyb_logits, y_cal_ans, temp_scale=1.0, beta=0.5))))
    pw_hyb, pw_n = compute_within_prompt_pairwise(
        [{"task_id": r["task_id"], "round_valid": int(r.get("ans_correct", r["round_valid"]))} for r in cal_recs],
        hyb_cal,
    )
    meta = {
        "alpha_px": best_alpha,
        "tau_stop_hyb": round(tau_hyb, 4),
        "cal_n": len(cal_recs),
        "cal_step_ans_auroc": round(float(compute_auroc(y_cal_ans, cal_st_noq)), 4),
        "cal_px_ans_auroc": round(float(compute_auroc(y_cal_ans, cal_px_noq)), 4),
        "cal_hyb_ans_auroc": round(float(best_au), 4),
        "cal_hyb_within_pair_ans": None if math.isnan(pw_hyb) else round(float(pw_hyb), 4),
        "cal_hyb_within_pair_n": int(pw_n),
    }
    meta_path = os.path.join(out_dir, "stopper_v3_hybrid_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[v3-train] Hybrid6 v3 meta: {json.dumps(meta)} -> {meta_path}", flush=True)
    return meta


# --------------------------------------------------------------------------- #
# Selection & OOD Answer-Key Helpers
# --------------------------------------------------------------------------- #
def _select_candidate(cands: list[dict], score_key: str, mode: str, tau_stop: float) -> tuple[dict, int, int]:
    if mode == "bo4":
        return max(cands, key=lambda x: x[score_key]), len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode in ("wmv", "wmv2", "adaptive_wmv2"):
        if mode == "adaptive_wmv2" and cands[0][score_key] >= tau_stop:
            return cands[0], 1, 0
        pw = 2.0 if "2" in mode else 1.0
        by_k: dict[str, float] = collections.defaultdict(float)
        for c in cands:
            ak = c["grade"]["ans_key"]
            if ak:
                by_k[ak] += max(1e-4, float(c[score_key])) ** pw
        if by_k:
            top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
            ch = max([c for c in cands if c["grade"]["ans_key"] == top_ak], key=lambda x: x[score_key])
        else:
            ch = max(cands, key=lambda x: x[score_key])
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode == "mv4":
        cnt = collections.Counter(c["grade"]["ans_key"] for c in cands if c["grade"]["ans_key"])
        if cnt:
            top_ak = max(
                cnt.items(),
                key=lambda kv: (kv[1], max(c[score_key] for c in cands if c["grade"]["ans_key"] == kv[0])),
            )[0]
            ch = max([c for c in cands if c["grade"]["ans_key"] == top_ak], key=lambda x: x[score_key])
        else:
            ch = max(cands, key=lambda x: x[score_key])
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode == "oracle":
        ch = max(cands, key=lambda x: (int(x["grade"]["ans_correct"]), int(x["grade"]["process_valid"]), x[score_key]))
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    raise ValueError(mode)


def _summarize_slice(items: list[dict], score_key: str, mode: str, tau_stop: float) -> dict[str, Any]:
    n = max(1, len(items))
    p1_ok = ans_ok = val_ok = c2w = w2c = sum_T = sum_ex = 0
    for it in items:
        cands = it["candidates"]
        g1 = cands[0]["grade"]
        ch, used_t, ex_t = _select_candidate(cands, score_key, mode, tau_stop)
        gf = ch["grade"]
        c1, cf, vf = bool(g1["ans_correct"]), bool(gf["ans_correct"]), bool(gf["process_valid"])
        p1_ok += int(c1); ans_ok += int(cf); val_ok += int(vf)
        c2w += int(c1 and not cf); w2c += int((not c1) and cf)
        sum_T += used_t; sum_ex += ex_t
    return {
        "n": len(items),
        "pass1": round(p1_ok / n, 4),
        "ans": round(ans_ok / n, 4),
        "delta_pp": round(100.0 * (ans_ok - p1_ok) / n, 2),
        "valid": round(val_ok / n, 4),
        "c_to_w": round(c2w / n, 4),
        "w_to_c": round(w2c / n, 4),
        "mean_T": round(sum_T / n, 2),
        "mean_extra_toks": round(sum_ex / n, 1),
    }


def _ood_ans_key(cat: str, text: str) -> str:
    if not text:
        return ""
    if cat == "bbh":
        pm = re.findall(r"\(([A-Z])\)", text)
        if pm:
            return pm[-1]
        pm2 = re.search(r"answer\s*(?:is|:)?\s*\(?([A-Z])\)?", text, re.IGNORECASE)
        return pm2.group(1).upper() if pm2 else ""
    if cat == "math_bench":
        from eval.datasets import _extract_boxed
        from eval.score import _norm_math

        b = _extract_boxed(text)
        if b is None:
            m = re.search(r"(?:ANS:|answer\s*(?:is|:|=))\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
            b = m.group(1).strip() if m else text.strip().splitlines()[-1]
        return _norm_math(b)
    return ""


# --------------------------------------------------------------------------- #
# Stage 3: Full n=200 Disjoint Paired ALU Eval + OOD BBH & MATH Level-5
# --------------------------------------------------------------------------- #
@torch.no_grad()
def stage_eval_v3_all(
    model,
    tok,
    htoks: dict[str, Any],
    inl_ext: InlineBatchedExtractor,
    val_tasks: list[dict],
    out_dir: str,
    v2_dir: str,
    adapter_label: str,
    K: int = 4,
    temp: float = 0.60,
    r1_max: int = 384,
    r1_max_long: int = 512,
    rollout_bs: int = 8,
    n_bbh: int = 40,
    n_math: int = 50,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    v1_val_feat = os.path.join(ROOT, "stopper_lab", "outputs", "features", "val_features.pt")
    v1_val_ids: set[str] = set()
    if os.path.exists(v1_val_feat) and not tiny_smoke:
        va = torch.load(v1_val_feat, map_location="cpu", weights_only=False)
        v1_val_ids = {str(r["task_id"]) for r in va.get("records", [])}
        del va
    for i, t in enumerate(val_tasks):
        t["_in_stopper_val"] = (i == 0) if tiny_smoke else (str(t.get("id")) in v1_val_ids)

    # Load Stopper v3 + Stopper v2 ensembles for head-to-head scoring on the exact same drafts
    st3_p = os.path.join(out_dir, "stopper_v3_step_ensemble.pt")
    px3_p = os.path.join(out_dir, "stopper_v3_prompt_xattn.pt")
    meta_p = os.path.join(out_dir, "stopper_v3_hybrid_meta.json")
    st3 = StopperV2Ensemble(st3_p, device=dev) if os.path.exists(st3_p) else None
    px3 = PromptXAttnEnsemble(px3_p, device=dev) if os.path.exists(px3_p) else None
    hyb_meta = json.load(open(meta_p, encoding="utf-8")) if os.path.exists(meta_p) else {"alpha_px": 0.5, "tau_stop_hyb": 0.80}
    alpha_px = float(hyb_meta.get("alpha_px", 0.5))
    tau_stop = float(hyb_meta.get("tau_stop_hyb", 0.80))

    st2_p = os.path.join(v2_dir, "stopper_v2_ensemble.pt")
    px2_p = os.path.join(v2_dir, "stopper_v2_prompt_xattn.pt")
    st2 = StopperV2Ensemble(st2_p, device=dev) if (os.path.exists(st2_p) and not tiny_smoke) else None
    px2 = PromptXAttnEnsemble(px2_p, device=dev) if (os.path.exists(px2_p) and not tiny_smoke) else None

    def _score_all(feats: dict[str, Any], family: str, h1_q: float, degen: bool) -> dict[str, float]:
        if degen:
            return {
                "p_st3": 0.0, "p_px3": 0.0, "p_hyb3": 0.0,
                "p_st2": 0.0, "p_px2": 0.0, "p_hyb2": 0.0,
            }
        p_h = feats["prompt_h"]
        s3 = st3.score_feats(feats, family, h1_q, p_h)["p_ans_noq"] if st3 else 0.5
        x3 = px3.score_feats(feats, family, h1_q)["p_ans_noq"] if px3 else s3
        h3 = alpha_px * x3 + (1.0 - alpha_px) * s3
        s2 = st2.score_feats(feats, family, h1_q, p_h)["p_ans_noq"] if st2 else 0.5
        x2 = px2.score_feats(feats, family, h1_q)["p_ans_noq"] if px2 else s2
        h2 = 0.5 * x2 + 0.5 * s2
        return {
            "p_st3": round(float(s3), 5),
            "p_px3": round(float(x3), 5),
            "p_hyb3": round(float(h3), 5),
            "p_st2": round(float(s2), 5),
            "p_px2": round(float(x2), 5),
            "p_hyb2": round(float(h2), 5),
        }

    # --- 1. Full n=200 rlvr_val Inline-KV ALU Pass 1 (Greedy) + Pass 2 (K-1 Fresh-KV) ---
    p_all = [prompt_string(tok, _halting_messages(t)) for t in val_tasks]
    r_all = [t["prompt"] for t in val_tasks]
    order = sorted(range(len(val_tasks)), key=lambda i: len(p_all[i]))
    eval_items: list[dict[str, Any] | None] = [None] * len(val_tasks)
    cached_ph: list[torch.Tensor | None] = [None] * len(val_tasks)

    t0 = time.time()
    r1_alu_hits = 0
    for bi in range(0, len(order), max(1, rollout_bs)):
        idxs = order[bi : bi + max(1, rollout_bs)]
        caps = [r1_max_long if val_tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i in idxs]
        res_b = inl_ext.generate_fresh_batch_with_features(
            [p_all[i] for i in idxs], [r_all[i] for i in idxs], caps, htoks, temp=0.0, use_alu=True
        )
        for idx, r in zip(idxs, res_b):
            t = val_tasks[idx]
            cached_ph[idx] = r["feats"]["prompt_h"]
            degen = bool(is_degenerate(r["raw_text"]))
            g = grade_draft(t, r["raw_text"])
            sc = _score_all(r["feats"], t["family"], r["h1_q_t"], degen)
            r1_alu_hits += int(r.get("alu_hits", 0))
            eval_items[idx] = {
                "task_id": t["id"],
                "family": t["family"],
                "subfamily": t.get("subfamily", t["family"]),
                "difficulty": t.get("difficulty", ""),
                "in_stopper_v1_val": bool(t["_in_stopper_val"]),
                "candidates": [{
                    "k": 1,
                    **sc,
                    "h1_q": round(float(r["h1_q_t"]), 5),
                    "alu_hits": int(r.get("alu_hits", 0)),
                    "n_gen_toks": int(r["n_gen_toks"]),
                    "grade": g,
                    "clean_draft": r["clean_draft"],
                }],
            }
        if (bi // max(1, rollout_bs) + 1) % 5 == 0 or bi + len(idxs) >= len(order):
            done_n = min(bi + len(idxs), len(order))
            ok_n = sum(1 for x in eval_items if x is not None and x["candidates"][0]["grade"]["ans_correct"])
            print(
                f"[v3-eval R1] {done_n}/{len(order)} | +ALU p@1={100*ok_n/max(1,done_n):.2f}% "
                f"| alu_hits={r1_alu_hits} | {(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    # Pass 2: K-1 fresh-KV samples for every task where ANY ensemble or safety check doesn't halt at >=0.92
    # (Always sample all tasks with p_hyb3 < 0.92 or p_hyb2 < 0.92 so Bo4/wMV2/Oracle@4 are fair!)
    t1 = time.time()
    jobs = [(idx, k) for idx in order for k in range(2, K + 1)]
    for bi in range(0, len(jobs), max(1, rollout_bs)):
        chunk = jobs[bi : bi + max(1, rollout_bs)]
        caps = [r1_max_long if val_tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i, _ in chunk]
        res_b = inl_ext.generate_fresh_batch_with_features(
            [p_all[i] for i, _ in chunk],
            [r_all[i] for i, _ in chunk],
            caps,
            htoks,
            temp=temp,
            cached_prompt_h=[cached_ph[i] for i, _ in chunk],
            use_alu=True,
        )
        for (idx, k), r in zip(chunk, res_b):
            t = val_tasks[idx]
            degen = bool(is_degenerate(r["raw_text"]))
            g = grade_draft(t, r["raw_text"])
            sc = _score_all(r["feats"], t["family"], r["h1_q_t"], degen)
            assert eval_items[idx] is not None
            eval_items[idx]["candidates"].append({
                "k": k,
                **sc,
                "h1_q": round(float(r["h1_q_t"]), 5),
                "alu_hits": int(r.get("alu_hits", 0)),
                "n_gen_toks": int(r["n_gen_toks"]),
                "grade": g,
            })
        if (bi // max(1, rollout_bs) + 1) % 15 == 0 or bi + len(chunk) >= len(jobs):
            print(f"[v3-eval R2..{K}] {min(bi+len(chunk), len(jobs))}/{len(jobs)} | {(time.time()-t1)/60:.1f}m", flush=True)

    final_items = [x for x in eval_items if x is not None]
    with open(os.path.join(out_dir, "v3_alu_eval_items.json"), "w", encoding="utf-8") as f:
        json.dump(final_items, f, indent=2)

    # Load prior baselines for paired comparison
    no_alu_map = {}
    p_v2_noalu = os.path.join(v2_dir, "eval_items_v2.json")
    if os.path.exists(p_v2_noalu) and not tiny_smoke:
        no_alu_map = {str(x["task_id"]): x for x in json.load(open(p_v2_noalu, encoding="utf-8"))}
    v2_alu_map = {}
    p_v2_alu = os.path.join(ROOT, "results", "alu_ablation", "alu_eval_items.json")
    if os.path.exists(p_v2_alu) and not tiny_smoke:
        v2_alu_map = {str(x["task_id"]): x for x in json.load(open(p_v2_alu, encoding="utf-8"))}

    slices = {
        "disjoint_all": [x for x in final_items if not x["in_stopper_v1_val"]],
        "disjoint_he": [x for x in final_items if (not x["in_stopper_v1_val"]) and x["difficulty"] in ("hard", "extreme")],
        "overlap_s999": [x for x in final_items if x["in_stopper_v1_val"]],
        "full_val": final_items,
    }

    summary: dict[str, Any] = {
        "adapter": adapter_label,
        "alpha_px": alpha_px,
        "tau_stop": tau_stop,
        "total_r1_alu_hits": r1_alu_hits,
        "slices": {},
        "auroc_r1": {},
        "per_family_disjoint": {},
        "per_subfamily_full": {},
    }

    for sname, sub in slices.items():
        if not sub:
            continue
        y1 = np.array([int(x["candidates"][0]["grade"]["ans_correct"]) for x in sub], dtype=np.int64)
        def _au(k):
            v = compute_auroc(y1, np.array([x["candidates"][0][k] for x in sub], dtype=np.float64))
            return None if math.isnan(v) else round(float(v), 4)
        summary["auroc_r1"][sname] = {
            "n": len(sub),
            "v3_step_auroc": _au("p_st3"),
            "v3_px_auroc": _au("p_px3"),
            "v3_hyb_auroc": _au("p_hyb3"),
            "v2_hyb_auroc": _au("p_hyb2") if (st2 or px2) else None,
        }
        strats = {
            "v3_alu_pass1": _summarize_slice(sub, "p_hyb3", "adaptive_wmv2", 2.0),
            "v3_step_wmv2": _summarize_slice(sub, "p_st3", "wmv2", tau_stop),
            "v3_px_wmv2": _summarize_slice(sub, "p_px3", "wmv2", tau_stop),
            "v3_hyb_bo4": _summarize_slice(sub, "p_hyb3", "bo4", tau_stop),
            "v3_hyb_wmv2": _summarize_slice(sub, "p_hyb3", "wmv2", tau_stop),
            "v3_hyb_adapt_wmv2": _summarize_slice(sub, "p_hyb3", "adaptive_wmv2", tau_stop),
            "v2_hyb_wmv2_on_v3": _summarize_slice(sub, "p_hyb2", "wmv2", 0.80),
            "v3_mv4": _summarize_slice(sub, "p_hyb3", "mv4", tau_stop),
            "v3_oracle_pass4": _summarize_slice(sub, "p_hyb3", "oracle", tau_stop),
        }
        summary["slices"][sname] = strats

    for fam in sorted({x["family"] for x in slices["disjoint_all"]}):
        f_sub = [x for x in slices["disjoint_all"] if x["family"] == fam]
        n = len(f_sub)
        p1_v3 = sum(int(x["candidates"][0]["grade"]["ans_correct"]) for x in f_sub) / n
        val_v3 = sum(int(x["candidates"][0]["grade"]["process_valid"]) for x in f_sub) / n
        wmv_v3 = _summarize_slice(f_sub, "p_hyb3", "wmv2", tau_stop)["ans"]
        wmv_v2_on_v3 = _summarize_slice(f_sub, "p_hyb2", "wmv2", 0.80)["ans"]
        orc_v3 = _summarize_slice(f_sub, "p_hyb3", "oracle", tau_stop)["ans"]
        b_noalu = [no_alu_map[str(x["task_id"])] for x in f_sub if str(x["task_id"]) in no_alu_map]
        b_v2alu = [v2_alu_map[str(x["task_id"])] for x in f_sub if str(x["task_id"]) in v2_alu_map]
        summary["per_family_disjoint"][fam] = {
            "n": n,
            "v2_noalu_p1": round(sum(int(b["candidates"][0]["grade"]["ans_correct"]) for b in b_noalu) / max(1, len(b_noalu)), 4) if b_noalu else None,
            "v2_alu_p1": round(sum(int(b["candidates"][0]["grade"]["ans_correct"]) for b in b_v2alu) / max(1, len(b_v2alu)), 4) if b_v2alu else None,
            "v3_alu_p1": round(p1_v3, 4),
            "v3_alu_valid": round(val_v3, 4),
            "v3_s3_wmv2": wmv_v3,
            "v3_s2_wmv2": wmv_v2_on_v3,
            "v3_oracle4": orc_v3,
        }

    for sf in sorted({x["subfamily"] for x in final_items}):
        s_sub = [x for x in final_items if x["subfamily"] == sf]
        n = len(s_sub)
        b_v2alu = [v2_alu_map[str(x["task_id"])] for x in s_sub if str(x["task_id"]) in v2_alu_map]
        summary["per_subfamily_full"][sf] = {
            "n": n,
            "v2_alu_p1": round(sum(int(b["candidates"][0]["grade"]["ans_correct"]) for b in b_v2alu) / max(1, len(b_v2alu)), 4) if b_v2alu else None,
            "v3_alu_p1": round(sum(int(x["candidates"][0]["grade"]["ans_correct"]) for x in s_sub) / n, 4),
            "v3_alu_valid": round(sum(int(x["candidates"][0]["grade"]["process_valid"]) for x in s_sub) / n, 4),
            "v3_s3_wmv2": _summarize_slice(s_sub, "p_hyb3", "wmv2", tau_stop)["ans"],
            "v3_oracle4": _summarize_slice(s_sub, "p_hyb3", "oracle", tau_stop)["ans"],
        }

    # --- 2. Zero-Shot OOD BBH (K=4) & OOD MATH Level-5 (K=4, Mode-2 + ALU) ---
    summary["ood"] = {}
    if not tiny_smoke:
        try:
            from eval import datasets as D
            from eval.score import score_item

            ood_specs = [
                ("bbh", load_bbh_ood_tasks_fixed(limit=n_bbh, seed=999), r1_max),
            ]
            math_raw = D.load_category("math_bench", limit=n_math, seed=999, difficulty="hard")
            math_tasks = [
                {
                    "id": str(it["id"]),
                    "family": "math_bench",
                    "category": "math_bench",
                    "prompt": it["question"],
                    "question": it["question"],
                    "gold": it["gold"],
                    "meta": it.get("meta", {}),
                    "messages_mode2": [
                        {"role": "system", "content": SYS_MODE2_HALTING},
                        {"role": "user", "content": it["question"]},
                    ],
                }
                for it in math_raw
            ]
            ood_specs.append(("math_bench_mode2_alu", math_tasks, r1_max_long))

            for ood_name, ood_list, ood_cap in ood_specs:
                t_ood = time.time()
                op_all = [prompt_string(tok, it["messages_mode2"]) for it in ood_list]
                or_all = [it["prompt"] for it in ood_list]
                cat_key = "bbh" if ood_name == "bbh" else "math_bench"
                ood_items: list[dict[str, Any]] = [{"task": it, "candidates": []} for it in ood_list]
                ood_ph: list[torch.Tensor | None] = [None] * len(ood_list)
                alu_tot = 0

                # Pass 1 greedy + Pass 2 K-1 sampled
                for bi in range(0, len(ood_list), max(1, rollout_bs)):
                    sl = list(range(bi, min(bi + max(1, rollout_bs), len(ood_list))))
                    res_b = inl_ext.generate_fresh_batch_with_features(
                        [op_all[i] for i in sl], [or_all[i] for i in sl], [ood_cap] * len(sl),
                        htoks, temp=0.0, use_alu=True,
                    )
                    for i, r in zip(sl, res_b):
                        ood_ph[i] = r["feats"]["prompt_h"]
                        degen = bool(is_degenerate(r["raw_text"]))
                        ok = bool(score_item(ood_list[i], r["raw_text"]) and not degen)
                        ak = _ood_ans_key(cat_key, r["raw_text"])
                        sc = _score_all(r["feats"], cat_key, r["h1_q_t"], degen)
                        alu_tot += int(r.get("alu_hits", 0))
                        ood_items[i]["candidates"].append({
                            "k": 1, **sc, "h1_q": float(r["h1_q_t"]), "n_gen_toks": int(r["n_gen_toks"]),
                            "grade": {"ans_correct": ok, "process_valid": ok, "ans_key": ak},
                        })

                ojobs = [(i, k) for i in range(len(ood_list)) for k in range(2, K + 1)]
                for bi in range(0, len(ojobs), max(1, rollout_bs)):
                    ch = ojobs[bi : bi + max(1, rollout_bs)]
                    res_b = inl_ext.generate_fresh_batch_with_features(
                        [op_all[i] for i, _ in ch], [or_all[i] for i, _ in ch], [ood_cap] * len(ch),
                        htoks, temp=temp, cached_prompt_h=[ood_ph[i] for i, _ in ch], use_alu=True,
                    )
                    for (i, k), r in zip(ch, res_b):
                        degen = bool(is_degenerate(r["raw_text"]))
                        ok = bool(score_item(ood_list[i], r["raw_text"]) and not degen)
                        ak = _ood_ans_key(cat_key, r["raw_text"])
                        sc = _score_all(r["feats"], cat_key, r["h1_q_t"], degen)
                        alu_tot += int(r.get("alu_hits", 0))
                        ood_items[i]["candidates"].append({
                            "k": k, **sc, "h1_q": float(r["h1_q_t"]), "n_gen_toks": int(r["n_gen_toks"]),
                            "grade": {"ans_correct": ok, "process_valid": ok, "ans_key": ak},
                        })

                y_ood = np.array([int(x["candidates"][0]["grade"]["ans_correct"]) for x in ood_items], dtype=np.int64)
                def _oau(key):
                    v = compute_auroc(y_ood, np.array([x["candidates"][0][key] for x in ood_items], dtype=np.float64))
                    return None if math.isnan(v) else round(float(v), 4)
                summary["ood"][ood_name] = {
                    "n": len(ood_items),
                    "alu_hits_total": alu_tot,
                    "pass1": round(float(y_ood.mean()), 4),
                    "mv4": _summarize_slice(ood_items, "p_hyb3", "mv4", tau_stop)["ans"],
                    "v3_hyb_wmv2": _summarize_slice(ood_items, "p_hyb3", "wmv2", tau_stop)["ans"],
                    "v3_px_wmv2": _summarize_slice(ood_items, "p_px3", "wmv2", tau_stop)["ans"],
                    "v3_step_wmv2": _summarize_slice(ood_items, "p_st3", "wmv2", tau_stop)["ans"],
                    "oracle4": _summarize_slice(ood_items, "p_hyb3", "oracle", tau_stop)["ans"],
                    "auroc_v3_step": _oau("p_st3"),
                    "auroc_v3_px": _oau("p_px3"),
                    "auroc_v3_hyb": _oau("p_hyb3"),
                    "auroc_v2_hyb": _oau("p_hyb2") if (st2 or px2) else None,
                    "elapsed_min": round((time.time() - t_ood) / 60.0, 1),
                }
                print(f"[v3-ood] {ood_name}: {json.dumps(summary['ood'][ood_name])}", flush=True)
        except Exception as e:
            summary["ood"]["error"] = str(e)
            print(f"[v3-ood] warning: {e}", flush=True)

    with open(os.path.join(out_dir, "v3_alu_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_v3_report(summary, os.path.join(out_dir, "TRACK3_V3_ALU_REPORT.md"))
    return summary


def _write_v3_report(summary: dict[str, Any], path: str) -> None:
    lines = [
        "# Track 2+3 Report: Thinker RLVR v3 (--use-alu) + Stopper v3 on ALU Drafts",
        "",
        f"- **Thinker Adapter:** `{summary['adapter']}`",
        f"- **Hybrid6 v3 blend (`alpha_px`):** `{summary['alpha_px']}` | **`tau_stop`:** `{summary['tau_stop']}` (calibrated strictly on internal `rlvr_train` cal fold)",
        f"- **Total R1 ALU executions (`n=200`):** `{summary['total_r1_alu_hits']}`",
        "",
        "## 1. Stopper v3 vs Stopper v2 Discrimination on Thinker v3 + ALU Drafts (R1)",
        "",
        "| Slice | n | StepTx v3 AUROC | PromptXAttn v3 AUROC | **Hybrid6 v3 AUROC** | Stopper v2 Hybrid AUROC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sname in ("disjoint_all", "disjoint_he", "overlap_s999", "full_val"):
        a = summary["auroc_r1"].get(sname)
        if not a:
            continue
        lines.append(
            f"| `{sname}` | {a['n']} | {a['v3_step_auroc']} | {a['v3_px_auroc']} | **{a['v3_hyb_auroc']}** | {a['v2_hyb_auroc']} |"
        )
    lines.append("")

    for sname in ("disjoint_all", "disjoint_he", "overlap_s999", "full_val"):
        st = summary["slices"].get(sname)
        if not st:
            continue
        lines.extend([
            f"## 2. Slice: `{sname}` (`n={st['v3_alu_pass1']['n']}`)",
            "",
            "| Strategy | pass@1 (+ALU) | **Final Ans** | Δ vs p@1 | Valid | C→W | W→C | mean_T | Extra Toks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k in (
            "v3_alu_pass1", "v3_step_wmv2", "v3_px_wmv2", "v3_hyb_bo4",
            "v3_hyb_wmv2", "v3_hyb_adapt_wmv2", "v2_hyb_wmv2_on_v3", "v3_mv4", "v3_oracle_pass4"
        ):
            r = st[k]
            lines.append(
                f"| `{k}` | {100*r['pass1']:.2f}% | **{100*r['ans']:.2f}%** | {r['delta_pp']:+.2f} | "
                f"{100*r['valid']:.2f}% | {100*r['c_to_w']:.2f}% | {100*r['w_to_c']:.2f}% | {r['mean_T']:.2f} | {r['mean_extra_toks']:.0f} |"
            )
        lines.append("")

    lines.extend([
        "## 3. Per-Family Progress (Strictly Unseen `disjoint_all`, `n=140`)",
        "",
        "| Family | n | v2 No-ALU p@1 | v2 +ALU p@1 | **v3 +ALU p@1** | v3 Valid | **v3 + Stopper v3 wMV2@4** | v3 + Stopper v2 wMV2@4 | v3 Oracle@4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for fam, d in summary["per_family_disjoint"].items():
        b0 = f"{100*d['v2_noalu_p1']:.1f}%" if d["v2_noalu_p1"] is not None else "n/a"
        b1 = f"{100*d['v2_alu_p1']:.1f}%" if d["v2_alu_p1"] is not None else "n/a"
        lines.append(
            f"| `{fam}` | {d['n']} | {b0} | {b1} | **{100*d['v3_alu_p1']:.1f}%** | {100*d['v3_alu_valid']:.1f}% | "
            f"**{100*d['v3_s3_wmv2']:.1f}%** | {100*d['v3_s2_wmv2']:.1f}% | {100*d['v3_oracle4']:.1f}% |"
        )
    lines.append("")

    lines.extend([
        "## 4. Per-Subfamily Breakdown (Full `rlvr_val`, `n=200`)",
        "",
        "| Subfamily | n | v2 +ALU p@1 | **v3 +ALU p@1** | v3 Valid | **v3 + Stopper v3 wMV2@4** | v3 Oracle@4 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for sf, d in summary["per_subfamily_full"].items():
        b1 = f"{100*d['v2_alu_p1']:.1f}%" if d["v2_alu_p1"] is not None else "n/a"
        lines.append(
            f"| `{sf}` | {d['n']} | {b1} | **{100*d['v3_alu_p1']:.1f}%** | {100*d['v3_alu_valid']:.1f}% | "
            f"**{100*d['v3_s3_wmv2']:.1f}%** | {100*d['v3_oracle4']:.1f}% |"
        )
    lines.append("")

    if summary.get("ood"):
        lines.extend([
            "## 5. Zero-Shot OOD Benchmarks (`K=4` Fresh-KV + Stopper v3 + ALU)",
            "",
            "| Benchmark | n | ALU Hits | pass@1 | MV@4 | **Stopper v3 Hybrid wMV2@4** | PromptXAttn v3 wMV2@4 | Oracle@4 | v3 Hyb AUROC | v2 Hyb AUROC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k, d in summary["ood"].items():
            if not isinstance(d, dict) or "pass1" not in d:
                continue
            lines.append(
                f"| `{k}` | {d['n']} | {d['alu_hits_total']} | {100*d['pass1']:.1f}% | {100*d['mv4']:.1f}% | "
                f"**{100*d['v3_hyb_wmv2']:.1f}%** | {100*d['v3_px_wmv2']:.1f}% | {100*d['oracle4']:.1f}% | "
                f"{d['auroc_v3_hyb']} | {d['auroc_v2_hyb']} |"
            )
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[v3-report] written -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Track-3 Stopper v3 on ALU Drafts + Paired Eval + OOD")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v3", "final"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    ap.add_argument("--v2-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v2"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu"))
    ap.add_argument("--stage", default="all", choices=["extract", "train", "eval", "all"])
    ap.add_argument("--n-train", type=int, default=280)
    ap.add_argument("--n-synth", type=int, default=140)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.60)
    ap.add_argument("--rollout-bs", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--n-bbh", type=int, default=40)
    ap.add_argument("--n-math", type=int, default=50)
    ap.add_argument("--seed", type=int, default=3037)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.makedirs(args.out_dir, exist_ok=True)
    feat_path = os.path.join(args.out_dir, "train_features_v3_alu.pt")

    all_tasks = load_tasks(args.tasks)
    train_tasks = [t for t in all_tasks if t.get("split") == "rlvr_train"]
    val_tasks = [t for t in all_tasks if t.get("split") == "rlvr_val"]

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        dev = torch.device("cpu")
        args.n_train = 8
        args.n_synth = 4
        args.K = 2
        args.rollout_bs = 2
        args.epochs = 3
        val_tasks = val_tasks[:6]
        r1_max = r1_max_long = 28
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        r1_max, r1_max_long = 384, 512

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    need_llm = args.stage in ("extract", "eval", "all")
    model = tok = htoks = inl_ext = None
    if need_llm:
        if args.tiny_smoke:
            model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        else:
            model, tok = load_native_model(args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        model.eval()
        htoks = resolve_halting_tokens(tok)
        inl_ext = InlineBatchedExtractor(model, tok)

    if args.stage in ("extract", "all"):
        stage_extract_v3_alu(
            model, tok, htoks, inl_ext, train_tasks, feat_path,
            n_train=args.n_train, K=args.K, n_synth=args.n_synth,
            temp=args.temp, r1_max=r1_max, r1_max_long=r1_max_long,
            rollout_bs=args.rollout_bs, seed=args.seed,
        )

    if args.stage in ("train", "all"):
        # Train Stopper v3 on CPU if LLM is loaded on 8GB GPU (zero VRAM conflict, ~4 min total)
        # or on GPU if stage=='train' standalone!
        train_dev = torch.device("cpu") if (need_llm and dev.type == "cuda") else dev
        seeds = (42, 123) if args.tiny_smoke else (42, 123, 777)
        stage_train_v3_both(
            feat_path, args.out_dir, device=train_dev,
            seeds=seeds, epochs=args.epochs, batch_size=32, lr=1e-3, split_seed=args.seed,
        )

    if args.stage in ("eval", "all"):
        stage_eval_v3_all(
            model, tok, htoks, inl_ext, val_tasks, args.out_dir, args.v2_dir,
            adapter_label="tiny_smoke" if args.tiny_smoke else args.adapter,
            K=args.K, temp=args.temp, r1_max=r1_max, r1_max_long=r1_max_long,
            rollout_bs=args.rollout_bs, n_bbh=args.n_bbh, n_math=args.n_math,
            tiny_smoke=args.tiny_smoke,
        )


if __name__ == "__main__":
    main()
