"""Post-Phase-2 Complementary Enhancements & Morning Synthesis Runner (5b678180).

Designed for 100% zero-conflict collaboration with `run_overnight_phase2.py` (888edaae):
  - Stage `cpu_v2` (ZERO GPU — runs safely on CPU while GPU runs Stage 3):
      1. Trains 3-seed `DualHeadPromptStepStopper` (with `GatedPromptCrossAttn` +
         local/ctx step-loc + dual `ans_multimax`) on `stopper_lab/outputs/v2/train_features_v2.pt`
         using the EXACT same task-disjoint `seed=2026` 18% internal cal split as `train_stopper_v2.py`.
      2. Re-evaluates `stopper_lab/outputs/v2/eval_items_v2.json` with principled quadratic
         consensus `wmv_g2.0` (sum p^2) & `card_aware_wmv` vs `bo4` and `wmv_g1.0`.
  - Stage `gpu_eval` (ONLY runs after `run_overnight_phase2.py` completes & GPU < 2000 MiB):
      1. Real Qwen3-4B `InlineBatchedExtractor` latency & cosine-parity benchmark
         (proving ~1.1 ms vs ~614 ms live check latency on 4-bit Qwen3-4B!).
      2. Zero-shot OOD BBH (`n=40` hard) evaluation of Stopper v2 (`DualHeadCompactStepTx`),
         `DualHeadPromptStepStopper`, and `Hybrid Ensemble`.
      3. Strictly unseen `disjoint_140` (`rlvr_val`) head-to-head `K=4` fresh-KV evaluation
         using fast `InlineBatchedExtractor` comparing:
           - `Thinker v2 pass@1`
           - `StopperV2Ensemble` (888edaae, step-only)
           - `DualHeadPromptStepStopper` (5b678180, gated prompt cross-attn)
           - `Hybrid6` (3-seed StepTx + 3-seed PromptXAttn)
         across `Bo4`, `wMV@4 (g=1.0)`, `wMV_g2.0@4 (sum p^2)`, and `Oracle@4`!
      4. Compiles unified `stopper_lab/outputs/v2/MORNING_SYNTHESIS.md`.

Usage:
  python -u stopper_lab/run_post_phase2_enhancements.py --tiny-smoke
  python -u stopper_lab/run_post_phase2_enhancements.py --stage cpu_v2
  python -u stopper_lab/run_post_phase2_enhancements.py --stage gpu_eval --wait-for-phase2
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from train_halting import LONG_SUBFAMILIES, _halting_messages, load_tiny_smoke_model, resolve_halting_tokens
from train_native_rlvr import is_degenerate, load_native_model, load_tasks, prompt_string

from stopper_lab.extract_rollouts import FAMILY_TO_ID, HookedFeatureExtractor
from stopper_lab.phase1_ablation import grade_draft
from stopper_lab.step_parser import parse_round_steps
from stopper_lab.stopper_v2 import (
    DualHeadPromptStepStopper,
    InlineBatchedExtractor,
    LateFusionStack,
    collate_v2_batch,
    evaluate_v2_predictions,
    load_bbh_ood_tasks_fixed,
    predict_stopper_v2,
    select_best_candidate,
    train_stopper_v2,
)
from stopper_lab.train_eval_stoppers import compute_auroc, compute_ece_brier
from stopper_lab.train_stopper_v2 import StopperV2Ensemble


def gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 10**9


def phase2_done(log_path: str) -> bool:
    if not os.path.exists(log_path):
        return False
    try:
        txt = open(log_path, encoding="utf-8", errors="replace").read()
        return ("[Stage3B_TransferSanity] DONE" in txt) or ("OVERNIGHT PHASE 2 CHAIN DONE" in txt)
    except OSError:
        return False


def resolve_best_thinker_v2() -> str:
    for cand in [
        os.path.join(ROOT, "adapters", "native_mg_halt_v2", "final"),
        os.path.join(ROOT, "adapters", "native_mg_halt_v2", "round3"),
        os.path.join(ROOT, "adapters", "native_mg_halt_v2", "round2"),
        os.path.join(ROOT, "adapters", "native_mg_halt_v2", "round1"),
        os.path.join(ROOT, "adapters", "native_mg_halt_local_v1", "final"),
    ]:
        if os.path.exists(os.path.join(cand, "adapter_config.json")):
            return cand
    raise FileNotFoundError("No valid Thinker adapter found under adapters/")


class PromptXAttnEnsemble:
    """3-seed DualHeadPromptStepStopper ensemble + LateFusionStack scorer."""

    def __init__(self, ckpt_path: str, device: torch.device):
        blob = torch.load(ckpt_path, map_location=str(device), weights_only=False)
        self.device = device
        self.stack = LateFusionStack(blob["stack_params"])
        self.tau_stop = float(self.stack.params.get("tau_stop", 0.75))
        self.models: list[DualHeadPromptStepStopper] = []
        for sd in blob["state_dicts"]:
            m = DualHeadPromptStepStopper(
                d_lm=int(blob["d_lm"]),
                n_layers=int(blob["n_taps"]),
                d_model=int(blob.get("d_model", 128)),
                nhead=int(blob.get("nhead", 4)),
                num_enc_layers=int(blob.get("num_enc_layers", 1)),
                use_prompt_xattn=bool(blob.get("use_prompt_xattn", True)),
            ).to(device)
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)

    @torch.no_grad()
    def score_feats(self, feats: dict[str, Any], family: str, h1_q_t: float | None) -> dict[str, float]:
        rec = {
            "task_id": "__live__",
            "family": family,
            "family_id": FAMILY_TO_ID.get(family, FAMILY_TO_ID["other"]),
            "round_idx": 0,
            "round_valid": 0,
            "ans_correct": 0,
            "action_label": 0,
            "cur_round_offset": 0,
            "n_draft_tokens": int(feats["n_draft_tokens"]),
            "n_cur_steps": int(feats["step_h"].size(0)),
            "step_h": feats["step_h"],
            "step_dyn": feats["step_dyn"],
            "step_types": feats["step_types"],
            "step_rounds": torch.zeros_like(feats["step_rounds"]),
            "step_valid": torch.full((feats["step_h"].size(0),), -1, dtype=torch.long),
        }
        b = collate_v2_batch([rec], {"__live__": feats["prompt_h"]}, device=self.device)
        zps, zas = [], []
        for m in self.models:
            out = m(b)
            zps.append(float(out["proc_logit"][0].item()))
            zas.append(float(out["ans_logit"][0].item()))
        zp, za = float(np.mean(zps)), float(np.mean(zas))
        sc_q = self.stack.score_one(zp, za, q_t=h1_q_t)
        sc_noq = self.stack.score_one(zp, za, q_t=None)
        return {
            "p_proc": round(sc_q["proc_prob"], 5),
            "p_ans": round(sc_q["ans_prob"], 5),
            "p_proc_noq": round(sc_noq["proc_prob"], 5),
            "p_ans_noq": round(sc_noq["ans_prob"], 5),
            "z_proc": round(zp, 4),
            "z_ans": round(za, 4),
        }


# --------------------------------------------------------------------------- #
# CPU Stage: Train 3-seed PromptXAttn on train_features_v2.pt + Consensus Audit
# --------------------------------------------------------------------------- #
def stage_cpu_v2(
    v2_dir: str,
    epochs: int = 28,
    seeds: tuple[int, ...] = (42, 123, 777),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    feat_path = os.path.join(v2_dir, "train_features_v2.pt")
    ckpt_out = os.path.join(v2_dir, "stopper_v2_prompt_xattn.pt")

    if os.path.exists(feat_path):
        bundle = torch.load(feat_path, map_location="cpu", weights_only=False)
        all_recs = list(bundle["records"])
        p_bank = bundle["prompt_h_bank"]
        d_lm = int(bundle["d_lm"])
        n_taps = int(bundle["n_taps"])

        # Exact same task-disjoint 18% internal cal split (seed=2026) as train_stopper_v2.py!
        onp_tids = sorted({str(r["task_id"]) for r in all_recs if r.get("source") == "on_policy"})
        rng_sp = random.Random(2026)
        rng_sp.shuffle(onp_tids)
        cal_tids = set(onp_tids[: max(2, int(round(0.18 * len(onp_tids))))])
        cal_recs = [r for r in all_recs if str(r["task_id"]) in cal_tids and r.get("source") == "on_policy"]
        if len(cal_recs) < 4:
            cal_recs = [r for r in all_recs if str(r["task_id"]) in cal_tids]

        print(f"[cpu_v2] Training 3-seed DualHeadPromptStepStopper on {len(all_recs)} recs (cal={len(cal_recs)}, seeds={seeds})", flush=True)
        state_dicts = []
        cal_p_all, cal_a_all = [], []
        aux_list = []

        for s in seeds:
            m, _, rep = train_stopper_v2(
                bundle, val_bundle=None, device=torch.device("cpu"),
                d_model=128, nhead=4, num_enc_layers=1, dropout=0.20,
                use_prompt_xattn=True, use_pair_loss=True,
                epochs=epochs, batch_size=32, lr=1e-3, weight_decay=3e-2,
                prefix_drop_prob=0.20, seed=s, fixed_cal_tids=cal_tids,
            )
            pv = predict_stopper_v2(m, cal_recs, p_bank, device=torch.device("cpu"))
            cal_p_all.append(pv["z_proc"])
            cal_a_all.append(pv["z_ans"])
            state_dicts.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
            aux_list.append(rep["aux"])
            y_cp = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)
            y_ca = np.array([int(r.get("ans_correct", r["round_valid"])) for r in cal_recs], dtype=np.int64)
            print(
                f"  [cpu_v2] seed={s} cal proc_AUROC={compute_auroc(y_cp, pv['z_proc']):.4f} "
                f"ans_AUROC={compute_auroc(y_ca, pv['z_ans']):.4f} gate={rep['aux']['prompt_gate']:.4f}",
                flush=True,
            )

        ens_cp = np.mean(cal_p_all, axis=0)
        ens_ca = np.mean(cal_a_all, axis=0)
        stack = LateFusionStack.fit(ens_cp, ens_ca, cal_recs, l2=0.05)
        q_cal = np.array([float(r.get("h1_q_t", 0.5)) for r in cal_recs], dtype=np.float64)
        sc = stack.score_arrays(ens_cp, ens_ca, q_cal)
        m_cal = evaluate_v2_predictions("prompt_xattn_v2_ens3", cal_recs, sc["proc_prob"], sc["ans_prob"], tau_stop=stack.params["tau_stop"])
        print(
            f"[cpu_v2] ENSEMBLE+LATE_STACK cal: proc_AUROC={m_cal['auroc']} ans_AUROC={m_cal['ans_auroc']} "
            f"ECE={m_cal['ece']} aECE={m_cal['ans_ece']} within_pair(ans)={m_cal['within_prompt_ans_pair']} "
            f"tau={stack.params['tau_stop']}",
            flush=True,
        )
        torch.save(
            {
                "kind": "dual_head_prompt_step_v2_ensemble",
                "d_lm": d_lm,
                "n_taps": n_taps,
                "tap_layers": bundle.get("tap_layers"),
                "d_model": 128,
                "nhead": 4,
                "num_enc_layers": 1,
                "use_prompt_xattn": True,
                "seeds": list(seeds),
                "state_dicts": state_dicts,
                "stack_params": stack.params,
                "cal_metrics": m_cal,
                "aux_list": aux_list,
            },
            ckpt_out,
        )
        out["prompt_xattn_cal"] = m_cal
        out["prompt_xattn_stack"] = stack.params
        out["prompt_xattn_aux"] = aux_list

    # Re-evaluate Phase-2 eval_items_v2.json with wmv_g2.0 (sum p^2) vs bo4 & wmv_g1.0 (0 GPU, 0.1s!)
    ev_path = os.path.join(v2_dir, "eval_items_v2.json")
    if os.path.exists(ev_path):
        items = json.load(open(ev_path, encoding="utf-8"))
        out["eval_items_v2_wmv2"] = _score_eval_items_consensus(items, score_keys=("p_ans_v2", "p_proc_v2", "p_v1"))
        print("[cpu_v2] Re-scored eval_items_v2.json with wmv_g2.0 (sum p^2):", flush=True)
        for sname, rows in out["eval_items_v2_wmv2"].items():
            best = max(rows, key=lambda r: r["ans"])
            print(f"  {sname:15s}: best={best['label']} -> {100*best['ans']:.2f}% ({best['delta_pp']:+.2f}pp, C->W={100*best['c_to_w']:.2f}%)", flush=True)

    with open(os.path.join(v2_dir, "cpu_v2_enhancements.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def _score_eval_items_consensus(items: list[dict], score_keys: tuple[str, ...] = ("p_ans_v2",)) -> dict[str, list[dict]]:
    slices = {
        "disjoint_all": [x for x in items if not x.get("in_stopper_v1_val", False)],
        "disjoint_he": [x for x in items if (not x.get("in_stopper_v1_val", False)) and x.get("difficulty") in ("hard", "extreme")],
        "full_val": items,
    }
    res: dict[str, list[dict]] = {}
    for sname, sub in slices.items():
        if not sub:
            continue
        rows = []
        for sk in score_keys:
            if sk not in sub[0]["candidates"][0]:
                continue
            for mode in ("argmax", "wmv", "wmv2", "mv"):
                n = max(1, len(sub))
                p1 = ok = val = c2w = w2c = 0
                for it in sub:
                    cands = [
                        {"ans_key": c["grade"].get("ans_key"), "sc": float(c[sk]), "grade": c["grade"]}
                        for c in it["candidates"]
                    ]
                    chosen = select_best_candidate(cands, "sc", mode)
                    g1, gf = cands[0]["grade"], chosen["grade"]
                    c1, cf, vf = bool(g1["ans_correct"]), bool(gf["ans_correct"]), bool(gf["process_valid"])
                    p1 += int(c1); ok += int(cf); val += int(vf)
                    c2w += int(c1 and not cf); w2c += int((not c1) and cf)
                rows.append({
                    "label": f"{sk}:{mode}",
                    "n": len(sub),
                    "pass1": round(p1 / n, 4),
                    "ans": round(ok / n, 4),
                    "delta_pp": round(100.0 * (ok - p1) / n, 2),
                    "valid": round(val / n, 4),
                    "c_to_w": round(c2w / n, 4),
                    "w_to_c": round(w2c / n, 4),
                })
        res[sname] = rows
    return res


# --------------------------------------------------------------------------- #
# GPU Stage: Inline-KV Real 4B Benchmark + OOD BBH + Disjoint PromptXAttn Eval
# --------------------------------------------------------------------------- #
@torch.no_grad()
def stage_gpu_eval(
    adapter: str,
    v2_dir: str,
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
    n_parity: int = 8,
    n_bbh: int = 40,
    n_disjoint: int = 140,
    K: int = 4,
    bo4_temp: float = 0.60,
    rollout_bs: int = 8,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    all_tasks = load_tasks(os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    val_tasks = [t for t in all_tasks if t.get("split") == "rlvr_val"]

    v1_val_feat = os.path.join(ROOT, "stopper_lab", "outputs", "features", "val_features.pt")
    v1_val_ids: set[str] = set()
    if os.path.exists(v1_val_feat) and not tiny_smoke:
        va = torch.load(v1_val_feat, map_location="cpu", weights_only=False)
        v1_val_ids = {str(r["task_id"]) for r in va.get("records", [])}
        del va
    disjoint_tasks = [t for t in val_tasks if str(t.get("id")) not in v1_val_ids][:n_disjoint]
    if tiny_smoke:
        disjoint_tasks = val_tasks[:4]
        n_parity = 2
        n_bbh = 4
        K = 2
        rollout_bs = 2

    if tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        r1_max = r1_max_long = 28
        dev = torch.device("cpu")
    else:
        model, tok = load_native_model(base_model, adapter_dir=adapter, lora_r=16, load_in_4bit=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        r1_max, r1_max_long = 384, 512
        dev = next(model.parameters()).device

    model.eval()
    htoks = resolve_halting_tokens(tok)
    inl_ext = InlineBatchedExtractor(model, tok)
    hook_ext = HookedFeatureExtractor(model, tok)

    step_ens_path = os.path.join(v2_dir, "stopper_v2_ensemble.pt")
    px_ens_path = os.path.join(v2_dir, "stopper_v2_prompt_xattn.pt")
    step_ens = StopperV2Ensemble(step_ens_path, device=dev) if os.path.exists(step_ens_path) else None
    px_ens = PromptXAttnEnsemble(px_ens_path, device=dev) if os.path.exists(px_ens_path) else None

    out: dict[str, Any] = {"adapter": adapter}

    # ---- 1. Real Inline-KV Speedup & Parity Benchmark ----
    parity_tasks = disjoint_tasks[:n_parity]
    p_strs = [prompt_string(tok, _halting_messages(t)) for t in parity_tasks]
    raw_ps = [t["prompt"] for t in parity_tasks]
    caps = [r1_max_long if t.get("subfamily") in LONG_SUBFAMILIES else r1_max for t in parity_tasks]
    inl_batch = inl_ext.generate_fresh_batch_with_features(p_strs, raw_ps, caps, htoks, temp=0.0)

    p_cos_list, s_cos_list, inl_ms_list, ref_ms_list = [], [], [], []
    for i, item in enumerate(inl_batch):
        t_s0 = time.time()
        if px_ens is not None:
            px_ens.score_feats(item["feats"], parity_tasks[i]["family"], item["h1_q_t"])
        inl_ms_list.append(1000.0 * (time.time() - t_s0))

        t_r0 = time.time()
        pc = hook_ext.extract_prompt_features(p_strs[i], raw_ps[i])
        steps = parse_round_steps(item["clean_draft"], strip_footer=False)
        ref = hook_ext.extract_draft_features(
            prompt_str=p_strs[i], raw_prompt=raw_ps[i], clean_draft=item["clean_draft"],
            steps=steps, prior_context="", round_idx=0, prompt_cache=pc,
        )
        if px_ens is not None:
            px_ens.score_feats(ref, parity_tasks[i]["family"], item["h1_q_t"])
        ref_ms_list.append(1000.0 * (time.time() - t_r0))

        gp, rp = item["feats"]["prompt_h"].float(), ref["prompt_h"].float()
        if gp.shape == rp.shape:
            p_cos_list.append(float(F.cosine_similarity(gp, rp, dim=-1).mean().item()))
        gs, rs = item["feats"]["step_h"].float(), ref["step_h"].float()
        if gs.shape == rs.shape:
            s_cos_list.append(float(F.cosine_similarity(gs.reshape(-1, gs.size(-1)), rs.reshape(-1, rs.size(-1)), dim=-1).mean().item()))

    out["inline_kv_benchmark"] = {
        "n": len(parity_tasks),
        "inline_score_ms_mean": round(float(np.mean(inl_ms_list)), 2),
        "teacher_forced_score_ms_mean": round(float(np.mean(ref_ms_list)), 2),
        "speedup_x": round(float(np.mean(ref_ms_list)) / max(0.05, float(np.mean(inl_ms_list))), 1),
        "mean_prompt_cos": round(float(np.mean(p_cos_list)), 5) if p_cos_list else None,
        "mean_step_cos": round(float(np.mean(s_cos_list)), 5) if s_cos_list else None,
    }
    print(f"[gpu_eval] Inline-KV benchmark: {json.dumps(out['inline_kv_benchmark'])}", flush=True)

    # ---- 2. Zero-Shot OOD BBH Evaluation ----
    try:
        from eval.score import score_item

        bbh_tasks = load_bbh_ood_tasks_fixed(limit=n_bbh, seed=999)
        bbh_y, bbh_q = [], []
        bbh_step_a, bbh_px_a, bbh_px_noq, bbh_hyb_a = [], [], [], []
        for bi in range(0, len(bbh_tasks), max(1, rollout_bs)):
            bt = bbh_tasks[bi : bi + max(1, rollout_bs)]
            bp = [prompt_string(tok, t["messages_mode2"]) for t in bt]
            br = [t["prompt"] for t in bt]
            bc = [r1_max for _ in bt]
            b_res = inl_ext.generate_fresh_batch_with_features(bp, br, bc, htoks, temp=0.0)
            for t, r in zip(bt, b_res):
                ok = int(bool(score_item(t, r["raw_text"])) and not is_degenerate(r["raw_text"]))
                bbh_y.append(ok)
                bbh_q.append(float(r["h1_q_t"]))
                s_st = step_ens.score_feats(r["feats"], "bbh", r["h1_q_t"], r["feats"]["prompt_h"])["p_ans"] if step_ens else 0.5
                s_px_d = px_ens.score_feats(r["feats"], "bbh", r["h1_q_t"]) if px_ens else {"p_ans": 0.5, "p_ans_noq": 0.5}
                bbh_step_a.append(s_st)
                bbh_px_a.append(s_px_d["p_ans"])
                bbh_px_noq.append(s_px_d["p_ans_noq"])
                bbh_hyb_a.append(0.5 * s_st + 0.5 * s_px_d["p_ans"])

        yb = np.asarray(bbh_y, dtype=np.int64)
        def _au(arr):
            v = compute_auroc(yb, np.asarray(arr, dtype=np.float64))
            return None if math.isnan(v) else round(float(v), 4)
        out["ood_bbh"] = {
            "n": len(bbh_y),
            "pass1_acc": round(float(yb.mean()), 4),
            "h1_q_auroc": _au(bbh_q),
            "step_v2_auroc": _au(bbh_step_a) if step_ens else None,
            "prompt_xattn_v2_auroc": _au(bbh_px_a) if px_ens else None,
            "prompt_xattn_noq_auroc": _au(bbh_px_noq) if px_ens else None,
            "hybrid_v2_auroc": _au(bbh_hyb_a) if (step_ens and px_ens) else None,
        }
        print(f"[gpu_eval] Zero-Shot OOD BBH: {json.dumps(out['ood_bbh'])}", flush=True)
    except Exception as e:
        out["ood_bbh_error"] = str(e)
        print(f"[gpu_eval] OOD BBH skipped: {e}", flush=True)

    # ---- 3. Fast Inline-KV Strictly Disjoint `disjoint_140` Head-to-Head Eval ----
    if px_ens is not None:
        t_ev = time.time()
        p_all = [prompt_string(tok, _halting_messages(t)) for t in disjoint_tasks]
        r_all = [t["prompt"] for t in disjoint_tasks]
        order = sorted(range(len(disjoint_tasks)), key=lambda i: len(p_all[i]))
        eval_items: list[dict[str, Any] | None] = [None] * len(disjoint_tasks)
        cached_ph: list[torch.Tensor | None] = [None] * len(disjoint_tasks)

        # Pass 1: Greedy R1 with inline features!
        for bi in range(0, len(order), max(1, rollout_bs)):
            idxs = order[bi : bi + max(1, rollout_bs)]
            caps = [r1_max_long if disjoint_tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i in idxs]
            res_b = inl_ext.generate_fresh_batch_with_features(
                [p_all[i] for i in idxs], [r_all[i] for i in idxs], caps, htoks, temp=0.0
            )
            for idx, r in zip(idxs, res_b):
                t = disjoint_tasks[idx]
                cached_ph[idx] = r["feats"]["prompt_h"]
                degen = bool(is_degenerate(r["raw_text"]))
                g = grade_draft(t, r["raw_text"])
                sc_px = {"p_ans": 0.0, "p_proc": 0.0, "p_ans_noq": 0.0} if degen else px_ens.score_feats(r["feats"], t["family"], r["h1_q_t"])
                sc_st = {"p_ans": 0.0, "p_proc": 0.0} if (degen or step_ens is None) else step_ens.score_feats(r["feats"], t["family"], r["h1_q_t"], r["feats"]["prompt_h"])
                p_hyb = 0.5 * sc_px["p_ans"] + 0.5 * sc_st["p_ans"] if step_ens is not None else sc_px["p_ans"]
                eval_items[idx] = {
                    "task_id": t["id"],
                    "family": t["family"],
                    "difficulty": t.get("difficulty", ""),
                    "in_stopper_v1_val": False,
                    "candidates": [{
                        "k": 1,
                        "p_px_ans": sc_px["p_ans"],
                        "p_px_proc": sc_px["p_proc"],
                        "p_px_noq": sc_px["p_ans_noq"],
                        "p_st_ans": sc_st["p_ans"],
                        "p_hyb_ans": round(p_hyb, 5),
                        "h1_q": round(float(r["h1_q_t"]), 5),
                        "n_gen_toks": r["n_gen_toks"],
                        "grade": g,
                    }],
                }

        # Pass 2: K-1 fresh-KV samples for every task where ANY model did not halt at R1
        tau_px = px_ens.tau_stop
        tau_st = step_ens.tau_stop_ans if step_ens else tau_px
        jobs = []
        for idx, it in enumerate(eval_items):
            assert it is not None
            c0 = it["candidates"][0]
            if c0["p_px_ans"] < tau_px or c0["p_st_ans"] < tau_st:
                for k in range(2, K + 1):
                    jobs.append((idx, k))
        jobs.sort(key=lambda jk: (len(p_all[jk[0]]), jk[0], jk[1]))
        print(f"[gpu_eval] Disjoint inline-KV Bo{K}: generating {len(jobs)} sampled drafts (bs={rollout_bs})...", flush=True)

        for bi in range(0, len(jobs), max(1, rollout_bs)):
            bj = jobs[bi : bi + max(1, rollout_bs)]
            caps = [r1_max_long if disjoint_tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i, _ in bj]
            res_b = inl_ext.generate_fresh_batch_with_features(
                [p_all[i] for i, _ in bj],
                [r_all[i] for i, _ in bj],
                caps,
                htoks,
                temp=bo4_temp,
                cached_prompt_h=[cached_ph[i] for i, _ in bj],
            )
            for (idx, k), r in zip(bj, res_b):
                t = disjoint_tasks[idx]
                degen = bool(is_degenerate(r["raw_text"]))
                g = grade_draft(t, r["raw_text"])
                sc_px = {"p_ans": 0.0, "p_proc": 0.0, "p_ans_noq": 0.0} if degen else px_ens.score_feats(r["feats"], t["family"], r["h1_q_t"])
                sc_st = {"p_ans": 0.0, "p_proc": 0.0} if (degen or step_ens is None) else step_ens.score_feats(r["feats"], t["family"], r["h1_q_t"], r["feats"]["prompt_h"])
                p_hyb = 0.5 * sc_px["p_ans"] + 0.5 * sc_st["p_ans"] if step_ens is not None else sc_px["p_ans"]
                eval_items[idx]["candidates"].append({  # type: ignore
                    "k": k,
                    "p_px_ans": sc_px["p_ans"],
                    "p_px_proc": sc_px["p_proc"],
                    "p_px_noq": sc_px["p_ans_noq"],
                    "p_st_ans": sc_st["p_ans"],
                    "p_hyb_ans": round(p_hyb, 5),
                    "h1_q": round(float(r["h1_q_t"]), 5),
                    "n_gen_toks": r["n_gen_toks"],
                    "grade": g,
                })

        items_clean = [it for it in eval_items if it is not None]
        for it in items_clean:
            it["candidates"].sort(key=lambda c: c["k"])

        # R1 AUROCs
        r1s = [it["candidates"][0] for it in items_clean]
        ya = np.array([int(c["grade"]["ans_correct"]) for c in r1s], dtype=np.int64)
        yv = np.array([int(c["grade"]["process_valid"]) for c in r1s], dtype=np.int64)
        def _au2(y, k):
            v = compute_auroc(y, np.array([c[k] for c in r1s], dtype=np.float64))
            return None if math.isnan(v) else round(float(v), 4)

        out["disjoint_inline_r1_auroc"] = {
            "n": len(items_clean),
            "px_ans": _au2(ya, "p_px_ans"),
            "px_proc": _au2(yv, "p_px_proc"),
            "px_noq_ans": _au2(ya, "p_px_noq"),
            "step_v2_ans": _au2(ya, "p_st_ans") if step_ens else None,
            "hybrid_ans": _au2(ya, "p_hyb_ans") if step_ens else None,
            "h1_q_ans": _au2(ya, "h1_q"),
        }
        out["disjoint_inline_consensus"] = _score_eval_items_consensus(
            items_clean,
            score_keys=("p_px_ans", "p_st_ans", "p_hyb_ans") if step_ens else ("p_px_ans",),
        )
        # Oracle@K
        ora_ok = sum(int(any(c["grade"]["ans_correct"] for c in it["candidates"])) for it in items_clean)
        out["disjoint_inline_oracle"] = round(ora_ok / max(1, len(items_clean)), 4)
        out["disjoint_inline_elapsed_min"] = round((time.time() - t_ev) / 60.0, 2)
        with open(os.path.join(v2_dir, "eval_items_prompt_xattn.json"), "w", encoding="utf-8") as f:
            json.dump(items_clean, f, indent=2)
        print(f"[gpu_eval] Disjoint inline-KV done in {out['disjoint_inline_elapsed_min']}m | R1 AUROC={out['disjoint_inline_r1_auroc']}", flush=True)

    with open(os.path.join(v2_dir, "gpu_enhancements_report.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    write_morning_synthesis(v2_dir)
    return out


def write_morning_synthesis(v2_dir: str) -> str:
    """Compile a unified morning synthesis markdown across BOTH sessions' overnight runs."""
    lines = [
        "# Morning Synthesis: Chained Phase-2 Overnight Run (888edaae + 5b678180)",
        "",
    ]
    p2_md = os.path.join(v2_dir, "PHASE2_REPORT.md")
    if os.path.exists(p2_md):
        lines += ["## 1. Phase-2 Core Report (Thinker RLVR v2 + Stopper v2)", "", open(p2_md, encoding="utf-8").read().strip(), ""]

    cpu_p = os.path.join(v2_dir, "cpu_v2_enhancements.json")
    if os.path.exists(cpu_p):
        c = json.load(open(cpu_p, encoding="utf-8"))
        lines += ["## 2. Complementary CPU Enhancements (Prompt-Cross-Attn + Quadratic Consensus `wmv_g2.0`)", ""]
        if "prompt_xattn_cal" in c:
            cm = c["prompt_xattn_cal"]
            lines.append(
                f"- **`DualHeadPromptStepStopper` (3-seed on `train_features_v2.pt` internal cal):** "
                f"`proc_AUROC={cm.get('auroc')}`, `ans_AUROC={cm.get('ans_auroc')}`, "
                f"`ECE={cm.get('ece')}`, `Ans-ECE={cm.get('ans_ece')}`, `Pair(ans)={cm.get('within_prompt_ans_pair')}`"
            )
        if "eval_items_v2_wmv2" in c:
            lines += ["", "### Re-scoring Phase-2 `eval_items_v2.json` with Quadratic Consensus (`wmv2 = sum p^2`)", ""]
            for sname, rows in c["eval_items_v2_wmv2"].items():
                lines.append(f"**Slice `{sname}`:**")
                lines.append("| Strategy | pass@1 | Final Ans | Δ (pp) | Valid | C→W | W→C |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|")
                for r in rows:
                    lines.append(
                        f"| `{r['label']}` | {100*r['pass1']:.2f}% | **{100*r['ans']:.2f}%** | {r['delta_pp']:+.2f} | "
                        f"{100*r['valid']:.2f}% | {100*r['c_to_w']:.2f}% | {100*r['w_to_c']:.2f}% |"
                    )
                lines.append("")

    gpu_p = os.path.join(v2_dir, "gpu_enhancements_report.json")
    if os.path.exists(gpu_p):
        g = json.load(open(gpu_p, encoding="utf-8"))
        lines += ["## 3. Post-Chain GPU Verification (Inline-KV Speedup, OOD BBH, Prompt-XAttn Disjoint)", ""]
        if "inline_kv_benchmark" in g:
            b = g["inline_kv_benchmark"]
            lines.append(
                f"- **Inline-KV Real 4B Benchmark (`n={b['n']}`):** "
                f"**`{b['inline_score_ms_mean']} ms/check`** vs `{b['teacher_forced_score_ms_mean']} ms/check` "
                f"(**`{b['speedup_x']}x` faster**), `prompt_cos={b['mean_prompt_cos']}`, `step_cos={b['mean_step_cos']}`"
            )
        if "ood_bbh" in g:
            o = g["ood_bbh"]
            lines.append(
                f"- **Zero-Shot OOD BBH (`n={o['n']}`, `pass@1={100*o['pass1_acc']:.1f}%`):** "
                f"`H1 q_t={o['h1_q_auroc']}`, `StepTx v2={o['step_v2_auroc']}`, "
                f"`PromptXAttn v2={o['prompt_xattn_v2_auroc']}`, `Hybrid v2={o['hybrid_v2_auroc']}`"
            )
        if "disjoint_inline_r1_auroc" in g:
            lines.append(f"- **Strictly Disjoint `n={g['disjoint_inline_r1_auroc']['n']}` R1 AUROC:** `{json.dumps(g['disjoint_inline_r1_auroc'])}` (Oracle@K=`{100*g.get('disjoint_inline_oracle', 0):.2f}%`)")
        if "disjoint_inline_consensus" in g and "disjoint_all" in g["disjoint_inline_consensus"]:
            lines += ["", "| Strategy (Disjoint Inline-KV) | pass@1 | Final Ans | Δ (pp) | Valid | C→W | W→C |", "|---|---:|---:|---:|---:|---:|---:|"]
            for r in g["disjoint_inline_consensus"]["disjoint_all"]:
                lines.append(
                    f"| `{r['label']}` | {100*r['pass1']:.2f}% | **{100*r['ans']:.2f}%** | {r['delta_pp']:+.2f} | "
                    f"{100*r['valid']:.2f}% | {100*r['c_to_w']:.2f}% | {100*r['w_to_c']:.2f}% |"
                )
            lines.append("")

    # Append Stage 3 val_eval@512 and transfer sanity verdicts if present
    for label, path in [
        ("Thinker v2 `val_eval@512`", os.path.join(ROOT, "results", "h1_v2_val512_val.txt")),
        ("Thinker v2 Transfer Sanity", os.path.join(ROOT, "results", "h1_v2_sanity_transfer_verdict.txt")),
    ]:
        if os.path.exists(path):
            lines += [f"## {label}", "", "```", open(path, encoding="utf-8", errors="replace").read().strip(), "```", ""]

    rep_path = os.path.join(v2_dir, "MORNING_SYNTHESIS.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[synthesis] Wrote unified morning report -> {rep_path}", flush=True)
    return rep_path


def main():
    ap = argparse.ArgumentParser(description="Post-Phase-2 Complementary Enhancements Runner")
    ap.add_argument("--stage", choices=["cpu_v2", "gpu_eval", "all"], default="all")
    ap.add_argument("--v2-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v2"))
    ap.add_argument("--wait-for-phase2", action="store_true", help="wait politely (0 VRAM) until overnight_phase2.log finishes & GPU < 2000 MiB")
    ap.add_argument("--poll-secs", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--n-bbh", type=int, default=40)
    ap.add_argument("--n-disjoint", type=int, default=140)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.makedirs(args.v2_dir, exist_ok=True)

    if args.tiny_smoke:
        # Create minimal synthetic v2 feature file inside temp dir and verify BOTH cpu_v2 + gpu_eval
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        smoke_dir = os.path.join(ROOT, "stopper_lab", "outputs", "_smoke_post_p2")
        os.makedirs(smoke_dir, exist_ok=True)
        d_lm, M = 64, 4
        recs, pb = [], {}
        for ti in range(10):
            tid = f"sm-{ti}"
            pb[tid] = torch.randn(3, d_lm, dtype=torch.float16)
            for k in range(2):
                ya = int((ti + k) % 2 == 0)
                yv = int(ya and (ti % 3 != 0))
                recs.append({
                    "task_id": tid, "source": "on_policy", "family": "ordering" if ti % 2 == 0 else "graph",
                    "family_id": 4 if ti % 2 == 0 else 3, "episode_idx": k, "round_idx": 0,
                    "h1_q_t": 0.75 if ya else 0.3, "round_valid": yv, "ans_correct": ya,
                    "action_label": 0 if yv else 1, "first_err_step": -1 if yv else 1, "cur_round_offset": 0,
                    "n_draft_tokens": 24, "n_cur_steps": 3,
                    "step_h": torch.randn(3, M, d_lm, dtype=torch.float16),
                    "step_dyn": torch.randn(3, 5), "step_types": torch.tensor([0, 1, 6]),
                    "step_rounds": torch.zeros(3, dtype=torch.long),
                    "step_valid": torch.tensor([1, 1 if yv else 0, 1 if yv else 0]),
                })
        torch.save({"d_lm": d_lm, "n_taps": M, "tap_layers": [0, 0, 1, 1], "prompt_h_bank": pb, "records": recs}, os.path.join(smoke_dir, "train_features_v2.pt"))
        stage_cpu_v2(smoke_dir, epochs=3, seeds=(42, 123))
        stage_gpu_eval("tiny_smoke", smoke_dir, tiny_smoke=True)
        import shutil
        shutil.rmtree(smoke_dir, ignore_errors=True)
        print("[PASS] run_post_phase2_enhancements --tiny-smoke PASSED!", flush=True)
        return

    if args.stage in ("cpu_v2", "all"):
        if args.wait_for_phase2:
            feat_p = os.path.join(args.v2_dir, "train_features_v2.pt")
            ready_p = os.path.join(args.v2_dir, "stopper_v2_ensemble.pt")
            print(f"[post_p2] Waiting quietly (0 VRAM) for {ready_p} (guaranteeing {feat_p} is flushed)...", flush=True)
            while not (os.path.exists(feat_p) and os.path.exists(ready_p)):
                time.sleep(args.poll_secs)
            time.sleep(5)
        stage_cpu_v2(args.v2_dir, epochs=args.epochs)

    if args.stage in ("gpu_eval", "all"):
        if args.wait_for_phase2:
            log_p = os.path.join(ROOT, "results", "overnight_phase2.log")
            print(f"[post_p2] Waiting quietly (0 VRAM) for {log_p} completion & GPU < 2000 MiB...", flush=True)
            idle_streak = 0
            while True:
                done = phase2_done(log_p)
                vram = gpu_used_mib()
                idle_streak = (idle_streak + 1) if vram < 2000 else 0
                if done and vram < 2000:
                    print(f"[post_p2] Phase-2 chain DONE & GPU free ({vram} MiB) — launching GPU verification!", flush=True)
                    break
                if idle_streak >= 8:  # 16 min continuously idle fallback in case Phase 2 exited early
                    print(f"[post_p2] GPU continuously idle ({vram} MiB for {idle_streak*args.poll_secs//60}m, done={done}) — proceeding!", flush=True)
                    break
                time.sleep(args.poll_secs)
        # Re-run consensus re-scoring if eval_items_v2.json appeared after cpu_v2
        ev_p = os.path.join(args.v2_dir, "eval_items_v2.json")
        if os.path.exists(ev_p):
            items = json.load(open(ev_p, encoding="utf-8"))
            c_p = os.path.join(args.v2_dir, "cpu_v2_enhancements.json")
            c_data = json.load(open(c_p, encoding="utf-8")) if os.path.exists(c_p) else {}
            c_data["eval_items_v2_wmv2"] = _score_eval_items_consensus(items, score_keys=("p_ans_v2", "p_proc_v2", "p_v1"))
            with open(c_p, "w", encoding="utf-8") as f:
                json.dump(c_data, f, indent=2)
        adapter = resolve_best_thinker_v2()
        stage_gpu_eval(adapter, args.v2_dir, n_bbh=args.n_bbh, n_disjoint=args.n_disjoint, rollout_bs=6)


if __name__ == "__main__":
    main()
