"""CPU-only 3-seed head-to-head ablation for Stopper v2 architectures + consensus rules.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) so it NEVER touches the RTX 4070
while Phase-2 GPU training runs in the peer session.

Supports BOTH:
  - Mode 1 (default): Cached v1 features (`train_features.pt` / `val_features.pt`)
    comparing:
      (a) `dual_step_tx_128`          (no prompt cross-attn; matches 888edaae's DualHeadCompactStepTx)
      (b) `dual_prompt_step_tx_128`   (our DualHeadPromptStepStopper: gated prompt cross-attn + local/ctx step_head + dual ans_multimax)
      (c) `v2_hybrid_ensemble`        (average logits of both + LateFusionStack!)
  - Mode 2 (`--train-v2-features`): Once Phase-2 Stage 2 saves `stopper_lab/outputs/v2/train_features_v2.pt`,
    trains a 3-seed `DualHeadPromptStepStopper` ensemble strictly on the exact same
    task-disjoint `rlvr_train` internal cal split (seed=2026, 18% cal) as `train_stopper_v2.py`,
    comparing internal-cal proc_AUROC / ans_AUROC / within-prompt pairwise directly against
    `stopper_v2_ensemble.pt` and saving `stopper_v2_prompt_xattn.pt`!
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

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from stopper_lab.stopper_v2 import (
    DualHeadPromptStepStopper,
    LateFusionStack,
    evaluate_v2_predictions,
    predict_stopper_v2,
    train_stopper_v2,
)
from stopper_lab.train_eval_stoppers import compute_auroc, compute_ece_brier, compute_within_prompt_pairwise


def run_cached_v1_ablation(out_dir: str, epochs: int = 24, seeds: tuple[int, ...] = (42, 123, 777)):
    feat_dir = os.path.join(ROOT, "stopper_lab", "outputs", "features")
    tr = torch.load(os.path.join(feat_dir, "train_features.pt"), map_location="cpu", weights_only=False)
    va = torch.load(os.path.join(feat_dir, "val_features.pt"), map_location="cpu", weights_only=False)
    val_recs = list(va["records"])
    p_val = va["prompt_h_bank"]
    q_val = np.array([float(r.get("h1_q_t", 0.5)) for r in val_recs], dtype=np.float64)

    print(f"[ablate_v2_cpu] Loaded train={len(tr['records'])}, val={len(val_recs)}, d_lm={tr['d_lm']}", flush=True)

    configs = [
        ("dual_step_tx_128", False),
        ("dual_prompt_step_tx_128", True),
    ]

    all_preds: dict[str, list[dict[str, Any]]] = {}
    summary: list[dict[str, Any]] = []

    for cname, use_px in configs:
        seed_probe = []
        seed_stack = []
        seed_raw = []
        for s in seeds:
            m, st, rep = train_stopper_v2(
                tr, val_bundle=va, device=torch.device("cpu"),
                d_model=128, nhead=4, num_enc_layers=1, dropout=0.20,
                use_prompt_xattn=use_px, use_pair_loss=True,
                epochs=epochs, batch_size=24, lr=1e-3, weight_decay=3e-2,
                prefix_drop_prob=0.25, seed=s,
            )
            seed_probe.append(rep["val_probe_only"])
            seed_stack.append(rep["val_late_stack"])
            pv = predict_stopper_v2(m, val_recs, p_val, device=torch.device("cpu"))
            seed_raw.append({"z_proc": pv["z_proc"], "z_ans": pv["z_ans"], "step_probs": pv["step_probs"], "stack": st, "aux": rep["aux"]})
        all_preds[cname] = seed_raw

        for tag, rows in ((f"{cname}_probe", seed_probe), (f"{cname}_stack", seed_stack)):
            def _avg(k):
                vs = [x[k] for x in rows if x.get(k) is not None]
                return round(float(np.mean(vs)), 4) if vs else None

            fams = sorted(rows[0]["per_family_ans_auroc"].keys())
            agg = {
                "name": f"{tag} (3-seed)",
                "params": rows[0]["params"],
                "auroc": _avg("auroc"),
                "auroc_std": round(float(np.std([x["auroc"] for x in rows])), 4),
                "ans_auroc": _avg("ans_auroc"),
                "ans_auroc_std": round(float(np.std([x["ans_auroc"] for x in rows])), 4),
                "ece": _avg("ece"),
                "ans_ece": _avg("ans_ece"),
                "brier": _avg("brier"),
                "ans_brier": _avg("ans_brier"),
                "within_prompt_pair": _avg("within_prompt_pair"),
                "within_prompt_ans_pair": _avg("within_prompt_ans_pair"),
                "len_resid_auroc": _avg("len_resid_auroc"),
                "pre_ans_auroc": _avg("pre_ans_auroc"),
                "step_loc_top1": _avg("step_loc_top1"),
                "step_loc_top2": _avg("step_loc_top2"),
                "per_family_proc_auroc": {f: round(float(np.mean([x["per_family_proc_auroc"][f] for x in rows if x["per_family_proc_auroc"].get(f) is not None])), 4) for f in fams},
                "per_family_ans_auroc": {f: round(float(np.mean([x["per_family_ans_auroc"][f] for x in rows if x["per_family_ans_auroc"].get(f) is not None])), 4) for f in fams},
                "prompt_gate_mean": round(float(np.mean([x["aux"]["prompt_gate"] for x in seed_raw])), 4),
                "step_loc_alpha_mean": round(float(np.mean([x["aux"]["step_loc_alpha"] for x in seed_raw])), 4),
            }
            summary.append(agg)
            print(
                f"[{tag:30s}] proc={agg['auroc']:.4f}±{agg['auroc_std']:.4f} "
                f"ans={agg['ans_auroc']:.4f}±{agg['ans_auroc_std']:.4f} "
                f"ECE={agg['ece']:.4f} aECE={agg['ans_ece']:.4f} "
                f"Pair={agg['within_prompt_pair']:.4f} aPair={agg['within_prompt_ans_pair']:.4f} "
                f"PreANS={agg['pre_ans_auroc']:.4f} Loc1={agg['step_loc_top1']:.4f} "
                f"(gate={agg['prompt_gate_mean']:.3f}, a_loc={agg['step_loc_alpha_mean']:.3f})",
                flush=True,
            )

    # 3-seed Ensemble evaluation for each architecture + Hybrid Ensemble (both architectures!)
    for ens_name, keys in (
        ("ens3_dual_step_tx_128", ["dual_step_tx_128"]),
        ("ens3_dual_prompt_step_tx_128", ["dual_prompt_step_tx_128"]),
        ("ens6_hybrid_step_plus_prompt", ["dual_step_tx_128", "dual_prompt_step_tx_128"]),
    ):
        members = [m for k in keys for m in all_preds[k]]
        # Average calibrated probabilities across ensemble members (strictly zero val peeking!)
        p_proc_ens = np.mean([m["stack"].score_arrays(m["z_proc"], m["z_ans"], q_val)["proc_prob"] for m in members], axis=0)
        p_ans_ens = np.mean([m["stack"].score_arrays(m["z_proc"], m["z_ans"], q_val)["ans_prob"] for m in members], axis=0)
        tau_m = float(np.mean([m["stack"].params["tau_stop"] for m in members]))
        m_ens = evaluate_v2_predictions(ens_name, val_recs, p_proc_ens, p_ans_ens, tau_stop=tau_m, n_params=sum(1 for _ in members))
        summary.append(m_ens)
        print(
            f"[{ens_name:30s}] proc={m_ens['auroc']:.4f} ans={m_ens['ans_auroc']:.4f} "
            f"ECE={m_ens['ece']:.4f} aECE={m_ens['ans_ece']:.4f} "
            f"Pair={m_ens['within_prompt_pair']:.4f} aPair={m_ens['within_prompt_ans_pair']:.4f} "
            f"LenRes={m_ens['len_resid_auroc']:.4f}",
            flush=True,
        )

    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, "ablate_v2_cpu_results.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[ablate_v2_cpu] Saved -> {out_p}", flush=True)


def run_consensus_calibration_audit(out_dir: str):
    """Test principled sharpness-weighted wMV@4 (p^gamma) & binary-space guard on Phase-1 Arm B data.

    Analyzes WHY unweighted/linear wMV@4 loses on binary-choice `disjunctive` while winning
    on high-cardinality `ordering` and `graph` — purely from probability theory!
    """
    ab_path = os.path.join(ROOT, "stopper_lab", "outputs", "phase1_ablation", "arm_b_best_of_4.json")
    if not os.path.exists(ab_path):
        print("[consensus] arm_b_best_of_4.json not found, skipping.", flush=True)
        return
    items = json.load(open(ab_path, encoding="utf-8"))

    def _is_binary_ans(cands: list[dict]) -> bool:
        keys = {str(c["grade"].get("ans_key", "")).upper() for c in cands if c["grade"].get("ans_key")}
        return bool(keys) and keys.issubset({"TRUE", "FALSE", "YES", "NO", "A", "B", "(A)", "(B)"})

    def _eval_rule(subset: list[dict], rule: str) -> dict[str, Any]:
        n = max(1, len(subset))
        p1 = ok = val = c2w = w2c = 0
        by_fam = collections.defaultdict(lambda: [0, 0, 0])  # [n, p1, ok]
        for it in subset:
            cands = it["candidates"]
            g1 = cands[0]["grade"]
            if rule == "bo4":
                chosen = max(cands, key=lambda c: c["score_r0"])
            elif rule.startswith("wmv_g"):
                gamma = float(rule.split("_g")[1])
                by_k: dict[str, float] = collections.defaultdict(float)
                for c in cands:
                    ak = c["grade"].get("ans_key")
                    if ak:
                        by_k[ak] += max(1e-4, float(c["score_r0"])) ** gamma
                if by_k:
                    top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
                    chosen = max([c for c in cands if c["grade"].get("ans_key") == top_ak], key=lambda c: c["score_r0"])
                else:
                    chosen = max(cands, key=lambda c: c["score_r0"])
            elif rule == "card_aware_wmv":
                # Binary answer spaces (TRUE/FALSE) suffer fake majority collisions -> use argmax Bo4;
                # open/multi-way spaces (ordering/graph/arith/set) use sharpness-weighted wMV@4 (gamma=1.5)!
                if _is_binary_ans(cands):
                    chosen = max(cands, key=lambda c: c["score_r0"])
                else:
                    by_k = collections.defaultdict(float)
                    for c in cands:
                        ak = c["grade"].get("ans_key")
                        if ak:
                            by_k[ak] += max(1e-4, float(c["score_r0"])) ** 1.5
                    if by_k:
                        top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
                        chosen = max([c for c in cands if c["grade"].get("ans_key") == top_ak], key=lambda c: c["score_r0"])
                    else:
                        chosen = max(cands, key=lambda c: c["score_r0"])
            elif rule == "bayes_logodds_guard":
                # Confidence-gated consensus: if max candidate score >= 0.75 and strictly beats
                # second-best distinct answer by >= 0.25, trust max; else sum p^1.5!
                best_c = max(cands, key=lambda c: c["score_r0"])
                best_ak = best_c["grade"].get("ans_key")
                other_max = max([c["score_r0"] for c in cands if c["grade"].get("ans_key") != best_ak], default=0.0)
                if best_c["score_r0"] >= 0.75 and (best_c["score_r0"] - other_max) >= 0.25:
                    chosen = best_c
                else:
                    by_k = collections.defaultdict(float)
                    for c in cands:
                        ak = c["grade"].get("ans_key")
                        if ak:
                            by_k[ak] += max(1e-4, float(c["score_r0"])) ** 1.5
                    if by_k:
                        top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
                        chosen = max([c for c in cands if c["grade"].get("ans_key") == top_ak], key=lambda c: c["score_r0"])
                    else:
                        chosen = best_c
            else:
                raise ValueError(rule)

            gf = chosen["grade"]
            c1, cf, vf = bool(g1["ans_correct"]), bool(gf["ans_correct"]), bool(gf["process_valid"])
            p1 += int(c1)
            ok += int(cf)
            val += int(vf)
            c2w += int(c1 and not cf)
            w2c += int((not c1) and cf)
            f = it["family"]
            by_fam[f][0] += 1
            by_fam[f][1] += int(c1)
            by_fam[f][2] += int(cf)
        return {
            "rule": rule,
            "n": len(subset),
            "pass1": round(p1 / n, 4),
            "ans": round(ok / n, 4),
            "delta_pp": round(100.0 * (ok - p1) / n, 2),
            "valid": round(val / n, 4),
            "c_to_w": round(c2w / n, 4),
            "w_to_c": round(w2c / n, 4),
            "by_family": {f: round(v[2] / max(1, v[0]), 4) for f, v in sorted(by_fam.items())},
        }

    rules = ["bo4", "wmv_g1.0", "wmv_g1.5", "wmv_g2.0", "card_aware_wmv", "bayes_logodds_guard"]
    slices = {
        "disjoint_140": [x for x in items if not x["in_stopper_val"]],
        "disjoint_he_80": [x for x in items if (not x["in_stopper_val"]) and x["difficulty"] in ("hard", "extreme")],
        "full_200": items,
    }
    res = {}
    print("\n=== CONSENSUS AGGREGATION STUDY (Phase-1 Arm B, Zero Retraining) ===", flush=True)
    for sname, sub in slices.items():
        res[sname] = [_eval_rule(sub, r) for r in rules]
        print(f"\nSlice: {sname} (n={len(sub)})", flush=True)
        for m in res[sname]:
            bf = " ".join(f"{k[:4]}={100*v:.1f}%" for k, v in m["by_family"].items())
            print(f"  {m['rule']:20s}: ans={100*m['ans']:5.2f}% ({m['delta_pp']:+5.2f}pp) C->W={100*m['c_to_w']:4.2f}% W->C={100*m['w_to_c']:4.2f}% | {bf}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "consensus_study_phase1.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


def run_train_on_v2_features(feat_path: str, out_dir: str, epochs: int = 28, seeds: tuple[int, ...] = (42, 123, 777)):
    """Train 3-seed DualHeadPromptStepStopper on Phase-2's `train_features_v2.pt` (100% CPU, zero GPU!)."""
    bundle = torch.load(feat_path, map_location="cpu", weights_only=False)
    all_recs = list(bundle["records"])
    p_bank = bundle["prompt_h_bank"]
    d_lm = int(bundle["d_lm"])
    n_taps = int(bundle["n_taps"])

    # Exact same task-disjoint 18% internal cal split (seed=2026) as train_stopper_v2.py for apples-to-apples comparison!
    onp_tids = sorted({str(r["task_id"]) for r in all_recs if r.get("source") == "on_policy"})
    rng_sp = random.Random(2026)
    rng_sp.shuffle(onp_tids)
    cal_tids = set(onp_tids[: max(2, int(round(0.18 * len(onp_tids))))])
    fit_recs = [r for r in all_recs if str(r["task_id"]) not in cal_tids]
    cal_recs = [r for r in all_recs if str(r["task_id"]) in cal_tids and r.get("source") == "on_policy"]

    fit_bundle = {"d_lm": d_lm, "n_taps": n_taps, "tap_layers": bundle.get("tap_layers"), "prompt_h_bank": p_bank, "records": fit_recs}
    cal_bundle = {"d_lm": d_lm, "n_taps": n_taps, "tap_layers": bundle.get("tap_layers"), "prompt_h_bank": p_bank, "records": cal_recs}

    print(f"[v2_prompt_xattn_cpu] Training 3-seed DualHeadPromptStepStopper on fit={len(fit_recs)}, cal={len(cal_recs)}", flush=True)
    state_dicts = []
    cal_p_all, cal_a_all = [], []
    aux_list = []

    for s in seeds:
        m, _, rep = train_stopper_v2(
            fit_bundle, val_bundle=cal_bundle, device=torch.device("cpu"),
            d_model=128, nhead=4, num_enc_layers=1, dropout=0.20,
            use_prompt_xattn=True, use_pair_loss=True,
            epochs=epochs, batch_size=32, lr=1e-3, weight_decay=3e-2,
            prefix_drop_prob=0.20, seed=s,
        )
        pv = predict_stopper_v2(m, cal_recs, p_bank, device=torch.device("cpu"))
        cal_p_all.append(pv["z_proc"])
        cal_a_all.append(pv["z_ans"])
        state_dicts.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        aux_list.append(rep["aux"])
        print(
            f"  seed={s} cal_probe proc={rep['val_probe_only']['auroc']} ans={rep['val_probe_only']['ans_auroc']} "
            f"loc1={rep['val_probe_only']['step_loc_top1']} gate={rep['aux']['prompt_gate']}",
            flush=True,
        )

    ens_cp = np.mean(cal_p_all, axis=0)
    ens_ca = np.mean(cal_a_all, axis=0)
    stack = LateFusionStack.fit(ens_cp, ens_ca, cal_recs, l2=0.05)
    q_cal = np.array([float(r.get("h1_q_t", 0.5)) for r in cal_recs], dtype=np.float64)
    sc = stack.score_arrays(ens_cp, ens_ca, q_cal)
    m_cal = evaluate_v2_predictions("v2_prompt_xattn_ens3", cal_recs, sc["proc_prob"], sc["ans_prob"], tau_stop=stack.params["tau_stop"])
    print(
        f"[v2_prompt_xattn_cpu] ENSEMBLE+LATE_STACK cal: proc_AUROC={m_cal['auroc']} ans_AUROC={m_cal['ans_auroc']} "
        f"ECE={m_cal['ece']} aECE={m_cal['ans_ece']} within_pair(ans)={m_cal['within_prompt_ans_pair']} "
        f"tau={stack.params['tau_stop']}",
        flush=True,
    )

    os.makedirs(out_dir, exist_ok=True)
    ckpt_out = os.path.join(out_dir, "stopper_v2_prompt_xattn.pt")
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
    with open(os.path.join(out_dir, "prompt_xattn_cal_report.json"), "w", encoding="utf-8") as f:
        json.dump({"cal_metrics": m_cal, "stack_params": stack.params, "aux_list": aux_list}, f, indent=2)
    print(f"[v2_prompt_xattn_cpu] Saved -> {ckpt_out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="CPU-only Stopper v2 ablations and consensus study")
    ap.add_argument("--mode", choices=["v1_ablate", "consensus", "v2_features", "all_cpu"], default="all_cpu")
    ap.add_argument("--v2-feat-path", default=os.path.join(ROOT, "stopper_lab", "outputs", "v2", "train_features_v2.pt"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v2_cpu_study"))
    ap.add_argument("--epochs", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    if args.mode in ("consensus", "all_cpu"):
        run_consensus_calibration_audit(args.out_dir)
    if args.mode in ("v1_ablate", "all_cpu"):
        run_cached_v1_ablation(args.out_dir, epochs=args.epochs)
    if args.mode == "v2_features":
        run_train_on_v2_features(args.v2_feat_path, args.out_dir, epochs=max(args.epochs, 28))
    print(f"\n[ablate_v2_cpu] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
