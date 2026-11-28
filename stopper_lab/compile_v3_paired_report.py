"""Compile Complete Paired Track 1 -> Track 2+3 Report from Saved Evaluation JSONs (100% CPU).

Because Stage 2 (`train_stopper_v3_alu.py`) completed 100% of extraction, training,
and full `n=200 x K=4` paired `rlvr_val` evaluation (`v3_alu_eval_items.json`) before
hitting the 4.5h timeout during OOD MATH Level-5, this pure-CPU script computes EVERY
paired metric cleanly:
  - Stopper v3 vs Stopper v2 head-to-head on the EXACT same Thinker v3 + ALU drafts
  - Adaptive wMV2@4 (both raw Stopper v3 and Blind-Trace-Audit gated!) showing exact
    mean_T, extra tokens, C->W, and W->C tradeoffs
  - 3-way evolution: Thinker v2 No-ALU -> Thinker v2 +ALU (Stopper v2) -> Thinker v3 +ALU (Stopper v3)
  - Per-family (`disjoint_140`) & per-subfamily (`full_val`) breakdown.

Writes:
  - `stopper_lab/outputs/v3_alu/v3_alu_paired_summary.json`
  - `stopper_lab/outputs/v3_alu/TRACK3_V3_ALU_PAIRED_REPORT.md`
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
from typing import Any

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from stopper_lab.blind_trace_audit import audit_symbolic_draft_blind
from stopper_lab.train_eval_stoppers import compute_auroc


def _select(
    cands: list[dict[str, Any]],
    score_key: str,
    mode: str,
    tau_stop: float = 0.75,
    audit_gate: bool = False,
) -> tuple[dict[str, Any], int, int]:
    if mode == "pass1":
        return cands[0], 1, 0
    if mode == "bo4":
        return max(cands, key=lambda x: float(x[score_key])), len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode in ("wmv", "wmv2", "adaptive_wmv2"):
        if mode == "adaptive_wmv2":
            can_stop = float(cands[0][score_key]) >= tau_stop
            if can_stop and audit_gate and cands[0].get("clean_draft"):
                if audit_symbolic_draft_blind(cands[0]["clean_draft"])["n_violations"] > 0:
                    can_stop = False
            if can_stop:
                return cands[0], 1, 0
        pw = 2.0 if "2" in mode else 1.0
        by_k: dict[str, float] = collections.defaultdict(float)
        for c in cands:
            ak = c["grade"]["ans_key"]
            if ak:
                by_k[ak] += max(1e-4, float(c[score_key])) ** pw
        if by_k:
            top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
            ch = max([c for c in cands if c["grade"]["ans_key"] == top_ak], key=lambda x: float(x[score_key]))
        else:
            ch = max(cands, key=lambda x: float(x[score_key]))
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode == "mv4":
        cnt = collections.Counter(c["grade"]["ans_key"] for c in cands if c["grade"]["ans_key"])
        if cnt:
            top_ak = max(
                cnt.items(),
                key=lambda kv: (kv[1], max(float(c[score_key]) for c in cands if c["grade"]["ans_key"] == kv[0])),
            )[0]
            ch = max([c for c in cands if c["grade"]["ans_key"] == top_ak], key=lambda x: float(x[score_key]))
        else:
            ch = max(cands, key=lambda x: float(x[score_key]))
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode == "oracle":
        ch = max(cands, key=lambda x: (int(x["grade"]["ans_correct"]), int(x["grade"]["process_valid"]), float(x[score_key])))
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    raise ValueError(mode)


def _summarize(items: list[dict[str, Any]], score_key: str, mode: str, tau_stop: float = 0.75, audit_gate: bool = False) -> dict[str, Any]:
    n = max(1, len(items))
    p1_ok = ans_ok = val_ok = c2w = w2c = sum_T = sum_ex = 0
    for it in items:
        cands = it["candidates"]
        g1 = cands[0]["grade"]
        ch, used_t, ex_t = _select(cands, score_key, mode, tau_stop=tau_stop, audit_gate=audit_gate)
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
        "c2w_n": c2w,
        "w2c_n": w2c,
        "mean_T": round(sum_T / n, 2),
        "mean_extra_toks": round(sum_ex / n, 1),
    }


def main() -> None:
    v3_dir = os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu")
    v3_items = json.load(open(os.path.join(v3_dir, "v3_alu_eval_items.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(v3_dir, "stopper_v3_hybrid_meta.json"), encoding="utf-8"))
    tau = float(meta.get("tau_stop_hyb", 0.75))

    p_v2_noalu = os.path.join(ROOT, "stopper_lab", "outputs", "v2", "eval_items_v2.json")
    p_v2_alu = os.path.join(ROOT, "results", "alu_ablation", "alu_eval_items.json")
    noalu_map = {str(x["task_id"]): x for x in json.load(open(p_v2_noalu, encoding="utf-8"))} if os.path.exists(p_v2_noalu) else {}
    v2alu_map = {str(x["task_id"]): x for x in json.load(open(p_v2_alu, encoding="utf-8"))} if os.path.exists(p_v2_alu) else {}

    slices = {
        "disjoint_all": [x for x in v3_items if not x["in_stopper_v1_val"]],
        "disjoint_he": [x for x in v3_items if (not x["in_stopper_v1_val"]) and x["difficulty"] in ("hard", "extreme")],
        "overlap_s999": [x for x in v3_items if x["in_stopper_v1_val"]],
        "full_val": v3_items,
    }

    summary: dict[str, Any] = {
        "adapter": "adapters/native_mg_halt_v3/final",
        "hybrid_meta": meta,
        "total_r1_alu_hits": sum(int(x["candidates"][0].get("alu_hits", 0)) for x in v3_items),
        "auroc_r1": {},
        "slices": {},
        "per_family_disjoint": {},
        "per_subfamily_full": {},
    }

    for sname, sub in slices.items():
        y1 = np.array([int(x["candidates"][0]["grade"]["ans_correct"]) for x in sub], dtype=np.int64)
        def _au(k):
            v = compute_auroc(y1, np.array([float(x["candidates"][0][k]) for x in sub], dtype=np.float64))
            return None if math.isnan(v) else round(float(v), 4)
        summary["auroc_r1"][sname] = {
            "n": len(sub),
            "v3_step": _au("p_st3"),
            "v3_px": _au("p_px3"),
            "v3_hyb": _au("p_hyb3"),
            "v2_step": _au("p_st2"),
            "v2_px": _au("p_px2"),
            "v2_hyb": _au("p_hyb2"),
            "h1_q": _au("h1_q"),
        }
        summary["slices"][sname] = {
            "v3_alu_pass1": _summarize(sub, "p_hyb3", "pass1"),
            "v3_step_wmv2": _summarize(sub, "p_st3", "wmv2", tau),
            "v3_px_wmv2": _summarize(sub, "p_px3", "wmv2", tau),
            "v3_hyb_bo4": _summarize(sub, "p_hyb3", "bo4", tau),
            "v3_hyb_wmv2": _summarize(sub, "p_hyb3", "wmv2", tau),
            "v3_hyb_adapt_t75": _summarize(sub, "p_hyb3", "adaptive_wmv2", 0.75, audit_gate=False),
            "v3_hyb_adapt_t75_audit": _summarize(sub, "p_hyb3", "adaptive_wmv2", 0.75, audit_gate=True),
            "v3_hyb_adapt_t85_audit": _summarize(sub, "p_hyb3", "adaptive_wmv2", 0.85, audit_gate=True),
            "v2_hyb_wmv2_on_v3": _summarize(sub, "p_hyb2", "wmv2", 0.80),
            "v3_mv4": _summarize(sub, "p_hyb3", "mv4", tau),
            "v3_oracle_pass4": _summarize(sub, "p_hyb3", "oracle", tau),
        }

    for fam in sorted({x["family"] for x in slices["disjoint_all"]}):
        f_sub = [x for x in slices["disjoint_all"] if x["family"] == fam]
        n = len(f_sub)
        b0 = [noalu_map[str(x["task_id"])] for x in f_sub if str(x["task_id"]) in noalu_map]
        b1 = [v2alu_map[str(x["task_id"])] for x in f_sub if str(x["task_id"]) in v2alu_map]
        summary["per_family_disjoint"][fam] = {
            "n": n,
            "v2_noalu_p1": round(sum(int(b["candidates"][0]["grade"]["ans_correct"]) for b in b0) / max(1, len(b0)), 4) if b0 else None,
            "v2_alu_p1": round(sum(int(b["candidates"][0]["grade"]["ans_correct"]) for b in b1) / max(1, len(b1)), 4) if b1 else None,
            "v2_alu_s2_wmv2": _summarize(b1, "p_hyb_noq", "wmv2", 0.80)["ans"] if b1 else None,
            "v3_alu_p1": round(sum(int(x["candidates"][0]["grade"]["ans_correct"]) for x in f_sub) / n, 4),
            "v3_alu_valid": round(sum(int(x["candidates"][0]["grade"]["process_valid"]) for x in f_sub) / n, 4),
            "v3_s3_wmv2": _summarize(f_sub, "p_hyb3", "wmv2", tau)["ans"],
            "v3_s2_wmv2": _summarize(f_sub, "p_hyb2", "wmv2", 0.80)["ans"],
            "v3_oracle4": _summarize(f_sub, "p_hyb3", "oracle", tau)["ans"],
        }

    for sf in sorted({x["subfamily"] for x in v3_items}):
        s_sub = [x for x in v3_items if x["subfamily"] == sf]
        n = len(s_sub)
        b1 = [v2alu_map[str(x["task_id"])] for x in s_sub if str(x["task_id"]) in v2alu_map]
        summary["per_subfamily_full"][sf] = {
            "n": n,
            "v2_alu_p1": round(sum(int(b["candidates"][0]["grade"]["ans_correct"]) for b in b1) / max(1, len(b1)), 4) if b1 else None,
            "v2_alu_s2_wmv2": _summarize(b1, "p_hyb_noq", "wmv2", 0.80)["ans"] if b1 else None,
            "v3_alu_p1": round(sum(int(x["candidates"][0]["grade"]["ans_correct"]) for x in s_sub) / n, 4),
            "v3_alu_valid": round(sum(int(x["candidates"][0]["grade"]["process_valid"]) for x in s_sub) / n, 4),
            "v3_s3_wmv2": _summarize(s_sub, "p_hyb3", "wmv2", tau)["ans"],
            "v3_oracle4": _summarize(s_sub, "p_hyb3", "oracle", tau)["ans"],
        }

    out_json = os.path.join(v3_dir, "v3_alu_paired_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Render Markdown report
    lines = [
        "# Track 2+3 Paired Report: Thinker RLVR v3 (`--use-alu`) + Stopper v3 on ALU Drafts",
        "",
        f"- **Thinker Adapter:** `{summary['adapter']}`",
        f"- **Stopper v3 Hybrid6 internal cal (`n={meta['cal_n']}`):** `alpha_px={meta['alpha_px']}`, `tau_stop={tau}`, `cal_ans_AUROC={meta['cal_hyb_ans_auroc']}`, `within_pair={meta['cal_hyb_within_pair_ans']}`",
        f"- **Total R1 ALU hits (`n=200`):** `{summary['total_r1_alu_hits']}`",
        "",
        "## 1. Stopper v3 vs Stopper v2 Discrimination on Thinker v3 + ALU Drafts (R1)",
        "",
        "| Slice | n | StepTx v3 | **PromptXAttn v3** | **Hybrid6 v3** | Stopper v2 Hybrid | H1 `q_t` | Δ(v3 vs v2) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sname in ("disjoint_all", "disjoint_he", "overlap_s999", "full_val"):
        a = summary["auroc_r1"][sname]
        dlt = (a["v3_hyb"] - a["v2_hyb"]) if (a["v3_hyb"] is not None and a["v2_hyb"] is not None) else 0.0
        lines.append(
            f"| `{sname}` | {a['n']} | {a['v3_step']} | **{a['v3_px']}** | **{a['v3_hyb']}** | {a['v2_hyb']} | {a['h1_q']} | **{dlt:+.4f}** |"
        )
    lines.append("")

    for sname in ("disjoint_all", "disjoint_he", "overlap_s999", "full_val"):
        st = summary["slices"][sname]
        lines.extend([
            f"## 2. Slice: `{sname}` (`n={st['v3_alu_pass1']['n']}`)",
            "",
            "| Strategy | pass@1 (+ALU) | **Final Ans** | Δ vs p@1 | Valid | C→W | W→C | mean_T | Extra Toks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k in (
            "v3_alu_pass1", "v3_step_wmv2", "v3_px_wmv2", "v3_hyb_bo4",
            "v3_hyb_wmv2", "v3_hyb_adapt_t75", "v3_hyb_adapt_t75_audit", "v3_hyb_adapt_t85_audit",
            "v2_hyb_wmv2_on_v3", "v3_mv4", "v3_oracle_pass4",
        ):
            r = st[k]
            lines.append(
                f"| `{k}` | {100*r['pass1']:.2f}% | **{100*r['ans']:.2f}%** | {r['delta_pp']:+.2f} | "
                f"{100*r['valid']:.2f}% | {100*r['c_to_w']:.2f}% | {100*r['w_to_c']:.2f}% | {r['mean_T']:.2f} | {r['mean_extra_toks']:.0f} |"
            )
        lines.append("")

    lines.extend([
        "## 3. Per-Family Evolution (`disjoint_all`, `n=140`)",
        "",
        "| Family | n | v2 No-ALU p@1 | v2 +ALU p@1 | v2 +ALU s2 wMV2 | v3 +ALU p@1 | **v3 + Stopper v3 wMV2@4** | v3 + Stopper v2 wMV2@4 | v3 Oracle@4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for fam, d in summary["per_family_disjoint"].items():
        fmt = lambda x: "n/a" if x is None else f"{100*x:.1f}%"
        lines.append(
            f"| `{fam}` | {d['n']} | {fmt(d['v2_noalu_p1'])} | {fmt(d['v2_alu_p1'])} | {fmt(d['v2_alu_s2_wmv2'])} | "
            f"{fmt(d['v3_alu_p1'])} | **{fmt(d['v3_s3_wmv2'])}** | {fmt(d['v3_s2_wmv2'])} | {fmt(d['v3_oracle4'])} |"
        )
    lines.append("")

    lines.extend([
        "## 4. Per-Subfamily Evolution (`full_val`, `n=200`)",
        "",
        "| Subfamily | n | v2 +ALU p@1 | v2 +ALU s2 wMV2 | v3 +ALU p@1 | v3 Valid | **v3 + Stopper v3 wMV2@4** | v3 Oracle@4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sf, d in summary["per_subfamily_full"].items():
        fmt = lambda x: "n/a" if x is None else f"{100*x:.1f}%"
        lines.append(
            f"| `{sf}` | {d['n']} | {fmt(d['v2_alu_p1'])} | {fmt(d['v2_alu_s2_wmv2'])} | {fmt(d['v3_alu_p1'])} | "
            f"{fmt(d['v3_alu_valid'])} | **{fmt(d['v3_s3_wmv2'])}** | {fmt(d['v3_oracle4'])} |"
        )

    out_md = os.path.join(v3_dir, "TRACK3_V3_ALU_PAIRED_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out_md} and {out_json}")


if __name__ == "__main__":
    main()
