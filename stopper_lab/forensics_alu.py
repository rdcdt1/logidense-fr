"""CPU Structural Failure & Reranker Gap Forensics on Track-1 Native Symbolic ALU Eval.

Strictly read-only analysis over `results/alu_ablation/alu_eval_items.json`,
`stopper_lab/outputs/v2/eval_items_v2.json`, and `data/rlvr_tasks_halting.jsonl`.
Zero GPU usage (`CUDA_VISIBLE_DEVICES=""`).

Outputs:
  - `stopper_lab/outputs/forensics/alu_forensics.json`
  - `stopper_lab/outputs/forensics/ALU_FORENSICS_REPORT.md`
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from symbolic_alu import check_alu_trigger
from train_halting import LONG_SUBFAMILIES
from train_native_rlvr import load_tasks
from stopper_lab.train_eval_stoppers import compute_auroc


def _classify_r1_failure(task: dict[str, Any], cand0: dict[str, Any]) -> dict[str, Any]:
    draft = cand0.get("clean_draft", "") or ""
    g = cand0["grade"]
    subfam = task.get("subfamily", task.get("family", ""))
    cap = 512 if subfam in LONG_SUBFAMILIES else 384
    n_tok = int(cand0.get("n_gen_toks", 0))
    has_ans = "ANS:" in draft
    truncated = (n_tok >= cap - 2) and (not has_ans)
    near_cap = n_tok >= cap - 4

    # Count lines and symbolic markers
    lines = [ln.strip() for ln in draft.splitlines() if ln.strip()]
    n_given = sum(1 for ln in lines if ln.startswith("GIVEN:"))
    n_step = sum(1 for ln in lines if ln.startswith("STEP:"))
    n_check = sum(1 for ln in lines if ln.startswith("CHECK:"))
    n_chain = sum(1 for ln in lines if ln.startswith("CHAIN:"))
    n_split = sum(1 for ln in lines if ln.startswith(("SPLIT:", "CASE:")))
    n_eq = sum(1 for ln in lines if " = " in ln or ln.endswith("="))
    n_minmax = sum(1 for ln in lines if re.search(r"\b(MIN|MAX|min|max)\b", ln))
    n_assign_no_eq = sum(1 for ln in lines if ":=" in ln and " = " not in ln and not ln.endswith("="))

    # Inspect missed ALU-like expressions: lines containing `=` where ALU didn't trigger OR could trigger with extensions
    missed_exprs: list[str] = []
    for i, ln in enumerate(lines):
        # Check prefix up to `=` inside each line
        if "=" not in ln or ln.startswith(("ANS:", "GIVEN:", "GOAL:", "QUERY:")):
            continue
        # Find `:= <rhs> = <claimed>`
        m = re.search(r":=\s*([^=\n]+?)\s*=\s*([^\n;]+)", ln)
        if m:
            lhs_prefix = "\n".join(lines[:i] + [ln[: m.start(2)].rstrip()])
            # lhs_prefix ends with `=`
            if lhs_prefix.endswith("="):
                trig = check_alu_trigger(lhs_prefix)
                if trig is None:
                    missed_exprs.append(f"{m.group(1).strip()} = {m.group(2).strip()}")
        else:
            # Check non-assign `=` like `STEP: dist(A,B) = 4 + 5 = 9` or `CHECK: min(12, 15) = 12`
            if re.search(r"\b(min|max|MIN|MAX|dist|pos|rank|deg|path)\b", ln) and "=" in ln:
                missed_exprs.append(ln[:140])

    # Specific error subtype
    if g["ans_correct"]:
        err_type = "correct"
    elif truncated:
        err_type = "truncated_no_ans"
    elif not has_ans:
        err_type = "missing_ans_early_stop"
    elif g.get("halluc"):
        err_type = "halluc_or_invalid_steps"
    elif near_cap:
        err_type = "near_cap_wrong_ans"
    else:
        err_type = "wrong_ans_complete_trace"

    return {
        "err_type": err_type,
        "truncated": truncated,
        "near_cap": near_cap,
        "has_ans": has_ans,
        "n_tok": n_tok,
        "cap": cap,
        "n_lines": len(lines),
        "n_given": n_given,
        "n_step": n_step,
        "n_check": n_check,
        "n_chain": n_chain,
        "n_split": n_split,
        "n_minmax": n_minmax,
        "n_assign_no_eq": n_assign_no_eq,
        "alu_hits": int(cand0.get("alu_hits", 0)),
        "missed_exprs": missed_exprs[:8],
    }


def _wmv2_pick(cands: list[dict], score_key: str) -> dict:
    by_k: dict[str, float] = collections.defaultdict(float)
    for c in cands:
        ak = c["grade"].get("ans_key", "")
        if ak:
            by_k[ak] += max(1e-4, float(c[score_key])) ** 2.0
    if by_k:
        top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
        return max([c for c in cands if c["grade"].get("ans_key", "") == top_ak], key=lambda x: float(x[score_key]))
    return max(cands, key=lambda x: float(x[score_key]))


def run_forensics(
    alu_path: str,
    out_dir: str,
    score_key: str | None = None,
    step_key: str | None = None,
    px_key: str | None = None,
    title: str = "Track-1 ALU Structural Failure & Reranker Gap Forensics",
) -> dict[str, Any]:
    v2_path = os.path.join(ROOT, "stopper_lab", "outputs", "v2", "eval_items_v2.json")
    tasks_path = os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    alu_items = json.load(open(alu_path, encoding="utf-8"))
    c0_sample = alu_items[0]["candidates"][0]
    if score_key is None:
        score_key = "p_hyb3" if "p_hyb3" in c0_sample else ("p_hyb_noq" if "p_hyb_noq" in c0_sample else "p_ans_v2_noq")
    if step_key is None:
        step_key = "p_st3" if "p_st3" in c0_sample else ("p_step_noq" if "p_step_noq" in c0_sample else score_key)
    if px_key is None:
        px_key = "p_px3" if "p_px3" in c0_sample else ("p_px_noq" if "p_px_noq" in c0_sample else score_key)
    v2_map = {str(x["task_id"]): x for x in json.load(open(v2_path, encoding="utf-8"))} if os.path.exists(v2_path) else {}
    task_map = {str(t["id"]): t for t in load_tasks(tasks_path)}

    disjoint = [x for x in alu_items if not x["in_stopper_v1_val"]]

    # 1. Basic candidate count distribution (why did some items have len(candidates)==1?)
    cand_len_dist = collections.Counter(len(x["candidates"]) for x in alu_items)
    cand_len_by_p1 = collections.Counter((len(x["candidates"]), bool(x["candidates"][0]["grade"]["ans_correct"])) for x in alu_items)

    # 2. Failure breakdown across ALL n=200 & Disjoint n=140
    subfam_stats: dict[str, dict[str, Any]] = {}
    r1_failures_detail: list[dict[str, Any]] = []
    rerank_misses: list[dict[str, Any]] = []
    c2w_cases: list[dict[str, Any]] = []
    all_missed_exprs_by_subfam: dict[str, list[str]] = collections.defaultdict(list)

    for it in alu_items:
        tid = str(it["task_id"])
        task = task_map[tid]
        sf = it["subfamily"]
        fam = it["family"]
        cands = it["candidates"]
        c0 = cands[0]
        info = _classify_r1_failure(task, c0)

        st = subfam_stats.setdefault(
            sf,
            {
                "family": fam,
                "n_full": 0,
                "n_disjoint": 0,
                "p1_ok": 0,
                "wmv2_ok": 0,
                "oracle_ok": 0,
                "k4_sampled": 0,
                "err_types": collections.Counter(),
                "mean_tok_ok": [],
                "mean_tok_fail": [],
                "gold_chars": [],
                "alu_hits_r1": 0,
            },
        )
        st["n_full"] += 1
        if not it["in_stopper_v1_val"]:
            st["n_disjoint"] += 1
        if len(cands) > 1:
            st["k4_sampled"] += 1
        st["alu_hits_r1"] += info["alu_hits"]
        st["gold_chars"].append(len(task.get("gold_trace", "") or task.get("target", "") or ""))

        wmv_ch = _wmv2_pick(cands, score_key)
        orc_ok = any(bool(c["grade"]["ans_correct"]) for c in cands)
        p1_ok = bool(c0["grade"]["ans_correct"])
        wmv_ok = bool(wmv_ch["grade"]["ans_correct"])

        st["p1_ok"] += int(p1_ok)
        st["wmv2_ok"] += int(wmv_ok)
        st["oracle_ok"] += int(orc_ok)
        st["err_types"][info["err_type"]] += 1
        if p1_ok:
            st["mean_tok_ok"].append(info["n_tok"])
        else:
            st["mean_tok_fail"].append(info["n_tok"])

        if info["missed_exprs"]:
            all_missed_exprs_by_subfam[sf].extend(info["missed_exprs"])

        # Track C->W flips
        if p1_ok and not wmv_ok:
            c2w_cases.append({
                "task_id": tid,
                "disjoint": not it["in_stopper_v1_val"],
                "family": fam,
                "subfamily": sf,
                "difficulty": it["difficulty"],
                "gold": task.get("answer"),
                "cands_summary": [
                    {
                        "k": c["k"],
                        "ok": c["grade"]["ans_correct"],
                        "val": c["grade"]["process_valid"],
                        "ans_key": c["grade"]["ans_key"],
                        "p_hyb": c[score_key],
                        "p_step": c[step_key],
                        "p_px": c[px_key],
                        "h1_q": c.get("h1_q", 0.5),
                        "alu_hits": c.get("alu_hits", 0),
                        "n_tok": c["n_gen_toks"],
                    }
                    for c in cands
                ],
            })

        # Track Oracle-solvable but wMV2 missed (the exact reranker gap!)
        if orc_ok and not wmv_ok:
            # Check cluster vote distribution
            ak_counts = collections.Counter(c["grade"]["ans_key"] for c in cands if c["grade"]["ans_key"])
            ok_cands = [c for c in cands if c["grade"]["ans_correct"]]
            bad_cands = [c for c in cands if not c["grade"]["ans_correct"]]
            max_ok_hyb = max(c[score_key] for c in ok_cands)
            max_bad_hyb = max(c[score_key] for c in bad_cands) if bad_cands else 0.0
            rerank_misses.append({
                "task_id": tid,
                "disjoint": not it["in_stopper_v1_val"],
                "family": fam,
                "subfamily": sf,
                "difficulty": it["difficulty"],
                "p1_ok": p1_ok,
                "n_cands": len(cands),
                "n_ok_cands": len(ok_cands),
                "ok_ans_keys": list({c["grade"]["ans_key"] for c in ok_cands}),
                "picked_ans_key": wmv_ch["grade"]["ans_key"],
                "ak_counts": dict(ak_counts),
                "max_ok_hyb": round(max_ok_hyb, 4),
                "max_bad_hyb": round(max_bad_hyb, 4),
                "argmax_would_win": max_ok_hyb > max_bad_hyb,
                "cands_summary": [
                    {
                        "k": c["k"],
                        "ok": c["grade"]["ans_correct"],
                        "val": c["grade"]["process_valid"],
                        "ans_key": c["grade"]["ans_key"],
                        "p_hyb": c[score_key],
                        "p_step": c[step_key],
                        "p_px": c[px_key],
                        "alu_hits": c.get("alu_hits", 0),
                        "n_tok": c["n_gen_toks"],
                    }
                    for c in cands
                ],
            })

        if not p1_ok:
            r1_failures_detail.append({
                "task_id": tid,
                "disjoint": not it["in_stopper_v1_val"],
                "family": fam,
                "subfamily": sf,
                "difficulty": it["difficulty"],
                "oracle_solved": orc_ok,
                "wmv2_solved": wmv_ok,
                "gold": task.get("answer"),
                "pred_key": c0["grade"]["ans_key"],
                "p_hyb_r1": c0[score_key],
                **info,
                "prompt_preview": (task.get("prompt", "") or "")[:240],
                "draft_tail": (c0.get("clean_draft", "") or "")[-360:],
                "draft_head": (c0.get("clean_draft", "") or "")[:360],
            })

    # 3. Check Stopper AUROC on ALU-hit tasks vs non-ALU-hit tasks + per-family AUROC
    auroc_breakdown: dict[str, Any] = {}
    for grp_name, pred_fn in [
        ("disjoint_all", lambda x: not x["in_stopper_v1_val"]),
        ("disjoint_alu_hits>0", lambda x: (not x["in_stopper_v1_val"]) and x["candidates"][0].get("alu_hits", 0) > 0),
        ("disjoint_alu_hits==0", lambda x: (not x["in_stopper_v1_val"]) and x["candidates"][0].get("alu_hits", 0) == 0),
        ("full_ordering", lambda x: x["family"] == "ordering"),
        ("full_graph", lambda x: x["family"] == "graph"),
        ("full_disjunctive", lambda x: x["family"] == "disjunctive"),
        ("full_k4_all_cands_flat", lambda x: True),
    ]:
        if grp_name == "full_k4_all_cands_flat":
            sub_c = [c for x in disjoint for c in x["candidates"]]
            y = np.array([int(c["grade"]["ans_correct"]) for c in sub_c], dtype=np.int64)
            s_st = np.array([float(c[step_key]) for c in sub_c])
            s_px = np.array([float(c[px_key]) for c in sub_c])
            s_hy = np.array([float(c[score_key]) for c in sub_c])
            s_q = np.array([float(c.get("h1_q", 0.5)) for c in sub_c])
        else:
            sub = [x for x in alu_items if pred_fn(x)]
            y = np.array([int(x["candidates"][0]["grade"]["ans_correct"]) for x in sub], dtype=np.int64)
            s_st = np.array([float(x["candidates"][0][step_key]) for x in sub])
            s_px = np.array([float(x["candidates"][0][px_key]) for x in sub])
            s_hy = np.array([float(x["candidates"][0][score_key]) for x in sub])
            s_q = np.array([float(x["candidates"][0].get("h1_q", 0.5)) for x in sub])
        def _clean(v):
            return None if (v is None or math.isnan(v)) else round(float(v), 4)
        auroc_breakdown[grp_name] = {
            "n": int(len(y)),
            "pos_rate": round(float(y.mean()), 4) if len(y) else 0.0,
            "step_noq": _clean(compute_auroc(y, s_st)),
            "px_noq": _clean(compute_auroc(y, s_px)),
            "hyb_noq": _clean(compute_auroc(y, s_hy)),
            "h1_q": _clean(compute_auroc(y, s_q)),
        }

    # 4. Oracle-solvable vs Unsolved breakdown (in disjoint_all & full_val)
    non_oracle_full = [x for x in r1_failures_detail if not x["oracle_solved"]]
    non_oracle_disj = [x for x in non_oracle_full if x["disjoint"]]
    rerank_misses_disj = [x for x in rerank_misses if x["disjoint"]]

    # 5. Test zero-training post-hoc group consensus / calibration hypotheses on alu_eval_items (strictly diagnostic!)
    # Compare: greedy-bonus wMV2 (since k=1 is T=0 greedy while k=2..4 are T=0.6!), temperature/gamma sweeps,
    # non-degenerate / ALU-hit consistency, length penalty, etc.
    diag_policies: dict[str, Any] = {}
    for name, fn in [
        ("hyb_wmv2_base", lambda cs: _wmv2_pick(cs, score_key)),
        (
            "hyb_wmv2_greedy_prior_1.35",
            lambda cs: _pick_custom(cs, score_key=score_key, gamma=2.0, greedy_mult=1.35),
        ),
        (
            "hyb_wmv3_sharp",
            lambda cs: _pick_custom(cs, score_key=score_key, gamma=3.0, greedy_mult=1.0),
        ),
        (
            "hyb_wmv3_greedy_1.35",
            lambda cs: _pick_custom(cs, score_key=score_key, gamma=3.0, greedy_mult=1.35),
        ),
        (
            "px_wmv3_greedy_1.35",
            lambda cs: _pick_custom(cs, score_key=px_key, gamma=3.0, greedy_mult=1.35),
        ),
        (
            "hyb_max_cluster_score",
            lambda cs: _pick_cluster_max_plus_cnt(cs, score_key=score_key, cnt_w=0.10),
        ),
    ]:
        for sname, sl in [("disjoint_140", disjoint), ("full_200", alu_items)]:
            ok = c2w = w2c = val_ok = 0
            for it in sl:
                c0 = it["candidates"][0]
                ch = fn(it["candidates"])
                b0 = bool(c0["grade"]["ans_correct"])
                bf = bool(ch["grade"]["ans_correct"])
                ok += int(bf)
                val_ok += int(bool(ch["grade"]["process_valid"]))
                c2w += int(b0 and not bf)
                w2c += int((not b0) and bf)
            diag_policies.setdefault(name, {})[sname] = {
                "ans": round(ok / len(sl), 4),
                "valid": round(val_ok / len(sl), 4),
                "c2w": c2w,
                "w2c": w2c,
            }

    # Format subfam_stats cleanly for JSON
    subfam_clean = {}
    for sf, st in sorted(subfam_stats.items()):
        n = st["n_full"]
        subfam_clean[sf] = {
            "family": st["family"],
            "n_full": n,
            "n_disjoint": st["n_disjoint"],
            "k4_sampled": st["k4_sampled"],
            "p1_acc": round(st["p1_ok"] / n, 4),
            "wmv2_acc": round(st["wmv2_ok"] / n, 4),
            "oracle_acc": round(st["oracle_ok"] / n, 4),
            "rerank_gap_pp": round(100.0 * (st["oracle_ok"] - st["wmv2_ok"]) / n, 2),
            "unsolved_n": n - st["oracle_ok"],
            "alu_hits_r1": st["alu_hits_r1"],
            "mean_tok_ok": round(float(np.mean(st["mean_tok_ok"])), 1) if st["mean_tok_ok"] else None,
            "mean_tok_fail": round(float(np.mean(st["mean_tok_fail"])), 1) if st["mean_tok_fail"] else None,
            "err_types": dict(st["err_types"]),
        }

    report = {
        "cand_len_dist": {str(k): v for k, v in cand_len_dist.items()},
        "cand_len_by_p1": {f"len={k[0]}_p1={k[1]}": v for k, v in cand_len_by_p1.items()},
        "auroc_breakdown": auroc_breakdown,
        "subfamily_stats": subfam_clean,
        "n_r1_failures_full": len(r1_failures_detail),
        "n_non_oracle_full": len(non_oracle_full),
        "n_non_oracle_disjoint": len(non_oracle_disj),
        "n_rerank_misses_full": len(rerank_misses),
        "n_rerank_misses_disjoint": len(rerank_misses_disj),
        "c2w_cases": c2w_cases,
        "rerank_misses": rerank_misses,
        "non_oracle_summary_by_subfam": dict(collections.Counter(x["subfamily"] for x in non_oracle_full)),
        "non_oracle_err_types": dict(collections.Counter(x["err_type"] for x in non_oracle_full)),
        "r1_fail_err_types": dict(collections.Counter(x["err_type"] for x in r1_failures_detail)),
        "missed_exprs_samples": {k: v[:12] for k, v in all_missed_exprs_by_subfam.items()},
        "diag_policies": diag_policies,
        "r1_failures_detail": r1_failures_detail,
    }

    out_json = os.path.join(out_dir, "alu_forensics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Write concise human-readable Markdown report
    lines = [
        f"# {title} (`n={len(alu_items)}` `rlvr_val`)",
        "",
        "## 1. Executive Breakdown",
        f"- **R1 Greedy Failures (`full_val`):** `{len(r1_failures_detail)} / {len(alu_items)}` (`err_types`: `{report['r1_fail_err_types']}`)",
        f"- **Unsolved Even by Oracle@4 (`full_val` / `disjoint_140`):** `{len(non_oracle_full)} / {len(alu_items)}` (`{len(non_oracle_disj)} / {len(disjoint)}`) — `{report['non_oracle_summary_by_subfam']}` (`err_types`: `{report['non_oracle_err_types']}`)",
        f"- **Reranker Gap (Oracle solved, `wMV2@4` missed):** `{len(rerank_misses)} / {len(alu_items)}` (`{len(rerank_misses_disj)} / {len(disjoint)}`)",
        f"- **C→W Flips (`wMV2@4` broke a correct greedy R1):** `{len(c2w_cases)} / {len(alu_items)}`",
        f"- **Candidate count distribution (`K=1` early stop vs `K=4`):** `{report['cand_len_dist']}` | by R1 correctness: `{report['cand_len_by_p1']}`",
        "",
        "## 2. Subfamily Frontier Table (`full_val`, `n=200`)",
        "",
        "| Subfamily | n | K=4 Sampled | R1 ALU Hits | p@1 | wMV2@4 | Oracle@4 | Rerank Gap | Unsolved | Mean Toks (OK / Fail) | Failure Modes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for sf, d in sorted(subfam_clean.items(), key=lambda kv: kv[1]["p1_acc"]):
        et = {k: v for k, v in d["err_types"].items() if k != "correct"}
        lines.append(
            f"| `{sf}` | {d['n_full']} | {d['k4_sampled']} | {d['alu_hits_r1']} | "
            f"{100*d['p1_acc']:.1f}% | {100*d['wmv2_acc']:.1f}% | {100*d['oracle_acc']:.1f}% | "
            f"{d['rerank_gap_pp']:+.1f} pp | {d['unsolved_n']} | {d['mean_tok_ok']} / {d['mean_tok_fail']} | `{et}` |"
        )
    lines.extend([
        "",
        "## 3. Stopper Discrimination Diagnosis on ALU Drafts",
        "",
        "| Slice | n | Pos Rate | StepTx | PromptXAttn | Hybrid6 | H1 `q_t` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for k, d in auroc_breakdown.items():
        lines.append(
            f"| `{k}` | {d['n']} | {100*d['pos_rate']:.1f}% | {d['step_noq']} | {d['px_noq']} | **{d['hyb_noq']}** | {d['h1_q']} |"
        )

    lines.extend(["", "## 4. Exact C→W Flips (Correct Greedy R1 Broken by wMV2@4)", ""])
    for c in c2w_cases:
        lines.append(f"- **`{c['task_id']}`** (`{c['subfamily']}`, disjoint={c['disjoint']}, gold=`{c['gold']}`): `{c['cands_summary']}`")

    lines.extend(["", "## 5. Exact Reranker Gap Cases (`disjoint_140`: Oracle Solved, wMV2 Missed)", ""])
    for m in rerank_misses_disj:
        lines.append(
            f"- **`{m['task_id']}`** (`{m['subfamily']}`, p1_ok={m['p1_ok']}, n_ok={m['n_ok_cands']}/{m['n_cands']}, "
            f"ok_keys=`{m['ok_ans_keys']}`, picked=`{m['picked_ans_key']}`, counts=`{m['ak_counts']}`, "
            f"max_ok={m['max_ok_hyb']}, max_bad={m['max_bad_hyb']}, argmax_wins={m['argmax_would_win']})"
        )

    lines.extend(["", "## 6. Diagnostic Group-Selection Policies (Zero Retraining)", ""])
    lines.append("| Policy | Disjoint-140 Ans | Disjoint C→W / W→C | Full-200 Ans | Full C→W / W→C |")
    lines.append("|---|---:|---|---:|---|")
    for pname, pd in diag_policies.items():
        d140 = pd["disjoint_140"]
        f200 = pd["full_200"]
        lines.append(
            f"| `{pname}` | **{100*d140['ans']:.2f}%** | {d140['c2w']} / {d140['w2c']} | "
            f"**{100*f200['ans']:.2f}%** | {f200['c2w']} / {f200['w2c']} |"
        )

    lines.extend(["", "## 7. Sample Missed / Structural Expressions in R1 Failures", ""])
    for sf, exprs in sorted(all_missed_exprs_by_subfam.items()):
        lines.append(f"### `{sf}` ({len(exprs)} matches)")
        for ex in exprs[:8]:
            lines.append(f"- `{ex}`")

    out_md = os.path.join(out_dir, "ALU_FORENSICS_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_json} and {out_md}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Structural Failure & Reranker Gap Forensics (CPU)")
    ap.add_argument("--items", default=os.path.join(ROOT, "results", "alu_ablation", "alu_eval_items.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "forensics"))
    ap.add_argument("--title", default="Track-1 ALU Structural Failure & Reranker Gap Forensics")
    args = ap.parse_args()
    run_forensics(args.items, args.out_dir, title=args.title)


def _pick_custom(cands: list[dict], score_key: str, gamma: float = 2.0, greedy_mult: float = 1.0) -> dict:
    by_k: dict[str, float] = collections.defaultdict(float)
    for idx, c in enumerate(cands):
        ak = c["grade"].get("ans_key", "")
        if ak:
            mult = greedy_mult if idx == 0 else 1.0
            by_k[ak] += mult * (max(1e-4, float(c[score_key])) ** gamma)
    if by_k:
        top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
        return max([c for c in cands if c["grade"].get("ans_key", "") == top_ak], key=lambda x: float(x[score_key]))
    return max(cands, key=lambda x: float(x[score_key]))


def _pick_cluster_max_plus_cnt(cands: list[dict], score_key: str, cnt_w: float = 0.10) -> dict:
    by_k: dict[str, list[dict]] = collections.defaultdict(list)
    for c in cands:
        ak = c["grade"].get("ans_key", "")
        if ak:
            by_k[ak].append(c)
    if by_k:
        best_ak = max(
            by_k.items(),
            key=lambda kv: max(float(x[score_key]) for x in kv[1]) + cnt_w * (len(kv[1]) - 1),
        )[0]
        return max(by_k[best_ak], key=lambda x: float(x[score_key]))
    return max(cands, key=lambda x: float(x[score_key]))


if __name__ == "__main__":
    main()
