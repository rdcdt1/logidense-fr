"""Autonomous Post-Track-2+3 CPU Analysis Suite (Zero GPU Usage, Zero File Collisions).

Runs immediately after `run_weekend_tracks23.py` Stage 2 writes:
  - `stopper_lab/outputs/v3_alu/v3_alu_eval_items.json`
  - `stopper_lab/outputs/v3_alu/train_features_v3_alu.pt`
  - `stopper_lab/outputs/v3_alu/stopper_v3_step_ensemble.pt`
  - `stopper_lab/outputs/v3_alu/stopper_v3_prompt_xattn.pt`

Executes 5 complementary CPU-only analyses (~20-30s total):
  1. Full Track-2+3 Structural Forensics (`forensics_alu.run_forensics`) -> checks if Stopper v3
     resolved the `alu_hits > 0` AUROC collapse (`0.369 -> ???`) and maps remaining structural misses.
  2. Blind Symbolic Trace Audit (`audit_symbolic_draft_blind`) precision/recall & 0% valid-FPR check.
  3. `GroupConsensusSelector` (`v3.5`) offline rescore (`logidense_infer.offline_rescore_eval_items`).
  4. Blind ALU v2 Prototype (`alu_v2_prototype.replay_benchmark_on_alu_items`) offline replay on v3 drafts.
  5. 10-param `LateListwiseMetaStack` (`late_listwise_stack.run_late_meta_benchmark`) nested 5-fold CV
     on `train_features_v3_alu.pt`'s internal `seed=3037` cal fold.

Writes unified summary to `<out_dir>/POST_V3_CPU_ANALYSIS.md` + `post_v3_cpu_summary.json`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from logidense_infer import offline_rescore_eval_items
from stopper_lab.alu_v2_prototype import replay_benchmark_on_alu_items
from stopper_lab.blind_trace_audit import audit_symbolic_draft_blind
from stopper_lab.forensics_alu import run_forensics
from stopper_lab.late_listwise_stack import run_late_meta_benchmark


def run_post_v3_cpu_suite(
    items_path: str,
    out_dir: str,
    feat_path: str | None = None,
    step_ckpt: str | None = None,
    px_ckpt: str | None = None,
    split_seed: int = 3037,
    label: str = "Track 2+3 (Thinker v3 + Stopper v3 + ALU)",
) -> dict[str, Any]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    forensics_dir = os.path.join(out_dir, "forensics")

    # 1. Forensics
    for_rep = run_forensics(items_path, forensics_dir, title=f"{label} Structural Forensics")

    # 2. Blind Trace Auditor precision/recall + valid FPR
    items = json.load(open(items_path, encoding="utf-8"))
    tp = fp = tn = fn = valid_fp = valid_tot = 0
    viol_bad = collections.Counter()
    for it in items:
        c0 = it["candidates"][0]
        draft = c0.get("clean_draft", "")
        if not draft:
            continue
        ok = bool(c0["grade"]["ans_correct"])
        pv = bool(c0["grade"]["process_valid"])
        aud = audit_symbolic_draft_blind(draft)
        flagged = aud["n_violations"] > 0
        if pv:
            valid_tot += 1
            if flagged:
                valid_fp += 1
        if not ok and flagged:
            tp += 1
            for v in aud["violations"]:
                viol_bad[v.split(":")[0]] += 1
        elif ok and flagged:
            fp += 1
        elif ok and not flagged:
            tn += 1
        else:
            fn += 1
    audit_stats = {
        "n": tp + fp + tn + fn,
        "tp_wrong_caught": tp,
        "fn_wrong_missed": fn,
        "fp_ok_flagged": fp,
        "tn_ok_clean": tn,
        "recall_on_r1_fail": round(tp / max(1, tp + fn), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "valid_fpr": round(valid_fp / max(1, valid_tot), 4),
        "valid_fp_count": valid_fp,
        "valid_total": valid_tot,
        "top_wrong_violations": dict(viol_bad.most_common(12)),
    }

    # 3. GroupConsensusSelector offline rescore
    rescore = offline_rescore_eval_items(items_path)

    # 4. Blind ALU v2 replay
    alu_v2 = replay_benchmark_on_alu_items(items_path)

    # 5. Late 10-param Listwise Meta-Stack (if features & stoppers exist)
    late_meta = None
    if feat_path and step_ckpt and px_ckpt and all(os.path.exists(p) for p in (feat_path, step_ckpt, px_ckpt)):
        late_meta = run_late_meta_benchmark(
            feat_path,
            step_ckpt,
            px_ckpt,
            out_json=os.path.join(out_dir, "late_meta_stack.json"),
            split_seed=split_seed,
            l2=0.50,
        )

    summary = {
        "label": label,
        "items_path": items_path,
        "elapsed_sec": round(time.time() - t0, 1),
        "auroc_breakdown": for_rep["auroc_breakdown"],
        "n_r1_failures": for_rep["n_r1_failures_full"],
        "n_non_oracle_full": for_rep["n_non_oracle_full"],
        "n_non_oracle_disjoint": for_rep["n_non_oracle_disjoint"],
        "n_rerank_misses_disjoint": for_rep["n_rerank_misses_disjoint"],
        "non_oracle_by_subfam": for_rep["non_oracle_summary_by_subfam"],
        "blind_audit": audit_stats,
        "v35_selector_rescore": rescore,
        "alu_v2_replay": {
            "false_triggers": alu_v2["false_triggers_on_prose_code"],
            "stats": alu_v2["v2_extension_stats"],
            "n_corrections": alu_v2["n_corrections"],
        },
        "late_meta": {
            "cal_n_groups": late_meta["cal_n_groups"],
            "hybrid6_noq": late_meta["hybrid6_noq"],
            "late_listwise_oof": late_meta["late_listwise_oof"],
        } if late_meta else None,
    }

    out_json = os.path.join(out_dir, "post_v3_cpu_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Write clean Markdown report
    lines = [
        f"# Post-Stage-2 CPU Analysis: {label}",
        "",
        f"- **Source items:** `{items_path}` | **Elapsed:** `{summary['elapsed_sec']}s` (100% CPU)",
        f"- **R1 failures (`full_val`):** `{summary['n_r1_failures']}` | **Unsolved Oracle@4:** `{summary['n_non_oracle_full']}` (`disjoint_140`: `{summary['n_non_oracle_disjoint']}`) — `{summary['non_oracle_by_subfam']}`",
        "",
        "## 1. Stopper ALU-Shift Check (AUROC on `alu_hits > 0` vs `alu_hits == 0`)",
        "",
        "| Slice | n | Pos Rate | StepTx | PromptXAttn | **Hybrid6** | H1 `q_t` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in summary["auroc_breakdown"].items():
        lines.append(
            f"| `{k}` | {d['n']} | {100*d['pos_rate']:.1f}% | {d['step_noq']} | {d['px_noq']} | **{d['hyb_noq']}** | {d['h1_q']} |"
        )

    lines.extend([
        "",
        "## 2. `GroupConsensusSelector` (`v3.5` Blind Audit + Greedy wMV2) Offline Rescore",
        "",
        "| Slice | n | pass@1 | Base wMV2@4 | **`v3.5` Selector** | Valid | C→W (Base → v3.5) | Oracle@4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sname in ("disjoint_140", "disjoint_he_80", "full_200"):
        r = rescore.get(sname)
        if not r:
            continue
        lines.append(
            f"| `{sname}` | {r['n']} | {100*r['pass1']:.2f}% | {100*r['base_wmv2']:.2f}% | "
            f"**{100*r['v35_selector']:.2f}%** | {100*r['v35_valid']:.2f}% | "
            f"{r['base_c2w']} → **{r['v35_c2w']}** | {100*r['oracle']:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Blind Trace Self-Consistency Audit (Zero Gold, Zero Prompt, Zero Z3)",
        f"- **Recall on R1 failures:** `{audit_stats['tp_wrong_caught']} / {audit_stats['tp_wrong_caught'] + audit_stats['fn_wrong_missed']}` (`{100*audit_stats['recall_on_r1_fail']:.1f}%`) | **Precision:** `{100*audit_stats['precision']:.1f}%`",
        f"- **False-Positive Rate on `process_valid = True` drafts:** `{audit_stats['valid_fp_count']} / {audit_stats['valid_total']}` (`{100*audit_stats['valid_fpr']:.2f}%`)",
        f"- **Violations caught:** `{audit_stats['top_wrong_violations']}`",
        "",
        "## 4. Blind ALU v2 Prototype Offline Replay",
        f"- **False triggers on prose/code:** `{len(alu_v2['false_triggers_on_prose_code'])}`",
        f"- **Extension stats:** `{alu_v2['v2_extension_stats']}` | **R1 corrections:** `{alu_v2['n_corrections']}`",
    ])

    if late_meta:
        h6 = late_meta["hybrid6_noq"]
        lm = late_meta["late_listwise_oof"]
        lines.extend([
            "",
            f"## 5. 10-Param Late Listwise Meta-Stack (Nested 5-Fold OOF on Internal Cal, `n={late_meta['cal_n_groups']}` groups)",
            "",
            "| Method | Ans-AUROC | Within-Prompt Pair | ECE | Bo4 argmax | C→W / W→C |",
            "|---|---:|---:|---:|---:|---|",
            f"| `Hybrid6_noq` | {h6['ans_auroc']} | {h6['within_pair_ans']} | {h6['ece']} | {100*h6['bok_argmax']:.2f}% | {h6['c2w']} / {h6['w2c']} |",
            f"| **`LateListwise_OOF`** | **{lm['ans_auroc']}** | **{lm['within_pair_ans']}** | **{lm['ece']}** | **{100*lm['bok_argmax']:.2f}%** | {lm['c2w']} / {lm['w2c']} |",
        ])

    out_md = os.path.join(out_dir, "POST_V3_CPU_ANALYSIS.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[post-v3-cpu] Wrote {out_md} & {out_json} in {summary['elapsed_sec']}s", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full Post-Stage-2 CPU Analysis Suite")
    ap.add_argument("--items", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu", "v3_alu_eval_items.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu", "post_cpu"))
    ap.add_argument("--features", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu", "train_features_v3_alu.pt"))
    ap.add_argument("--step-ckpt", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu", "stopper_v3_step_ensemble.pt"))
    ap.add_argument("--px-ckpt", default=os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu", "stopper_v3_prompt_xattn.pt"))
    ap.add_argument("--split-seed", type=int, default=3037)
    ap.add_argument("--label", default="Track 2+3 (Thinker v3 + Stopper v3 + ALU)")
    args = ap.parse_args()
    run_post_v3_cpu_suite(
        args.items, args.out_dir, args.features, args.step_ckpt, args.px_ckpt,
        split_seed=args.split_seed, label=args.label,
    )


if __name__ == "__main__":
    main()
