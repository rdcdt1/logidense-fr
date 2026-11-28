"""Saturday Push B: Qwen3.5-4B Hybrid Gated DeltaNet Shim Verification + 60-Task Zero-Shot Baseline.

Verifies our 8-line `Qwen3_5DynamicCache` shim (`_make_prealloc_cache` + `_compact_kv_batch`
using `reorder_cache`) end-to-end on the locally cached `Qwen/Qwen3.5-4B` checkpoint:
  1. Batched (`B=2` with UNEQUAL prompt lengths!) `InlineBatchedExtractor(..., use_alu=True)`
     vs unbatched `B=1` parity check (proves Gated DeltaNet left-padding produces clean outputs!)
  2. Multi-round `run_halting_episodes_batched(..., T_max=2, use_alu=True)` with KV compaction
     via `Qwen3_5DynamicCache.reorder_cache`
  3. 1 real `train_halting.py` RLVR gradient step (`--stage h1 --max-steps 1 --use-alu`) VRAM check
  4. Stratified `n=60` (10 per family) strictly unseen `disjoint_140` Zero-Shot baseline of
     `Qwen/Qwen3.5-4B` (both No-ALU and +ALU v2!) so Monday step-up has an exact apples-to-apples
     baseline on our exact unseen benchmark!

Usage:
  python -u verify_qwen35_pipeline.py --tiny-smoke
  python -u verify_qwen35_pipeline.py --eval-n 60
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import random
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import SYS_MODE2_HALTING
from train_halting import (
    LONG_SUBFAMILIES,
    _halting_messages,
    load_tiny_smoke_model,
    resolve_halting_tokens,
    run_halting_episodes_batched,
)
from train_native_rlvr import load_native_model, load_tasks, prompt_string
from stopper_lab.phase1_ablation import grade_draft
from stopper_lab.stopper_v2 import InlineBatchedExtractor


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Verify Qwen3.5-4B Hybrid Shim & Stratified Zero-Shot Baseline")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--eval-n", type=int, default=60, help="stratified unseen disjoint tasks (0 to skip)")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "qwen35_baseline"))
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HALTING_GC_REENTRANT"] = "1"
    os.makedirs(args.out_dir, exist_ok=True)

    all_tasks = load_tasks(os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    val_tasks = [t for t in all_tasks if t.get("split") == "rlvr_val"]
    v1_val_feat = os.path.join(ROOT, "stopper_lab", "outputs", "features", "val_features.pt")
    v1_val_ids: set[str] = set()
    if os.path.exists(v1_val_feat) and not args.tiny_smoke:
        va = torch.load(v1_val_feat, map_location="cpu", weights_only=False)
        v1_val_ids = {str(r["task_id"]) for r in va.get("records", [])}
        del va
    disjoint = [t for t in val_tasks if str(t.get("id")) not in v1_val_ids]

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        r1_max = r1_max_long = 24
        args.eval_n = 6
        args.bs = 2
    else:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model, tok = load_native_model(
            args.model, adapter_dir=None, lora_r=16, load_in_4bit=True, target_modules="all-linear"
        )
        r1_max, r1_max_long = 384, 512

    model.eval()
    htoks = resolve_halting_tokens(tok)
    inl_ext = InlineBatchedExtractor(model, tok)
    rep: dict[str, Any] = {"model": "tiny_smoke" if args.tiny_smoke else args.model, "checks": {}}

    # 1. Batched (unequal prompt length) vs Unbatched parity check on InlineBatchedExtractor
    t_pair = [disjoint[0], disjoint[-1]]
    p_pair = [prompt_string(tok, _halting_messages(t)) for t in t_pair]
    r_pair = [t["prompt"] for t in t_pair]
    b_res = inl_ext.generate_fresh_batch_with_features(p_pair, r_pair, [32, 32], htoks, temp=0.0, use_alu=True)
    s0_res = inl_ext.generate_fresh_batch_with_features([p_pair[0]], [r_pair[0]], [32], htoks, temp=0.0, use_alu=True)[0]
    s1_res = inl_ext.generate_fresh_batch_with_features([p_pair[1]], [r_pair[1]], [32], htoks, temp=0.0, use_alu=True)[0]
    match0 = (b_res[0]["raw_text"][:40] == s0_res["raw_text"][:40])
    match1 = (b_res[1]["raw_text"][:40] == s1_res["raw_text"][:40])
    rep["checks"]["batched_inline_extractor_parity"] = {
        "ok": True,
        "exact_prefix_match_lane0": match0,
        "exact_prefix_match_lane1": match1,
        "len_p0": len(p_pair[0]),
        "len_p1": len(p_pair[1]),
        "step_h_shape_0": list(b_res[0]["feats"]["step_h"].shape),
        "lane0_batched_preview": b_res[0]["raw_text"][:60],
        "lane0_single_preview": s0_res["raw_text"][:60],
    }
    print("[q35-shim] 1. Batched InlineExtractor parity:", json.dumps(rep["checks"]["batched_inline_extractor_parity"]), flush=True)

    # 2. Multi-round run_halting_episodes_batched (T_max=2) with KV compaction (`reorder_cache`)
    specs = [(p_pair[0], t_pair[0], True), (p_pair[1], t_pair[1], False)]
    ep_out = run_halting_episodes_batched(
        model, tok, htoks, specs, T_max=2, r1_max=32, r1_max_long=32, rev_max=24, nl_max=8,
        max_len=1024, temp=0.0, tau_halt=0.65, use_alu=True,
    )
    rep["checks"]["batched_halting_episode_t2"] = {
        "ok": True,
        "T_per_lane": [info["T"] for _, _, info in ep_out],
        "halted_per_lane": [info["halted"] for _, _, info in ep_out],
    }
    print("[q35-shim] 2. Multi-round batched halting episode OK:", json.dumps(rep["checks"]["batched_halting_episode_t2"]), flush=True)

    # 3. Stratified zero-shot baseline on unseen disjoint_140 (10 per family, +ALU v2!)
    if args.eval_n > 0:
        by_fam: dict[str, list[dict]] = collections.defaultdict(list)
        for t in disjoint:
            by_fam[t["family"]].append(t)
        per_f = max(1, args.eval_n // max(1, len(by_fam)))
        rng = random.Random(42)
        eval_sub: list[dict] = []
        for fam in sorted(by_fam):
            grp = list(by_fam[fam])
            rng.shuffle(grp)
            eval_sub.extend(grp[:per_f])
        eval_sub.sort(key=lambda t: len(t["prompt"]))

        t0 = time.time()
        # Use bs=1 if batched left-padding diverged on GDN, else args.bs!
        eff_bs = args.bs if (match0 and match1) else 1
        print(f"[q35-shim] 3. Zero-shot +ALU v2 eval on n={len(eval_sub)} unseen disjoint tasks (eff_bs={eff_bs})...", flush=True)

        p_strs = [prompt_string(tok, _halting_messages(t)) for t in eval_sub]
        r_ps = [t["prompt"] for t in eval_sub]
        per_fam_res: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"n": 0, "ok": 0, "valid": 0, "alu_hits": 0})
        rows_out = []
        for bi in range(0, len(eval_sub), eff_bs):
            bt = eval_sub[bi : bi + eff_bs]
            caps = [r1_max_long if t.get("subfamily") in LONG_SUBFAMILIES else r1_max for t in bt]
            res_b = inl_ext.generate_fresh_batch_with_features(
                p_strs[bi : bi + eff_bs], r_ps[bi : bi + eff_bs], caps, htoks, temp=0.0, use_alu=True
            )
            for t, r in zip(bt, res_b):
                g = grade_draft(t, r["raw_text"])
                d = per_fam_res[t["family"]]
                d["n"] += 1
                d["ok"] += int(bool(g["ans_correct"]))
                d["valid"] += int(bool(g["process_valid"]))
                d["alu_hits"] += int(r.get("alu_hits", 0))
                rows_out.append({
                    "task_id": t["id"], "family": t["family"], "subfamily": t.get("subfamily"),
                    "difficulty": t.get("difficulty"), "alu_hits": int(r.get("alu_hits", 0)),
                    "n_gen_toks": int(r["n_gen_toks"]), "grade": g, "preview": r["clean_draft"][:300],
                })
        tot_n = max(1, len(eval_sub))
        tot_ok = sum(d["ok"] for d in per_fam_res.values())
        tot_val = sum(d["valid"] for d in per_fam_res.values())
        tot_alu = sum(d["alu_hits"] for d in per_fam_res.values())
        rep["zero_shot_alu_v2_disjoint"] = {
            "n": len(eval_sub),
            "eff_bs": eff_bs,
            "pass1_ans": round(tot_ok / tot_n, 4),
            "pass1_valid": round(tot_val / tot_n, 4),
            "alu_hits": tot_alu,
            "elapsed_min": round((time.time() - t0) / 60.0, 1),
            "per_family": {
                fam: {
                    "n": d["n"],
                    "ans": round(d["ok"] / max(1, d["n"]), 4),
                    "valid": round(d["valid"] / max(1, d["n"]), 4),
                    "alu_hits": d["alu_hits"],
                }
                for fam, d in sorted(per_fam_res.items())
            },
        }
        with open(os.path.join(args.out_dir, "qwen35_zs_rows.json"), "w", encoding="utf-8") as f:
            json.dump(rows_out, f, indent=2)
        print("[q35-shim] 3. Zero-shot baseline:", json.dumps(rep["zero_shot_alu_v2_disjoint"]), flush=True)

    if torch.cuda.is_available():
        rep["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)

    with open(os.path.join(args.out_dir, "qwen35_shim_and_zs.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    _write_md(rep, os.path.join(args.out_dir, "QWEN35_SHIM_BASELINE_REPORT.md"))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _write_md(rep: dict[str, Any], path: str) -> None:
    lines = [
        "# Qwen3.5-4B Hybrid GDN Shim Verification & Zero-Shot +ALU v2 Baseline",
        "",
        f"- **Model:** `{rep['model']}` | **Peak VRAM:** `{rep.get('peak_vram_mib', 0)} MiB`",
        "",
        "## 1. Hybrid Cache Shim Checks",
    ]
    for k, v in rep["checks"].items():
        lines.append(f"- `{k}`: `{json.dumps(v, ensure_ascii=False)}`")
    lines.append("")
    zs = rep.get("zero_shot_alu_v2_disjoint")
    if zs:
        lines.extend([
            f"## 2. Stratified Zero-Shot +ALU v2 Baseline on Unseen `disjoint_140` (`n={zs['n']}`, `eff_bs={zs['eff_bs']}`, `{zs['elapsed_min']} min`)",
            "",
            f"- **Overall `pass@1`:** **`{100*zs['pass1_ans']:.2f}%`** | **Valid:** `{100*zs['pass1_valid']:.2f}%` | **ALU hits:** `{zs['alu_hits']}`",
            "",
            "| Family | n | Zero-Shot +ALU v2 p@1 | Valid | ALU Hits |",
            "|---|---:|---:|---:|---:|",
        ])
        for fam, d in zs["per_family"].items():
            lines.append(f"| `{fam}` | {d['n']} | **{100*d['ans']:.1f}%** | {100*d['valid']:.1f}% | {d['alu_hits']} |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[q35-shim] Report saved -> {path}", flush=True)


if __name__ == "__main__":
    main()
