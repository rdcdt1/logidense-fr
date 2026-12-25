"""Track-1 Paired GPU Ablation: Native Symbolic ALU Co-Processor on Thinker v2 + Stopper v2.

Zero-training evaluation measuring the exact impact of attaching `symbolic_alu.py`
(pure deterministic `:= <expr> =` calculator/set ALU reading ONLY the model's own
current-round text — zero Z3, zero gold, zero prompt access!) to `Thinker v2` (`round2`):

  1. Pass@1 (`greedy`, `bs=8`, `use_alu=True`) across ALL n=200 `rlvr_val` tasks,
     paired head-to-head against the recorded No-ALU baseline (`eval_items_v2.json`)
     with per-family & per-subfamily breakdown + ALU trigger counts.
  2. Fresh-KV `Bo4` (`K=4`, `T=0.6`, `bs=8`, `use_alu=True`) scored with BOTH:
       - `StopperV2Ensemble` (`stopper_v2_ensemble.pt`, step-only)
       - `PromptXAttnEnsemble` (`stopper_v2_prompt_xattn.pt`, gated prompt cross-attn)
       - `Hybrid6` (50/50 blend of both 3-seed ensembles, `no-q`)
     under `Bo4 (argmax)`, `wMV@4 (sum p)`, `wMV2@4 (sum p^2)`, `MV@4`, and `Oracle@4`,
     strictly separated into `disjoint_all (n=140)`, `disjoint_he (n=80)`,
     `overlap_s999 (n=60)`, and `full_val (n=200)`.

Usage:
  python -u eval_alu_ablation.py --tiny-smoke
  python -u eval_alu_ablation.py --wait-for-gpu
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

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from train_halting import (
    LONG_SUBFAMILIES,
    _decode_batched_loop,
    _halting_messages,
    _strip_chat_controls,
    _trim_stop_ids,
    load_tiny_smoke_model,
    resolve_halting_tokens,
)
from train_native_rlvr import is_degenerate, load_native_model, load_tasks, prompt_string

from stopper_lab.extract_rollouts import HookedFeatureExtractor
from stopper_lab.phase1_ablation import _prefill_batched_chunked, grade_draft
from stopper_lab.run_post_phase2_enhancements import PromptXAttnEnsemble
from stopper_lab.step_parser import parse_round_steps, strip_post_check_footer
from stopper_lab.train_eval_stoppers import compute_auroc
from stopper_lab.train_stopper_v2 import StopperV2Ensemble


def _gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 10**9


def _select_candidate(cands: list[dict], score_key: str, mode: str, tau_stop: float) -> tuple[dict, int, int]:
    """Return (chosen_cand, n_used, extra_toks)."""
    if mode == "adaptive_bo4":
        used = []
        for c in cands:
            used.append(c)
            if c[score_key] >= tau_stop:
                return c, len(used), sum(int(x["n_gen_toks"]) for x in used[1:])
        return max(used, key=lambda x: x[score_key]), len(used), sum(int(x["n_gen_toks"]) for x in used[1:])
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
                by_k[ak] += float(c[score_key]) ** pw
        if by_k:
            top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
            ch = max([c for c in cands if c["grade"]["ans_key"] == top_ak], key=lambda x: x[score_key])
        else:
            ch = max(cands, key=lambda x: x[score_key])
        return ch, len(cands), sum(int(x["n_gen_toks"]) for x in cands[1:])
    if mode == "mv4":
        cnt = collections.Counter(c["grade"]["ans_key"] for c in cands if c["grade"]["ans_key"])
        if cnt:
            top_ak = max(cnt.items(), key=lambda kv: (kv[1], max(c[score_key] for c in cands if c["grade"]["ans_key"] == kv[0])))[0]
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
        p1_ok += int(c1)
        ans_ok += int(cf)
        val_ok += int(vf)
        c2w += int(c1 and not cf)
        w2c += int((not c1) and cf)
        sum_T += used_t
        sum_ex += ex_t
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


def main():
    ap = argparse.ArgumentParser(description="Track-1 Paired Native Symbolic ALU Ablation")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v2", "round2"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    ap.add_argument("--v2-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v2"))
    ap.add_argument("--v1-val-feat", default=os.path.join(ROOT, "stopper_lab", "outputs", "features", "val_features.pt"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "alu_ablation"))
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.60)
    ap.add_argument("--rollout-bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wait-for-gpu", action="store_true", help="wait at 0 VRAM until MORNING_SYNTHESIS.md exists & GPU < 2500 MiB")
    ap.add_argument("--poll-secs", type=int, default=45)
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)

    if args.wait_for_gpu and not args.tiny_smoke:
        synth_marker = os.path.join(args.v2_dir, "MORNING_SYNTHESIS.md")
        print(f"[alu_eval] Waiting quietly (0 VRAM) for {synth_marker} & GPU < 2500 MiB...", flush=True)
        idle_streak = 0
        while True:
            vram = _gpu_used_mib()
            done_m = os.path.exists(synth_marker)
            idle_streak = (idle_streak + 1) if vram < 2500 else 0
            if (done_m and vram < 2500) or idle_streak >= 4:
                print(f"[alu_eval] GPU clear ({vram} MiB, synthesis_done={done_m}) — starting ALU ablation!", flush=True)
                break
            print(f"[alu_eval] still waiting (VRAM={vram} MiB, synthesis_done={done_m})", flush=True)
            time.sleep(args.poll_secs)

    torch.manual_seed(args.seed)

    all_tasks = load_tasks(args.tasks)
    val_tasks = [t for t in all_tasks if t.get("split") == "rlvr_val"]

    v1_val_ids: set[str] = set()
    if os.path.exists(args.v1_val_feat) and not args.tiny_smoke:
        va = torch.load(args.v1_val_feat, map_location="cpu", weights_only=False)
        v1_val_ids = {str(r["task_id"]) for r in va.get("records", [])}
        del va
    for t in val_tasks:
        t["_in_stopper_val"] = str(t.get("id")) in v1_val_ids

    # Load No-ALU Phase-2 baseline items for exact paired comparison
    no_alu_map: dict[str, dict] = {}
    base_items_path = os.path.join(args.v2_dir, "eval_items_v2.json")
    if os.path.exists(base_items_path) and not args.tiny_smoke:
        for it in json.load(open(base_items_path, encoding="utf-8")):
            no_alu_map[str(it["task_id"])] = it

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        # Pick 6 tasks covering arithmetic, set, graph, logic, ordering, disjunctive
        by_f: dict[str, dict] = {}
        for t in val_tasks:
            if t["family"] not in by_f:
                by_f[t["family"]] = t
        val_tasks = list(by_f.values())[:6]
        for idx, t in enumerate(val_tasks):
            t["_in_stopper_val"] = (idx == 0)
        model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
        dev = torch.device("cpu")
        r1_max = r1_max_long = 28
        args.K = 2
        args.rollout_bs = 2
        step_ens = px_ens = None
    else:
        model, tok = load_native_model(args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev = next(model.parameters()).device
        r1_max, r1_max_long = 384, 512
        step_ckpt = os.path.join(args.v2_dir, "stopper_v2_ensemble.pt")
        px_ckpt = os.path.join(args.v2_dir, "stopper_v2_prompt_xattn.pt")
        step_ens = StopperV2Ensemble(step_ckpt, device=dev) if os.path.exists(step_ckpt) else None
        px_ens = PromptXAttnEnsemble(px_ckpt, device=dev) if os.path.exists(px_ckpt) else None

    model.eval()
    htoks = resolve_halting_tokens(tok)
    extractor = HookedFeatureExtractor(model, tok)
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    stop_ids = {htoks["eos"], htoks["pad"]}
    pad_id = htoks["pad"]
    tau_stop = 0.80

    t_all = time.time()
    p_strs = [prompt_string(tok, _halting_messages(t)) for t in val_tasks]
    p_seqs = [tok(ps, add_special_tokens=False)["input_ids"] for ps in p_strs]

    # 1. Shared Greedy Round 1 WITH Native Symbolic ALU (`use_alu=True`)
    order = sorted(range(len(val_tasks)), key=lambda i: len(p_seqs[i]))
    r1_raw: list[dict[str, Any] | None] = [None] * len(val_tasks)
    t0 = time.time()
    tot_toks = 0
    tot_alu_hits = 0

    for bi in range(0, len(order), max(1, args.rollout_bs)):
        idxs = order[bi : bi + max(1, args.rollout_bs)]
        caps = [r1_max_long if val_tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i in idxs]
        past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
            model, [p_seqs[i] for i in idxs], pad_id, dev, extra_cap=max(caps) + 16
        )
        alu_st: dict[str, Any] = {}
        out_ids, _, _, _, next_logits, _ = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=0.0, eos_id=htoks["eos"], pad_id=pad_id,
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
            use_alu=True, alu_stats=alu_st,
        )
        for slot, idx in enumerate(idxs):
            r_ids = out_ids[slot]
            tot_toks += len(r_ids)
            ah = int(alu_st["alu_hits"][slot])
            tot_alu_hits += ah
            r_txt = _strip_chat_controls(tok.decode(_trim_stop_ids(r_ids, stop_ids), skip_special_tokens=False))
            lt = float(next_logits[slot, htoks["true_sp"]].float().item())
            lc = float(next_logits[slot, htoks["contra_0"]].float().item())
            q1 = float(torch.sigmoid(torch.tensor(lt - lc)).item())
            r1_raw[idx] = {"r1_text": r_txt, "h1_q": round(q1, 5), "n_gen_toks": len(r_ids), "alu_hits": ah}
        del past_kv, attn_mask, next_logits
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        done = min(bi + len(idxs), len(order))
        if done % max(args.rollout_bs * 4, 32) == 0 or done == len(order):
            dt = max(1e-3, time.time() - t0)
            print(f"[alu-R1] {done}/{len(order)} | {tot_toks} toks ({tot_toks/dt:.1f} tok/s) | alu_hits={tot_alu_hits} | {dt/60:.1f}m", flush=True)

    def _score_draft(idx: int, clean_draft: str, degen: bool, h1_q: float, p_cache: dict[str, Any]) -> dict[str, float]:
        if degen or (step_ens is None and px_ens is None):
            return {"p_step_noq": 0.5 if not degen else 0.0, "p_px_noq": 0.5 if not degen else 0.0, "p_hyb_noq": 0.5 if not degen else 0.0, "p_step_q": 0.5 if not degen else 0.0, "h1_q": h1_q}
        task = val_tasks[idx]
        steps = parse_round_steps(clean_draft, strip_footer=False)
        feats = extractor.extract_draft_features(
            prompt_str=p_strs[idx], raw_prompt=task.get("prompt", ""),
            clean_draft=clean_draft, steps=steps, prior_context="", round_idx=0, prompt_cache=p_cache,
        )
        s_noq = s_q = 0.5
        if step_ens is not None:
            r_s = step_ens.score_feats(feats, task.get("family", "other"), h1_q, p_cache["prompt_h"])
            s_noq = r_s["p_ans_noq"]
            s_q = r_s["p_ans"]
        px_noq = s_noq
        if px_ens is not None:
            r_p = px_ens.score_feats(feats, task.get("family", "other"), h1_q)
            px_noq = r_p["p_ans_noq"]
        hyb = round(0.5 * s_noq + 0.5 * px_noq, 5)
        return {"p_step_noq": s_noq, "p_px_noq": px_noq, "p_hyb_noq": hyb, "p_step_q": s_q, "h1_q": h1_q}

    eval_items: list[dict[str, Any]] = []
    p_caches: list[dict[str, Any]] = []
    jobs: list[tuple[int, int]] = []

    for i, task in enumerate(val_tasks):
        raw = r1_raw[i]
        assert raw is not None
        pc = extractor.extract_prompt_features(p_strs[i], task.get("prompt", ""))
        p_caches.append(pc)
        clean_d, _ = strip_post_check_footer(raw["r1_text"])
        degen = bool(is_degenerate(raw["r1_text"]))
        sc = _score_draft(i, clean_d, degen, raw["h1_q"], pc)
        g = grade_draft(task, raw["r1_text"])
        eval_items.append({
            "task_id": task.get("id"),
            "family": task.get("family", "other"),
            "subfamily": task.get("subfamily", ""),
            "difficulty": task.get("difficulty", ""),
            "in_stopper_v1_val": bool(task.get("_in_stopper_val", False)),
            "candidates": [{
                "k": 1,
                **sc,
                "alu_hits": raw["alu_hits"],
                "n_gen_toks": raw["n_gen_toks"],
                "grade": g,
                "clean_draft": clean_d,
            }],
        })
        if sc["p_hyb_noq"] < tau_stop or sc["p_step_noq"] < tau_stop:
            for k in range(2, args.K + 1):
                jobs.append((i, k))

    # 2. Fresh-KV Bo4 WITH Native Symbolic ALU (`use_alu=True`)
    jobs.sort(key=lambda j: (len(p_seqs[j[0]]), j[0], j[1]))
    print(f"[alu-Bo{args.K}] generating {len(jobs)} fresh-KV ALU drafts (T={args.temp}, bs={args.rollout_bs})...", flush=True)
    t_b = time.time()
    bo_toks = 0
    for bi in range(0, len(jobs), max(1, args.rollout_bs)):
        b_jobs = jobs[bi : bi + max(1, args.rollout_bs)]
        caps = [r1_max_long if val_tasks[idx].get("subfamily") in LONG_SUBFAMILIES else r1_max for idx, _ in b_jobs]
        past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
            model, [p_seqs[idx] for idx, _ in b_jobs], pad_id, dev, extra_cap=max(caps) + 16
        )
        alu_st = {}
        out_ids, _, _, _, next_logits, _ = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=args.temp, eos_id=htoks["eos"], pad_id=pad_id,
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
            use_alu=True, alu_stats=alu_st,
        )
        qs = []
        for slot in range(len(b_jobs)):
            lt = float(next_logits[slot, htoks["true_sp"]].float().item())
            lc = float(next_logits[slot, htoks["contra_0"]].float().item())
            qs.append(round(float(torch.sigmoid(torch.tensor(lt - lc)).item()), 5))
        del past_kv, attn_mask, next_logits
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        for slot, (idx, k) in enumerate(b_jobs):
            r_ids = out_ids[slot]
            bo_toks += len(r_ids)
            r_txt = _strip_chat_controls(tok.decode(_trim_stop_ids(r_ids, stop_ids), skip_special_tokens=False))
            clean_d, _ = strip_post_check_footer(r_txt)
            degen = bool(is_degenerate(r_txt))
            sc = _score_draft(idx, clean_d, degen, qs[slot], p_caches[idx])
            g = grade_draft(val_tasks[idx], r_txt)
            eval_items[idx]["candidates"].append({
                "k": k,
                **sc,
                "alu_hits": int(alu_st["alu_hits"][slot]),
                "n_gen_toks": len(r_ids),
                "grade": g,
            })
        done = min(bi + len(b_jobs), len(jobs))
        if done % max(args.rollout_bs * 6, 48) == 0 or done == len(jobs):
            dt = max(1e-3, time.time() - t_b)
            print(f"[alu-Bo{args.K}] {done}/{len(jobs)} | {bo_toks} toks ({bo_toks/dt:.1f} tok/s) | {dt/60:.1f}m", flush=True)

    for it in eval_items:
        it["candidates"].sort(key=lambda c: c["k"])

    # 3. Build Comprehensive Before-vs-After Report
    slices = [
        ("disjoint_all", lambda x: not x["in_stopper_v1_val"]),
        ("disjoint_he", lambda x: (not x["in_stopper_v1_val"]) and x["difficulty"] in ("hard", "extreme")),
        ("overlap_s999", lambda x: x["in_stopper_v1_val"]),
        ("full_val", lambda x: True),
    ]
    summary: dict[str, Any] = {
        "adapter": args.adapter,
        "elapsed_secs": round(time.time() - t_all, 1),
        "r1_alu_hits_total": tot_alu_hits,
        "r1_auroc": {},
        "slices": {},
        "per_family_disjoint": {},
        "per_subfamily_full": {},
    }
    md: list[str] = [
        "# Track-1 Native Symbolic ALU Ablation Report (Zero Training, Zero Z3)",
        "",
        f"- **Model:** `{args.adapter}` + `symbolic_alu.py` (`:= <expr> =` pure calculator/set ALU)",
        f"- **Total R1 ALU executions:** `{tot_alu_hits}` across `{len(val_tasks)}` tasks",
        "",
    ]

    # Stopper AUROC on ALU drafts
    md.append("## Stopper Discrimination on ALU Drafts (R1)")
    md.append("")
    md.append("| Slice | n | StepV2(no-q) Ans-AUROC | PromptXAttn(no-q) Ans-AUROC | Hybrid6(no-q) Ans-AUROC |")
    md.append("|---|---:|---:|---:|---:|")
    for sname, pred in slices:
        xs = [x for x in eval_items if pred(x)]
        if not xs:
            continue
        r1s = [x["candidates"][0] for x in xs]
        ya = np.array([int(c["grade"]["ans_correct"]) for c in r1s], dtype=np.int64)
        au_s = compute_auroc(ya, np.array([c["p_step_noq"] for c in r1s]))
        au_p = compute_auroc(ya, np.array([c["p_px_noq"] for c in r1s]))
        au_h = compute_auroc(ya, np.array([c["p_hyb_noq"] for c in r1s]))
        def _fmt(v): return "n/a" if math.isnan(v) else f"{v:.4f}"
        summary["r1_auroc"][sname] = {"n": len(xs), "step_noq": None if math.isnan(au_s) else round(float(au_s), 4), "px_noq": None if math.isnan(au_p) else round(float(au_p), 4), "hyb_noq": None if math.isnan(au_h) else round(float(au_h), 4)}
        md.append(f"| `{sname}` | {len(xs)} | {_fmt(au_s)} | {_fmt(au_p)} | **{_fmt(au_h)}** |")
    md.append("")

    # Per-slice tables
    for sname, pred in slices:
        xs = [x for x in eval_items if pred(x)]
        if not xs:
            continue
        rows = {
            "alu_pass1_greedy": _summarize_slice(xs, "p_hyb_noq", "adaptive_bo4", 0.0),
            "alu_step_wmv2": _summarize_slice(xs, "p_step_noq", "wmv2", tau_stop),
            "alu_px_wmv2": _summarize_slice(xs, "p_px_noq", "wmv2", tau_stop),
            "alu_hyb_bo4": _summarize_slice(xs, "p_hyb_noq", "bo4", tau_stop),
            "alu_hyb_wmv2": _summarize_slice(xs, "p_hyb_noq", "wmv2", tau_stop),
            "alu_hyb_adapt_wmv2": _summarize_slice(xs, "p_hyb_noq", "adaptive_wmv2", tau_stop),
            "alu_mv4": _summarize_slice(xs, "p_hyb_noq", "mv4", tau_stop),
            "alu_oracle_pass4": _summarize_slice(xs, "p_hyb_noq", "oracle", tau_stop),
        }
        # Recompute exact pass1 row cleanly (T=1)
        n_s = len(xs)
        p1_ans = sum(int(x["candidates"][0]["grade"]["ans_correct"]) for x in xs)
        p1_val = sum(int(x["candidates"][0]["grade"]["process_valid"]) for x in xs)
        rows["alu_pass1_greedy"] = {
            "n": n_s, "pass1": round(p1_ans / n_s, 4), "ans": round(p1_ans / n_s, 4),
            "delta_pp": 0.0, "valid": round(p1_val / n_s, 4), "c_to_w": 0.0, "w_to_c": 0.0, "mean_T": 1.0, "mean_extra_toks": 0.0,
        }
        # Compute paired No-ALU baseline if available
        no_alu_xs = [no_alu_map[str(x["task_id"])] for x in xs if str(x["task_id"]) in no_alu_map]
        no_alu_note = ""
        if len(no_alu_xs) == len(xs):
            na_p1 = 100.0 * sum(int(x["candidates"][0]["grade"]["ans_correct"]) for x in no_alu_xs) / n_s
            na_pv = 100.0 * sum(int(x["candidates"][0]["grade"]["process_valid"]) for x in no_alu_xs) / n_s
            no_alu_note = f" *(No-ALU baseline: pass@1 `{na_p1:.2f}%`, valid `{na_pv:.2f}%`)*"
        summary["slices"][sname] = rows
        md.append(f"## Slice: `{sname}` (`n={len(xs)}`){no_alu_note}")
        md.append("")
        md.append("| Strategy (+ALU) | pass@1 (+ALU) | Final Ans | Δ vs ALU p@1 | Valid | C→W | W→C | mean_T | Extra Toks |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rname, m in rows.items():
            md.append(
                f"| `{rname}` | {100*m['pass1']:.2f}% | **{100*m['ans']:.2f}%** | {m['delta_pp']:+.2f} | "
                f"{100*m['valid']:.2f}% | {100*m['c_to_w']:.2f}% | {100*m['w_to_c']:.2f}% | "
                f"{m['mean_T']:.2f} | {m['mean_extra_toks']:.0f} |"
            )
        md.append("")

    # Per-family No-ALU vs +ALU on strictly disjoint rlvr_val (n=140)
    fams = sorted({x["family"] for x in eval_items if not x["in_stopper_v1_val"]})
    if fams:
        md.append("## Per-Family Impact: No-ALU vs +ALU (Strictly Disjoint `rlvr_val`)")
        md.append("")
        md.append("| Family | n | R1 ALU Hits | No-ALU p@1 | **+ALU p@1** | **+ALU Valid** | **+ALU Hybrid wMV2@4** | +ALU Oracle@4 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for fam in fams:
            fx = [x for x in eval_items if (not x["in_stopper_v1_val"]) and x["family"] == fam]
            nf = len(fx)
            ah = sum(int(x["candidates"][0]["alu_hits"]) for x in fx)
            p1_a = sum(int(x["candidates"][0]["grade"]["ans_correct"]) for x in fx) / nf
            pv_a = sum(int(x["candidates"][0]["grade"]["process_valid"]) for x in fx) / nf
            mw = _summarize_slice(fx, "p_hyb_noq", "wmv2", tau_stop)
            mo = _summarize_slice(fx, "p_hyb_noq", "oracle", tau_stop)
            na_fx = [no_alu_map[str(x["task_id"])] for x in fx if str(x["task_id"]) in no_alu_map]
            na_str = f"{100*sum(int(x['candidates'][0]['grade']['ans_correct']) for x in na_fx)/len(na_fx):.1f}%" if len(na_fx) == nf else "n/a"
            summary["per_family_disjoint"][fam] = {
                "n": nf, "alu_hits": ah, "alu_pass1": round(p1_a, 4), "alu_valid": round(pv_a, 4),
                "alu_hyb_wmv2": mw["ans"], "alu_oracle4": mo["ans"],
            }
            md.append(
                f"| `{fam}` | {nf} | {ah} | {na_str} | **{100*p1_a:.1f}%** | **{100*pv_a:.1f}%** | "
                f"**{100*mw['ans']:.1f}%** | {100*mo['ans']:.1f}% |"
            )
        md.append("")

    # Per-subfamily full n=200 breakdown
    sfs = sorted({x["subfamily"] for x in eval_items})
    md.append("## Per-Subfamily Pass@1: No-ALU vs +ALU (Full `rlvr_val`, `n=200`)")
    md.append("")
    md.append("| Subfamily | n | R1 ALU Hits | No-ALU p@1 | **+ALU p@1** | **+ALU Valid** |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for sf in sfs:
        sx = [x for x in eval_items if x["subfamily"] == sf]
        ns = len(sx)
        ah = sum(int(x["candidates"][0]["alu_hits"]) for x in sx)
        p1_a = sum(int(x["candidates"][0]["grade"]["ans_correct"]) for x in sx) / ns
        pv_a = sum(int(x["candidates"][0]["grade"]["process_valid"]) for x in sx) / ns
        na_sx = [no_alu_map[str(x["task_id"])] for x in sx if str(x["task_id"]) in no_alu_map]
        na_str = f"{100*sum(int(x['candidates'][0]['grade']['ans_correct']) for x in na_sx)/len(na_sx):.1f}%" if len(na_sx) == ns else "n/a"
        summary["per_subfamily_full"][sf] = {"n": ns, "alu_hits": ah, "alu_pass1": round(p1_a, 4), "alu_valid": round(pv_a, 4)}
        md.append(f"| `{sf}` | {ns} | {ah} | {na_str} | **{100*p1_a:.1f}%** | **{100*pv_a:.1f}%** |")
    md.append("")

    with open(os.path.join(args.out_dir, "alu_eval_items.json"), "w", encoding="utf-8") as f:
        json.dump(eval_items, f, indent=2)
    with open(os.path.join(args.out_dir, "alu_ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    rep_md = "\n".join(md) + "\n"
    rep_path = os.path.join(args.out_dir, "ALU_ABLATION_REPORT.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(rep_md)

    print(f"\n[alu_eval] DONE in {summary['elapsed_secs']/60:.1f} min -> {rep_path}", flush=True)
    print(rep_md, flush=True)


if __name__ == "__main__":
    main()
