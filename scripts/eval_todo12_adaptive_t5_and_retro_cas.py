"""Evaluation runner for Budgeted Backlog #1 & #2 (0-GPU CPU smoke + WSL2 Marlin INT4 GPU ready).

Mode 1 (`--task retro_cas_4096`):
  Uninterrupted 4096t single-epoch CoT + inline `[CAS]` + hard call-budget cap + closing nudge
  + Retroactive `[CAS]` KV refinement (`damping=0.0` vs `0.25`) on `aime_24_25 (n=20)`.
  Directly tests whether removing destructive `4x1536` epoch resets + capping `[CAS]` calls unlocks
  AIME items 11..20!

Mode 2 (`--task adaptive_t5_kl`):
  3-Tier Adaptive Upward Depth (`T in {1, 3, 5}`: `36L / 70L / 104L`) + Zero-Cost
  `KL(p_{T=1} || p_{deep})` & Argmax-Flip verifier telemetry on `math_l5 (n=50)` (or any suite).
  Reports Pass@1, truncation, T1/T3/T5 distribution, avg layers/tok, effective tok/s, AND
  AUROC / separation of `mean_kl_t1_deep`, `flip_rate_all`, and `mean_draft_entropy` vs Pass@1!

Usage:
  # 0-GPU CPU smoke test:
  CUDA_VISIBLE_DEVICES="" python scripts/eval_todo12_adaptive_t5_and_retro_cas.py --tiny-smoke

  # WSL2 Marlin INT4 GPU runs (when GPU CLEAR):
  python -u scripts/eval_todo12_adaptive_t5_and_retro_cas.py --task retro_cas_4096 \
      --base-model marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507 \
      --loop-adapter adapters/coda_pingpong_rlvr_v1/final \
      --suite aime_24_25 --max-per-suite 20 --max-new 4096 \
      --max-cas-calls 12 --retroactive-damping 0.25 --out-prefix results/todo12/aime20_retro025_4096

  python -u scripts/eval_todo12_adaptive_t5_and_retro_cas.py --task adaptive_t5_kl \
      --base-model marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507 \
      --loop-adapter adapters/coda_pingpong_rlvr_v1/final \
      --suite math_l5 --max-per-suite 50 --max-new 2048 \
      --conf-threshold 0.85 --deep-passes 5 --deep-conf-threshold 0.65 --omega 0.15 \
      --out-prefix results/todo12/math50_adaptive_t135_2048
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from adaptive_reverse_inference import generate_adaptive_depth
from cas_alu import PersistentCasWorker, build_cas_messages, generate_with_cas_alu
from eval_frontier_hard import _format_chat
from eval_lockbox_v2 import grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from looped_qwen3 import load_raw_4bit_base, wrap_with_loop_adapter
from math_phys_verifier import build_compact_messages
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter


def compute_auroc(labels: list[int], scores: list[float], higher_means_correct: bool = False) -> float | None:
    """Exact rank-based AUROC (no scipy/sklearn dependency)."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if higher_means_correct:
                wins += 1.0 if p > n else (0.5 if p == n else 0.0)
            else:
                wins += 1.0 if p < n else (0.5 if p == n else 0.0)
    return round(wins / (len(pos) * len(neg)), 4)


def _load_existing_jsonl(path: str) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "id" in row:
                done[str(row["id"])] = row
    return done


def _append_jsonl(path: str, row: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_tiny_smoke() -> None:
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(17)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=7,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )).eval()
    pcfg = PingPongConfig(
        core_start=2, core_end=5, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8,
        coda_feedback=True, coda_fb_rank=8,
        lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = PingPongLoopedQwen3(base, pcfg).eval()
    with torch.no_grad():
        for _, p in lm.loop_named_parameters():
            p.add_(torch.randn_like(p) * 0.05)

    # Smoke 1: adaptive T in {1, 3, 5} + KL verifier
    ids = tok("Solve 2+2:", return_tensors="pt", add_special_tokens=False)["input_ids"]
    out = generate_adaptive_depth(
        lm, ids, max_new_tokens=10, num_passes=3, deep_passes=5,
        loop_cd_omega=0.15, conf_threshold=0.85, deep_conf_threshold=0.70,
        use_cudagraph=False,
    )
    assert out["n_generated"] == 10
    assert "mean_kl_t1_deep" in out and "deep5_rate" in out
    assert compute_auroc([1, 1, 0, 0], [0.01, 0.02, 0.15, 0.25], higher_means_correct=False) == 1.0

    # Smoke 2: single-epoch retro CAS with call cap + closing nudge
    res = generate_with_cas_alu(
        lm, tok, "Compute 2+2:\n", is_looped=True, num_passes=3, omega=0.15,
        max_new_tokens=16, enable_cas=True, enable_thrash_guard=False,
        max_cas_calls=4, cas_budget_nudge=True, closing_nudge_frac=0.5,
        retroactive_damping=0.25, use_cudagraph=False,
    )
    assert res["n_tokens"] > 0 and "cas_budget_nudge_sent" in res
    print(
        f"[PASS] eval_todo12 tiny-smoke OK! "
        f"(T135 layers/tok={out['avg_layers_per_token']:.1f}, kl={out['mean_kl_t1_deep']:.4f}, "
        f"cas_smoke_toks={res['n_tokens']})"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny-smoke", action="store_true")
    ap.add_argument("--task", choices=["retro_cas_4096", "adaptive_t5_kl"], default="adaptive_t5_kl")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--suite", default="math_l5")
    ap.add_argument("--max-per-suite", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--omega", type=float, default=0.15)
    # Task 1 flags
    ap.add_argument("--max-cas-calls", type=int, default=12)
    ap.add_argument("--retroactive-damping", type=float, default=0.25)
    ap.add_argument("--retroactive-window", type=int, default=96)
    ap.add_argument("--closing-nudge-frac", type=float, default=0.85)
    # Task 2 flags
    ap.add_argument("--conf-threshold", type=float, default=0.85)
    ap.add_argument("--deep-passes", type=int, default=5)
    ap.add_argument("--deep-conf-threshold", type=float, default=0.65)
    ap.add_argument("--deep-kl-threshold", type=float, default=None)
    ap.add_argument("--no-cudagraph", action="store_true")
    ap.add_argument("--out-prefix", default="results/todo12/run")
    args = ap.parse_args()

    if args.tiny_smoke:
        run_tiny_smoke()
        return

    by_suite = load_sealed_lockbox_v2()
    items = by_suite[args.suite][: args.max_per_suite]
    print(f"[todo12] task={args.task} suite={args.suite} n={len(items)} max_new={args.max_new}", flush=True)

    base_model, tok = load_raw_4bit_base(args.base_model)
    cfg_meta_p = os.path.join(args.loop_adapter, "loop_config.json")
    arch = json.load(open(cfg_meta_p, encoding="utf-8")).get("arch", "") if os.path.exists(cfg_meta_p) else ""
    if "pingpong" in arch:
        model = wrap_with_pingpong_adapter(base_model, args.loop_adapter, num_passes=3, loop_cd_omega=args.omega)
    else:
        model = wrap_with_loop_adapter(base_model, args.loop_adapter, num_passes=3, loop_cd_omega=args.omega)
    model.eval()
    dev = next(model.workspace_entry.parameters()).device

    jsonl_path = f"{args.out_prefix}_{args.suite}.jsonl"
    summary_path = f"{args.out_prefix}_{args.suite}_summary.json"
    done_map = _load_existing_jsonl(jsonl_path)
    print(f"[todo12] resuming {len(done_map)}/{len(items)} existing items from {jsonl_path}", flush=True)

    t_all = time.time()
    cas_worker = PersistentCasWorker(timeout_s=1.5) if args.task == "retro_cas_4096" else None
    try:
        for idx, item in enumerate(items, 1):
            iid = str(item["id"])
            if iid in done_map:
                continue
            if args.task == "retro_cas_4096":
                msgs = build_cas_messages(item, args.suite)
                p_str = _format_chat(tok, msgs)
                res = generate_with_cas_alu(
                    model, tok, p_str, is_looped=True, num_passes=3, omega=args.omega,
                    max_new_tokens=args.max_new, temperature=0.0,
                    cas_backend=cas_worker, reset_cas_session=True,
                    enable_cas=True, enable_thrash_guard=True,
                    max_cas_calls=args.max_cas_calls,
                    cas_budget_nudge=True,
                    closing_nudge_frac=args.closing_nudge_frac,
                    use_cudagraph=(not args.no_cudagraph),
                    retroactive_damping=args.retroactive_damping,
                    retroactive_window=args.retroactive_window,
                )
                txt = res["text"]
                ok, pred_ext = grade_item_v2(item, args.suite, txt)
                row = {
                    "id": iid,
                    "ok": bool(ok),
                    "pred": pred_ext,
                    "n_tokens": res["n_tokens"],
                    "truncated": res["n_tokens"] >= args.max_new - 2,
                    "cas_calls": res["cas_calls"],
                    "cas_ok": res["cas_ok"],
                    "retro_refinements": res["retroactive_refinements"],
                    "retro_kv_delta": res["retroactive_kv_delta"],
                    "cas_budget_nudge_sent": res["cas_budget_nudge_sent"],
                    "closing_nudge_sent": res["closing_nudge_sent"],
                    "elapsed_s": res["elapsed_s"],
                    "text_tail": txt[-400:],
                }
            else:
                msgs = item_messages_v2(item, args.suite)
                p_str = _format_chat(tok, msgs)
                in_ids = tok(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                dp = args.deep_passes if args.deep_passes and args.deep_passes > 3 else None
                out = generate_adaptive_depth(
                    model, in_ids, max_new_tokens=args.max_new,
                    num_passes=3, deep_passes=dp,
                    loop_cd_omega=args.omega,
                    conf_threshold=args.conf_threshold,
                    deep_conf_threshold=args.deep_conf_threshold,
                    deep_kl_threshold=args.deep_kl_threshold,
                    temperature=0.0,
                    eos_token_id=tok.eos_token_id,
                    use_cudagraph=(not args.no_cudagraph),
                )
                gen_toks = out["sequences"][0, in_ids.shape[1]:]
                txt = tok.decode(gen_toks, skip_special_tokens=True).strip()
                ok, pred_ext = grade_item_v2(item, args.suite, txt)
                row = {
                    "id": iid,
                    "ok": bool(ok),
                    "pred": pred_ext,
                    "n_tokens": out["n_generated"],
                    "truncated": out["n_generated"] >= args.max_new - 2,
                    "early_exit_rate": round(out["early_exit_rate"], 4),
                    "deep5_rate": round(out["deep5_rate"], 4),
                    "avg_layers_per_token": round(out["avg_layers_per_token"], 2),
                    "mean_kl_t1_deep": round(out["mean_kl_t1_deep"], 5),
                    "mean_kl_all_tokens": round(out["mean_kl_all_tokens"], 5),
                    "max_kl_t1_deep": round(out["max_kl_t1_deep"], 5),
                    "flip_rate_deep": round(out["flip_rate_deep"], 4),
                    "flip_rate_all": round(out["flip_rate_all"], 4),
                    "mean_draft_entropy": round(out["mean_draft_entropy"], 4),
                    "tok_per_s": round(out["tok_per_s"], 2),
                    "used_cudagraph": out["used_cudagraph"],
                    "elapsed_s": round(out["elapsed_s"] if "elapsed_s" in out else out["wall_s"], 2),
                    "text_tail": txt[-400:],
                }
            _append_jsonl(jsonl_path, row)
            done_map[iid] = row
            cur_ok = sum(1 for r in done_map.values() if r["ok"])
            print(
                f"  [{idx}/{len(items)}] {iid} ok={row['ok']} toks={row['n_tokens']} "
                f"cum={cur_ok}/{len(done_map)} ({100*cur_ok/len(done_map):.1f}%) "
                f"t={row['elapsed_s']:.1f}s",
                flush=True,
            )
    finally:
        if cas_worker is not None:
            cas_worker.close()

    rows = [done_map[str(it["id"])] for it in items if str(it["id"]) in done_map]
    n = max(1, len(rows))
    n_ok = sum(1 for r in rows if r["ok"])
    summary: dict[str, Any] = {
        "task": args.task,
        "suite": args.suite,
        "n": len(rows),
        "n_ok": n_ok,
        "pass_at_1": round(100.0 * n_ok / n, 2),
        "trunc_rate": round(100.0 * sum(1 for r in rows if r["truncated"]) / n, 2),
        "avg_tokens": round(sum(r["n_tokens"] for r in rows) / n, 1),
        "total_wall_min": round((time.time() - t_all) / 60.0, 2),
        "args": vars(args),
    }
    if args.task == "adaptive_t5_kl" and rows:
        labels = [1 if r["ok"] else 0 for r in rows]
        summary.update({
            "mean_early_exit_rate": round(100.0 * sum(r["early_exit_rate"] for r in rows) / n, 2),
            "mean_deep5_rate": round(100.0 * sum(r["deep5_rate"] for r in rows) / n, 2),
            "mean_layers_per_tok": round(sum(r["avg_layers_per_token"] for r in rows) / n, 2),
            "mean_tok_per_s": round(sum(r["tok_per_s"] for r in rows) / n, 2),
            "auroc_low_kl_predicts_ok": compute_auroc(labels, [r["mean_kl_all_tokens"] for r in rows], False),
            "auroc_low_flip_predicts_ok": compute_auroc(labels, [r["flip_rate_all"] for r in rows], False),
            "auroc_low_entropy_predicts_ok": compute_auroc(labels, [r["mean_draft_entropy"] for r in rows], False),
        })
    elif args.task == "retro_cas_4096" and rows:
        summary.update({
            "avg_cas_calls": round(sum(r["cas_calls"] for r in rows) / n, 2),
            "avg_cas_ok": round(sum(r["cas_ok"] for r in rows) / n, 2),
            "avg_retro_refinements": round(sum(r["retro_refinements"] for r in rows) / n, 2),
        })

    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
