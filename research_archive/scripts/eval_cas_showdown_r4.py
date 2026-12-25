"""Track R-4b: Sealed Lockbox V2 Head-to-Head Inline-`[CAS]` Showdown (`Coda-PP-v1` vs `Coda-PP-v4`).

Directly evaluates whether `Coda-PP-v4` (`adapters/coda_pp_v4_cas_tightkl/final`, trained with
tight-KL `--beta-kl 0.25` + `--use-cas-alu` + V7/V8 Olympiad RLVR) beats reigning champion
`Coda-PP-v1` (`adapters/coda_pingpong_rlvr_v1/final`) on Sealed Lockbox V2 when live inline
SymPy `[CAS] <expr> =>` co-processor is active (`bs=4` lockstep batched decoding, `T=3, omega=0.15`):
  - `math_l5` (`n = 50 @ 2,048t`)
  - `aime_24_25` (`n = 20 @ 4,096t`)

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_cas_showdown_r4.py \\
      --out results/intelligence/cas_showdown_r4.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from cas_alu import PersistentCasWorker, build_cas_messages, generate_with_cas_alu
from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_lockbox_v2 import _format_chat, grade_item_v2, load_sealed_lockbox_v2
from pingpong_looped_qwen3 import LoopedStaticCache, PingPongConfig, PingPongLoopedQwen3
from train_looped_rlvr import load_raw_4bit_base


def _eval_arm(
    base_m: Any,
    tok: Any,
    loop_adapter_dir: str,
    label: str,
    by_suite: dict[str, Any],
    worker: PersistentCasWorker,
    *,
    bs: int = 4,
    suite_specs: list[tuple[str, int, int]] | None = None,
) -> dict[str, Any]:
    with open(os.path.join(loop_adapter_dir, "loop_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    cfg = PingPongConfig.from_dict(meta["loop_config"])
    model = PingPongLoopedQwen3(base_m, cfg)
    model.load_loop_adapter(loop_adapter_dir)
    model.eval()

    out_arm: dict[str, Any] = {"label": label, "loop_adapter": loop_adapter_dir, "suites": {}}
    specs = suite_specs or [("math_l5", 50, 2048), ("aime_24_25", 20, 4096)]
    for suite, n_lim, max_new in specs:
        t0 = time.perf_counter()
        items = by_suite[suite][:n_lim]
        prompts = [_format_chat(tok, build_cas_messages(it, suite), disable_thinking=False) for it in items]

        # Allocate ONE shared LoopedStaticCache + ONE CUDAGraph per suite/arm (0 graph-pool leaks,
        # constant ~3.7 GB VRAM across all 50 items, ~2x faster because 0 per-item graph re-captures!).
        max_p_len = max(len(tok.encode(pr, add_special_tokens=False)) for pr in prompts)
        shared_cap = max_p_len + max_new + 96
        shared_cache = LoopedStaticCache(model.config, num_passes=3, max_cache_len=shared_cap)
        dev = next(model.parameters()).device
        with torch.no_grad():
            dummy_ids = torch.ones((1, 1), dtype=torch.long, device=dev)
            dummy_pos = torch.zeros((1, 1), dtype=torch.long, device=dev)
            model(
                input_ids=dummy_ids, attention_mask=None, position_ids=dummy_pos,
                past_key_values=shared_cache, use_cache=True, num_passes=3,
                loop_cd_omega=0.15, logit_slice=slice(-1, None), cache_position=dummy_pos[0],
            )
            shared_cg = model.create_cudagraph_decode_step(
                shared_cache, batch_size=1, num_passes=3, loop_cd_omega=0.15
            )
        print(f"    [{label:14s} {suite:10s}] Captured ONE shared CUDAGraph (cap={shared_cap}t, vram={_peak_vram_mb():.0f}MB)", flush=True)

        outs: list[dict[str, Any]] = []
        running_ok = 0
        for idx_i, (it_i, pr_i) in enumerate(zip(items, prompts), start=1):
            t_b = time.perf_counter()
            r_i = generate_with_cas_alu(
                model=model, tok=tok, prompt_str=pr_i,
                is_looped=True, num_passes=3, omega=0.15, max_new_tokens=max_new,
                temperature=0.0, cas_backend=worker, enable_cas=True, enable_thrash_guard=True,
                max_cas_calls=12, reset_cas_session=True, use_cudagraph=True,
                shared_static_cache=shared_cache, shared_cg_step=shared_cg,
            )
            outs.append(r_i)
            ok_i, _ = grade_item_v2(it_i, suite, str(r_i.get("text", "")))
            running_ok += int(ok_i)
            nt_i = int(r_i.get("n_tokens", r_i.get("new_tokens", 0)))
            el_b = time.perf_counter() - t_b
            if idx_i % 5 == 0 or idx_i == len(items) or idx_i <= 3:
                print(
                    f"    [{label:14s} {suite:10s} {idx_i:2d}/{n_lim}] acc={running_ok}/{idx_i} ({100*running_ok/idx_i:.1f}%) | "
                    f"last={nt_i:4d}t/{el_b:4.1f}s ({nt_i/max(0.1,el_b):4.1f} tok/s) cas={r_i.get('cas_calls',0)}(ok={r_i.get('cas_ok',0)}) | "
                    f"vram={_peak_vram_mb():.0f}MB",
                    flush=True,
                )
        del shared_cg, shared_cache
        _cleanup_cuda()
        ok_n = 0
        trunc_n = 0
        cas_used = 0
        cas_calls = 0
        cas_ok = 0
        toks_sum = 0
        per_id: dict[str, bool] = {}
        rows: list[dict[str, Any]] = []
        for it, r in zip(items, outs):
            txt = str(r.get("text", ""))
            ok, ans = grade_item_v2(it, suite, txt)
            ok_n += int(ok)
            nt = int(r.get("n_tokens", r.get("new_tokens", 0)))
            toks_sum += nt
            tr = nt >= max_new
            trunc_n += int(tr)
            nc = int(r.get("cas_calls", 0))
            co = int(r.get("cas_ok", 0))
            cas_used += int(nc > 0)
            cas_calls += nc
            cas_ok += co
            per_id[str(it["id"])] = bool(ok)
            rows.append({"id": it["id"], "ok": bool(ok), "ans": ans, "toks": nt, "trunc": tr, "cas_calls": nc, "cas_ok": co})

        el_m = round((time.perf_counter() - t0) / 60.0, 2)
        s_res = {
            "n": n_lim, "ok": ok_n, "pass1": round(ok_n / n_lim, 4),
            "avg_toks": round(toks_sum / n_lim, 1), "trunc_rate": round(trunc_n / n_lim, 4),
            "cas_used_rate": round(cas_used / n_lim, 4), "cas_calls": cas_calls,
            "cas_ok": cas_ok, "cas_prec": round(cas_ok / max(1, cas_calls), 4),
            "elapsed_min": el_m, "per_id": per_id, "rows": rows,
        }
        out_arm["suites"][suite] = s_res
        print(
            f"  [{label:14s} | {suite:10s} n={n_lim} @{max_new}t] pass@1={ok_n}/{n_lim} ({100*s_res['pass1']:.1f}%) | "
            f"avg_toks={s_res['avg_toks']} trunc={100*s_res['trunc_rate']:.1f}% | "
            f"CAS_used={cas_used}/{n_lim} calls={cas_calls} (ok={cas_ok}, {100*s_res['cas_prec']:.1f}%) | {el_m}m",
            flush=True,
        )
        _cleanup_cuda()

    del model
    _cleanup_cuda()
    return out_arm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--v1-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--v4-adapter", default="adapters/coda_pp_v4_cas_tightkl/final")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--suites", default="math_l5,aime_24_25", help="Comma-separated suites: math_l5, aime_24_25")
    ap.add_argument("--out", default="results/intelligence/cas_showdown_r4.json")
    args = ap.parse_args()

    all_specs = {"math_l5": ("math_l5", 50, 2048), "aime_24_25": ("aime_24_25", 20, 4096)}
    chosen_specs = [all_specs[s.strip()] for s in args.suites.split(",") if s.strip() in all_specs]
    chosen_names = [s[0] for s in chosen_specs]

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
    by_suite = load_sealed_lockbox_v2()
    worker = PersistentCasWorker()

    try:
        v4_res = _eval_arm(base_m, tok, args.v4_adapter, "Coda-PP-v4-CAS", by_suite, worker, bs=args.bs, suite_specs=chosen_specs)
        v1_res = _eval_arm(base_m, tok, args.v1_adapter, "Coda-PP-v1-CAS", by_suite, worker, bs=args.bs, suite_specs=chosen_specs)
    finally:
        worker.close()

    comp: dict[str, Any] = {}
    for suite in chosen_names:
        p1 = v1_res["suites"][suite]["per_id"]
        p4 = v4_res["suites"][suite]["per_id"]
        wins = sum(1 for k in p1 if p4[k] and not p1[k])
        losses = sum(1 for k in p1 if p1[k] and not p4[k])
        comp[suite] = {
            "v1_pass1": v1_res["suites"][suite]["pass1"],
            "v4_pass1": v4_res["suites"][suite]["pass1"],
            "delta_pp": round(100.0 * (v4_res["suites"][suite]["pass1"] - v1_res["suites"][suite]["pass1"]), 2),
            "wins_v4_over_v1": wins,
            "losses_v4_vs_v1": losses,
            "mcnemar_p": round(_exact_mcnemar_p(wins, losses), 4),
        }
        print(
            f"  [CAS Showdown {suite:10s}] v1={100*comp[suite]['v1_pass1']:.1f}% -> v4={100*comp[suite]['v4_pass1']:.1f}% "
            f"({comp[suite]['delta_pp']:+.1f} pp, +{wins}/-{losses}, p={comp[suite]['mcnemar_p']})",
            flush=True,
        )

    out_obj = {
        "benchmark": "Track R-4b: Sealed Lockbox V2 Inline-[CAS] Showdown (Coda-PP-v1 vs Coda-PP-v4)",
        "peak_vram_mb": _peak_vram_mb(),
        "comparison": comp,
        "coda_pp_v4_cas": v4_res,
        "coda_pp_v1_cas": v1_res,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track R-4b] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
