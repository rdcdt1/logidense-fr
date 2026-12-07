"""Live GPU Parity, Throughput, and `math_l5 (n=20)` Intelligence Benchmark for Dual-Graph Adaptive CUDAGraph.

Tests BOTH:
  1. `BL-Unified-v1` (`adapters/base_looped_unified_v1`, `T=3, omega=0.15`)
  2. `Coda-Driven Ping-Pong RLVR` (`adapters/coda_pingpong_rlvr_v1/final`, `T=3, omega=0.0`)

Using a SINGLE frozen 4-bit `Qwen3-4B-Instruct-2507` load (reused via `_unwrap_pass_loras`):
  - Part A: 128-token live GPU parity check (`use_cudagraph=True` vs `use_cudagraph=False`) at
    `tau = 0.0` (100% T=1), `tau = 1.01` (100% T=3), and `tau = 0.85` (mixed dynamic depth),
    plus 512-token steady-state decode `tok/s` measurement!
  - Part B: Full unseen `math_l5 (n=20 @ 2048t)` greedy `Pass@1` accuracy vs wall-clock speed
    across `tau in (1.01, 0.90, 0.85)` on `BL-Unified-v1` and `tau in (1.01, 0.85)` on `coda_pingpong_rlvr_v1`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from adaptive_reverse_inference import generate_adaptive_depth
from eval_lockbox_v2_verified import _format_chat, build_compact_messages, grade_item_v2
from looped_qwen3 import PassGatedLoRALinear, load_raw_4bit_base, wrap_with_loop_adapter
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from scripts.run_pass1_showdown import load_lockbox_suite_items


def _unwrap_pass_loras(base_m: Any) -> None:
    for layer in base_m.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"):
                mod = getattr(parent, nm, None)
                if isinstance(mod, PassGatedLoRALinear):
                    setattr(parent, nm, mod.base)


def run_parity_and_speed_probe(
    label: str,
    model: Any,
    tok: Any,
    dev: torch.device,
    omega: float,
) -> dict[str, Any]:
    prompt = (
        "Solve step by step: Find the sum of all positive integers n <= 50 such that "
        "n^2 + 3n + 2 is divisible by 6. Put your final answer in \\boxed{}."
    )
    p_str = _format_chat(tok, [{"role": "user", "content": prompt}], disable_thinking=False)
    ids = tok(p_str, return_tensors="pt")["input_ids"].to(dev)
    L0 = int(ids.shape[1])

    out: dict[str, Any] = {}
    for tau in (0.0, 1.01, 0.85):
        r_eager = generate_adaptive_depth(
            model, ids, max_new_tokens=96, num_passes=3, loop_cd_omega=omega,
            conf_threshold=tau, temperature=0.0, use_cudagraph=False,
        )
        r_cg = generate_adaptive_depth(
            model, ids, max_new_tokens=96, num_passes=3, loop_cd_omega=omega,
            conf_threshold=tau, temperature=0.0, use_cudagraph=True,
        )
        assert r_cg["used_cudagraph"], f"[{label} tau={tau}] Dual-Graph CUDAGraph fell back to eager!"
        s_e = r_eager["sequences"][0, L0:]
        s_c = r_cg["sequences"][0, L0:]
        m_len = min(len(s_e), len(s_c))
        match = float((s_e[:m_len] == s_c[:m_len]).float().mean().item()) if m_len > 0 else 1.0

        # Also measure 384-token throughput at tau (amortizing graph capture)
        r_long = generate_adaptive_depth(
            model, ids, max_new_tokens=384, num_passes=3, loop_cd_omega=omega,
            conf_threshold=tau, temperature=0.0, eos_token_id=None, use_cudagraph=True,
        )
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        out[f"tau_{tau:.2f}"] = {
            "token_match_vs_eager": match,
            "eager_tok_per_s": r_eager["tok_per_s"],
            "cg_96_tok_per_s": r_cg["tok_per_s"],
            "cg_384_tok_per_s": r_long["tok_per_s"],
            "early_exit_rate": r_long["early_exit_rate"],
            "avg_layers_per_tok": r_long["avg_layers_per_token"],
            "peak_vram_gb": peak_gb,
        }
        print(
            f"[PARITY+SPEED {label} | tau={tau:.2f}] match={match*100:.1f}% | "
            f"eager={r_eager['tok_per_s']:.2f} tok/s -> DualCG(384t)={r_long['tok_per_s']:.2f} tok/s "
            f"({r_long['tok_per_s']/max(1e-6, r_eager['tok_per_s']):.2f}x) | "
            f"exit={r_long['early_exit_rate']*100:.1f}% | layers/tok={r_long['avg_layers_per_token']:.1f} | "
            f"vram={peak_gb:.2f} GB"
        )
    return out


def eval_math_adaptive_cg(
    label: str,
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    dev: torch.device,
    *,
    omega: float,
    taus: tuple[float, ...],
    max_new: int,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for tau in taus:
        t0 = time.perf_counter()
        ok_cnt = 0
        trunc_cnt = 0
        tot_toks = 0
        exit_rates, avg_layers = [], []
        cg_used = 0
        for it in items:
            msgs = build_compact_messages(it, "math_l5", use_python=False)
            p_str = _format_chat(tok, msgs, disable_thinking=False)
            ids = tok(p_str, return_tensors="pt")["input_ids"].to(dev)
            out = generate_adaptive_depth(
                model, ids, max_new_tokens=max_new, num_passes=3, loop_cd_omega=omega,
                conf_threshold=tau, temperature=0.0, eos_token_id=tok.eos_token_id,
                use_cudagraph=True,
            )
            txt = tok.decode(out["sequences"][0, ids.shape[1]:], skip_special_tokens=True)
            ok, _ = grade_item_v2(it, "math_l5", txt)
            ok_cnt += int(ok)
            n_gen = int(out["n_generated"])
            trunc_cnt += int(n_gen >= max_new - 2)
            tot_toks += n_gen
            exit_rates.append(float(out["early_exit_rate"]))
            avg_layers.append(float(out["avg_layers_per_token"]))
            cg_used += int(bool(out.get("used_cudagraph", False)))
        wall_s = time.perf_counter() - t0
        key = f"tau_{tau:.2f}"
        res[key] = {
            "conf_threshold": tau,
            "correct": ok_cnt,
            "n": len(items),
            "accuracy": ok_cnt / max(1, len(items)),
            "trunc_rate": trunc_cnt / max(1, len(items)),
            "total_tokens": tot_toks,
            "wall_s": wall_s,
            "effective_tok_per_s": tot_toks / max(1e-6, wall_s),
            "mean_early_exit_rate": sum(exit_rates) / max(1, len(exit_rates)),
            "mean_layers_per_tok": sum(avg_layers) / max(1, len(avg_layers)),
            "cudagraph_items": cg_used,
        }
        print(
            f"[MATH_L5 {label} | tau={tau:.2f}] Pass@1={ok_cnt}/{len(items)} ({res[key]['accuracy']*100:.1f}%) | "
            f"trunc={res[key]['trunc_rate']*100:.1f}% | exit={res[key]['mean_early_exit_rate']*100:.1f}% | "
            f"eff_speed={res[key]['effective_tok_per_s']:.2f} tok/s (wall={wall_s/60:.2f}m, cg={cg_used}/{len(items)})"
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Dual-Graph Adaptive CUDAGraph on RTX 4070")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--lockbox", default="data/lockbox_v2_77777.jsonl")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--out-json", default="results/pingpong_ab/adaptive_cudagraph_summary.json")
    args = ap.parse_args()

    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    t0_all = time.perf_counter()

    items = load_lockbox_suite_items(args.lockbox, "math_l5", args.n)
    base_m, tok = load_raw_4bit_base(args.base_model)
    dev = next(base_m.parameters()).device

    summary: dict[str, Any] = {"args": vars(args)}

    # 1. BL-Unified-v1 (Forward F->F->F champion)
    print("\n================ [1/2] BL-Unified-v1 (Forward F->F->F, T=3, omega=0.15) ================")
    bl_m = wrap_with_loop_adapter(base_m, "adapters/base_looped_unified_v1", num_passes=3, loop_cd_omega=0.15)
    bl_m.eval()
    summary["bl_unified_v1_parity_speed"] = run_parity_and_speed_probe("BL-Unified-v1", bl_m, tok, dev, omega=0.15)
    summary["bl_unified_v1_math_l5"] = eval_math_adaptive_cg(
        "BL-Unified-v1", bl_m, tok, items, dev, omega=0.15, taus=(1.01, 0.90, 0.85), max_new=args.max_new
    )
    _unwrap_pass_loras(base_m)
    del bl_m
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Coda-Driven Ping-Pong RLVR (D->R->F->C champion)
    print("\n================ [2/2] Coda-Driven Ping-Pong RLVR (D->R->F->C, T=3, omega=0.0) ================")
    pp_m = wrap_with_pingpong_adapter(base_m, "adapters/coda_pingpong_rlvr_v1/final", num_passes=3, loop_cd_omega=0.0)
    pp_m.eval()
    summary["coda_pp_rlvr_parity_speed"] = run_parity_and_speed_probe("Coda-PP-RLVR", pp_m, tok, dev, omega=0.0)
    summary["coda_pp_rlvr_math_l5"] = eval_math_adaptive_cg(
        "Coda-PP-RLVR", pp_m, tok, items, dev, omega=0.0, taus=(1.01, 0.85), max_new=args.max_new
    )
    del pp_m, base_m
    gc.collect()
    torch.cuda.empty_cache()

    summary["total_wall_min"] = (time.perf_counter() - t0_all) / 60.0
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Dual-Graph Adaptive CUDAGraph report -> {args.out_json} ({summary['total_wall_min']:.1f}m)")


if __name__ == "__main__":
    main()
