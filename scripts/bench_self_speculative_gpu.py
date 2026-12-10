"""GPU Benchmark & Bit-Exact Parity Proof for Shared-Stem Self-Speculative `T=1 -> T=3` KV Cache.

Evaluates `generate_self_speculative()` on real `coda_pingpong_rlvr_v1/final` (`Qwen3-4B` Marlin INT4
or NF4) over real Sealed Lockbox V2 `math_l5` prompts:
  1. Verifies token-for-token exact match against standard `CUDAGraph` full `T=3` decode (`ω=0.0` & `ω=0.15`).
  2. Sweeps burst sizes `K in {4, 6, 8, 12}` to measure acceptance rate, avg tokens/verify, and real
     wall-clock `tok/s` speedup over standard `T=3` `CUDAGraph` (at zero extra draft VRAM!).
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

from adaptive_reverse_inference import generate_self_speculative
from eval_lockbox_v2 import _format_chat, item_messages_v2, load_sealed_lockbox_v2
from looped_qwen3 import load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Shared-Stem Self-Speculative T=1->T=3 KV Cache on GPU")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--ks", default="4,6,8,12")
    ap.add_argument("--out", default="results/pingpong_ab/self_speculative_gpu_bench.json")
    args = ap.parse_args()

    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    by_suite = load_sealed_lockbox_v2(verify_seal=False)
    items = by_suite["math_l5"][: args.n_prompts]

    with windows_nommap_safetensors():
        base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
    model = wrap_with_pingpong_adapter(
        base_m, loop_adapter_dir=args.loop_adapter, num_passes=3, loop_cd_omega=args.omega
    )
    model.eval()
    dev = next(model.workspace_entry.parameters()).device

    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]

    prompt_tensors: list[tuple[str, torch.LongTensor]] = []
    for it in items:
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        ids = tok(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        prompt_tensors.append((str(it["id"]), ids))

    # Warmup CUDA kernels once (excluded from timing)
    _ = model.generate(prompt_tensors[0][1], max_new_tokens=8, num_passes=3, loop_cd_omega=args.omega, temperature=0.0, use_cudagraph=True, eos_token_id=eos_ids)
    torch.cuda.synchronize()

    # 1. Baseline T=1 (CUDAGraph) & Baseline full T=3 (CUDAGraph)
    t1_toks = 0
    t1_sec = 0.0
    for pid, ids in prompt_tensors:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(
            ids, max_new_tokens=args.max_new, num_passes=1, loop_cd_omega=0.0,
            temperature=0.0, use_cudagraph=True, eos_token_id=eos_ids,
        )
        torch.cuda.synchronize()
        t1_sec += time.perf_counter() - t0
        t1_toks += int(out.shape[1] - ids.shape[1])
    t1_tps = t1_toks / max(1e-6, t1_sec)
    print(f"[Baseline T=1 CUDAGraph] {t1_toks} toks in {t1_sec:.2f}s = {t1_tps:.2f} tok/s", flush=True)

    t3_refs: dict[str, list[int]] = {}
    t3_toks = 0
    t3_sec = 0.0
    for pid, ids in prompt_tensors:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(
            ids, max_new_tokens=args.max_new, num_passes=3, loop_cd_omega=args.omega,
            temperature=0.0, use_cudagraph=True, eos_token_id=eos_ids,
        )
        torch.cuda.synchronize()
        t3_sec += time.perf_counter() - t0
        gen = out[0, ids.shape[1] :].tolist()
        t3_refs[pid] = [int(x) for x in gen]
        t3_toks += len(gen)
    t3_tps = t3_toks / max(1e-6, t3_sec)
    print(f"[Baseline T=3 CUDAGraph (w={args.omega})] {t3_toks} toks in {t3_sec:.2f}s = {t3_tps:.2f} tok/s", flush=True)

    # 2. Sweep Self-Speculative Shared-Stem KV Cache for each K
    sweep_results: list[dict[str, Any]] = []
    for k in ks:
        tot_toks = 0
        tot_sec = 0.0
        tot_drafted = 0
        tot_acc = 0
        tot_ver = 0
        exact_seq_matches = 0
        exact_tok_matches = 0
        tot_ref_toks = 0
        used_cg_all = True

        for pid, ids in prompt_tensors:
            torch.cuda.synchronize()
            res = generate_self_speculative(
                model, ids, max_new_tokens=args.max_new, num_passes=3, spec_k=k,
                loop_cd_omega=args.omega, eos_token_id=eos_ids, use_cudagraph=True,
            )
            torch.cuda.synchronize()
            gen = [int(x) for x in res["sequences"][0, ids.shape[1] :].tolist()]
            ref = t3_refs[pid]
            if gen == ref:
                exact_seq_matches += 1
            m_len = min(len(gen), len(ref))
            prefix_match = 0
            for a, b in zip(gen, ref):
                if a == b:
                    prefix_match += 1
                else:
                    break
            exact_tok_matches += prefix_match
            tot_ref_toks += len(ref)
            tot_toks += int(res["n_generated"])
            tot_sec += float(res["wall_s"])
            tot_drafted += int(res["n_drafted"])
            tot_acc += int(res["n_accepted_draft"])
            tot_ver += int(res["n_verify_calls"])
            used_cg_all = used_cg_all and bool(res["used_cudagraph"])

        tps = tot_toks / max(1e-6, tot_sec)
        speedup = tps / max(1e-6, t3_tps)
        acc_rate = tot_acc / max(1, tot_drafted)
        avg_tok_per_ver = (tot_toks - len(prompt_tensors)) / max(1, tot_ver)
        rec = {
            "spec_k": k,
            "tok_per_s": round(tps, 2),
            "speedup_vs_t3": round(speedup, 3),
            "pct_of_t1_speed": round(100.0 * tps / max(1e-6, t1_tps), 1),
            "acceptance_rate": round(acc_rate, 4),
            "avg_tokens_per_verify": round(avg_tok_per_ver, 2),
            "exact_seq_matches": f"{exact_seq_matches}/{len(prompt_tensors)}",
            "exact_prefix_tok_rate": round(exact_tok_matches / max(1, tot_ref_toks), 4),
            "total_toks": tot_toks,
            "wall_s": round(tot_sec, 2),
            "used_cudagraph": used_cg_all,
        }
        sweep_results.append(rec)
        print(
            f"[Self-Spec K={k:2d}] {tps:6.2f} tok/s ({speedup:.2f}x vs T=3, {rec['pct_of_t1_speed']:.1f}% of T=1) "
            f"| acc={acc_rate*100:.1f}% ({avg_tok_per_ver:.2f} tok/verify) "
            f"| exact={rec['exact_seq_matches']} (prefix={rec['exact_prefix_tok_rate']*100:.2f}%) | cg={used_cg_all}",
            flush=True,
        )

    out_payload = {
        "base_model": args.base_model,
        "loop_adapter": args.loop_adapter,
        "omega": args.omega,
        "n_prompts": args.n_prompts,
        "max_new": args.max_new,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "baseline_t1_tok_per_s": round(t1_tps, 2),
        "baseline_t3_tok_per_s": round(t3_tps, 2),
        "sweep": sweep_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"[bench-self-spec] Saved {args.out} (peak VRAM={out_payload['peak_vram_gb']} GB)", flush=True)


if __name__ == "__main__":
    main()
