"""Surgical GPU diagnostic for Dual-Graph Adaptive CUDAGraph parity (`adaptive_reverse_inference.py`)."""
from __future__ import annotations

import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from adaptive_reverse_inference import generate_adaptive_depth
from eval_lockbox_v2_verified import _format_chat
from looped_qwen3 import load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter


def main() -> None:
    base_m, tok = load_raw_4bit_base("marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    dev = next(base_m.parameters()).device
    model = wrap_with_pingpong_adapter(base_m, "adapters/coda_pingpong_rlvr_v1/final", num_passes=3, loop_cd_omega=0.15)
    model.eval()

    prompt = (
        "Solve step by step: Find the sum of all positive integers n <= 50 such that "
        "n^2 + 3n + 2 is divisible by 6. Put your final answer in \\boxed{}."
    )
    p_str = _format_chat(tok, [{"role": "user", "content": prompt}], disable_thinking=False)
    ids = tok(p_str, return_tensors="pt")["input_ids"].to(dev)
    L0 = int(ids.shape[1])

    for tau in (0.0, 1.01, 0.85):
        r_e = generate_adaptive_depth(
            model, ids, max_new_tokens=160, num_passes=3, loop_cd_omega=0.15,
            conf_threshold=tau, temperature=0.0, eos_token_id=None, use_cudagraph=False,
        )
        r_c = generate_adaptive_depth(
            model, ids, max_new_tokens=160, num_passes=3, loop_cd_omega=0.15,
            conf_threshold=tau, temperature=0.0, eos_token_id=None, use_cudagraph=True,
        )
        te = r_e["sequences"][0, L0:].tolist()
        tc = r_c["sequences"][0, L0:].tolist()
        first_diff = next((i for i, (a, b) in enumerate(zip(te, tc)) if a != b), None)
        match = sum(1 for a, b in zip(te, tc) if a == b)
        print(
            f"\n[tau={tau:.2f}] used_cg={r_c['used_cudagraph']} match={match}/{len(te)} "
            f"first_diff={first_diff} | eager_exit={r_e['early_exit_rate']*100:.1f}% ({r_e['tok_per_s']:.1f} tok/s) "
            f"| cg_exit={r_c['early_exit_rate']*100:.1f}% ({r_c['tok_per_s']:.1f} tok/s)"
        )
        if first_diff is not None:
            lo = max(0, first_diff - 2)
            hi = min(len(r_e["trace"]), first_diff + 3)
            for s in range(lo, hi):
                print(
                    f"  step {s:3d}: eager=(tok={te[s+1] if s+1<len(te) else -1}, {r_e['trace'][s]}) "
                    f"vs cg=(tok={tc[s+1] if s+1<len(tc) else -1}, {r_c['trace'][s]})"
                )


if __name__ == "__main__":
    main()
