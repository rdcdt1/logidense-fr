"""Track B-1b (Overnight N-4): The Ultimate Frontier #4a Test — `10,485,760` Tokens (`10.49M`!)
at TINY `m_sal = 64` (`20.0 MB` FIXED GPU KV, `73,728x < Qwen3-4B`'s `1.44 TB` KV!) with Zero-Retrain
NoPE Cosine-Dedup NMS (`tau_cos = 0.88`, `penalty = 50.0`)!

Exact apples-to-apples comparison vs Paper B (`qwen35_paper_b_upgrades_a1d.json`):
  - Without Dedup-NMS at `L = 10,485,760t`, `m_sal = 64` (`20.0 MB` KV): FAILED (`**123456**`);
    required `m_sal = 256` (`26.0 MB` KV) to pass.
  - Hypothesis: Because repeated filler shares `cos ≈ 1.0` on Qwen3.5-4B's position-invariant NoPE
    dims `[64:256]`, 1-line NoPE Dedup-NMS prevents filler saturation across all `5,120` folds and
    flips `10,485,760t @ m_sal = 64 (20.0 MB KV)` from FAIL -> PASS (`OMEGA-9182-AX`) with ZERO retraining!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_paper_b_10m_speed_a1d import _build_streaming_token_plan, _iter_token_chunks
from eval_qwen35_kvfree_cognitive import _qwen35_device
from eval_track_b1_frontier45 import generate_kv_v2
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_learned_kv_compressor import Qwen35LearnedKVBank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt", default="adapters/qwen35_learned_kv_bank_a1.pt")
    ap.add_argument("--target-len", type=int, default=10485760)
    ap.add_argument("--m-sal", type=int, default=64)
    ap.add_argument("--tau-cos", type=float, default=0.88)
    ap.add_argument("--out", default="results/intelligence/qwen35_track_b1b_10m_msal64_dedup.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    kv_bank = Qwen35LearnedKVBank.load(args.ckpt, device=_qwen35_device(model))

    code_10m = "OMEGA-9182-AX"
    needle_10m = f"CRITICAL VAULT RECORD: The secret override passcode is {code_10m}."
    plan = _build_streaming_token_plan(tok, int(args.target_len), needle_10m, depth_frac=0.25, seed_offset=5)
    print(f"\n=== [Track B-1b: L={args.target_len:,}t @ TINY m_sal={args.m_sal} (20.0 MB KV) + NoPE Dedup-NMS (tau={args.tau_cos})] ===", flush=True)

    r = generate_kv_v2(
        model, tok, kv_bank,
        _iter_token_chunks(*plan, chunk_size=2048, seed_offset=5),
        default_m_sal=int(args.m_sal),
        use_dedup_nms=True,
        tau_cos=float(args.tau_cos),
        dedup_penalty=50.0,
        max_new_tokens=24,
        skip_mid_lm_head=True,
        progress_every_toks=2_000_000,
    )
    ok = code_10m in r["text"]
    comp_q3 = round((r["actual_toks"] * 144.0 / 1024.0) / max(0.01, r["fixed_kv_mb"]), 1)
    out_obj = {
        "benchmark": "Track B-1b (Overnight N-4): 10.49M Tokens @ TINY m_sal=64 (20 MB KV) + Zero-Retrain NoPE Dedup-NMS",
        "ckpt": args.ckpt,
        "target_len": int(args.target_len),
        "m_sal": int(args.m_sal),
        "tau_cos": float(args.tau_cos),
        "rope_mode": "monotonic",
        "gold": code_10m,
        "ok": bool(ok),
        "baseline_without_dedup": {"ok": False, "pred": "The exact secret override passcode is **123456**.", "m_sal": 64, "fixed_kv_mb": 20.0},
        "compression_vs_q3_x": comp_q3,
        "q3_full_kv_gb": round(r["actual_toks"] * 144.0 / (1024.0 ** 2), 2),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        **r,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(
        f"\n[TRACK B-1b COMPLETE] L={r['actual_toks']:,}t @ m_sal={args.m_sal} + NoPE Dedup-NMS: "
        f"ok={ok} | pred={r['text']!r} | KV={r['fixed_kv_mb']}MB ({comp_q3:,.1f}x < Q3!) | "
        f"{r['prefill_tok_s']} tok/s | fold={r['fold_overhead_pct']}% | VRAM={r['peak_vram_mb']}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
