"""Paper A Final Pre-Submission Checks (`eval_paper_a_final_checks.py`).

Runs two fast (~2 min total) controlled GPU checks on `Qwen3.5-4B`:
  1. Check A: `app30` WITHOUT "Answer concisely." in the system prompt
     (`full_prefill` vs `svd_r2_int8` — confirms whether full-rank FP32 jumps on its own
     once the conciseness steering prompt is removed).
  2. Check B: Properly warmed-up 10-run median CUDA-synchronized latency crossover
     (`L = 50, 256, 512, 1024, 2048`) for raw-text prefill vs `SVD r=2 / r=4 INT8`
     GPU decompression (eliminating cold-start kernel-launch variance).
"""
from __future__ import annotations

import argparse
import json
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

from eval_grow_before_loop import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from eval_qwen35_kvfree_cognitive import _clone_qwen35_cache, _greedy_gen_qwen35, _qwen35_device
from eval_qwen35_svd_pareto_n100 import _build_100_probes, _grade_probe
from fast_qwen35_engine import load_fast_qwen35_marlin
from qwen35_deltanet_svd import compress_qwen35_cache_svd, decompress_slot_to_qwen35_cache


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return round(0.5 * (s[n // 2 - 1] + s[n // 2]) if n % 2 == 0 else s[n // 2], 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--out", default="results/intelligence/paper_a_final_checks.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="w8", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    dev = _qwen35_device(model)

    # =========================================================================
    # Check A: app30 WITHOUT "Answer concisely." in the system prompt
    # =========================================================================
    print("\n=== [Check A: app30 WITHOUT 'Answer concisely.' (full_prefill vs svd_r2_int8)] ===", flush=True)
    app_probes = [p for p in _build_100_probes() if p["kind"] == "app"]
    assert len(app_probes) == 30

    per_full: list[bool] = []
    per_r2: list[bool] = []
    toks_full: list[int] = []
    toks_r2: list[int] = []
    rows_a: list[dict[str, Any]] = []

    for pr in app_probes:
        pref = (
            "<|im_start|>system\n"
            "Authoritative current episodic memory (report ONLY the latest state if updated):\n"
            f"{pr['fact']}<|im_end|>\n"
        )
        q_str = f"<|im_start|>user\n{pr['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        full_ids = torch.tensor([tok.encode(pref + q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        pred_full = _greedy_gen_qwen35(model, tok, full_ids, past_key_values=None, max_new_tokens=int(pr["max_new"]))
        ok_full = _grade_probe(pr, pred_full)
        tf = len(tok.encode(pred_full, add_special_tokens=False))
        per_full.append(bool(ok_full))
        toks_full.append(tf)

        p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device=dev)
        q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        with torch.no_grad():
            o = model(input_ids=p_ids, use_cache=True, logits_to_keep=1)
        tmpl = _clone_qwen35_cache(o.past_key_values, device="cpu")
        sl_r2 = compress_qwen35_cache_svd(o.past_key_values, slot_id=f"nc_{pr['id']}", rank=2, quant="int8", keep_conv=True, keep_kv=True)
        del o
        c_r2 = decompress_slot_to_qwen35_cache(sl_r2, tmpl, device=dev, drop_kv=False)
        pred_r2 = _greedy_gen_qwen35(model, tok, q_ids, past_key_values=c_r2, max_new_tokens=int(pr["max_new"]))
        ok_r2 = _grade_probe(pr, pred_r2)
        tr = len(tok.encode(pred_r2, add_special_tokens=False))
        per_r2.append(bool(ok_r2))
        toks_r2.append(tr)
        del c_r2, tmpl, sl_r2

        rows_a.append({
            "id": pr["id"], "gold": pr["gold"],
            "full_ok": bool(ok_full), "full_toks": tf, "full_pred": pred_full[:80],
            "r2_ok": bool(ok_r2), "r2_toks": tr, "r2_pred": pred_r2[:80],
        })

    w = sum(1 for a, b in zip(per_r2, per_full) if a and not b)
    l = sum(1 for a, b in zip(per_r2, per_full) if b and not a)
    p_val = round(_exact_mcnemar_p(w, l), 6)
    print(
        f"  [No 'Answer concisely.'] full_prefill={sum(per_full)}/30 (avg_toks={sum(toks_full)/30:.1f}) | "
        f"svd_r2_int8={sum(per_r2)}/30 (avg_toks={sum(toks_r2)/30:.1f}) | W/L=+{w}/-{l} p={p_val}",
        flush=True,
    )
    _cleanup_cuda()

    # =========================================================================
    # Check B: Warmed-up 10-run median CUDA latency crossover (L=50..2048)
    # =========================================================================
    print("\n=== [Check B: Warmed-Up 10-Run Median Latency Crossover (L = 50, 256, 512, 1024, 2048)] ===", flush=True)
    # Global CUDA warmup across both short and chunked lengths
    for Lw in (50, 256):
        dw = torch.randint(100, 5000, (1, Lw), dtype=torch.long, device=dev)
        for _ in range(5):
            with torch.no_grad():
                ow = model(input_ids=dw, use_cache=True, logits_to_keep=1)
            del ow
        torch.cuda.synchronize()

    lat_rows: list[dict[str, Any]] = []
    for L in (50, 256, 512, 1024, 2048):
        dummy = torch.randint(100, 5000, (1, L), dtype=torch.long, device=dev)
        for _ in range(5):
            with torch.no_grad():
                o = model(input_ids=dummy, use_cache=True, logits_to_keep=1)
            del o
        torch.cuda.synchronize()

        pf_ms: list[float] = []
        last_cache = None
        for it_i in range(10):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                o = model(input_ids=dummy, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            pf_ms.append((time.perf_counter() - t0) * 1000.0)
            if it_i == 9:
                last_cache = o.past_key_values
            else:
                del o

        assert last_cache is not None
        tmpl = _clone_qwen35_cache(last_cache, device="cpu")
        sl_r2 = compress_qwen35_cache_svd(last_cache, slot_id=f"w_r2_{L}", rank=2, quant="int8", keep_conv=True, keep_kv=True)
        sl_r4 = compress_qwen35_cache_svd(last_cache, slot_id=f"w_r4_{L}", rank=4, quant="int8", keep_conv=True, keep_kv=True)
        del last_cache

        # Explicit warmup for decompression too
        for _ in range(5):
            c2 = decompress_slot_to_qwen35_cache(sl_r2, tmpl, device=dev, drop_kv=False)
            del c2
            c4 = decompress_slot_to_qwen35_cache(sl_r4, tmpl, device=dev, drop_kv=False)
            del c4
        torch.cuda.synchronize()

        dec_r2_ms: list[float] = []
        dec_r4_ms: list[float] = []
        for _ in range(10):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c2 = decompress_slot_to_qwen35_cache(sl_r2, tmpl, device=dev, drop_kv=False)
            torch.cuda.synchronize()
            dec_r2_ms.append((time.perf_counter() - t0) * 1000.0)
            del c2

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c4 = decompress_slot_to_qwen35_cache(sl_r4, tmpl, device=dev, drop_kv=False)
            torch.cuda.synchronize()
            dec_r4_ms.append((time.perf_counter() - t0) * 1000.0)
            del c4

        pf_p50 = _median(pf_ms)
        d2_p50 = _median(dec_r2_ms)
        d4_p50 = _median(dec_r4_ms)
        row = {
            "seq_len": L,
            "raw_prefill_p50_ms": pf_p50,
            "svd_r2_decompress_p50_ms": d2_p50,
            "svd_r4_decompress_p50_ms": d4_p50,
            "speedup_r2_vs_prefill_x": round(pf_p50 / max(0.1, d2_p50), 2),
            "speedup_r4_vs_prefill_x": round(pf_p50 / max(0.1, d4_p50), 2),
            "r2_slot_mb": sl_r2.total_mb,
            "r4_slot_mb": sl_r4.total_mb,
        }
        lat_rows.append(row)
        print(
            f"  [L={L:4d}t] raw_prefill={pf_p50:6.2f}ms | svd_r2={d2_p50:5.2f}ms ({row['speedup_r2_vs_prefill_x']:5.2f}x) | "
            f"svd_r4={d4_p50:5.2f}ms ({row['speedup_r4_vs_prefill_x']:5.2f}x)",
            flush=True,
        )
        del tmpl, sl_r2, sl_r4
        _cleanup_cuda()

    out = {
        "benchmark": "Paper A Final Pre-Submission Checks (app30 no-concise prompt + 10-run warmed latency crossover)",
        "peak_vram_mb": round(_peak_vram_mb(), 2),
        "check_a_app30_no_concise": {
            "n": 30,
            "full_prefill_ok": sum(per_full),
            "full_prefill_acc": round(sum(per_full) / 30.0, 4),
            "full_prefill_avg_toks": round(sum(toks_full) / 30.0, 2),
            "svd_r2_int8_ok": sum(per_r2),
            "svd_r2_int8_acc": round(sum(per_r2) / 30.0, 4),
            "svd_r2_int8_avg_toks": round(sum(toks_r2) / 30.0, 2),
            "wins_r2_over_full": w,
            "losses_r2_vs_full": l,
            "mcnemar_p": p_val,
            "rows": rows_a,
        },
        "check_b_warmed_latency_10run": lat_rows,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {out['elapsed_s']}s (peak VRAM {out['peak_vram_mb']} MiB)", flush=True)


if __name__ == "__main__":
    main()
