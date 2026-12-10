"""Track #5: Live RTX 4070 GPU Benchmark & Baseline for Hybrid Gated-DeltaNet `Qwen3.5-4B` (`qwen35_pingpong.py`).

Tests:
  1. Zero-disk Marlin INT4 text-only loading of `/home/rdcdt/models/Qwen3.5-4B` (strips vision & MTP),
     measuring load time, base VRAM, and `Qwen35PingPongLooped` param count (`core=[10..20]`).
  2. Live CUDA `T=1` bit-exact parity (`0.0` drift vs stock `Qwen3_5ForCausalLM`) & step-0 `T=3` parity!
  3. Live CUDA RLVR backward smoke (`seq=512, T=3`) verifying peak VRAM fits comfortably inside 8 GB
     RTX 4070 with finite non-zero gradients across BOTH Gated-DeltaNet and full-attention layers!
  4. Fast `math_l5 (n=20 @ 2048t)` Stock Base (`T=1`) benchmark on `Qwen3.5-4B` Marlin INT4 to
     establish the exact intelligence baseline vs `Qwen3-4B-Instruct-2507` (`46%` on `n=50` / `50%` on `n=20`)!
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

from eval_frontier_hard import _format_chat
from eval_lockbox_v2 import grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from qwen35_pingpong import Qwen35PingPongLooped, load_qwen35_marlin_text_base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--n-math", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--out", default="results/todo5_qwen35/qwen35_marlin_pingpong_bench.json")
    args = ap.parse_args()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    base_m, tok = load_qwen35_marlin_text_base(args.model_dir, group_size=64, dtype=torch.bfloat16, device="cuda")
    load_s = time.time() - t0
    base_vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[todo5] Loaded Qwen3.5-4B text-only Marlin INT4 in {load_s:.1f}s | base_vram={base_vram_gb:.3f} GB", flush=True)

    # 1. Wrap in Qwen35PingPongLooped and verify step-0 T=1 and T=3 bit-exact parity on CUDA!
    lm = Qwen35PingPongLooped(base_m)
    pcounts = lm.count_loop_params()
    wrap_vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[todo5] Wrapped Qwen35PingPongLooped: params={pcounts} | vram={wrap_vram_gb:.3f} GB", flush=True)

    ids = tok("Solve for x: 2x + 7 = 19.\n", return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
    lm.eval()
    with torch.no_grad():
        ref_lg = base_m(ids).logits[:, -1, :].float()
        t1_lg = lm(ids, num_passes=1)["logits"][:, -1, :].float()
        t3_lg = lm(ids, num_passes=3)["logits"][:, -1, :].float()
    d_t1 = float((t1_lg - ref_lg).abs().max().item())
    d_t3 = float((t3_lg - ref_lg).abs().max().item())
    print(f"[todo5] CUDA Step-0 Parity: max_abs(T=1 - ref)={d_t1:.2e}, max_abs(T=3 - ref)={d_t3:.2e}", flush=True)

    # 2. Live CUDA T=3 RLVR backward pass check (seq=512)
    lm.train()
    torch.cuda.reset_peak_memory_stats()
    tb0 = time.time()
    seq_ids = torch.randint(10, 5000, (1, 512), device="cuda", dtype=torch.long)
    stem = lm.compute_stem(seq_ids)
    out = lm.forward_from_stem(stem, num_passes=3)
    loss = out["logits"][:, -64:, :].float().pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    bwd_s = time.time() - tb0
    bwd_peak_gb = torch.cuda.max_memory_allocated() / 1e9
    nz_grads = sum(1 for _, p in lm.loop_named_parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)
    tot_p = len(lm.loop_named_parameters())
    lm.zero_grad(set_to_none=True)
    del stem, out, loss, seq_ids
    torch.cuda.empty_cache()
    print(f"[todo5] CUDA T=3 Backward (seq=512): {bwd_s:.2f}s | peak_vram={bwd_peak_gb:.3f} GB | finite_nz_grads={nz_grads}/{tot_p}", flush=True)

    # 3. Measure decode throughput (T=1 vs T=3) & run Stock Base math_l5 (n=20)
    lm.eval()
    with torch.no_grad():
        ts1 = time.time()
        g1 = lm.generate(ids, max_new_tokens=64, num_passes=1, temperature=0.0, use_cudagraph=False)
        torch.cuda.synchronize()
        tps_t1 = (g1.shape[1] - ids.shape[1]) / max(1e-3, time.time() - ts1)

        ts3 = time.time()
        g3 = lm.generate(ids, max_new_tokens=64, num_passes=3, temperature=0.0, use_cudagraph=False)
        torch.cuda.synchronize()
        tps_t3 = (g3.shape[1] - ids.shape[1]) / max(1e-3, time.time() - ts3)
    print(f"[todo5] Qwen3.5-4B Decode Speed (eager B=1): T=1={tps_t1:.2f} tok/s | T=3={tps_t3:.2f} tok/s", flush=True)

    # Evaluate Stock Base Qwen3.5-4B (T=1) on math_l5 (n=args.n_math)
    items = load_sealed_lockbox_v2()["math_l5"][: args.n_math]
    rows = []
    t_eval = time.time()
    for i, it in enumerate(items, 1):
        msgs = item_messages_v2(it, "math_l5")
        try:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            p_str = _format_chat(tok, msgs)
        in_ids = tok(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        ti = time.time()
        with torch.no_grad():
            out_ids = base_m.generate(
                input_ids=in_ids, max_new_tokens=args.max_new, do_sample=False,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
            )
        gen = out_ids[0, in_ids.shape[1]:]
        txt = tok.decode(gen, skip_special_tokens=True).strip()
        ok, pred_ext = grade_item_v2(it, "math_l5", txt)
        rows.append({"id": str(it["id"]), "ok": bool(ok), "pred": pred_ext, "n_tokens": int(gen.shape[0]), "elapsed_s": round(time.time() - ti, 1)})
        cur_ok = sum(1 for r in rows if r["ok"])
        print(f"  [qwen35-base] [{i}/{len(items)}] {it['id']} ok={ok} toks={len(gen)} cum={cur_ok}/{i} ({100*cur_ok/i:.1f}%) t={rows[-1]['elapsed_s']}s", flush=True)

    summary = {
        "model": args.model_dir,
        "load_s": round(load_s, 2),
        "base_vram_gb": round(base_vram_gb, 3),
        "wrap_vram_gb": round(wrap_vram_gb, 3),
        "loop_params": pcounts,
        "parity_t1_max_abs": d_t1,
        "parity_t3_step0_max_abs": d_t3,
        "bwd_seq512_t3_s": round(bwd_s, 2),
        "bwd_seq512_t3_peak_gb": round(bwd_peak_gb, 3),
        "bwd_finite_nz_grads": f"{nz_grads}/{tot_p}",
        "eager_b1_t1_tok_s": round(tps_t1, 2),
        "eager_b1_t3_tok_s": round(tps_t3, 2),
        "math_l5_base_n": len(rows),
        "math_l5_base_ok": sum(1 for r in rows if r["ok"]),
        "math_l5_base_pass1": round(100.0 * sum(1 for r in rows if r["ok"]) / max(1, len(rows)), 2),
        "math_l5_base_avg_toks": round(sum(r["n_tokens"] for r in rows) / max(1, len(rows)), 1),
        "eval_wall_min": round((time.time() - t_eval) / 60.0, 2),
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== TRACK #5 QWEN3.5-4B SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
