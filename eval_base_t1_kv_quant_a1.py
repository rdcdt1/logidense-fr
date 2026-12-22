"""Track A1 (Paper A Table 1 Control): `Qwen3-4B Base (T=1)` with `INT8` & `FP4-E2M1` KV Cache
on Sealed Lockbox V2 `math_l5` (`n = 50 @ 2,048t`)!

Directly completes Paper A Table 1 by isolating whether KV quantization fragility (`62% -> 48% INT8`
/ `46% FP4` on `Coda-PP-v1 T=3`) also degrades `Base T=1` (`46.0% BF16`) or is specifically
amplified by iterative multi-pass (`T=3`) looping!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_base_t1_kv_quant_a1.py \\
      --out results/intelligence/base_t1_kv_quant_a1.json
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
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from kv_v41_compress import generate_with_compressed_kv
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from train_looped_rlvr import load_raw_4bit_base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", default="results/intelligence/base_t1_kv_quant_a1.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
    with open(os.path.join(args.loop_adapter, "loop_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    # `PingPongLoopedQwen3` with `num_passes=1` is 100% bit-exact frozen Base T=1 (core/coda LoRAs OFF!)
    model = PingPongLoopedQwen3(base_m, PingPongConfig.from_dict(meta["loop_config"]))
    model.load_loop_adapter(args.loop_adapter)
    model.eval()
    dev = next(model.causallm.parameters()).device

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_raw = tok.eos_token_id
    eos_list = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id)

    items = load_sealed_lockbox_v2()["math_l5"][: int(args.n)]
    prompts = [_format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False) for it in items]

    # Load existing Base T=1 BF16 per-item predictions for exact paired McNemar!
    bf16_pred_path = os.path.join(ROOT, "results/lockbox_v2_n50/base_marlin_t1_2048_n50_math_l5_preds.jsonl")
    bf16_per_id: dict[str, bool] = {}
    if os.path.exists(bf16_pred_path):
        for ln in open(bf16_pred_path, encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                bf16_per_id[str(obj["id"])] = bool(obj.get("correct", False))

    arms_out: dict[str, Any] = {}
    for kv_dt in ("int8", "fp4_e2m1"):
        t0 = time.perf_counter()
        ok_n = 0
        trunc_n = 0
        fin_n = 0
        fin_ok = 0
        toks_sum = 0
        per_id: dict[str, bool] = {}
        rows: list[dict[str, Any]] = []
        print(f"\n=== [Track A1: Qwen3-4B Base T=1 | kv_dtype={kv_dt} | math_l5 n={len(items)} @{args.max_new}t bs={args.bs}] ===", flush=True)

        for s0 in range(0, len(items), int(args.bs)):
            b_items = items[s0 : s0 + int(args.bs)]
            b_pr = prompts[s0 : s0 + int(args.bs)]
            enc = tok(b_pr, return_tensors="pt", padding=True, add_special_tokens=False)
            inp = enc["input_ids"].to(dev)
            amask = enc["attention_mask"].to(dev)
            in_len = int(inp.shape[1])

            out_ids, _ = generate_with_compressed_kv(
                model, inp, amask,
                max_new_tokens=int(args.max_new),
                num_passes=1,
                loop_cd_omega=0.0,
                kv_dtype=kv_dt,
                kv_reuse_mode="none",
                use_cudagraph=True,
                use_triton=True,
                eos_token_id=eos_list,
                pad_token_id=pad_id,
            )
            for bi, it in enumerate(b_items):
                gen = out_ids[bi, in_len:].tolist()
                trimmed = []
                hit_eos = False
                for tid in gen:
                    if tid in eos_list or tid == pad_id:
                        hit_eos = True
                        break
                    trimmed.append(tid)
                txt = tok.decode(trimmed, skip_special_tokens=True).strip()
                nt = len(trimmed)
                tr = (not hit_eos) and (nt >= int(args.max_new) - 2)
                ok, ans = grade_item_v2(it, "math_l5", txt)
                ok_n += int(ok)
                toks_sum += nt
                trunc_n += int(tr)
                if not tr:
                    fin_n += 1
                    fin_ok += int(ok)
                per_id[str(it["id"])] = bool(ok)
                rows.append({"id": it["id"], "ok": bool(ok), "ans": str(ans)[:36], "toks": nt, "trunc": tr})

            done = min(len(items), s0 + int(args.bs))
            if done % 12 == 0 or done == len(items):
                print(
                    f"  [Base-T1-{kv_dt:8s} {done:2d}/{len(items)}] acc={ok_n}/{done} ({100*ok_n/done:.1f}%) | "
                    f"trunc={trunc_n}/{done} | vram={_peak_vram_mb():.0f}MB",
                    flush=True,
                )
            _cleanup_cuda()

        comp_bf16 = {}
        if bf16_per_id:
            w = sum(1 for k in per_id if per_id[k] and not bf16_per_id.get(k, False))
            l = sum(1 for k in per_id if bf16_per_id.get(k, False) and not per_id[k])
            bf_acc = sum(1 for k in per_id if bf16_per_id.get(k, False)) / len(items)
            comp_bf16 = {
                "bf16_acc": round(bf_acc, 4), "quant_acc": round(ok_n / len(items), 4),
                "delta_pp": round(100.0 * (ok_n / len(items) - bf_acc), 2),
                "wins": w, "losses": l, "mcnemar_p": round(_exact_mcnemar_p(w, l), 5),
            }
            print(
                f"  ==> [Base T=1 {kv_dt} vs BF16] {100*bf_acc:.1f}% -> {100*ok_n/len(items):.1f}% "
                f"({comp_bf16['delta_pp']:+.1f} pp, +{w}/-{l}, p={comp_bf16['mcnemar_p']})",
                flush=True,
            )

        arms_out[f"base_t1_{kv_dt}_none_b{args.bs}"] = {
            "n": len(items), "ok": ok_n, "acc": round(ok_n / len(items), 4),
            "avg_tokens": round(toks_sum / len(items), 1),
            "n_truncated": trunc_n, "n_finished": fin_n,
            "finished_precision": round(fin_ok / max(1, fin_n), 4),
            "vs_base_t1_bf16": comp_bf16,
            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            "per_id": per_id, "rows": rows,
        }

    out_obj = {
        "benchmark": "Track A1 (Paper A Table 1 Control): Qwen3-4B Base T=1 INT8 & FP4-E2M1 KV Parity on Lockbox V2 math_l5 (n=50 @ 2,048t)",
        "peak_vram_mb": _peak_vram_mb(),
        "arms": arms_out,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Track A1] COMPLETE! Peak VRAM={out_obj['peak_vram_mb']} MB | Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
