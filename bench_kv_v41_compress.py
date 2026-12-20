"""Track V4.1-KV GPU Benchmark: DeepSeek-V4.1 FP4-E2M1 / INT8 / INT4 KV Cache
+ CSA2 Cross-Pass KV Reuse on Live `Qwen3-4B` (Marlin INT4) + `Coda-PP-v1` (RTX 4070 8 GB).

Measures:
  1. Triton 3.8 vs PyTorch CUDA kernel exactness (`int8`, `int4`, `fp4_e2m1`).
  2. Real `Qwen3-4B` + `Coda-PP-v1` (`T=3, omega=0.15`) logit KL & argmax-match rate across
     ALL 16 (`kv_dtype` x `kv_reuse_mode`) combinations on real `math_l5` traces.
  3. Live Bucketed `CUDAGraph` throughput (`agg tok/s`) & peak VRAM on:
       - Batched `2,048t` decode (`B=4, B=6, B=8` — testing breaking the old `B=4` BF16 WDDM wall!)
       - Native `8,192t` StaticCache `CUDAGraph` (`B=1` — which previously OOMed in BF16!)

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u bench_kv_v41_compress.py \\
      --out results/intelligence/kv_v41_compress_bench.json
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
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_lockbox_v2 import _format_chat, item_messages_v2, load_sealed_lockbox_v2
from kv_v41_compress import (
    FP4_E2M1_LUT,
    VALID_KV_DTYPES,
    VALID_KV_REUSE_MODES,
    CompressedLoopedStaticCache,
    _dequantize_fp4_e2m1_into,
    _dequantize_int4_asym_into,
    _dequantize_int8_into,
    _quantize_fp4_e2m1,
    _quantize_int4_asym,
    _quantize_int8,
    generate_with_compressed_kv,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from train_looped_rlvr import load_raw_4bit_base


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _peak_vram_mb() -> float:
    return round(float(torch.cuda.max_memory_allocated()) / (1024 ** 2), 1)


def test_triton_vs_pytorch_exactness(dev: torch.device) -> dict[str, Any]:
    torch.manual_seed(7)
    x_full = torch.randn((2, 8, 512, 128), dtype=torch.bfloat16, device=dev)
    lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=dev)
    res: dict[str, Any] = {}
    cap = 320  # Non-contiguous slice along dim 2 (exact bucketed CUDAGraph layout!)

    # INT8
    q8, s8 = _quantize_int8(x_full, 32)
    o_tri_full, o_ref_full = torch.empty_like(x_full), torch.empty_like(x_full)
    _dequantize_int8_into(q8[:, :, :cap, :], s8[:, :, :cap, :], o_tri_full[:, :, :cap, :], group_size=32, use_triton=True)
    _dequantize_int8_into(q8[:, :, :cap, :], s8[:, :, :cap, :], o_ref_full[:, :, :cap, :], group_size=32, use_triton=False)
    res["int8_noncontig_max_diff"] = float((o_tri_full[:, :, :cap, :].float() - o_ref_full[:, :, :cap, :].float()).abs().max().item())

    # FP4-E2M1
    qp, sp = _quantize_fp4_e2m1(x_full, 32)
    o_tri_full, o_ref_full = torch.empty_like(x_full), torch.empty_like(x_full)
    _dequantize_fp4_e2m1_into(qp[:, :, :cap, :], sp[:, :, :cap, :], lut, o_tri_full[:, :, :cap, :], group_size=32, use_triton=True)
    _dequantize_fp4_e2m1_into(qp[:, :, :cap, :], sp[:, :, :cap, :], lut, o_ref_full[:, :, :cap, :], group_size=32, use_triton=False)
    res["fp4_e2m1_noncontig_max_diff"] = float((o_tri_full[:, :, :cap, :].float() - o_ref_full[:, :, :cap, :].float()).abs().max().item())

    # INT4-asym
    q4, s4, z4 = _quantize_int4_asym(x_full, 32)
    o_tri_full, o_ref_full = torch.empty_like(x_full), torch.empty_like(x_full)
    _dequantize_int4_asym_into(q4[:, :, :cap, :], s4[:, :, :cap, :], z4[:, :, :cap, :], o_tri_full[:, :, :cap, :], group_size=32, use_triton=True)
    _dequantize_int4_asym_into(q4[:, :, :cap, :], s4[:, :, :cap, :], z4[:, :, :cap, :], o_ref_full[:, :, :cap, :], group_size=32, use_triton=False)
    res["int4_noncontig_max_diff"] = float((o_tri_full[:, :, :cap, :].float() - o_ref_full[:, :, :cap, :].float()).abs().max().item())

    for k, v in res.items():
        assert v == 0.0, f"Triton vs PyTorch mismatch for {k}: {v}"
    print(f"[Stage 1] Triton 3.8 vs PyTorch CUDA non-contiguous slice exactness PASS: {res}", flush=True)
    return res


@torch.no_grad()
def bench_logit_kl_matrix(
    model: PingPongLoopedQwen3,
    tok: Any,
    dev: torch.device,
    *,
    n_prompts: int = 3,
    n_tf_steps: int = 48,
) -> list[dict[str, Any]]:
    """Measure exact teacher-forced logit KL & argmax-match rate across all 16 (dtype x reuse) combos."""
    items = load_sealed_lockbox_v2()["math_l5"][:n_prompts]
    # Load real Coda-PP-v1 generated traces so we evaluate KL on real reasoning tokens!
    pred_path = os.path.join(ROOT, "results/lockbox_v2_n50/coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_math_l5_preds.jsonl")
    preds_by_id: dict[str, str] = {}
    if os.path.exists(pred_path):
        with open(pred_path, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    preds_by_id[str(r["id"])] = str(r.get("response", ""))

    seqs: list[tuple[torch.LongTensor, torch.LongTensor]] = []
    for it in items:
        pstr = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=True)
        resp = preds_by_id.get(str(it["id"]), "To solve this problem, let us compute step by step. First, note that ")
        p_ids = tok.encode(pstr, add_special_tokens=False)
        r_ids = tok.encode(resp, add_special_tokens=False)
        # Prefill: prompt + first 384 reasoning tokens; teacher-force next `n_tf_steps` tokens!
        prefill_ids = p_ids + r_ids[:384]
        tf_ids = r_ids[384 : 384 + n_tf_steps]
        if len(tf_ids) < n_tf_steps:
            tf_ids = (r_ids * 4)[:n_tf_steps]
        seqs.append((
            torch.tensor([prefill_ids], dtype=torch.long, device=dev),
            torch.tensor([tf_ids], dtype=torch.long, device=dev),
        ))

    def _collect_logits(kv_dtype: str, kv_reuse_mode: str) -> tuple[list[torch.Tensor], dict[str, Any]]:
        all_lg: list[torch.Tensor] = []
        last_stats: dict[str, Any] = {}
        for prefill, tf in seqs:
            L0 = int(prefill.shape[1])
            max_len = L0 + int(tf.shape[1]) + 8
            cache = CompressedLoopedStaticCache(
                config=model.config,
                num_passes=4,
                max_cache_len=max_len,
                kv_dtype=kv_dtype,
                group_size=32,
                kv_reuse_mode=kv_reuse_mode,
                core_start=int(model.cfg.core_start),
                core_end=int(model.cfg.core_end),
                use_triton=True,
            )
            cache.set_active_cap(max_len)
            pos0 = torch.arange(L0, device=dev, dtype=torch.long).unsqueeze(0)
            out = model.forward(
                input_ids=prefill, position_ids=pos0, past_key_values=cache, use_cache=True,
                num_passes=3, loop_cd_omega=0.15, logit_slice=slice(-1, None), cache_position=pos0[0],
            )
            lgs = [out["logits"][:, -1, :].float().cpu()]
            for t in range(int(tf.shape[1])):
                cpos = L0 + t
                out = model.forward(
                    input_ids=tf[:, t : t + 1],
                    position_ids=torch.tensor([[cpos]], device=dev, dtype=torch.long),
                    past_key_values=cache,
                    use_cache=True,
                    num_passes=3,
                    loop_cd_omega=0.15,
                    logit_slice=slice(-1, None),
                    cache_position=torch.tensor([cpos], device=dev, dtype=torch.long),
                )
                lgs.append(out["logits"][:, -1, :].float().cpu())
            all_lg.append(torch.cat(lgs, dim=0))
            last_stats = cache.memory_stats()
            del cache
        _cleanup_cuda()
        return all_lg, last_stats

    ref_lgs, ref_st = _collect_logits("bf16", "none")
    ref_cat = torch.cat(ref_lgs, dim=0)
    ref_p = F.softmax(ref_cat, dim=-1)
    ref_lp = F.log_softmax(ref_cat, dim=-1)
    ref_top1 = ref_cat.argmax(dim=-1)

    rows: list[dict[str, Any]] = []
    print("\n=== [Stage 2] Real Qwen3-4B + Coda-PP-v1 (T=3, w=0.15) Logit KL & Argmax Match ===", flush=True)
    print(f"{'kv_dtype':<10} {'reuse':<10} {'owned':>5} {'reused':>6} {'kv_MB':>7} {'KL(ref||arm)':>13} {'top1_match':>11}", flush=True)
    for kdt in VALID_KV_DTYPES:
        for mode in VALID_KV_REUSE_MODES:
            if kdt == "bf16" and mode == "none":
                kl, match, st = 0.0, 1.0, ref_st
            else:
                lgs, st = _collect_logits(kdt, mode)
                cat = torch.cat(lgs, dim=0)
                lp = F.log_softmax(cat, dim=-1)
                kl = float((ref_p * (ref_lp - lp)).sum(dim=-1).mean().item())
                match = float((cat.argmax(dim=-1) == ref_top1).float().mean().item())
            row = {
                "kv_dtype": kdt,
                "kv_reuse_mode": mode,
                "owned_layers": st["owned_layers"],
                "reused_layers": st["reused_layers"],
                "total_kv_mb_sample": st["total_kv_mb"],
                "kl_vs_bf16_none": round(kl, 6),
                "top1_match_rate": round(match, 4),
            }
            rows.append(row)
            print(
                f"{kdt:<10} {mode:<10} {st['owned_layers']:>5} {st['reused_layers']:>6} "
                f"{st['total_kv_mb']:>7.2f} {kl:>13.6f} {match * 100:>10.2f}%",
                flush=True,
            )
    return rows


@torch.no_grad()
def bench_cudagraph_throughput(
    model: PingPongLoopedQwen3,
    tok: Any,
    dev: torch.device,
) -> list[dict[str, Any]]:
    """Benchmark live Bucketed CUDAGraph throughput & peak VRAM on RTX 4070."""
    items = load_sealed_lockbox_v2()["math_l5"][:8]
    prompts = [_format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=True) for it in items]

    # 1. Batched 2,048t Lockbox/RLVR configs (allocating full 2,200+ static cache, generating 256t per slot!)
    # 2. Native 8,192t StaticCache CUDAGraph configs (B=1, allocating 8,256-slot cache, decoding at pos=7,800..8,056!)
    configs: list[dict[str, Any]] = [
        # Batched 2048t workload (full 2,224 static cache capacity!)
        {"name": "B4_2048_bf16_none", "B": 4, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "bf16", "reuse": "none"},
        {"name": "B4_2048_bf16_all", "B": 4, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "bf16", "reuse": "all"},
        {"name": "B4_2048_int8_none", "B": 4, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "int8", "reuse": "none"},
        {"name": "B4_2048_int8_all", "B": 4, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "int8", "reuse": "all"},
        {"name": "B4_2048_fp4_none", "B": 4, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "fp4_e2m1", "reuse": "none"},
        {"name": "B6_2048_bf16_all", "B": 6, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "bf16", "reuse": "all"},
        {"name": "B6_2048_int8_all", "B": 6, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "int8", "reuse": "all"},
        {"name": "B6_2048_fp4_all", "B": 6, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "fp4_e2m1", "reuse": "all"},
        {"name": "B8_2048_int8_all", "B": 8, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "int8", "reuse": "all"},
        {"name": "B8_2048_fp4_all", "B": 8, "prefill_len": 160, "max_new": 2048, "run_steps": 256, "kv_dtype": "fp4_e2m1", "reuse": "all"},
        # Ultra-horizon native 8,192t StaticCache CUDAGraph (B=1, prefill=1,024 + full 8,208-slot cache!)
        {"name": "B1_8192_bf16_all", "B": 1, "prefill_len": 1024, "max_new": 7168, "run_steps": 256, "kv_dtype": "bf16", "reuse": "all"},
        {"name": "B1_8192_int8_none", "B": 1, "prefill_len": 1024, "max_new": 7168, "run_steps": 256, "kv_dtype": "int8", "reuse": "none"},
        {"name": "B1_8192_int8_all", "B": 1, "prefill_len": 1024, "max_new": 7168, "run_steps": 256, "kv_dtype": "int8", "reuse": "all"},
        {"name": "B1_8192_int4_all", "B": 1, "prefill_len": 1024, "max_new": 7168, "run_steps": 256, "kv_dtype": "int4", "reuse": "all"},
        {"name": "B1_8192_fp4_all", "B": 1, "prefill_len": 1024, "max_new": 7168, "run_steps": 256, "kv_dtype": "fp4_e2m1", "reuse": "all"},
        # Extreme 16,384t StaticCache CUDAGraph proof-of-concept on 8 GB GPU!
        {"name": "B1_16384_int8_all", "B": 1, "prefill_len": 1024, "max_new": 15360, "run_steps": 128, "kv_dtype": "int8", "reuse": "all"},
        {"name": "B1_16384_fp4_all", "B": 1, "prefill_len": 1024, "max_new": 15360, "run_steps": 128, "kv_dtype": "fp4_e2m1", "reuse": "all"},
    ]

    results: list[dict[str, Any]] = []
    print("\n=== [Stage 3] Live RTX 4070 Bucketed CUDAGraph Speed & VRAM Scaling ===", flush=True)
    print(f"{'config':<22} {'B':>2} {'cap_max':>7} {'kv_MB':>7} {'peak_MB':>8} {'agg_tok/s':>10} {'status'}", flush=True)

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    for cfg in configs:
        _cleanup_cuda()
        torch.cuda.reset_peak_memory_stats()
        B = int(cfg["B"])
        prefill_len = int(cfg["prefill_len"])
        max_new = int(cfg["max_new"])
        run_steps = int(cfg["run_steps"])
        kdt = str(cfg["kv_dtype"])
        reuse = str(cfg["reuse"])
        max_cache_len = prefill_len + max_new + 16

        # Build exact-length synthetic/real prompt tensor of shape [B, prefill_len]
        base_ids = tok.encode(prompts[0], add_special_tokens=False)
        tiled = (base_ids * ((prefill_len // max(1, len(base_ids))) + 2))[:prefill_len]
        inp = torch.tensor([tiled for _ in range(B)], dtype=torch.long, device=dev)

        try:
            cache = CompressedLoopedStaticCache(
                config=model.config,
                num_passes=4,
                max_cache_len=max_cache_len,
                kv_dtype=kdt,
                group_size=32,
                kv_reuse_mode=reuse,
                core_start=int(model.cfg.core_start),
                core_end=int(model.cfg.core_end),
                use_triton=True,
            )
            cache.set_active_cap(max_cache_len)
            pos0 = torch.arange(prefill_len, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)
            out = model.forward(
                input_ids=inp, position_ids=pos0, past_key_values=cache, use_cache=True,
                num_passes=3, loop_cd_omega=0.15, logit_slice=slice(-1, None),
                cache_position=torch.arange(prefill_len, device=dev, dtype=torch.long),
            )
            # Capture bucketed CUDAGraph (tightest bucket > prefill_len + 4!)
            cg_fn = model.create_bucketed_cudagraph_decode_step(
                cache,  # type: ignore[arg-type]
                batch_size=B,
                num_passes=3,
                loop_cd_omega=0.15,
                start_len=prefill_len,
                bucket_sizes=(512, 1024, 1536, 2200, 3200, 4400, 6600, 8800, 12800, 16800),
            )
            next_logits = out["logits"][:, -1, :]
            cur_pos = pos0[:, -1:].clone()
            cpos = prefill_len

            # Warmup 4 steps
            for _ in range(4):
                nxt = next_logits.argmax(dim=-1, keepdim=True)
                cur_pos = cur_pos + 1
                next_logits = cg_fn(nxt, cur_pos, cpos)
                cpos += 1
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(run_steps):
                nxt = next_logits.argmax(dim=-1, keepdim=True)
                cur_pos = cur_pos + 1
                next_logits = cg_fn(nxt, cur_pos, cpos)
                cpos += 1
            torch.cuda.synchronize()
            wall_s = max(1e-6, time.perf_counter() - t0)
            agg_tps = (B * run_steps) / wall_s
            peak_mb = _peak_vram_mb()
            st = cache.memory_stats()

            row = {
                "name": cfg["name"],
                "B": B,
                "prefill_len": prefill_len,
                "max_cache_len": max_cache_len,
                "run_steps": run_steps,
                "kv_dtype": kdt,
                "kv_reuse_mode": reuse,
                "kv_mb": st["total_kv_mb"],
                "main_kv_mb": st["main_kv_mb"],
                "pass_kv_mb": st["pass_kv_mb"],
                "scratch_mb": st["scratch_mb"],
                "peak_vram_mb": peak_mb,
                "agg_tok_per_s": round(agg_tps, 2),
                "per_seq_tok_per_s": round(agg_tps / B, 2),
                "wall_s": round(wall_s, 3),
                "status": "OK",
            }
            del cg_fn, cache, out, next_logits, inp
        except Exception as e:
            row = {
                "name": cfg["name"],
                "B": B,
                "prefill_len": prefill_len,
                "max_cache_len": max_cache_len,
                "kv_dtype": kdt,
                "kv_reuse_mode": reuse,
                "kv_mb": None,
                "peak_vram_mb": _peak_vram_mb(),
                "agg_tok_per_s": None,
                "status": f"ERR: {type(e).__name__}: {str(e)[:80]}",
            }
        _cleanup_cuda()
        results.append(row)
        kv_s = f"{row['kv_mb']:.1f}" if row["kv_mb"] is not None else "ERR"
        tps_s = f"{row['agg_tok_per_s']:.1f}" if row["agg_tok_per_s"] is not None else "ERR"
        print(
            f"{row['name']:<22} {B:>2} {max_cache_len:>7} {kv_s:>7} {row['peak_vram_mb']:>8.1f} {tps_s:>10} {row['status']}",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--out", default="results/intelligence/kv_v41_compress_bench.json")
    ap.add_argument("--reuse-kl-from", default=None, help="Reuse already-measured Stage 2 KL matrix JSON")
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device("cuda")

    triton_res = test_triton_vs_pytorch_exactness(dev)

    base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
    with open(os.path.join(args.loop_adapter, "loop_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    cfg = PingPongConfig.from_dict(meta["loop_config"])
    model = PingPongLoopedQwen3(base_m, cfg)
    model.load_loop_adapter(args.loop_adapter)
    model.eval()

    if args.reuse_kl_from and os.path.exists(args.reuse_kl_from):
        with open(args.reuse_kl_from, "r", encoding="utf-8") as f:
            kl_rows = json.load(f)["logit_kl_matrix"]
        print(f"[Stage 2] Reused {len(kl_rows)} measured KL rows from {args.reuse_kl_from}", flush=True)
    else:
        kl_rows = bench_logit_kl_matrix(model, tok, dev, n_prompts=3, n_tf_steps=48)
    speed_rows = bench_cudagraph_throughput(model, tok, dev)

    out_obj = {
        "benchmark": "Track V4.1-KV: DeepSeek-V4.1 FP4-E2M1/INT8/INT4 KV + CSA2 Cross-Pass KV Reuse",
        "base_model": args.base_model,
        "loop_adapter": args.loop_adapter,
        "triton_exactness": triton_res,
        "logit_kl_matrix": kl_rows,
        "cudagraph_speed_vram": speed_rows,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[Track V4.1-KV] Saved -> {args.out} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
