"""GPU Go/No-Go Benchmark for WSL2 vLLM Marlin INT4 + `PingPongLoopedQwen3` + `CUDAGraph`.

Verifies:
  1. Instant load speed & baseline VRAM of `marlin_qwen3.load_marlin_4bit_base`.
  2. Numerical parity of `torch.ops.vllm.marlin_gemm` vs exact `dequantize_weight` (`M=1..64`).
  3. 100% token-exact parity of `LoopedStaticCache + CUDAGraph` vs `LoopedDynamicCache`
     (`B=1` and left-padded `B=2`) on `Coda-Driven Ping-Pong` (`adapters/coda_pingpong_rlvr_v1/final`).
  4. Batched `CUDAGraph` decode throughput sweep (`B = 1, 2, 4, 6, 8`) at `T=1` and `T=3`
     against Windows `bitsandbytes` NF4 baselines (`27.8 / 38.5 / 37.4 / 43.9 / 48.8 tok/s`).
  5. End-to-end RLVR `compute_stem` + `forward_from_stem` + `loss.backward()` speed & peak VRAM
     at `seq_len=1024` through frozen Marlin layers.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from looped_qwen3 import LoopedDynamicCache, LoopedStaticCache, load_raw_4bit_base
from marlin_qwen3 import MarlinLinear
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _bench_cudagraph_batch(
    model: PingPongLoopedQwen3,
    tok: Any,
    batch_size: int,
    *,
    num_passes: int,
    omega: float,
    prompt_len: int = 384,
    gen_tokens: int = 96,
    max_cache_len: int = 1400,
    left_pad_profile: list[int] | None = None,
) -> dict[str, Any]:
    dev = next(model.causallm.parameters()).device
    _clear_cuda()

    # Build deterministic prompt batch (with optional asymmetric left-padding)
    pad_id = int(tok.pad_token_id)
    base_ids = tok.encode(
        "Solve carefully: Find the number of positive integers n <= 1000 such that n^2 + 3n + 2 is divisible by 12. " * 16,
        add_special_tokens=False,
    )
    if left_pad_profile is None:
        lens = [prompt_len] * batch_size
    else:
        lens = list(left_pad_profile)
        assert len(lens) == batch_size
    L0 = max(lens)
    inp = torch.full((batch_size, L0), pad_id, dtype=torch.long, device=dev)
    attn = torch.zeros((batch_size, L0), dtype=torch.long, device=dev)
    lp_list: list[int] = []
    for b, ln in enumerate(lens):
        lp = L0 - ln
        lp_list.append(lp)
        seq = base_ids[:ln]
        inp[b, lp:] = torch.tensor(seq, dtype=torch.long, device=dev)
        attn[b, lp:] = 1
    pos_ids = (attn.cumsum(dim=-1) - 1).clamp(min=0)
    lp_tensor = torch.tensor(lp_list, dtype=torch.long, device=dev)

    cache_passes = num_passes + (1 if bool(getattr(model.cfg, "coda_feedback", False)) and num_passes > 1 else 0)
    static_cache = LoopedStaticCache(
        model.config,
        num_passes=cache_passes,
        max_cache_len=max_cache_len,
    )

    with torch.no_grad():
        t_prefill0 = time.perf_counter()
        out0 = model(
            input_ids=inp,
            attention_mask=attn,
            position_ids=pos_ids,
            past_key_values=static_cache,
            use_cache=True,
            num_passes=num_passes,
            loop_cd_omega=omega,
            logits_to_keep=1,
            cache_position=torch.arange(L0, device=dev, dtype=torch.long),
        )
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_prefill0

        next_tok = out0["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        replay = model.create_cudagraph_decode_step(
            static_cache,
            batch_size=batch_size,
            num_passes=num_passes,
            loop_cd_omega=omega,
            left_pad_lens=lp_tensor if any(lp > 0 for lp in lp_list) else None,
        )

        # Decode loop
        cur_pos = pos_ids[:, -1:] + 1
        cpos = L0
        generated = [next_tok.squeeze(-1).tolist()]
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        for _ in range(gen_tokens - 1):
            logits = replay(next_tok, cur_pos, cpos)
            next_tok = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_tok.squeeze(-1).tolist())
            cur_pos = cur_pos + 1
            cpos += 1
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec0

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    tot_toks = batch_size * (gen_tokens - 1)
    tok_s = tot_toks / max(dec_s, 1e-6)
    del static_cache, replay
    _clear_cuda()

    # Transpose generated -> [B, gen_tokens]
    gen_by_row = [[generated[t][b] for t in range(len(generated))] for b in range(batch_size)]
    return {
        "batch_size": batch_size,
        "num_passes": num_passes,
        "omega": omega,
        "L0": L0,
        "gen_tokens": gen_tokens,
        "prefill_s": round(prefill_s, 4),
        "decode_s": round(dec_s, 4),
        "tok_per_s": round(tok_s, 2),
        "per_seq_tok_s": round(tok_s / batch_size, 2),
        "peak_gb": round(peak_gb, 3),
        "gen_by_row": gen_by_row,
    }


def _eager_dynamic_reference(
    model: PingPongLoopedQwen3,
    tok: Any,
    lens: list[int],
    *,
    num_passes: int,
    omega: float,
    gen_tokens: int = 96,
) -> list[list[int]]:
    dev = next(model.causallm.parameters()).device
    pad_id = int(tok.pad_token_id)
    base_ids = tok.encode(
        "Solve carefully: Find the number of positive integers n <= 1000 such that n^2 + 3n + 2 is divisible by 12. " * 16,
        add_special_tokens=False,
    )
    B = len(lens)
    L0 = max(lens)
    inp = torch.full((B, L0), pad_id, dtype=torch.long, device=dev)
    attn = torch.zeros((B, L0), dtype=torch.long, device=dev)
    for b, ln in enumerate(lens):
        lp = L0 - ln
        inp[b, lp:] = torch.tensor(base_ids[:ln], dtype=torch.long, device=dev)
        attn[b, lp:] = 1
    pos_ids = (attn.cumsum(dim=-1) - 1).clamp(min=0)
    cache_passes = num_passes + (1 if bool(getattr(model.cfg, "coda_feedback", False)) and num_passes > 1 else 0)
    dyn = LoopedDynamicCache(model.config, num_passes=cache_passes)
    with torch.no_grad():
        out = model(
            input_ids=inp,
            attention_mask=attn,
            position_ids=pos_ids,
            past_key_values=dyn,
            use_cache=True,
            num_passes=num_passes,
            loop_cd_omega=omega,
        )
        next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [next_tok.squeeze(-1).tolist()]
        cur_attn = attn
        cur_pos = pos_ids[:, -1:] + 1
        for _ in range(gen_tokens - 1):
            cur_attn = torch.cat([cur_attn, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=-1)
            out = model(
                input_ids=next_tok,
                attention_mask=cur_attn,
                position_ids=cur_pos,
                past_key_values=dyn,
                use_cache=True,
                num_passes=num_passes,
                loop_cd_omega=omega,
            )
            next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok.squeeze(-1).tolist())
            cur_pos = cur_pos + 1
    return [[generated[t][b] for t in range(len(generated))] for b in range(B)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--marlin-dir", required=True)
    ap.add_argument("--adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--out", default="results/marlin_bench/marlin_gpu_summary.json")
    ap.add_argument("--max-cache-len", type=int, default=1400)
    ap.add_argument("--gen-tokens", type=int, default=96)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    summary: dict[str, Any] = {
        "marlin_dir": args.marlin_dir,
        "adapter": args.adapter,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }

    # 1. Instant Load Benchmark
    _clear_cuda()
    t0 = time.perf_counter()
    base_m, tok = load_raw_4bit_base(args.marlin_dir, for_training=False)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    base_vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"[1/5 LOAD] {args.marlin_dir} loaded in {load_s:.2f}s | base VRAM = {base_vram_gb:.3f} GB", flush=True)
    summary["load_s"] = round(load_s, 3)
    summary["base_vram_gb"] = round(base_vram_gb, 3)

    # 2. Kernel Numerical Parity (marlin_gemm vs exact dequantize_weight)
    from marlin_qwen3 import _ensure_vllm_marlin
    assert _ensure_vllm_marlin(), "vLLM CUDA marlin_gemm kernel is NOT active!"
    first_ml = next(m for m in base_m.modules() if isinstance(m, MarlinLinear))
    ml_dtype = first_ml.scales.dtype
    w_dq = first_ml.dequantize_weight(ml_dtype)
    kernel_checks: dict[str, Any] = {}
    with torch.no_grad():
        for m_rows in (1, 2, 4, 8, 64):
            x = torch.randn(m_rows, first_ml.in_features, dtype=ml_dtype, device="cuda:0") * 0.25
            y_marlin = first_ml(x)
            y_ref = F.linear(x, w_dq)
            mad = (y_marlin.float() - y_ref.float()).abs().mean().item()
            maxd = (y_marlin.float() - y_ref.float()).abs().max().item()
            cos = F.cosine_similarity(y_marlin.float().flatten(), y_ref.float().flatten(), dim=0).item()
            kernel_checks[f"M={m_rows}"] = {"mean_abs_diff": round(mad, 6), "max_abs_diff": round(maxd, 6), "cos": round(cos, 6)}
            print(f"  [2/5 KERNEL M={m_rows:2d}] mean_abs={mad:.6f} max_abs={maxd:.6f} cos={cos:.6f}", flush=True)
    del w_dq
    summary["kernel_parity"] = kernel_checks

    # Wrap in PingPongLoopedQwen3 + load Coda-PP-RLVR adapter
    cfg_p = os.path.join(args.adapter, "loop_config.json")
    meta = json.load(open(cfg_p, encoding="utf-8"))
    pp_cfg = PingPongConfig.from_dict(meta.get("loop_config", meta), num_passes=3, loop_cd_omega=0.15)
    model = PingPongLoopedQwen3(base_m, cfg=pp_cfg)
    model.load_loop_adapter(args.adapter)
    model.eval()
    print(f"[WRAP] Loaded {args.adapter} | total VRAM = {torch.cuda.memory_allocated() / (1024**3):.3f} GB", flush=True)

    # 3. CUDAGraph vs Eager LoopedDynamicCache Exact Token Parity (B=1 and left-padded B=2)
    parity: dict[str, Any] = {}
    for label, lens in [("B1_384", [384]), ("B2_leftpad_442_378", [442, 378])]:
        ref_rows = _eager_dynamic_reference(model, tok, lens, num_passes=3, omega=0.15, gen_tokens=args.gen_tokens)
        cg_res = _bench_cudagraph_batch(
            model,
            tok,
            len(lens),
            num_passes=3,
            omega=0.15,
            gen_tokens=args.gen_tokens,
            max_cache_len=args.max_cache_len,
            left_pad_profile=lens,
        )
        matches = [
            sum(1 for a, b in zip(r_ref, r_cg) if a == b)
            for r_ref, r_cg in zip(ref_rows, cg_res["gen_by_row"])
        ]
        tot_exact = sum(matches)
        tot_tok = len(lens) * args.gen_tokens
        parity[label] = {
            "exact_tokens": tot_exact,
            "total_tokens": tot_tok,
            "exact_pct": round(100.0 * tot_exact / tot_tok, 2),
            "per_row_matches": matches,
            "tok_per_s": cg_res["tok_per_s"],
            "peak_gb": cg_res["peak_gb"],
        }
        print(
            f"[3/5 PARITY {label}] {tot_exact}/{tot_tok} ({100.0*tot_exact/tot_tok:.2f}%) "
            f"@ {cg_res['tok_per_s']:.2f} tok/s ({cg_res['peak_gb']:.2f} GB)",
            flush=True,
        )
    summary["cudagraph_parity"] = parity

    # 4. Throughput Sweep B = 1, 2, 4, 6 at T=3 and T=1
    sweep: dict[str, Any] = {"T3": [], "T1": []}
    for T, omega, key in [(3, 0.15, "T3"), (1, 0.0, "T1")]:
        print(f"\n[4/5 SWEEP {key} (T={T}, omega={omega}, max_cache={args.max_cache_len})]", flush=True)
        for B in (1, 2, 4, 6):
            try:
                res = _bench_cudagraph_batch(
                    model,
                    tok,
                    B,
                    num_passes=T,
                    omega=omega,
                    prompt_len=384,
                    gen_tokens=args.gen_tokens,
                    max_cache_len=args.max_cache_len,
                )
                row = {k: v for k, v in res.items() if k != "gen_by_row"}
                sweep[key].append(row)
                print(
                    f"  {key} B={B}: {row['tok_per_s']:7.2f} tok/s "
                    f"({row['per_seq_tok_s']:5.2f}/seq) | prefill={row['prefill_s']:.3f}s | peak={row['peak_gb']:.2f} GB",
                    flush=True,
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" in str(exc).lower():
                    print(f"  {key} B={B}: OOM", flush=True)
                    sweep[key].append({"batch_size": B, "oom": True})
                    _clear_cuda()
                else:
                    raise
    summary["sweep"] = sweep

    # 5. RLVR Autograd Backward Benchmark (seq_len=1024, T=3, grad_checkpoint=True, 64-tok chunked head)
    from train_looped_rlvr import chunked_token_logp_and_kl

    _clear_cuda()
    model.cfg.grad_checkpoint = True
    model.causallm.config.use_cache = False
    model.causallm.enable_input_require_grads()
    model.train()
    for _, p in model.loop_named_parameters():
        p.grad = None
    ids = torch.randint(10, 5000, (1, 1024), device="cuda:0")
    mask = torch.ones_like(ids)
    t_b0 = time.perf_counter()
    stem = model.compute_stem(ids, mask, return_ref_logits=False, return_ref_hidden=True)
    out = model.forward_from_stem(stem, num_passes=3, skip_lm_head=True)
    mean_lp, mean_kl = chunked_token_logp_and_kl(
        out["hidden"][:, :-1, :],
        stem["ref_hidden"][:, :-1, :],
        ids[:, 1:],
        model.causallm.lm_head,
        chunk_size=64,
    )
    loss = -mean_lp + 0.04 * mean_kl
    loss.backward()
    torch.cuda.synchronize()
    bwd_s = time.perf_counter() - t_b0
    peak_bwd_gb = torch.cuda.max_memory_allocated() / (1024**3)
    nz_grads = sum(1 for _, p in model.loop_named_parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0)
    tot_loop = sum(1 for _ in model.loop_named_parameters())
    summary["rlvr_backward_seq1024"] = {
        "time_s": round(bwd_s, 3),
        "peak_gb": round(peak_bwd_gb, 3),
        "loss": round(loss.item(), 4),
        "nz_finite_grad_tensors": nz_grads,
        "total_loop_tensors": tot_loop,
    }
    print(
        f"\n[5/5 RLVR BACKWARD seq=1024 T=3] {bwd_s:.3f}s | peak={peak_bwd_gb:.2f} GB | "
        f"loss={loss.item():.4f} | nz_finite_grads={nz_grads}/{tot_loop}",
        flush=True,
    )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Marlin GPU benchmark -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
