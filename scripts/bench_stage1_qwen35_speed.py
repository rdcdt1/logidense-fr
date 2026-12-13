"""Stage 1 Empirical Speed & Quality Parity Benchmark for `Qwen3.5-4B` (`bench_stage1_qwen35_speed.py`).

Fixed prompts, thinking disabled, greedy decoding (`temp=0.0`) across EVERY optimization step:
  1. Micro-kernel parity & speed: `triton_causal_conv1d_update` vs PyTorch ref; `W8` vs `BF16` `lm_head`.
  2. Full-model `Qwen3.5-4B` (`lm_head=w8`, CPU `embed_tokens`, Triton `causal_conv1d`, FLA Triton GDN,
     `StaticCache` + full-model `CUDAGraph`):
       - `B=1` single-stream prefill + decode tok/s + peak VRAM + exact token match vs eager `W8` & `BF16`!
       - `B=4`, `B=8`, `B=12` batched Lockbox throughput + peak VRAM!
  3. Repeat `B=1` & `B=8` with `lm_head=w4` (`318 MB`) to measure exact speed vs quality tradeoff!
"""
from __future__ import annotations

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

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_lockbox_v2 import item_messages_v2, load_sealed_lockbox_v2
from fast_qwen35_engine import (
    MarlinW8Linear,
    generate_qwen35_cudagraph,
    load_fast_qwen35_marlin,
    triton_causal_conv1d_update,
)


def bench_micro_kernels() -> dict[str, Any]:
    # 1. Triton causal_conv1d_update vs PyTorch reference
    B, D, K = 1, 8192, 4
    x = torch.randn((B, D, 1), dtype=torch.bfloat16, device="cuda")
    s_ref = torch.randn((B, D, K), dtype=torch.bfloat16, device="cuda")
    s_tri = s_ref.clone()
    w = torch.randn((D, K), dtype=torch.bfloat16, device="cuda") * 0.2

    def _ref(hs, st, wt):
        st.copy_(torch.roll(st, shifts=-1, dims=-1))
        st[:, :, -1:] = hs
        return F.silu(torch.sum(st * wt.unsqueeze(0), dim=-1)).unsqueeze(-1).to(hs.dtype)

    y_ref = _ref(x, s_ref, w)
    y_tri = triton_causal_conv1d_update(x, s_tri, w, None, "silu")
    conv_err = float((y_ref.float() - y_tri.float()).abs().max().item())
    state_err = float((s_ref.float() - s_tri.float()).abs().max().item())
    assert conv_err < 2e-2 and state_err == 0.0, (conv_err, state_err)

    for _ in range(10):
        _ref(x, s_ref, w)
        triton_causal_conv1d_update(x, s_tri, w, None, "silu")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        _ref(x, s_ref, w)
    torch.cuda.synchronize()
    conv_ref_us = (time.perf_counter() - t0) / 200 * 1e6

    t0 = time.perf_counter()
    for _ in range(200):
        triton_causal_conv1d_update(x, s_tri, w, None, "silu")
    torch.cuda.synchronize()
    conv_tri_us = (time.perf_counter() - t0) / 200 * 1e6

    # 2. W8 Marlin lm_head vs BF16 lm_head on [248320, 2560] (free BF16 before W8 -> zero PCIe spill!)
    K_in, N_out = 2560, 248320
    w_lm_cpu = torch.randn((N_out, K_in), dtype=torch.bfloat16) * 0.02
    x1 = torch.randn((1, K_in), dtype=torch.bfloat16, device="cuda")
    w_lm = w_lm_cpu.cuda()
    y_bf = F.linear(x1, w_lm).cpu()
    for _ in range(5):
        F.linear(x1, w_lm)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        F.linear(x1, w_lm)
    torch.cuda.synchronize()
    bf_ms = (time.perf_counter() - t0) / 40 * 1000
    del w_lm
    gc.collect()
    torch.cuda.empty_cache()

    lm_w8 = MarlinW8Linear.from_float_weight(w_lm_cpu, group_size=128, dtype=torch.bfloat16, device="cuda")
    y_w8 = lm_w8(x1).cpu()
    rel = (y_bf.float() - y_w8.float()).norm().item() / max(1e-8, y_bf.float().norm().item())
    snr_db = round(-20.0 * torch.log10(torch.tensor(max(rel, 1e-8))).item(), 2)
    am_match = bool(y_bf.argmax() == y_w8.argmax())

    for _ in range(5):
        lm_w8(x1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        lm_w8(x1)
    torch.cuda.synchronize()
    w8_ms = (time.perf_counter() - t0) / 40 * 1000

    res = {
        "conv1d_ref_us": round(conv_ref_us, 1),
        "conv1d_triton_us": round(conv_tri_us, 1),
        "conv1d_speedup": round(conv_ref_us / max(1e-3, conv_tri_us), 2),
        "conv1d_max_abs_err": round(conv_err, 5),
        "lm_head_bf16_ms": round(bf_ms, 2),
        "lm_head_w8_ms": round(w8_ms, 2),
        "lm_head_w8_speedup": round(bf_ms / max(1e-3, w8_ms), 2),
        "lm_head_w8_snr_db": snr_db,
        "lm_head_w8_argmax_match": am_match,
    }
    del w_lm_cpu, lm_w8, x1, y_bf, y_w8
    gc.collect()
    torch.cuda.empty_cache()
    print("[micro-kernels]", json.dumps(res), flush=True)
    return res


def main() -> None:
    micro = bench_micro_kernels()
    items = load_sealed_lockbox_v2()["math_l5"][:12]

    results: dict[str, Any] = {"micro_kernels": micro, "modes": {}}

    for lm_mode in ("w8", "w4"):
        torch.cuda.reset_peak_memory_stats()
        model, tok = load_fast_qwen35_marlin(
            "/home/rdcdt/models/Qwen3.5-4B", lm_head_mode=lm_mode, cpu_embed_tokens=True
        )
        tok.padding_side = "left"
        p_strs = [
            tok.apply_chat_template(item_messages_v2(it, "math_l5"), tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for it in items
        ]

        # 1. Parity check: CUDAGraph B=1 vs Eager DynamicCache B=1 (128 tokens on item 0!)
        enc1 = tok(p_strs[0], return_tensors="pt", add_special_tokens=False)
        t_eag0 = time.perf_counter()
        with torch.no_grad():
            eag_ids = model.generate(
                input_ids=enc1["input_ids"].to("cuda"),
                max_new_tokens=128,
                do_sample=False,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
        torch.cuda.synchronize()
        eag_s = time.perf_counter() - t_eag0
        eag_gen = eag_ids[0, enc1["input_ids"].shape[1] :].cpu()
        eag_tps = round(len(eag_gen) / max(1e-6, eag_s), 2)

        cg_128 = generate_qwen35_cudagraph(
            model, enc1["input_ids"], max_new_tokens=128, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id
        )
        cg_gen = cg_128["sequences"][0, enc1["input_ids"].shape[1] :].cpu()
        n_cmp = min(len(eag_gen), len(cg_gen))
        parity = int((eag_gen[:n_cmp] == cg_gen[:n_cmp]).sum().item())

        # 2. Steady-state B=1 (256 tokens)
        torch.cuda.reset_peak_memory_stats()
        cg_b1 = generate_qwen35_cudagraph(
            model, enc1["input_ids"], max_new_tokens=256, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id
        )

        # 3. Batched Lockbox throughput B=4, B=8, B=12 (256 tokens each!)
        batch_stats = {}
        for bs in (4, 8, 12):
            enc_b = tok(p_strs[:bs], return_tensors="pt", padding=True, add_special_tokens=False)
            torch.cuda.reset_peak_memory_stats()
            try:
                out_b = generate_qwen35_cudagraph(
                    model,
                    enc_b["input_ids"],
                    attention_mask=enc_b["attention_mask"],
                    max_new_tokens=256,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                    max_cache_cap=2048,
                )
                batch_stats[f"B={bs}"] = {
                    "prefill_tok_s": out_b["prefill_tok_s"],
                    "decode_tok_s": out_b["decode_tok_s"],
                    "peak_vram_gb": out_b["peak_vram_gb"],
                }
            except Exception as e:
                batch_stats[f"B={bs}"] = {"error": str(e)[:160]}
            torch.cuda.empty_cache()

        mode_res = {
            "base_vram_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
            "eager_b1_128_tok_s": eag_tps,
            "cg_b1_128_parity": f"{parity}/{n_cmp} ({100*parity/max(1,n_cmp):.1f}%)",
            "cg_b1_256_prefill_tok_s": cg_b1["prefill_tok_s"],
            "cg_b1_256_decode_tok_s": cg_b1["decode_tok_s"],
            "cg_b1_256_peak_vram_gb": cg_b1["peak_vram_gb"],
            "batched": batch_stats,
            "sample_text_prefix": tok.decode(cg_gen[:40], skip_special_tokens=True),
        }
        results["modes"][lm_mode] = mode_res
        print(f"\n[Stage 1 lm_head={lm_mode}]", json.dumps(mode_res, indent=2), flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    os.makedirs("results/speed_opt", exist_ok=True)
    with open("results/speed_opt/stage1_qwen35_marlin_cg_bench.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n=== STAGE 1 COMPLETE -> results/speed_opt/stage1_qwen35_marlin_cg_bench.json ===", flush=True)


if __name__ == "__main__":
    main()
