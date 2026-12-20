"""0-GPU CPU verification tests for Track V4.1-KV (`kv_v41_compress.py`).

Run:
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u tests/test_kv_v41_compress.py
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kv_v41_compress import (
    FP4_E2M1_LUT,
    CompressedLoopedStaticCache,
    _dequantize_fp4_e2m1_into,
    _dequantize_int4_asym_into,
    _dequantize_int8_into,
    _quantize_fp4_e2m1,
    _quantize_int4_asym,
    _quantize_int8,
    generate_with_compressed_kv,
)
from looped_qwen3 import LoopedStaticCache
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _build_tiny_pingpong(seed: int = 42) -> PingPongLoopedQwen3:
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
    )
    base = Qwen3ForCausalLM(qcfg).to(dtype=torch.float32)
    base.eval()
    pcfg = PingPongConfig(
        core_start=2,
        core_end=5,
        num_passes=3,
        max_passes=5,
        t_max=5,
        entry_rank=8,
        mixer_rank=6,
        rev_mixer_rank=6,
        coda_feedback=True,
        coda_fb_rank=8,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=2,
        grad_checkpoint=False,
    )
    model = PingPongLoopedQwen3(base, pcfg)
    # Give small non-zero perturbation to loop parameters so T=3 != T=1!
    with torch.no_grad():
        for name, p in model.loop_named_parameters():
            p.add_(torch.randn_like(p) * 0.02)
    model.eval()
    return model


def test_1_quantization_snr_and_exact_fp4_levels() -> None:
    torch.manual_seed(123)
    x = torch.randn(2, 4, 32, 128, dtype=torch.bfloat16)
    lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32)

    def _snr_db(ref: torch.Tensor, rec: torch.Tensor) -> float:
        r = ref.float()
        e = r - rec.float()
        return float(10.0 * torch.log10((r.pow(2).sum() + 1e-12) / (e.pow(2).sum() + 1e-12)).item())

    # INT8
    q8, s8 = _quantize_int8(x, group_size=32)
    o8 = torch.empty_like(x)
    _dequantize_int8_into(q8, s8, o8, group_size=32, use_triton=False)
    snr8 = _snr_db(x, o8)
    assert snr8 > 35.0, f"INT8 SNR too low: {snr8:.2f} dB"

    # FP4-E2M1
    qp, sp = _quantize_fp4_e2m1(x, group_size=32)
    op = torch.empty_like(x)
    _dequantize_fp4_e2m1_into(qp, sp, lut, op, group_size=32, use_triton=False)
    snrp = _snr_db(x, op)
    assert snrp > 14.0, f"FP4-E2M1 SNR too low: {snrp:.2f} dB"

    # INT4 asymmetric
    q4, s4, z4 = _quantize_int4_asym(x, group_size=32)
    o4 = torch.empty_like(x)
    _dequantize_int4_asym_into(q4, s4, z4, o4, group_size=32, use_triton=False)
    snr4 = _snr_db(x, o4)
    assert snr4 > 16.0, f"INT4-asym SNR too low: {snr4:.2f} dB"

    # Exact E2M1 codebook preservation test (every exact level round-trips with 0 error!)
    exact_vals = torch.tensor(list(FP4_E2M1_LUT) * 8, dtype=torch.bfloat16).view(1, 1, 1, 128)
    qe, se = _quantize_fp4_e2m1(exact_vals, group_size=32)
    oe = torch.empty_like(exact_vals)
    _dequantize_fp4_e2m1_into(qe, se, lut, oe, group_size=32, use_triton=False)
    max_exact_err = float((exact_vals.float() - oe.float()).abs().max().item())
    assert max_exact_err == 0.0, f"Exact E2M1 levels failed round-trip: err={max_exact_err}"

    print(
        f"[PASS] test_1_quantization_snr_and_exact_fp4_levels "
        f"(INT8={snr8:.2f}dB, INT4-asym={snr4:.2f}dB, FP4-E2M1={snrp:.2f}dB, exact_E2M1_err=0.0)"
    )


def test_2_bf16_bit_exact_parity_vs_stock_static_cache() -> None:
    model = _build_tiny_pingpong(seed=7)
    torch.manual_seed(99)
    ids = torch.randint(4, 250, (2, 14), dtype=torch.long)
    mask = torch.ones_like(ids)
    mask[0, :3] = 0  # Left-padded B=2 parity test!

    stock_out = model.generate(
        input_ids=ids,
        attention_mask=mask,
        max_new_tokens=10,
        num_passes=3,
        loop_cd_omega=0.15,
        temperature=0.0,
        eos_token_id=[],
        use_cudagraph=False,
    )
    comp_out, stats = generate_with_compressed_kv(
        model,
        ids,
        attention_mask=mask,
        max_new_tokens=10,
        num_passes=3,
        loop_cd_omega=0.15,
        kv_dtype="bf16",
        group_size=32,
        kv_reuse_mode="none",
        use_cudagraph=False,
        use_triton=False,
        eos_token_id=[],
    )
    assert torch.equal(stock_out, comp_out), f"BF16 CompressedLoopedStaticCache differed from stock! {stock_out} vs {comp_out}"
    assert stats["reused_layers"] == 0
    assert stats["owned_layers"] == 8 + 3 + 3 + 3  # main(8) + R1(3) + F2(3) + FinalCoda(3) = 17
    print(f"[PASS] test_2_bf16_bit_exact_parity_vs_stock_static_cache (B=2 left-padded bit-exact, owned={stats['owned_layers']})")


def test_3_quantized_kv_logit_kl_and_memory_savings() -> None:
    model = _build_tiny_pingpong(seed=13)
    torch.manual_seed(101)
    prefill = torch.randint(4, 250, (1, 16), dtype=torch.long)
    step_toks = torch.randint(4, 250, (1, 6), dtype=torch.long)
    max_len = 32

    def _run_logits(kv_dtype: str, kv_reuse_mode: str = "none") -> tuple[torch.Tensor, dict]:
        cache = CompressedLoopedStaticCache(
            config=model.config,
            num_passes=4,
            max_cache_len=max_len,
            kv_dtype=kv_dtype,
            group_size=16,
            kv_reuse_mode=kv_reuse_mode,
            core_start=model.cfg.core_start,
            core_end=model.cfg.core_end,
            use_triton=False,
        )
        pos0 = torch.arange(prefill.shape[1], dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            o = model.forward(
                input_ids=prefill, position_ids=pos0, past_key_values=cache, use_cache=True,
                num_passes=3, loop_cd_omega=0.15, logit_slice=slice(-1, None),
                cache_position=pos0[0],
            )
            logits_list = [o["logits"][:, -1, :]]
            for t in range(step_toks.shape[1]):
                cpos = prefill.shape[1] + t
                o = model.forward(
                    input_ids=step_toks[:, t : t + 1],
                    position_ids=torch.tensor([[cpos]], dtype=torch.long),
                    past_key_values=cache,
                    use_cache=True,
                    num_passes=3,
                    loop_cd_omega=0.15,
                    logit_slice=slice(-1, None),
                    cache_position=torch.tensor([cpos], dtype=torch.long),
                )
                logits_list.append(o["logits"][:, -1, :])
        return torch.stack(logits_list, dim=1), cache.memory_stats()

    ref_logits, st_bf16 = _run_logits("bf16", "none")
    ref_p = F.softmax(ref_logits.float(), dim=-1)
    ref_lp = F.log_softmax(ref_logits.float(), dim=-1)

    report = []
    for kdt in ("int8", "int4", "fp4_e2m1"):
        lg, st = _run_logits(kdt, "none")
        lp = F.log_softmax(lg.float(), dim=-1)
        kl = float((ref_p * (ref_lp - lp)).sum(dim=-1).mean().item())
        assert kl < 0.05, f"KV dtype {kdt} KL too large: {kl}"
        assert st["main_kv_mb"] + st["pass_kv_mb"] < st_bf16["main_kv_mb"] + st_bf16["pass_kv_mb"]
        report.append(f"{kdt}:KL={kl:.2e},kv_mb={st['main_kv_mb'] + st['pass_kv_mb']:.3f}")

    print(f"[PASS] test_3_quantized_kv_logit_kl_and_memory_savings ({' | '.join(report)})")


def test_4_cross_pass_reuse_non_mutation_and_layer_counts() -> None:
    model = _build_tiny_pingpong(seed=21)
    torch.manual_seed(202)
    prefill = torch.randint(4, 250, (1, 12), dtype=torch.long)
    tok1 = torch.randint(4, 250, (1, 1), dtype=torch.long)

    # Expected owned/reused counts for tiny 8-layer model (core=[2..5), coda=[5..8)):
    # main=8, R1=3, F2=3, FinalCoda=3 -> total 17
    expected = {
        "none": (17, 0),
        "coda": (14, 3),
        "fwd_coda": (11, 6),
        "all": (8, 9),
    }

    for mode, (exp_owned, exp_reused) in expected.items():
        cache = CompressedLoopedStaticCache(
            config=model.config,
            num_passes=4,
            max_cache_len=32,
            kv_dtype="fp4_e2m1",
            group_size=16,
            kv_reuse_mode=mode,
            core_start=model.cfg.core_start,
            core_end=model.cfg.core_end,
            use_triton=False,
        )
        pos0 = torch.arange(prefill.shape[1], dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            model.forward(
                input_ids=prefill, position_ids=pos0, past_key_values=cache, use_cache=True,
                num_passes=3, loop_cd_omega=0.15, logit_slice=slice(-1, None),
                cache_position=pos0[0],
            )
            # Snapshot main_cache quantized tensors before a T=3 decode step
            snap_kq = [l.k_q.clone() for l in cache.main_cache.layers]
            # Verify Pass 0 writes slot 12, and recurrent passes NEVER overwrite slot 0..11 of main_cache!
            cpos = prefill.shape[1]
            model.forward(
                input_ids=tok1, position_ids=torch.tensor([[cpos]], dtype=torch.long),
                past_key_values=cache, use_cache=True, num_passes=3, loop_cd_omega=0.15,
                logit_slice=slice(-1, None), cache_position=torch.tensor([cpos], dtype=torch.long),
            )
            for lid, old_k in enumerate(snap_kq):
                cur_k = cache.main_cache.layers[lid].k_q
                assert torch.equal(old_k[:, :, :cpos, :], cur_k[:, :, :cpos, :]), (
                    f"CrossPassReuse mode='{mode}' mutated main_cache past tokens at layer {lid}!"
                )
        st = cache.memory_stats()
        assert (st["owned_layers"], st["reused_layers"]) == (exp_owned, exp_reused), (
            f"mode='{mode}': got ({st['owned_layers']}, {st['reused_layers']}), expected ({exp_owned}, {exp_reused})"
        )
        if mode == "all":
            assert st["pass_kv_mb"] == 0.0, f"Expected 0.0 pass_kv_mb in mode='all', got {st['pass_kv_mb']}"

    print("[PASS] test_4_cross_pass_reuse_non_mutation_and_layer_counts (all 4 CSA2 cross-pass modes verified, 0 mutation)")


def test_5_active_cap_slicing_and_generate_combos() -> None:
    model = _build_tiny_pingpong(seed=31)
    ids = torch.randint(4, 250, (1, 10), dtype=torch.long)
    for kdt in ("int8", "int4", "fp4_e2m1"):
        for mode in ("none", "coda", "all"):
            out, st = generate_with_compressed_kv(
                model,
                ids,
                max_new_tokens=6,
                num_passes=3,
                loop_cd_omega=0.15,
                kv_dtype=kdt,
                group_size=16,
                kv_reuse_mode=mode,
                use_cudagraph=False,
                use_triton=False,
                eos_token_id=[],
            )
            assert out.shape == (1, 16), f"Bad output shape {out.shape}"
            assert st["n_gen_steps"] == 6
    print("[PASS] test_5_active_cap_slicing_and_generate_combos (9 dtype x reuse combinations verified)")


if __name__ == "__main__":
    test_1_quantization_snr_and_exact_fp4_levels()
    test_2_bf16_bit_exact_parity_vs_stock_static_cache()
    test_3_quantized_kv_logit_kl_and_memory_savings()
    test_4_cross_pass_reuse_non_mutation_and_layer_counts()
    test_5_active_cap_slicing_and_generate_combos()
    print("\nALL 5/5 TRACK V4.1-KV CPU TESTS PASSED!")
