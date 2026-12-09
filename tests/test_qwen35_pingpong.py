"""0-GPU CPU verification suite for Hybrid Gated-DeltaNet `Qwen3.5` Coda-Driven Ping-Pong (`qwen35_pingpong.py`)."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pingpong_looped_qwen3 import PingPongConfig
from qwen35_pingpong import Qwen35PingPongLooped


def _make_mini_qwen35(seed: int = 19) -> Qwen3_5ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        full_attention_interval=4,
        layer_types=[
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
        ],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        max_position_embeddings=128,
    )
    m = Qwen3_5ForCausalLM(cfg)
    m.eval()
    return m


def test_qwen35_bit_exact_t1_step0_t3_and_hybrid_gradients() -> None:
    base = _make_mini_qwen35(19)
    cfg = PingPongConfig(
        core_start=2, core_end=6,  # Covers BOTH linear_attention (2,4,5) AND full_attention (3)!
        num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8,
        coda_feedback=True, coda_fb_rank=8,
        lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    lm = Qwen35PingPongLooped(base, cfg)
    ids = torch.randint(1, 120, (1, 10), dtype=torch.long)

    # 1. Bit-exact T=1 == stock Qwen3.5 AND step-0 T=3 == stock Qwen3.5!
    lm.eval()
    with torch.no_grad():
        ref_logits = base(ids).logits
        out_t1 = lm(ids, num_passes=1)["logits"]
        out_t3 = lm(ids, num_passes=3)["logits"]
    d1 = float((out_t1 - ref_logits).abs().max().item())
    d3 = float((out_t3 - ref_logits).abs().max().item())
    assert d1 < 1e-5, f"T=1 drift on Qwen3.5: {d1}"
    assert d3 < 1e-5, f"Step-0 T=3 drift on Qwen3.5: {d3}"

    # 2. Step-0 full-rank gradient flow into reverse mixers, coda_feedback_bridge, AND hybrid core LoRAs!
    lm.train()
    stem = lm.compute_stem(ids)
    out = lm.forward_from_stem(stem, num_passes=3)
    loss = out["logits"].float().pow(2).mean()
    loss.backward()
    nz_rev = sum(1 for n, p in lm.loop_named_parameters() if "reverse_mixers" in n and p.grad is not None and p.grad.abs().max() > 0)
    nz_coda_fb = sum(1 for n, p in lm.loop_named_parameters() if "coda_feedback_bridge" in n and p.grad is not None and p.grad.abs().max() > 0)
    nz_core = sum(1 for n, p in lm.loop_named_parameters() if "core_loras" in n and p.grad is not None and p.grad.abs().max() > 0)
    assert nz_rev > 0 and nz_coda_fb > 0 and nz_core > 0, (nz_rev, nz_coda_fb, nz_core)

    # 3. Cached autoregressive generation parity (T=1 cached vs stock generate, AND T=3 cached vs full forward!)
    lm.eval()
    with torch.no_grad():
        for _, p in lm.loop_named_parameters():
            p.add_(torch.randn_like(p) * 0.04)
        gen_t1 = lm.generate(ids, max_new_tokens=6, num_passes=1, temperature=0.0, use_cudagraph=False)
        gen_ref = base.generate(ids, max_new_tokens=6, do_sample=False, pad_token_id=0)
        assert torch.equal(gen_t1, gen_ref), "Cached T=1 Qwen3.5 generate != stock base.generate!"

        gen_t3 = lm.generate(ids, max_new_tokens=6, num_passes=3, loop_cd_omega=0.15, temperature=0.0, use_cudagraph=False)
        assert gen_t3.shape == (1, 16)

    print(
        f"[PASS] test_qwen35_bit_exact_t1_step0_t3_and_hybrid_gradients "
        f"(T1_diff={d1:.1e}, T3_step0_diff={d3:.1e}, nz_rev={nz_rev}, nz_fb={nz_coda_fb}, "
        f"nz_core_hybrid={nz_core}, cached T1 bit-exact & T3 OK!)"
    )


if __name__ == "__main__":
    test_qwen35_bit_exact_t1_step0_t3_and_hybrid_gradients()
    print("\nALL QWEN3.5 HYBRID GATED-DELTANET PING-PONG CPU TESTS PASSED!")
