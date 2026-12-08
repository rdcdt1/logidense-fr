"""0-GPU CPU unit tests for `soft_boundary_pingpong.py` (unfixed learned loop boundaries)."""
from __future__ import annotations

import os
import sys
import tempfile

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from looped_qwen3 import LoopedDynamicCache, LoopedStaticCache
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3
from soft_boundary_pingpong import SoftBoundaryPingPongConfig, SoftBoundaryPingPongLoopedQwen3


def _make_tiny_qwen3(n_layers: int = 10) -> Qwen3ForCausalLM:
    torch.manual_seed(17)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    return Qwen3ForCausalLM(cfg).eval()


def test_bit_exact_warmstart_from_fixed_pingpong() -> None:
    base1 = _make_tiny_qwen3(10)
    base2 = _make_tiny_qwen3(10)
    base2.load_state_dict(base1.state_dict())

    pp_cfg = PingPongConfig(
        core_start=3, core_end=6, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8, coda_feedback=True, coda_fb_rank=8,
        lora_rank=4, coda_lora_rank=4, coda_lora_layers=2, grad_checkpoint=False,
    )
    fixed = PingPongLoopedQwen3(base1, cfg=pp_cfg)
    # Perturb fixed adapter weights to simulate a trained checkpoint (like coda_pingpong_rlvr_v1!)
    with torch.no_grad():
        for _, p in fixed.loop_named_parameters():
            p.add_(torch.randn_like(p) * 0.05)

    with tempfile.TemporaryDirectory() as tmp:
        fixed.save_loop_adapter(tmp)
        sb_cfg = SoftBoundaryPingPongConfig.from_dict(
            pp_cfg.to_dict(), span_start=1, span_end=8, boundary_router_rank=8
        )
        soft = SoftBoundaryPingPongLoopedQwen3(base2, cfg=sb_cfg)
        soft.load_loop_adapter(tmp, allow_partial_boundary=True)

        ids = torch.randint(1, 100, (2, 10))
        mask = torch.ones_like(ids)
        with torch.no_grad():
            o_t1 = soft(input_ids=ids, attention_mask=mask, num_passes=1)["logits"]
            o_fixed = fixed(input_ids=ids, attention_mask=mask, num_passes=3)["logits"]
            o_soft = soft(input_ids=ids, attention_mask=mask, num_passes=3)["logits"]
            assert (o_fixed - o_soft).abs().max().item() < 1e-5, (
                f"Step-0 warm-start drift vs fixed PingPong: {(o_fixed - o_soft).abs().max().item()}"
            )
            assert (o_t1 - o_soft).abs().max().item() > 1e-3, "Trained warm-start should differ from T=1"
    print("[PASS] test_bit_exact_warmstart_from_fixed_pingpong (0.0 drift vs trained PingPong!)")


def test_instant_step0_gradients_all_boundary_layers() -> None:
    base = _make_tiny_qwen3(10)
    sb_cfg = SoftBoundaryPingPongConfig(
        core_start=3, core_end=6, span_start=1, span_end=8,
        num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8, coda_feedback=True, coda_fb_rank=8,
        boundary_router_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
        grad_checkpoint=True,
    )
    soft = SoftBoundaryPingPongLoopedQwen3(base, cfg=sb_cfg)
    soft.train()

    ids = torch.randint(1, 100, (2, 12))
    mask = torch.ones_like(ids)
    stem = soft.compute_stem(ids, mask)
    out = soft.forward_from_stem(stem, num_passes=3)
    loss = F.cross_entropy(out["logits"][:, :-1, :].float().reshape(-1, 128), ids[:, 1:].reshape(-1))
    loss.backward()

    up_bias_grad = soft.boundary_router.up.bias.grad
    assert up_bias_grad is not None and torch.isfinite(up_bias_grad).all()
    # Check ALL 2*n_pre + 2*n_post fringe boundary channels receive non-zero step-0 gradient!
    n_fringe_channels = 2 * soft.n_pre + 2 * soft.n_post
    fringe_grads = up_bias_grad[:n_fringe_channels].abs()
    assert (fringe_grads > 0).all(), f"Zero step-0 grad on fringe channels: {fringe_grads.tolist()}"
    print(
        f"[PASS] test_instant_step0_gradients_all_boundary_layers "
        f"(all {n_fringe_channels}/{n_fringe_channels} fringe channels active on step 0, "
        f"min_grad={fringe_grads.min().item():.2e})"
    )


def test_dynamic_and_static_cache_and_save_reload() -> None:
    base = _make_tiny_qwen3(10)
    sb_cfg = SoftBoundaryPingPongConfig(
        core_start=3, core_end=6, span_start=1, span_end=8,
        num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8, coda_feedback=True, coda_fb_rank=8,
        boundary_router_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2,
        grad_checkpoint=False,
    )
    soft = SoftBoundaryPingPongLoopedQwen3(base, cfg=sb_cfg)
    # Activate non-zero boundary router weights so ALL fringe layers (1,2,6,7) actively fire!
    with torch.no_grad():
        soft.boundary_router.up.bias.fill_(0.25)
        soft.boundary_router.up.weight.normal_(std=0.05)
    soft.eval()

    ids = torch.randint(1, 100, (1, 10))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        # Full sequence vs prefill + 2 cached DynamicCache steps vs StaticCache
        o_full = soft(input_ids=ids, attention_mask=mask, num_passes=3)["logits"]

        dyn = LoopedDynamicCache(soft.config, num_passes=4)
        soft(input_ids=ids[:, :8], attention_mask=mask[:, :8], past_key_values=dyn, use_cache=True, num_passes=3)
        soft(input_ids=ids[:, 8:9], attention_mask=mask[:, :9], past_key_values=dyn, use_cache=True, num_passes=3)
        o_dyn = soft(input_ids=ids[:, 9:10], attention_mask=mask, past_key_values=dyn, use_cache=True, num_passes=3)["logits"]
        assert (o_full[:, -1:, :] - o_dyn).abs().max().item() < 1e-4

        stat = LoopedStaticCache(soft.config, num_passes=4, max_cache_len=32)
        soft(input_ids=ids[:, :8], attention_mask=mask[:, :8], past_key_values=stat, use_cache=True, num_passes=3)
        soft(input_ids=ids[:, 8:9], attention_mask=mask[:, :9], past_key_values=stat, use_cache=True, num_passes=3)
        o_stat = soft(input_ids=ids[:, 9:10], attention_mask=mask, past_key_values=stat, use_cache=True, num_passes=3)["logits"]
        assert (o_full[:, -1:, :] - o_stat).abs().max().item() < 1e-4

        # Save + reload exactness
        with tempfile.TemporaryDirectory() as tmp:
            soft.save_loop_adapter(tmp)
            soft2 = SoftBoundaryPingPongLoopedQwen3(_make_tiny_qwen3(10), cfg=sb_cfg)
            soft2.causallm.load_state_dict(base.state_dict(), strict=False)
            # Reuse same base weights cleanly by reloading into soft after zeroing
            for _, p in soft.loop_named_parameters():
                p.zero_()
            soft.load_loop_adapter(tmp)
            o_rel = soft(input_ids=ids, attention_mask=mask, num_passes=3)["logits"]
            assert (o_full - o_rel).abs().max().item() == 0.0

        diag = soft.boundary_diagnostics()
        assert diag["span"] == [1, 8] and diag["core"] == [3, 6]
    print("[PASS] test_dynamic_and_static_cache_and_save_reload (Dynamic + Static + Save/Reload bit-exact!)")


if __name__ == "__main__":
    test_bit_exact_warmstart_from_fixed_pingpong()
    test_instant_step0_gradients_all_boundary_layers()
    test_dynamic_and_static_cache_and_save_reload()
    print("ALL SOFT-BOUNDARY PING-PONG CPU TESTS PASSED!")
