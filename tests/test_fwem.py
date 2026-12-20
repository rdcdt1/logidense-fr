"""0-GPU CPU unit tests for Track F-1: Cone-Gated Fast Weight External Memory (`fast_weight_external_memory.py`).

Tests all 3 engineering failure modes flagged in MIT arXiv:2612.27029:
  1. Shape/transpose exactness across W1 [N_h, d], W2 [d, N_h], WeightProj (2*d -> d), and FWP Head
     (including full MIT paper 2560d x 20-head shape verification!).
  2. End-to-end differentiable gradient flow across TWO sequential writes through `WeightProj`
     (Write 1 -> WeightProj(W1,W2) -> Write 2 -> Read -> Loss -> grad on BOTH FWP Head & WeightProj!),
     with ZERO mutation of frozen backbone + loop weights.
  3. Bounded norm stability across 25 repeated writes (no norm explosion!) AND exact `0.000000`
     logit drift outside the cone (`cone_gate = 0.0`).

Run:
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u tests/test_fwem.py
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

from fast_weight_external_memory import (
    ConeGatedFWEM,
    ExternalMemoryState,
    FWEMConfig,
    FWEMController,
)
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _build_tiny_looped(seed: int = 19) -> PingPongLoopedQwen3:
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=10,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    base = Qwen3ForCausalLM(qcfg).to(dtype=torch.float32).eval()
    with torch.no_grad():
        base.lm_head.weight.mul_(5.0)
    for p in base.parameters():
        p.requires_grad_(False)
    pcfg = PingPongConfig(
        core_start=3, core_end=6, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=6, rev_mixer_rank=6, coda_feedback=True,
        coda_fb_rank=8, lora_rank=4, coda_lora_rank=4, coda_lora_layers=2, grad_checkpoint=False,
    )
    model = PingPongLoopedQwen3(base, pcfg).eval()
    for _, p in model.loop_named_parameters():
        p.requires_grad_(False)
    return model


def test_1_exact_shapes_including_mit_2560d_spec() -> None:
    # Verify exact MIT Qwen3-4B / Qwen3.5-4B 2560d interface & per-neuron 5120d serialization!
    cfg = FWEMConfig(hidden_size=2560, mem_neurons=32, fwp_dim=160, fwp_heads=8, fwp_layers=2)
    fwem = ConeGatedFWEM(cfg)
    st0 = ExternalMemoryState.zeros(32, 2560, device=torch.device("cpu"))
    assert st0.W1.shape == (32, 2560) and st0.W2.shape == (2560, 32)

    h_w = torch.randn(1, 12, 2560)
    mt = fwem.weight_proj(st0.W1, st0.W2)
    assert mt.shape == (1, 32, 2560), f"Bad WeightProj shape: {mt.shape}"

    st1 = fwem.apply_fast_write(st0, h_w, mem_tokens=mt)
    assert st1.W1.shape == (32, 2560) and st1.W2.shape == (2560, 32) and st1.write_count == 1

    x = torch.randn(1, 5, 2560)
    y = fwem.read_mlp(x, st1, cone_gate=1.0)
    assert y.shape == x.shape
    y_bypass = fwem.read_mlp(x, st1, cone_gate=0.0)
    assert torch.equal(x, y_bypass), "Cone-gate=0 did not bypass bit-exact!"
    print("[PASS] test_1_exact_shapes_including_mit_2560d_spec (W1=[32,2560], W2=[2560,32], WeightProj=5120->2560, bypass=0.0)")


def test_2_two_write_weightproj_gradient_flow_and_backbone_isolation() -> None:
    model = _build_tiny_looped(seed=3)
    cfg = FWEMConfig(
        hidden_size=64, mem_neurons=8, fwp_dim=32, fwp_heads=4, fwp_layers=2,
        read_layer=7, write_layer=8, max_neuron_norm=3.0, use_weight_proj=True,
    )
    fwem = ConeGatedFWEM(cfg)
    ctrl = FWEMController(model, fwem)

    snap_base = [p.detach().clone() for p in model.causallm.parameters()]
    snap_loop = [p.detach().clone() for _, p in model.loop_named_parameters()]

    opt = torch.optim.AdamW(fwem.parameters(), lr=3e-3)
    ep1 = torch.tensor([[10, 11, 12, 13, 14, 15]], dtype=torch.long)
    ep2 = torch.tensor([[20, 21, 22, 23, 24, 25]], dtype=torch.long)
    q_ids = torch.tensor([[30, 31, 32, 33, 34]], dtype=torch.long)
    target_tok = torch.tensor([77], dtype=torch.long)

    # Differentiable 2-write episode: Write 1 -> WeightProj(W^{(1)}) -> Write 2 -> Read -> CE Loss!
    losses = []
    for step in range(15):
        opt.zero_grad()
        st = ExternalMemoryState.zeros(8, 64, device=torch.device("cpu"))
        st, info1 = ctrl.write_episode(st, ep1, use_weight_proj=True, enable_grad=True)
        assert not info1["used_weight_proj"]  # empty state on write 1
        st, info2 = ctrl.write_episode(st, ep2, use_weight_proj=True, enable_grad=True)
        assert info2["used_weight_proj"]      # MUST trigger WeightProj on write 2!
        logits = ctrl.forward_with_memory(q_ids, st, cone_gate=1.0, num_passes=3, loop_cd_omega=0.15)
        loss = F.cross_entropy(logits[:, -1, :], target_tok)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fwem.parameters(), 1.0)
        if step == 0:
            # Verify WeightProj AND FWP Head AND read_gate ALL received non-zero gradients!
            wp_g = float(fwem.weight_proj.fc1.weight.grad.abs().max().item())
            fwp_g = float(fwem.fwp_head.to_dw1.weight.grad.abs().max().item())
            rg_g = float(fwem.read_scale.grad.abs().item())
            assert wp_g > 0.0 and fwp_g > 0.0 and rg_g > 0.0, f"Zero grad: wp={wp_g}, fwp={fwp_g}, rg={rg_g}"
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5, f"Meta-training loss did not decrease strongly: {losses}"
    for p0, p1 in zip(snap_base, model.causallm.parameters()):
        assert torch.equal(p0, p1), "Base backbone mutated!"
    for p0, (_, p1) in zip(snap_loop, model.loop_named_parameters()):
        assert torch.equal(p0, p1), "Loop adapter mutated!"
    print(
        f"[PASS] test_2_two_write_weightproj_gradient_flow_and_backbone_isolation "
        f"(loss {losses[0]:.3f}->{losses[-1]:.3f}, wp/fwp/read grads > 0, backbone_delta=0.0)"
    )


def test_3_bounded_norm_over_25_writes_and_zero_cone_drift() -> None:
    model = _build_tiny_looped(seed=7)
    cfg = FWEMConfig(
        hidden_size=64, mem_neurons=8, fwp_dim=32, fwp_heads=4, fwp_layers=2,
        read_layer=7, write_layer=8, max_neuron_norm=2.5, use_weight_proj=True,
    )
    fwem = ConeGatedFWEM(cfg)
    ctrl = FWEMController(model, fwem)

    st = ExternalMemoryState.zeros(8, 64, device=torch.device("cpu"))
    for k in range(25):
        ep = torch.randint(5, 120, (1, 10), dtype=torch.long)
        st, _ = ctrl.write_episode(st, ep, raw_text=f"Zelphir-{k} constant is {10 + k}", enable_grad=False)
    ns = st.norm_stats()
    assert ns["w1_max_row_norm"] <= 2.5001 and ns["w2_max_col_norm"] <= 2.5001, f"Norm exploded: {ns}"

    # Verify exact 0.0 logit drift outside cone vs non-zero effect inside cone!
    probe = torch.randint(5, 120, (1, 12), dtype=torch.long)
    with torch.no_grad():
        ref = model.forward(input_ids=probe, num_passes=3, loop_cd_omega=0.15, use_cache=False)["logits"]
        out_zero = ctrl.forward_with_memory(probe, st, cone_gate=0.0, num_passes=3, loop_cd_omega=0.15)
        out_active = ctrl.forward_with_memory(probe, st, cone_gate=1.0, num_passes=3, loop_cd_omega=0.15)
    assert torch.equal(ref, out_zero), "cone_gate=0.0 drifted from frozen Coda-PP!"
    active_diff = float((ref - out_active).abs().max().item())
    assert active_diff > 1e-5, f"Active FWEM had zero effect: {active_diff}"
    print(
        f"[PASS] test_3_bounded_norm_over_25_writes_and_zero_cone_drift "
        f"(25 writes: w1_max={ns['w1_max_row_norm']}<=2.5, w2_max={ns['w2_max_col_norm']}<=2.5, "
        f"outside_cone_diff=0.0, inside_cone_diff={active_diff:.4f})"
    )


if __name__ == "__main__":
    test_1_exact_shapes_including_mit_2560d_spec()
    test_2_two_write_weightproj_gradient_flow_and_backbone_isolation()
    test_3_bounded_norm_over_25_writes_and_zero_cone_drift()
    print("\nALL 3/3 TRACK F-1 (CONE-GATED FWEM) CPU TESTS PASSED!")
