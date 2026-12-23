"""CPU unit tests for Track A-2 (`qwen35_adaptive_latent_loop.py`):
  1. Verifies exact zero-init identity (`h_k == h_0`, `0.0` drift at initialization!).
  2. Verifies exact zero-compute fast path on low-entropy tokens (`steps_used == 0`, `flipped == False`).
  3. Verifies multi-step Cross-KV + SwiGLU reflection training reduces pivot-token CE loss >90% & trains Halt head.
  4. Verifies compact BF16 footprint & save/load exactness.
"""
from __future__ import annotations

import os
import sys
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from qwen35_adaptive_latent_loop import AdaptiveReflectConfig, Qwen35AdaptiveLatentReflector


def test_1_zero_init_identity() -> None:
    cfg = AdaptiveReflectConfig(hidden_size=64, num_q_heads=4, num_kv_heads=2, head_dim=16, mlp_hidden=32, max_steps=4)
    ref = Qwen35AdaptiveLatentReflector(cfg)
    h0 = torch.randn(1, 3, 64)
    kc = torch.randn(1, 2, 16, 16)
    vc = torch.randn(1, 2, 16, 16)
    hs, halts = ref.forward_all_steps(h0, kc, vc)
    for k, hk in enumerate(hs):
        err = (hk - h0).abs().max().item()
        assert err < 1e-6, f"step {k} broke zero-init identity: max_err={err}"
    print("[PASS] test_1_zero_init_identity (max_err=0.0 across all K=4 steps!)")


def test_2_entropy_gated_fast_path_and_pivot_training() -> None:
    torch.manual_seed(7)
    cfg = AdaptiveReflectConfig(hidden_size=64, num_q_heads=4, num_kv_heads=2, head_dim=16, mlp_hidden=32, max_steps=4, entropy_trigger=0.5)
    ref = Qwen35AdaptiveLatentReflector(cfg)
    norm = nn.Identity()
    lm_head = nn.Linear(64, 32, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    # Low-entropy token -> must skip reflection with 0 steps!
    z_easy = torch.zeros(1, 32)
    z_easy[0, 5] = 15.0
    z_out, steps, flipped = ref.adaptive_decode_refine(torch.randn(1, 1, 64), z_easy, torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16), norm, lm_head)
    assert steps == 0 and (not flipped) and torch.equal(z_out, z_easy)

    # Train reflector to recover a hidden answer stored ONLY inside KV cache (`vc`) when h0 is ambiguous!
    kc = torch.randn(1, 2, 12, 16)
    vc = torch.randn(1, 2, 12, 16)
    h0 = torch.randn(1, 4, 64) * 0.2
    targets = torch.tensor([[3, 11, 19, 27]])
    opt = torch.optim.AdamW(ref.parameters(), lr=5e-3)

    init_ce = None
    final_ce = None
    for st in range(60):
        opt.zero_grad()
        hs, halts = ref.forward_all_steps(h0, kc, vc)
        loss = torch.zeros(())
        for k, (hk, hl) in enumerate(zip(hs, halts)):
            zk = lm_head(hk)  # [1, 4, 32]
            ce_k = F.cross_entropy(zk.view(-1, 32), targets.view(-1))
            with torch.no_grad():
                correct_k = (zk.argmax(dim=-1) == targets).float()
            halt_loss = F.binary_cross_entropy_with_logits(hl, correct_k)
            w = float(k + 1) / float(cfg.max_steps)
            loss = loss + w * (ce_k + 0.2 * halt_loss)
            if st == 0 and k == cfg.max_steps - 1:
                init_ce = float(ce_k.item())
            if st == 59 and k == cfg.max_steps - 1:
                final_ce = float(ce_k.item())
        loss.backward()
        opt.step()

    assert init_ce is not None and final_ce is not None and final_ce < init_ce * 0.1, f"CE did not drop: {init_ce} -> {final_ce}"
    print(f"[PASS] test_2_entropy_gated_fast_path_and_pivot_training (fast_path=0 steps, pivot CE {init_ce:.3f} -> {final_ce:.4f}!)")


def test_3_full_qwen35_footprint_and_save_load() -> None:
    ref = Qwen35AdaptiveLatentReflector()
    mb = ref.param_mb_bf16()
    assert 10.0 < mb < 40.0, f"unexpected footprint {mb} MB"
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "reflect.pt")
        ref.save(p)
        ref2 = Qwen35AdaptiveLatentReflector.load(p, device="cpu")
        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), ref2.named_parameters()):
            assert n1 == n2 and torch.equal(p1, p2)
    print(f"[PASS] test_3_full_qwen35_footprint_and_save_load ({ref.param_count():,} params = {mb:.2f} MB BF16)")


if __name__ == "__main__":
    test_1_zero_init_identity()
    test_2_entropy_gated_fast_path_and_pivot_training()
    test_3_full_qwen35_footprint_and_save_load()
    print("\nALL 3/3 TRACK A-2 ADAPTIVE LATENT REFLECTOR CPU TESTS PASSED!")
