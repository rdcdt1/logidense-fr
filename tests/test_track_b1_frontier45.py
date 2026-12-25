"""CPU unit tests for Track B-1 (Frontier #4 Cosine-Dedup NMS Salience + Frontier #5 Linear Associative O(1) Bypass)."""
from __future__ import annotations

import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from qwen35_kv_v2_dedup_pyramid import (
    LinearAssociativeO1Bypass,
    SparseHubLinearBypassBank,
    dedup_nms_topk_salience,
)


def test_1_dedup_nms_eliminates_repeated_filler_and_keeps_unique_needles() -> None:
    torch.manual_seed(42)
    B, H, D, rot_dim = 1, 4, 256, 64
    # Create 40 near-identical filler tokens with VERY high salience (score=5.0)
    # and 8 distinct needle tokens with slightly lower salience (score=3.5),
    # with DIFFERENT RoPE [0:64] but identical NoPE [64:256] for the filler!
    filler_nope = F.normalize(torch.randn(B, H, 1, D - rot_dim), dim=-1)
    filler_rope = torch.randn(B, H, 40, rot_dim)
    k_fill = torch.cat([filler_rope, filler_nope.expand(B, H, 40, -1) + 0.01 * torch.randn(B, H, 40, D - rot_dim)], dim=-1)
    v_fill = torch.randn(B, H, 40, D)
    s_fill = torch.full((B, H, 40), 5.0)

    k_needle = torch.randn(B, H, 8, D)
    v_needle = torch.randn(B, H, 8, D)
    s_needle = torch.full((B, H, 8), 3.5)

    # Interleave needles at indices 10..17
    k_pool = torch.cat([k_fill[:, :, :10], k_needle, k_fill[:, :, 10:]], dim=-2)
    v_pool = torch.cat([v_fill[:, :, :10], v_needle, v_fill[:, :, 10:]], dim=-2)
    s_pool = torch.cat([s_fill[:, :, :10], s_needle, s_fill[:, :, 10:]], dim=-1)

    # Standard Top-12 would pick ONLY filler (0/8 needles kept!)
    _, raw_idx = torch.topk(s_pool, k=12, dim=-1)
    raw_needles = ((raw_idx >= 10) & (raw_idx < 18)).sum().item()
    assert raw_needles == 0, f"Expected 0 raw needles, got {raw_needles}"

    # Dedup NMS Top-12 on NoPE should keep ALL 8/8 needles across all 4 heads (32/32 head-copies!)
    k_out, v_out, s_out = dedup_nms_topk_salience(k_pool, v_pool, s_pool, m_sal=12, tau_cos=0.90, penalty=50.0, use_nope_only=True, rot_dim=rot_dim)
    assert k_out.shape == (B, H, 12, D)
    # Verify every needle vector is present in k_out for every head
    needles_found = 0
    for h in range(H):
        for ni in range(8):
            diffs = (k_out[0, h] - k_needle[0, h, ni]).abs().amax(dim=-1)
            if diffs.min().item() < 1e-5:
                needles_found += 1
    assert needles_found == 32, f"Expected 32/32 needle copies kept, got {needles_found}/32"
    print(f"[PASS] test_1_dedup_nms (raw_topk_needles={raw_needles}/32 -> dedup_nms_needles={needles_found}/32!)")


def test_2_linear_associative_o1_bypass_and_distillation() -> None:
    torch.manual_seed(7)
    mod = LinearAssociativeO1Bypass(num_kv_heads=4, num_q_heads=16, head_dim=256, rot_dim=64, feat_dim=64)
    k_ev = torch.randn(1, 4, 128, 256)
    v_ev = torch.randn(1, 4, 128, 256)
    q = torch.randn(1, 16, 16, 256)

    # Fold 10 recursive chunks -> state shape stays strictly O(1) `[1, 4, 64, 256]`!
    st = None
    for _ in range(10):
        st = mod.fold_evicted(k_ev, v_ev, state=st)
    assert st[0].shape == (1, 4, 64, 256) and st[1].shape == (1, 4, 64)
    out = mod.query_memory(q, st)
    assert out.shape == q.shape and torch.isfinite(out).all()

    # Verify gradients flow cleanly through fold + query!
    target = torch.randn_like(out)
    opt = torch.optim.AdamW(mod.parameters(), lr=5e-3)
    loss0 = None
    for step in range(15):
        opt.zero_grad()
        s_tr = mod.fold_evicted(k_ev, v_ev)
        y = mod.query_memory(q, s_tr)
        loss = F.mse_loss(y, target)
        if loss0 is None:
            loss0 = loss.item()
        loss.backward()
        opt.step()
    loss1 = loss.item()
    assert loss1 < loss0, f"Expected loss drop: {loss0:.4f} -> {loss1:.4f}"

    bank = SparseHubLinearBypassBank((3, 11, 19, 23, 27, 31))
    print(f"[PASS] test_2_linear_bypass (O(1) state={bank.state_mb():.2f}MB for 6 layers, loss {loss0:.4f} -> {loss1:.4f})")


import torch.nn.functional as F

if __name__ == "__main__":
    test_1_dedup_nms_eliminates_repeated_filler_and_keeps_unique_needles()
    test_2_linear_associative_o1_bypass_and_distillation()
    print("\nALL 2/2 TRACK B-1 (FRONTIERS #4 + #5) CPU TESTS PASSED!")
