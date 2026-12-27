"""CPU unit tests for 5x Conflicting Fact Overwrite Audit (`eval_qwen35_5x_overwrite_audit.py`)."""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_qwen35_5x_overwrite_audit import (  # noqa: E402
    classify_overwrite_answer,
    dedup_nms_topk_salience_recency,
)
from qwen35_kv_v2_dedup_pyramid import dedup_nms_topk_salience  # noqa: E402


def test_recency_vs_score_priority_nms_on_5x_overwritten_fact():
    """When 5 versions of the same fact share cos_NoPE > 0.90 with declining salience
    (v1 highest salience -> v5 slightly lower), Score-Priority NMS keeps stale v1,
    while Recency-Priority NMS keeps latest v5 and promotes its salience!"""
    torch.manual_seed(42)
    B, H, L, D = 1, 2, 10, 128
    rot_dim = 32
    k = torch.randn(B, H, L, D)
    v = torch.arange(L, dtype=torch.float32).view(1, 1, L, 1).expand(B, H, L, D).clone()
    s = torch.full((B, H, L), 1.0)

    # Put 5 conflicting versions of the same fact at chronological positions [1, 3, 5, 7, 9]
    # Identical NoPE direction [rot_dim:] (cos_NoPE ~ 0.995 > 0.90), different RoPE [0:rot_dim]
    base_nope = torch.randn(1, H, D - rot_dim)
    fact_pos = [1, 3, 5, 7, 9]
    fact_sal = [5.5, 5.2, 5.0, 4.8, 4.5]  # v1 has highest raw salience; v5 is newest!
    for p, sc in zip(fact_pos, fact_sal):
        k[:, :, p, rot_dim:] = base_nope + 0.02 * torch.randn_like(base_nope)
        s[:, :, p] = sc
    # Background tokens have moderate salience 2.0 (so bank of m_sal=3 keeps 1 fact + 2 bg)
    for p in [0, 2, 4, 6, 8]:
        s[:, :, p] = 2.0 + 0.1 * p

    _, v_score, _ = dedup_nms_topk_salience(k, v, s, m_sal=3, tau_cos=0.90, penalty=50.0, rot_dim=rot_dim)
    _, v_rec, s_rec = dedup_nms_topk_salience_recency(k, v, s, m_sal=3, tau_cos=0.90, penalty=50.0, rot_dim=rot_dim)

    kept_score = set(int(x) for x in v_score[0, 0, :, 0].tolist())
    kept_rec = set(int(x) for x in v_rec[0, 0, :, 0].tolist())

    assert 1 in kept_score and 9 not in kept_score, f"Score-priority should keep v1 (pos 1), got {kept_score}"
    assert 9 in kept_rec and 1 not in kept_rec, f"Recency-priority should keep v5 (pos 9), got {kept_rec}"
    # Verify v5 inherited v1's peak salience (5.5)!
    assert float(s_rec[0, 0, -1].item()) >= 5.49


def test_classify_overwrite_answer_buckets():
    vals = ("HELIOS-1", "HELIOS-2", "HELIOS-3", "HELIOS-4", "HELIOS-5")
    assert classify_overwrite_answer("HELIOS-5", vals)["bucket"] == "latest_v5"
    assert classify_overwrite_answer("HELIOS-5", vals)["correct"] is True
    assert classify_overwrite_answer("The code is HELIOS-1.", vals)["bucket"] == "stale_v1"
    assert classify_overwrite_answer("HELIOS-3", vals)["bucket"] == "stale_v3"
    assert classify_overwrite_answer("Previously HELIOS-2, now HELIOS-5", vals)["bucket"] == "latest_v5"
    assert classify_overwrite_answer("I do not know", vals)["bucket"] == "hallucination"
