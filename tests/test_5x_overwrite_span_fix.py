"""CPU unit tests for Span-Level Key-Triggered Overwrite O(1) Memory (`eval_qwen35_5x_overwrite_span_fix.py`)."""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_qwen35_5x_overwrite_span_fix import (  # noqa: E402
    SpanOverwriteBank,
    compute_span_nope_key_overlap,
    extract_candidate_spans_from_chunk,
)


def test_span_key_triggered_overwrite_replaces_stale_value_digits_atomically():
    """Verify that when an updated fact span v5 shares key NoPE directions with archived v1
    (even with completely different value digit keys AND lower raw salience than v1!),
    SpanOverwriteBank evicts v1 (key + stale digits) and keeps v5 (key + fresh digits) with promoted score!"""
    torch.manual_seed(7)
    B, H, C, D = 1, 4, 48, 128
    rot_dim = 32
    bank = SpanOverwriteBank(
        m_sal=48, span_len=16, left_ctx=4, tau_span=0.85, top_key_tokens=4, age_decay=0.98, enable_key_overwrite=True, rot_dim=rot_dim
    )

    # Shared entity key NoPE directions (4 key tokens)
    key_nope = torch.randn(1, H, 4, D - rot_dim)

    # Chunk 1: contains v1 at tokens 10..17 (4 key tokens at 10..13, 4 value digits tagged v=1.0 at 14..17)
    k1 = torch.randn(B, H, C, D)
    v1 = torch.zeros(B, H, C, D)
    s1 = torch.full((B, H, C), 0.5)
    k1[:, :, 10:14, rot_dim:] = key_nope
    v1[:, :, 10:18, :] = 1.0  # Tag v1 span values = 1.0
    s1[:, :, 10:14] = 6.0     # High v1 first-occurrence novelty salience!
    k_sal1, v_sal1 = bank.fold_evicted(k1, v1, s1)
    assert (v_sal1[:, :, :, 0] == 1.0).any(), "v1 span should be stored after chunk 1"

    # Chunk 2: contains unrelated distinct fact (entity B, tagged v=2.0) -> must NOT evict v1!
    k2 = torch.randn(B, H, C, D)
    v2 = torch.zeros(B, H, C, D)
    s2 = torch.full((B, H, C), 0.5)
    v2[:, :, 20:28, :] = 2.0
    s2[:, :, 20:24] = 5.5
    k_sal2, v_sal2 = bank.fold_evicted(k2, v2, s2)
    assert (v_sal2[:, :, :, 0] == 1.0).any() and (v_sal2[:, :, :, 0] == 2.0).any()
    assert bank.overwrites_triggered == 0

    # Chunk 3: contains v5 update of entity A (SAME key_nope at 12..15, COMPLETELY DIFFERENT random
    # value digit keys at 16..19 tagged v=5.0, AND LOWER raw salience 4.2 < 6.0!)
    k3 = torch.randn(B, H, C, D)
    v3 = torch.zeros(B, H, C, D)
    s3 = torch.full((B, H, C), 0.5)
    k3[:, :, 12:16, rot_dim:] = key_nope + 0.03 * torch.randn_like(key_nope)
    v3[:, :, 12:20, :] = 5.0  # Tag v5 span values = 5.0
    s3[:, :, 12:16] = 4.2     # Lower raw salience than v1's 6.0!
    k_sal3, v_sal3 = bank.fold_evicted(k3, v3, s3)

    assert bank.overwrites_triggered == 1, f"Expected 1 atomic key-triggered overwrite, got {bank.overwrites_triggered}"
    assert not (v_sal3[:, :, :, 0] == 1.0).any(), "Stale v1 span (including stale digits) MUST be evicted!"
    assert (v_sal3[:, :, :, 0] == 5.0).any(), "Fresh v5 span MUST replace v1!"
    assert (v_sal3[:, :, :, 0] == 2.0).any(), "Unrelated distinct fact (entity B) MUST remain intact!"
    # Strict O(1) capacity invariant
    assert int(k_sal3.shape[-2]) <= bank.m_sal
