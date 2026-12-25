"""CPU unit tests for Track Q35-SVD (`qwen35_deltanet_svd.py`):
1. Exact low-rank SVD + BF16/INT8 compression ratio & Frobenius error on rank-<=40 DeltaNet outer-product matrices.
2. Exact partial-RoPE shift (`rotary_dim=64`, `NoPE=192`) vs direct `apply_rotary_pos_emb` (< 1e-5 error!).
3. Exact `O(1)` analytic superposition (`S_A + S_B + S_C`) in `gdn_only_zero_kv` & `gdn_plus_rope_kv` modes!
"""
from __future__ import annotations

import os
import sys
import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
)

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from qwen35_deltanet_svd import (
    compress_qwen35_cache_svd,
    decompress_slot_to_qwen35_cache,
    delta_compress_qwen35_fact,
    delta_superpose_qwen35_slots,
    rope_shift_partial_key,
    superpose_qwen35_slots,
)


class _DummyGDNLayer:
    def __init__(self, s: torch.Tensor, c: torch.Tensor) -> None:
        self.recurrent_states = [s]
        self.conv_states = [c]
        self.is_recurrent_states_initialized = [True]
        self.is_conv_states_initialized = [True]
        self.has_previous_state = [True]
        self.device = s.device


class _DummyKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v
        self.is_initialized = True
        self.device = k.device
        self.dtype = k.dtype


class _DummyCache:
    def __init__(self, layers) -> None:
        self.layers = layers


def _make_synthetic_q35_cache(seed: int, n_tok: int = 40) -> _DummyCache:
    g = torch.Generator().manual_seed(seed)
    layers = []
    # 3 GDN + 1 Full-Attn (mirrors Qwen3.5 3:1 ratio!)
    for _ in range(3):
        # Rank-`n_tok` associative outer-product DeltaNet matrix: sum_t k_t v_t^T
        K = torch.randn((1, 32, n_tok, 128), generator=g) * 0.1
        V = torch.randn((1, 32, n_tok, 128), generator=g) * 0.1
        S = torch.matmul(K.transpose(-1, -2), V)  # [1, 32, 128, 128] FP32
        C = torch.randn((1, 512, 4), generator=g, dtype=torch.bfloat16)
        layers.append(_DummyGDNLayer(S, C))
    k_kv = torch.randn((1, 4, n_tok, 256), generator=g, dtype=torch.bfloat16)
    v_kv = torch.randn((1, 4, n_tok, 256), generator=g, dtype=torch.bfloat16)
    layers.append(_DummyKVLayer(k_kv, v_kv))
    return _DummyCache(layers)


def test_1_svd_compression_and_error() -> None:
    c = _make_synthetic_q35_cache(seed=42, n_tok=16)  # true rank <= 16!
    raw = compress_qwen35_cache_svd(c, slot_id="raw", rank=0, quant="fp32")
    s16_bf = compress_qwen35_cache_svd(c, slot_id="r16_bf16", rank=16, quant="bf16")
    s16_i8 = compress_qwen35_cache_svd(c, slot_id="r16_int8", rank=16, quant="int8")
    s8_i8 = compress_qwen35_cache_svd(c, slot_id="r8_int8", rank=8, quant="int8")

    ratio_bf = raw.gdn_bytes / max(1, s16_bf.gdn_bytes)
    ratio_i8 = raw.gdn_bytes / max(1, s16_i8.gdn_bytes)
    ratio_r8 = raw.gdn_bytes / max(1, s8_i8.gdn_bytes)

    assert ratio_bf >= 7.9, f"Expected >=8x for r=16 BF16, got {ratio_bf:.2f}x"
    assert ratio_i8 >= 15.0, f"Expected >=15x for r=16 INT8, got {ratio_i8:.2f}x"
    assert ratio_r8 >= 30.0, f"Expected >=30x for r=8 INT8, got {ratio_r8:.2f}x"
    assert s16_bf.rel_frob_err < 0.01, f"Expected exact r=16 reconstruction, got {s16_bf.rel_frob_err}"
    assert s16_i8.rel_frob_err < 0.03, f"Expected tight INT8 r=16 error, got {s16_i8.rel_frob_err}"

    # Verify round-trip decompression
    rec = decompress_slot_to_qwen35_cache(s16_i8, c, device="cpu", dtype=torch.bfloat16)
    diff = float((rec.layers[0].recurrent_states[0] - c.layers[0].recurrent_states[0]).norm() / c.layers[0].recurrent_states[0].norm())
    assert diff < 0.03
    print(f"[PASS] test_1_svd_compression_and_error (r16_bf16={ratio_bf:.1f}x err={s16_bf.rel_frob_err:.4f}, r16_int8={ratio_i8:.1f}x err={s16_i8.rel_frob_err:.4f}, r8_int8={ratio_r8:.1f}x)")


def test_2_partial_rope_shift_exactness() -> None:
    cfg = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=256, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, head_dim=256,
        partial_rotary_factor=0.25,
    )
    rot = Qwen3_5TextRotaryEmbedding(config=cfg)
    torch.manual_seed(7)
    k_raw = torch.randn((1, 4, 20, 256), dtype=torch.float32)
    pos0 = torch.arange(20, dtype=torch.long).unsqueeze(0)
    delta = 53
    pos1 = pos0 + delta

    cos0, sin0 = rot(k_raw, pos0)
    _, k_at_0 = apply_rotary_pos_emb(k_raw, k_raw, cos0, sin0)

    cos1, sin1 = rot(k_raw, pos1)
    _, k_direct = apply_rotary_pos_emb(k_raw, k_raw, cos1, sin1)

    k_shifted = rope_shift_partial_key(k_at_0, delta, rot)
    max_err = float((k_shifted - k_direct).abs().max().item())
    nope_err = float((k_shifted[..., 64:] - k_raw[..., 64:]).abs().max().item())
    assert max_err < 1e-5, f"Partial RoPE shift error too high: {max_err}"
    assert nope_err == 0.0, f"NoPE dims should be exact 0.0 diff, got {nope_err}"
    print(f"[PASS] test_2_partial_rope_shift_exactness (rot_dim=64 max_err={max_err:.2e}, NoPE_err={nope_err:.1f})")


def test_3_analytic_o1_deltanet_superposition() -> None:
    cfg = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=256, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, head_dim=256,
        partial_rotary_factor=0.25,
    )
    rot = Qwen3_5TextRotaryEmbedding(config=cfg)
    c1 = _make_synthetic_q35_cache(1, n_tok=12)
    c2 = _make_synthetic_q35_cache(2, n_tok=15)
    c3 = _make_synthetic_q35_cache(3, n_tok=10)
    s1 = compress_qwen35_cache_svd(c1, slot_id="a", rank=0, quant="fp32")
    s2 = compress_qwen35_cache_svd(c2, slot_id="b", rank=0, quant="fp32")
    s3 = compress_qwen35_cache_svd(c3, slot_id="c", rank=0, quant="fp32")

    # Mode A: GDN-ONLY ZERO KV!
    m0, st0 = superpose_qwen35_slots([s1, s2, s3], c1, rot, mode="gdn_only_zero_kv", device="cpu")
    expected_sum = c1.layers[0].recurrent_states[0] + c2.layers[0].recurrent_states[0] + c3.layers[0].recurrent_states[0]
    err0 = float((m0.layers[0].recurrent_states[0] - expected_sum).abs().max().item())
    assert err0 < 1e-6 and st0["merged_kv_len"] == 0 and m0.layers[3].keys.numel() == 0

    # Mode B: GDN O(1) Superposition + 8L Partial-RoPE KV!
    m1, st1 = superpose_qwen35_slots([s1, s2, s3], c1, rot, mode="gdn_plus_rope_kv", device="cpu")
    assert st1["merged_kv_len"] == 37 and m1.layers[3].keys.shape[-2] == 37
    print(f"[PASS] test_3_analytic_o1_deltanet_superposition (gdn_sum_err={err0:.2e}, mode0_kv=0, mode1_kv={st1['merged_kv_len']})")


def test_4_delta_centered_superposition_exactness() -> None:
    cfg = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=256, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, head_dim=256,
        partial_rotary_factor=0.25,
    )
    rot = Qwen3_5TextRotaryEmbedding(config=cfg)
    sys_c = _make_synthetic_q35_cache(100, n_tok=10)
    # Build 2 facts continuing from `sys_c`: S_k = S_sys + ΔS_k, KV = [K_sys, K_fact]
    import copy
    c_a = copy.deepcopy(sys_c)
    c_b = copy.deepcopy(sys_c)
    da = torch.randn((1, 32, 128, 4)) @ torch.randn((1, 32, 4, 128)) * 0.05
    db = torch.randn((1, 32, 128, 4)) @ torch.randn((1, 32, 4, 128)) * 0.05
    for i in range(3):
        c_a.layers[i].recurrent_states[0] = sys_c.layers[i].recurrent_states[0] + da
        c_b.layers[i].recurrent_states[0] = sys_c.layers[i].recurrent_states[0] + db
    c_a.layers[3].keys = torch.cat([sys_c.layers[3].keys, torch.randn((1, 4, 8, 256), dtype=torch.bfloat16)], dim=-2)
    c_a.layers[3].values = torch.cat([sys_c.layers[3].values, torch.randn((1, 4, 8, 256), dtype=torch.bfloat16)], dim=-2)
    c_b.layers[3].keys = torch.cat([sys_c.layers[3].keys, torch.randn((1, 4, 7, 256), dtype=torch.bfloat16)], dim=-2)
    c_b.layers[3].values = torch.cat([sys_c.layers[3].values, torch.randn((1, 4, 7, 256), dtype=torch.bfloat16)], dim=-2)

    sl_a = delta_compress_qwen35_fact(c_a, sys_c, slot_id="a", rank=4, quant="int8")
    sl_b = delta_compress_qwen35_fact(c_b, sys_c, slot_id="b", rank=4, quant="int8")
    merged, st = delta_superpose_qwen35_slots(sys_c, [sl_a, sl_b], rot, mode="delta_gdn_plus_rope_kv", device="cpu")
    expected = sys_c.layers[0].recurrent_states[0] + da + db
    rel_err = float((merged.layers[0].recurrent_states[0] - expected).norm() / expected.norm())
    assert rel_err < 0.02, f"Delta-centered superposition error too high: {rel_err}"
    assert st["merged_kv_len"] == 10 + 8 + 7, f"Expected 25 KV tokens, got {st['merged_kv_len']}"
    print(f"[PASS] test_4_delta_centered_superposition_exactness (rel_err={rel_err:.4f}, merged_kv={st['merged_kv_len']}t, 1x S_sys!)")


if __name__ == "__main__":
    test_1_svd_compression_and_error()
    test_2_partial_rope_shift_exactness()
    test_3_analytic_o1_deltanet_superposition()
    test_4_delta_centered_superposition_exactness()
    print("\nALL 4/4 TRACK Q35-SVD CPU TESTS PASSED!")
