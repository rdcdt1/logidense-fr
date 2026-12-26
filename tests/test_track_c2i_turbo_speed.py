"""100% CPU Unit Tests for Stage D-8 (`Track C-2i`: Turbo Compression & Decompression Speed)
(`tests/test_track_c2i_turbo_speed.py`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, zero GPU/CUDA calls!):
  1. `TopKFastGPUCDF` (`K = 1024, V = 248,320, B = 32` & `B = 64`):
     - Exact bit-exact encode/decode for BOTH in-top-K symbols AND rare out-of-top-K escape symbols
       (including boundary tokens `0` and `V - 1`)
     - Exact coding overhead `< 0.5%` on realistic Zipf LLM logits
     - `> 5x` faster CPU CDF speed than full-248k CDF (`probs_to_cdf` AND `FastVectorizedCDF` CDF stage!)
     - Out-of-top-K Suffix/LZ77 candidate promotion into tiny `K + 2` table (zero escape, bit-exact!)
     - Verifies `B = 64` Python/RangeDecoder overhead `< 2.0 ms/step` (`> 30,000 tok/s` CPU ceiling)
  2. Full `TurboBatchedQwen35Codec` end-to-end `SHA256 == EXACT` round-trip on Mock Tiny LM at
     `B = 8, 16, 32, 64` (including non-divisible lengths `L = 259`, `L < B`, `top_k = 16` forcing
     genuine escapes, `top_k = 0` Full-V ref, with & without `CausalSuffixMatchMixer` & prefix!)
  3. Batched-Prefill encoder (`measure_turbo_batched_prefill_speed`) + Logic-Only physically sliced
     MLPs (`keep = 0.75, 0.50, 0.25`) round-trip & clean restore on CPU Mock SwiGLU CausalLM!
  4. `.q35t` binary container pack/unpack round-trip (`B = 8..96`) & corruption rejection tests.
  5. `py_compile` & `eval_track_c2i_turbo_speed.py --help` smoke test.
"""
from __future__ import annotations

import hashlib
import math
import os
import py_compile
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from qwen35_fast_batched_decompressor import FastRangeDecoder, FastVectorizedCDF  # noqa: E402
from qwen35_logic_only_pruner import LogicOnlyMLPPruner  # noqa: E402
from qwen35_o1_neural_compressor import DEFAULT_TOTAL_FREQ, RangeEncoder, probs_to_cdf  # noqa: E402
from qwen35_turbo_codec import (  # noqa: E402
    FLAG_T_LOGIC_PRUNED,
    FLAG_T_SHARED_PREFIX,
    FLAG_T_SUFFIX_MIXER,
    FLAG_T_SYMMETRIC_CG,
    FLAG_T_TOPK_CDF,
    TopKFastGPUCDF,
    TurboBatchedQwen35Codec,
    TurboCodecConfig,
    apply_physically_sliced_logic_mlps,
    compress_tokens_turbo,
    decompress_tokens_turbo,
    measure_turbo_batched_prefill_speed,
    pack_q35t_container,
    restore_physically_sliced_logic_mlps,
    unpack_q35t_container,
)


# ---------------------------------------------------------------------------
# Tiny CPU Mock SwiGLU CausalLM (supports arbitrary B = 1..96 & LogicOnlyMLPPruner!)
# ---------------------------------------------------------------------------


class _MockKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v


class _MockCache:
    def __init__(self, layers: list[_MockKVLayer]) -> None:
        self.layers = layers

    def get_seq_length(self) -> int:
        return int(self.layers[0].keys.shape[-2]) if self.layers else 0


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.hidden_size = d_model
        self.intermediate_size = d_ff
        self.act_fn = F.silu
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _MockDecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.H = num_heads
        self.D = d_model // num_heads
        self.d_model = d_model
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = _MockSwiGLUMLP(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        past_layer: _MockKVLayer | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, _MockKVLayer | None]:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.H, self.D).transpose(1, 2)
        k_new = self.wk(x).view(B, T, self.H, self.D).transpose(1, 2)
        v_new = self.wv(x).view(B, T, self.H, self.D).transpose(1, 2)
        if past_layer is not None:
            k_all = torch.cat([past_layer.keys, k_new], dim=-2)
            v_all = torch.cat([past_layer.values, v_new], dim=-2)
            past_layer.keys = k_all
            past_layer.values = v_all
            out_layer = past_layer
        else:
            k_all, v_all = k_new, v_new
            out_layer = _MockKVLayer(k_all, v_all) if use_cache else None

        S = int(k_all.shape[-2])
        past_len = S - T
        scores = torch.matmul(q, k_all.transpose(-1, -2)) / math.sqrt(self.D)
        q_idx = torch.arange(T, device=x.device).view(T, 1)
        k_idx = torch.arange(S, device=x.device).view(1, S)
        causal = k_idx <= (past_len + q_idx)
        scores = scores.masked_fill(~causal.view(1, 1, T, S), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).reshape(B, T, self.d_model)
        h = self.norm1(x + ctx)
        h = self.norm2(h + self.mlp(h))
        return h, out_layer


class _TinySwiGLUBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, num_heads: int = 2, d_ff: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(1024, d_model)
        self.layers = nn.ModuleList([_MockDecoderLayer(d_model, num_heads, d_ff) for _ in range(n_layers)])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: _MockCache | None = None,
        use_cache: bool = True,
    ) -> Any:
        B, T = input_ids.shape
        if position_ids is None:
            past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(past_len, past_len + T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        h = self.emb(input_ids) + self.pos_emb(position_ids.clamp(max=1023))
        new_layers: list[_MockKVLayer] = []
        for idx, lyr in enumerate(self.layers):
            past_l = past_key_values.layers[idx] if (past_key_values is not None and idx < len(past_key_values.layers)) else None
            h, out_l = lyr(h, past_layer=past_l, use_cache=use_cache)
            if out_l is not None:
                new_layers.append(out_l)
        cache_out = past_key_values if (past_key_values is not None and use_cache) else (_MockCache(new_layers) if use_cache else None)
        return SimpleNamespace(last_hidden_state=h, past_key_values=cache_out)


class _TinySwiGLUCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, num_heads: int = 2, d_ff: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, hidden_size=d_model, intermediate_size=d_ff, num_hidden_layers=n_layers)
        self.model = _TinySwiGLUBackbone(vocab_size=vocab_size, d_model=d_model, num_heads=num_heads, d_ff=d_ff, n_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: _MockCache | None = None,
        use_cache: bool = True,
        logits_to_keep: int | None = None,
    ) -> Any:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(out.last_hidden_state)
        if logits_to_keep == 1:
            logits = logits[:, -1:, :]
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


# ---------------------------------------------------------------------------
# Test 1: TopKFastGPUCDF (K=1024, V=248,320, B=32 & B=64): Bit-Exact, Overhead < 0.5%, > 5x Speedup!
# ---------------------------------------------------------------------------


def test_1_topk_fast_gpu_cdf_exactness_overhead_speed_and_suffix_boost() -> None:
    B, V, K = 32, 248320, 1024
    g = torch.Generator().manual_seed(202608)

    # Construct realistic Zipf LLM logits (V=248,320; top-1024 captures >99.85% probability mass!)
    ranks = torch.arange(1, V + 1, dtype=torch.float32)
    # Zipf exponent alpha=1.90 matches real Qwen3.5-4B ~2.2-2.7 bits/tok entropy & ~0.12% tail mass beyond K=1024
    base_zipf_logits = -1.90 * torch.log(ranks)
    # Permute per row so top-K indices differ across every stream b in [0, B)
    z = torch.empty((B, V), dtype=torch.float32)
    for b in range(B):
        shift = (b * 7919) % V
        z[b] = torch.roll(base_zipf_logits, shifts=shift)
    z.add_(torch.randn((B, V), generator=g, dtype=torch.float32) * 0.15)

    tk = TopKFastGPUCDF(vocab_size=V, top_k=K, total_freq=DEFAULT_TOTAL_FREQ)
    cdf, tbl_idx = tk.build_cdf(z)

    # 1. Exact structural invariants: 242x smaller CDF!
    assert cdf.shape == (B, K + 2), f"Expected {(B, K + 2)}, got {tuple(cdf.shape)}"
    assert tbl_idx.shape == (B, K)
    assert cdf.dtype == torch.int32
    assert bool((cdf[:, 0] == 0).all().item())
    assert bool((cdf[:, -1] == DEFAULT_TOTAL_FREQ).all().item())
    diffs = cdf[:, 1:] - cdf[:, :-1]
    assert int(diffs.min().item()) >= 1, f"Non-monotonic CDF! min_diff={diffs.min().item()}"

    # 2. Exact coding overhead < 0.5% vs true FP64 Shannon entropy across V = 248,320!
    p_true = torch.softmax(z.double(), dim=-1)  # [B, V]
    H_shannon = float(-(p_true * torch.log2(p_true.clamp(min=1e-30))).sum(dim=-1).mean().item())

    # Exact expected coded bits under TopKFastGPUCDF (in-top-K: -log2(q_r), tail: -log2(q_esc) + log2(V))
    q_table = diffs.double() / float(DEFAULT_TOTAL_FREQ)  # [B, K + 1]
    p_in_topk = p_true.gather(-1, tbl_idx)                # [B, K]
    p_tail_true = (1.0 - p_in_topk.sum(dim=-1)).clamp(min=0.0)
    H_topk_bits = (
        -(p_in_topk * torch.log2(q_table[:, :K])).sum(dim=-1)
        + p_tail_true * (-torch.log2(q_table[:, K]) + math.log2(float(V)))
    ).mean().item()
    overhead_pct = 100.0 * (H_topk_bits - H_shannon) / max(1e-9, H_shannon)
    assert overhead_pct < 0.5, (
        f"TopKFastGPUCDF overhead {overhead_pct:.4f}% >= 0.5%! "
        f"(H_shannon={H_shannon:.4f} b/tok, H_topk={H_topk_bits:.4f} b/tok)"
    )

    # 3. Exact bit-exact encode/decode for BOTH in-top-K AND rare out-of-top-K escape symbols!
    # Pick explicit mix: rank 0, rank 17, rank K-1, AND guaranteed out-of-top-K tokens (including 0 and V-1)!
    step1_syms: list[int] = []
    step2_syms: list[int] = []
    expected_esc_1: list[bool] = []
    for b in range(B):
        top_set = set(tbl_idx[b].tolist())
        if b % 4 == 0:
            # Force escape with boundary / rare token IDs!
            cand = 0 if (b == 0 and 0 not in top_set) else (V - 1 if (b == 4 and (V - 1) not in top_set) else 123456 + b)
            while cand in top_set:
                cand = (cand + 137) % V
            step1_syms.append(cand)
            expected_esc_1.append(True)
        elif b % 4 == 1:
            step1_syms.append(int(tbl_idx[b, 0].item()))
            expected_esc_1.append(False)
        elif b % 4 == 2:
            step1_syms.append(int(tbl_idx[b, K - 1].item()))
            expected_esc_1.append(False)
        else:
            step1_syms.append(int(tbl_idx[b, 17].item()))
            expected_esc_1.append(False)
        # Step 2: opposite pattern
        step2_syms.append(int(tbl_idx[b, (b * 31) % K].item()))

    encs = [RangeEncoder() for _ in range(B)]
    active_all = [True] * B
    cdf_snap = cdf.clone()
    _, esc1 = tk.encode_batch(encs, step1_syms, active_all, cdf_snap, tbl_idx, vocab_size=V)
    _, esc2 = tk.encode_batch(encs, step2_syms, active_all, cdf_snap, tbl_idx, vocab_size=V)
    assert esc1 == expected_esc_1, f"Escape flags mismatch: {esc1} vs {expected_esc_1}"
    assert any(esc1) and not all(esc1), "Test must exercise BOTH in-top-K and escape paths!"
    assert not any(esc2)
    pays = [e.finish() for e in encs]

    decs = [FastRangeDecoder(p) for p in pays]
    dec1, _, dec_esc1 = tk.decode_batch(decs, active_all, cdf_snap, tbl_idx, vocab_size=V)
    dec2, _, dec_esc2 = tk.decode_batch(decs, active_all, cdf_snap, tbl_idx, vocab_size=V)
    assert dec1 == step1_syms, "Step 1 decode mismatch (mixed in-top-K + escape)!"
    assert dec2 == step2_syms, "Step 2 decode mismatch!"
    assert dec_esc1 == esc1 and dec_esc2 == esc2

    # 4. Suffix/LZ77 promotion of an OUT-OF-TOP-K candidate into tiny K+2 table -> ZERO escape & bit-exact!
    rare_cands: list[int] = []
    queries: list[tuple[int | None, int, int, float]] = []
    for b in range(B):
        top_set = set(tbl_idx[b].tolist())
        rc = 200000 + b
        while rc in top_set:
            rc = (rc + 1) % V
        rare_cands.append(rc)
        queries.append((6, rc, int(tbl_idx[b, 0].item()), 0.80))

    cdf_s, tbl_s = tk.build_cdf(z, suffix_queries=queries)
    assert cdf_s.shape == (B, K + 4) and tbl_s.shape == (B, K + 2)
    encs_s = [RangeEncoder() for _ in range(B)]
    _, esc_s = tk.encode_batch(encs_s, rare_cands, active_all, cdf_s, tbl_s, vocab_size=V)
    assert not any(esc_s), "Out-of-top-K Suffix/LZ77 candidates must be promoted with ZERO escapes!"
    decs_s = [FastRangeDecoder(e.finish()) for e in encs_s]
    got_s, _, dec_esc_s = tk.decode_batch(decs_s, active_all, cdf_s, tbl_s, vocab_size=V)
    assert got_s == rare_cands and not any(dec_esc_s)

    # 5. Speed Verification (> 5x faster CPU CDF speed than full-248k CDF!)
    # (a) Full-248k reference probs_to_cdf (B=32) vs TopKFastGPUCDF.build_cdf (B=32)
    t0 = time.perf_counter()
    for b in range(B):
        _ = probs_to_cdf(z[b], is_logits=True, total_freq=DEFAULT_TOTAL_FREQ)
    ref_probs_cdf_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(2):
        _ = tk.build_cdf(z)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = tk.build_cdf(z)
    topk_full_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    speedup_vs_ref = ref_probs_cdf_ms / max(1e-6, topk_full_ms)
    assert speedup_vs_ref > 5.0, (
        f"Expected TopKFastGPUCDF.build_cdf > 5x faster than full-248k probs_to_cdf, got {speedup_vs_ref:.2f}x "
        f"({ref_probs_cdf_ms:.2f} ms vs {topk_full_ms:.2f} ms)"
    )

    # (b) FastVectorizedCDF (full-248k build + searchsorted) vs TopKFastGPUCDF (tiny CDF build + searchsorted)
    fcdf = FastVectorizedCDF(total_freq=DEFAULT_TOTAL_FREQ)
    for _ in range(2):
        _ = fcdf.build_cdf(z, is_logits=True)
    t0 = time.perf_counter()
    for _ in range(10):
        c_full = fcdf.build_cdf(z, is_logits=True)
        q_s = torch.full((B, 1), DEFAULT_TOTAL_FREQ // 2, dtype=torch.int32)
        _ = torch.searchsorted(c_full, q_s, right=True)
    full_vec_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    tv, ti, lz, _ = tk.extract_topk(z)
    for _ in range(5):
        _ = tk.build_cdf_from_topk(tv, ti, lz, vocab_size=V)
    t0 = time.perf_counter()
    for _ in range(50):
        c_tk, _ = tk.build_cdf_from_topk(tv, ti, lz, vocab_size=V)
        q_s = torch.full((B, 1), DEFAULT_TOTAL_FREQ // 2, dtype=torch.int32)
        _ = torch.searchsorted(c_tk, q_s, right=True)
    tiny_cdf_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    speedup_cdf_stage = full_vec_ms / max(1e-6, tiny_cdf_ms)
    assert speedup_cdf_stage > 5.0, (
        f"Expected tiny K=1024 CDF+searchsorted > 5x faster than full-248k FastVectorizedCDF, "
        f"got {speedup_cdf_stage:.2f}x ({full_vec_ms:.2f} ms vs {tiny_cdf_ms:.3f} ms)"
    )

    # (c) B=64 decode_batch Python overhead check (< 2.0 ms/step -> >30,000 tok/s CPU ceiling!)
    B64 = 64
    cdf64 = cdf_snap.repeat(2, 1)
    tbl64 = tbl_idx.repeat(2, 1)
    encs64 = [RangeEncoder() for _ in range(B64)]
    syms64 = [int(tbl64[b, b % 32].item()) for b in range(B64)]
    act64 = [True] * B64
    for _ in range(40):
        tk.encode_batch(encs64, syms64, act64, cdf64, tbl64, vocab_size=V)
    decs64 = [FastRangeDecoder(e.finish()) for e in encs64]
    t0 = time.perf_counter()
    for _ in range(40):
        got64, _, _ = tk.decode_batch(decs64, act64, cdf64, tbl64, vocab_size=V)
    dec64_ms = (time.perf_counter() - t0) * 1000.0 / 40.0
    assert got64 == syms64
    assert dec64_ms < 2.0, f"B=64 decode_batch too slow: {dec64_ms:.3f} ms/step >= 2.0 ms!"

    print(
        f"[Test1 OK] overhead={overhead_pct:.4f}% (<0.5%) | "
        f"speedup_vs_ref248k={speedup_vs_ref:.1f}x | speedup_cdf_stage={speedup_cdf_stage:.1f}x "
        f"({full_vec_ms:.2f}ms -> {tiny_cdf_ms:.3f}ms) | B=64 decode_batch={dec64_ms:.3f}ms/step",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Test 2: Full TurboBatchedQwen35Codec End-to-End SHA256 == EXACT (B = 8, 16, 32, 64!)
# ---------------------------------------------------------------------------


def test_2_turbo_codec_end_to_end_sha256_b8_b16_b32_b64() -> None:
    torch.manual_seed(2026082)
    model = _TinySwiGLUCausalLM(vocab_size=128, d_model=32, num_heads=2, d_ff=64, n_layers=2).eval()

    raw_text = (
        '{"svc":"billing","op":"charge","amt":1024,"ok":true,"node":"eu-west-1"}\n'
        '{"svc":"billing","op":"charge","amt":2048,"ok":true,"node":"eu-west-1"}\n'
        '{"svc":"billing","op":"refund","amt":512,"ok":false,"node":"us-east-2"}\n'
        '{"svc":"billing","op":"charge","amt":4096,"ok":true,"node":"eu-west-1"}\n'
    )
    orig_bytes = raw_text.encode("ascii")[:259]  # Indivisible by 8, 16, 32, and 64!
    orig_tokens = list(orig_bytes)
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    configs = [
        # Full-V reference at B=8
        ("b8_full_v", TurboCodecConfig(n_streams=8, top_k=0, prefix_len=0, use_cudagraph=False, use_suffix_mixer=False)),
        # TopK=16 on V=128 forces genuine out-of-top-K escapes!
        ("b8_topk16", TurboCodecConfig(n_streams=8, top_k=16, prefix_len=0, use_cudagraph=False, use_suffix_mixer=False)),
        ("b16_topk16", TurboCodecConfig(n_streams=16, top_k=16, prefix_len=0, use_cudagraph=False, use_suffix_mixer=False)),
        ("b32_topk16", TurboCodecConfig(n_streams=32, top_k=16, prefix_len=0, use_cudagraph=False, use_suffix_mixer=False)),
        ("b64_topk16", TurboCodecConfig(n_streams=64, top_k=16, prefix_len=0, use_cudagraph=False, use_suffix_mixer=False)),
        # Suffix/LZ77 + CausalTemp + Shared Prefix P=32!
        ("b16_topk16_suffix", TurboCodecConfig(n_streams=16, top_k=16, prefix_len=32, use_cudagraph=False, use_suffix_mixer=True, use_causal_temp=True)),
        ("b32_topk16_suffix", TurboCodecConfig(n_streams=32, top_k=16, prefix_len=0, use_cudagraph=False, use_suffix_mixer=True, use_causal_temp=False)),
        ("b64_topk16_suffix", TurboCodecConfig(n_streams=64, top_k=16, prefix_len=0, use_cudagraph=False, use_suffix_mixer=True, use_causal_temp=False)),
    ]

    saw_escape = False
    for label, cfg in configs:
        codec = TurboBatchedQwen35Codec(model, cfg=cfg)
        bs, enc_stats = codec.compress_tokens(orig_tokens, raw_bytes_len=len(orig_bytes))
        dec_tokens, dec_stats = codec.decompress_tokens(bs, raw_bytes_len=len(orig_bytes))
        dec_bytes = bytes(dec_tokens)
        dec_sha = hashlib.sha256(dec_bytes).hexdigest()
        assert dec_tokens == orig_tokens, f"{label}: token mismatch!"
        assert dec_sha == orig_sha, f"{label}: SHA-256 mismatch!"
        assert enc_stats["escape_count"] == dec_stats["escape_count"]
        if cfg.top_k > 0 and enc_stats["escape_count"] > 0:
            saw_escape = True

    assert saw_escape, "Expected top_k=16 on V=128 mock LM to exercise genuine escape symbols!"

    # Edge cases: L < B (17 tokens across B=64 streams!) and L == 0
    for short_toks in ([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 5, 15, 25, 35, 45], []):
        cfg_s = TurboCodecConfig(n_streams=64, top_k=16, prefix_len=0, use_cudagraph=False, use_suffix_mixer=True)
        bs, _ = compress_tokens_turbo(model, short_toks, cfg_s)
        dec, _ = decompress_tokens_turbo(model, bs, use_cudagraph=False)
        assert dec == short_toks, f"Edge case failed for len={len(short_toks)}"


# ---------------------------------------------------------------------------
# Test 3: Batched Prefill Speed Helper + Logic-Only Sliced MLPs (keep=0.75/0.50/0.25) Round-Trip!
# ---------------------------------------------------------------------------


def test_3_batched_prefill_and_logic_only_sliced_mlps_roundtrip() -> None:
    torch.manual_seed(2026083)
    model = _TinySwiGLUCausalLM(vocab_size=128, d_model=32, num_heads=2, d_ff=64, n_layers=2).eval()
    tokens = [int((i * 7 + (i // 4) * 3) % 128) for i in range(256)]

    # 3A: measure_turbo_batched_prefill_speed on CPU mock LM
    pf = measure_turbo_batched_prefill_speed(
        model,
        tokens,
        raw_bytes_len=len(tokens),
        batch_sizes=(1, 4, 8),
        chunk_len=32,
        top_k=16,
        lm_head_slice=16,
        include_topk_cdf=True,
    )
    for b_p in (1, 4, 8):
        arm = pf["arms"][f"b{b_p}_chunk32"]
        assert arm["status"] == "ok"
        assert arm["tokens_per_forward"] == b_p * 32
        assert arm["encode_tok_s"] > 0.0 and arm["forward_only_tok_s"] > 0.0

    # 3B: LogicOnlyMLPPruner + apply_physically_sliced_logic_mlps (0.75, 0.50, 0.25) + B=16 round-trip!
    pruner = LogicOnlyMLPPruner(model)
    cstats = pruner.calibrate(tokens, chunk_size=64, max_ridge_samples=128)
    assert cstats["num_layers"] == 2

    orig_w0 = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    for keep in (0.75, 0.50, 0.25):
        swap_info, restore_recs = apply_physically_sliced_logic_mlps(
            pruner,
            keep_ratio=keep,
            repair_mode="ridge_repaired",
            weight_format="auto",
            quantize_marlin_if_cuda=False,
        )
        try:
            expected_k = int(round(keep * 64))
            assert swap_info["d_ff_kept"] == expected_k
            assert model.model.layers[0].mlp.intermediate_size == expected_k
            assert model.model.layers[0].mlp.down_proj.weight.shape == (32, expected_k)

            cfg = TurboCodecConfig(
                n_streams=16, top_k=16, prefix_len=0, use_cudagraph=False, use_suffix_mixer=True, logic_pruned=True
            )
            bs, _ = compress_tokens_turbo(model, tokens[:195], cfg, raw_bytes_len=195)
            dec, _ = decompress_tokens_turbo(model, bs, use_cudagraph=False, raw_bytes_len=195)
            assert dec == tokens[:195], f"SHA256 mismatch with keep={keep} physically sliced MLP!"
        finally:
            restore_physically_sliced_logic_mlps(pruner, restore_recs)

    # Confirm exact restoration of original unpruned MLPs!
    assert model.model.layers[0].mlp.intermediate_size == 64
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, orig_w0)


# ---------------------------------------------------------------------------
# Test 4: `.q35t` Container Pack/Unpack Round-Trip & Corruption Validation
# ---------------------------------------------------------------------------


def test_4_q35t_container_pack_unpack_and_validation() -> None:
    for B in (8, 16, 32, 64, 96):
        slens = [512 + (1 if b < 7 else 0) for b in range(B)]
        spays = [bytes([(b * 13 + j) & 0xFF for j in range(16 + (b % 5))]) for b in range(B)]
        pref = b"\xAA\xBB\xCC\xDD"
        total_toks = 128 + sum(slens)
        flags = FLAG_T_SYMMETRIC_CG | FLAG_T_TOPK_CDF | FLAG_T_SUFFIX_MIXER | FLAG_T_SHARED_PREFIX | FLAG_T_LOGIC_PRUNED

        blob = pack_q35t_container(
            flags=flags,
            freq_bits=28,
            n_streams=B,
            top_k=1024,
            vocab_size=248320,
            total_tokens=total_toks,
            prefix_tokens=128,
            bos_token_id=151643,
            temp_update_every=64,
            stream_token_lens=slens,
            prefix_payload=pref,
            stream_payloads=spays,
        )
        c = unpack_q35t_container(blob)
        assert c.version == 1
        assert c.flags == flags
        assert c.freq_bits == 28
        assert c.n_streams == B
        assert c.top_k == 1024
        assert c.vocab_size == 248320
        assert c.total_tokens == total_toks
        assert c.prefix_tokens == 128
        assert c.bos_token_id == 151643
        assert c.stream_token_lens == slens
        assert c.prefix_payload == pref
        assert c.stream_payloads == spays
        assert c.total_bytes == len(blob)

    # Corruption checks: bad magic, truncated buffer, mismatched lengths
    try:
        unpack_q35t_container(b"XXXX" + blob[4:])
        raise AssertionError("Expected ValueError on bad magic")
    except ValueError:
        pass

    try:
        unpack_q35t_container(blob[:-3])
        raise AssertionError("Expected ValueError on truncated payload")
    except ValueError:
        pass

    try:
        pack_q35t_container(
            flags=0, freq_bits=28, n_streams=4, top_k=1024, vocab_size=128,
            total_tokens=999, prefix_tokens=0, bos_token_id=0, temp_update_every=64,
            stream_token_lens=[10, 10, 10, 10], prefix_payload=b"", stream_payloads=[b"a"] * 4,
        )
        raise AssertionError("Expected ValueError on mismatched token sum")
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Test 5: py_compile & CLI --help Smoke Check (CPU-only!)
# ---------------------------------------------------------------------------


def test_5_py_compile_and_cli_help() -> None:
    files = [
        os.path.join(ROOT, "qwen35_turbo_codec.py"),
        os.path.join(ROOT, "eval_track_c2i_turbo_speed.py"),
        os.path.join(ROOT, "tests", "test_track_c2i_turbo_speed.py"),
    ]
    for fp in files:
        py_compile.compile(fp, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run(
        [sys.executable, os.path.join(ROOT, "eval_track_c2i_turbo_speed.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert res.returncode == 0, f"--help failed: {res.stderr}"
    assert "--only" in res.stdout and "--top-k" in res.stdout and "--logic-keeps" in res.stdout
