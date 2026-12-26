"""100% CPU Unit Tests for Track C-2e (Practical 6-8x Faster Bit-Exact Lossless LLM Decompression)
(`tests/test_track_c2e_fast_decompression.py`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, zero GPU/CUDA calls!):
  1. `FastVectorizedCDF` exactness & speed test on `V = 248,320`, `B = 8`:
     - Verifies `cdf[:, 0] == 0`, `cdf[:, -1] == DEFAULT_TOTAL_FREQ` (`2^28`)
     - Strictly monotonic (`>= 1` per symbol across all `248,320` symbols)
     - Coding overhead `< 0.1%` vs exact FP64 Shannon entropy (sharp LLM logits & flat logits)
     - `< 5.0 ms` per batch of `B = 8` on CPU
     - Exact `RangeEncoder` -> `FastRangeDecoder` batched round-trip (including symbols `0`, `V-1`, tail!)
  2. Multi-stream `B = 1, 4, 8` bit-exact `SHA-256` encode/decode round-trip on Mock Tiny CausalLM:
     - Both independent streams (`prefix_len=0`) and shared-prefix warm-start (`prefix_len=64`)
     - Both plain and with `CausalSuffixMatchMixer` + `CausalOnlineTemperature` enabled
     - Verifies exact byte reconstruction when `L` is NOT divisible by `B` (`L=259`, `259 % 8 == 3`)
       AND edge cases (`L=0`, `L=3 < B=8`, `L=65` with `prefix_len=64`)!
  3. `fast_prefill_encode_cg_decode` mode & `diagnose_prefill_vs_cg_divergence` verification:
     - Exact FP32 CPU prefill-encode + step-decode matches 100% bit-for-bit (`cdf_mismatch_rate == 0.0`)
     - Intentional logit perturbation (`1e-2`) accurately detected by `diagnose_prefill_vs_cg_divergence`!
  4. `.q35b` multi-stream binary container pack/unpack round-trip & corruption checks.
  5. `py_compile` & `eval_track_c2e_fast_decompression.py --help` smoke check.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from qwen35_fast_batched_decompressor import (  # noqa: E402
    FLAG_B_CAUSAL_TEMP,
    FLAG_B_SHARED_PREFIX,
    FLAG_B_SUFFIX_MIXER,
    FLAG_B_SYMMETRIC_CG,
    FastBatchedCodecConfig,
    FastRangeDecoder,
    FastVectorizedCDF,
    compress_tokens_batched,
    decompress_tokens_batched,
    diagnose_prefill_vs_cg_divergence,
    join_streams_to_tokens,
    pack_q35b_container,
    split_tokens_for_streams,
    unpack_q35b_container,
)
from qwen35_o1_neural_compressor import DEFAULT_TOTAL_FREQ, RangeEncoder  # noqa: E402


# ---------------------------------------------------------------------------
# Tiny Batched Mock CausalLM (strictly CPU, supports arbitrary B >= 1 & L >= 1)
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


class _TinyBatchedBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, num_heads: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.V = vocab_size
        self.H = num_heads
        self.D = head_dim
        self.d_model = num_heads * head_dim
        self.emb = nn.Embedding(vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(1024, self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.norm = nn.LayerNorm(self.d_model)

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
        x = self.emb(input_ids) + self.pos_emb(position_ids.clamp(max=1023))
        q = self.wq(x).view(B, T, self.H, self.D).transpose(1, 2)
        k_new = self.wk(x).view(B, T, self.H, self.D).transpose(1, 2)
        v_new = self.wv(x).view(B, T, self.H, self.D).transpose(1, 2)

        if past_key_values is not None and past_key_values.layers:
            lyr = past_key_values.layers[0]
            k_all = torch.cat([lyr.keys, k_new], dim=-2)
            v_all = torch.cat([lyr.values, v_new], dim=-2)
            lyr.keys = k_all
            lyr.values = v_all
            cache_out = past_key_values
        else:
            k_all, v_all = k_new, v_new
            cache_out = _MockCache([_MockKVLayer(k_all, v_all)])

        S = int(k_all.shape[-2])
        past_len = S - T
        scores = torch.matmul(q, k_all.transpose(-1, -2)) / math.sqrt(self.D)
        q_idx = torch.arange(T, device=input_ids.device).view(T, 1)
        k_idx = torch.arange(S, device=input_ids.device).view(1, S)
        causal = k_idx <= (past_len + q_idx)
        scores = scores.masked_fill(~causal.view(1, 1, T, S), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).reshape(B, T, self.d_model)
        h = self.norm(ctx + x)
        return SimpleNamespace(last_hidden_state=h, past_key_values=cache_out)


class _TinyBatchedCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, num_heads: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.model = _TinyBatchedBackbone(vocab_size=vocab_size, num_heads=num_heads, head_dim=head_dim)
        self.lm_head = nn.Linear(num_heads * head_dim, vocab_size, bias=True)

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
# Test 1: FastVectorizedCDF Exactness, Entropy Overhead (< 0.1%), & Speed (< 5 ms) on V=248,320, B=8
# ---------------------------------------------------------------------------


def test_1_fast_vectorized_cdf_exactness_overhead_and_speed_248k() -> None:
    B, V = 8, 248320
    g = torch.Generator().manual_seed(2026)

    # Realistic sharp LLM logits (~2–4 bits/tok entropy, plus heavy tail across 248,320 tokens)
    z_sharp = torch.randn((B, V), generator=g, dtype=torch.float32) * 1.4
    z_sharp[:, :8] += 11.5
    z_sharp[:, 8:32] += 7.5

    # Also test near-uniform flat logits to verify monotonicity & overhead in the worst-case regime
    z_flat = torch.randn((B, V), generator=g, dtype=torch.float32) * 0.25

    cdf_builder = FastVectorizedCDF(total_freq=DEFAULT_TOTAL_FREQ)

    for label, z in (("sharp_llm", z_sharp), ("flat_worst_case", z_flat)):
        cdf = cdf_builder.build_cdf(z, is_logits=True)
        assert cdf.shape == (B, V + 1)
        assert cdf.dtype == torch.int32
        assert bool((cdf[:, 0] == 0).all().item()), f"{label}: cdf[:, 0] != 0"
        assert bool((cdf[:, -1] == DEFAULT_TOTAL_FREQ).all().item()), f"{label}: cdf[:, -1] != TOTAL_FREQ"
        diffs = cdf[:, 1:] - cdf[:, :-1]
        assert int(diffs.min().item()) >= 1, f"{label}: non-monotonic CDF! min diff = {diffs.min().item()}"

        # Exact expected coding overhead vs FP64 Shannon entropy
        p_true = torch.softmax(z.double(), dim=-1)
        q_cdf = diffs.double() / float(DEFAULT_TOTAL_FREQ)
        H_shannon = float(-(p_true * torch.log2(p_true.clamp(min=1e-30))).sum(dim=-1).mean().item())
        H_cross = float(-(p_true * torch.log2(q_cdf)).sum(dim=-1).mean().item())
        overhead_pct = 100.0 * (H_cross - H_shannon) / max(1e-9, H_shannon)
        assert overhead_pct < 0.1, f"{label}: overhead {overhead_pct:.5f}% >= 0.1%!"

    # Speed benchmark on V=248,320, B=8 (CPU) — warmup then time 20 batches!
    for _ in range(3):
        _ = cdf_builder.build_cdf(z_sharp, is_logits=True)
    n_iters = 20
    t0 = time.perf_counter()
    for _ in range(n_iters):
        cdf = cdf_builder.build_cdf(z_sharp, is_logits=True)
    ms_per_batch = (time.perf_counter() - t0) * 1000.0 / n_iters
    assert ms_per_batch < 5.0, f"FastVectorizedCDF too slow on CPU: {ms_per_batch:.2f} ms/batch >= 5.0 ms!"

    # Batched RangeEncoder -> FastRangeDecoder exact symbol round-trip on V=248,320, B=8!
    # Include boundary symbols (0 and V-1) and rare tail symbols!
    test_steps = [
        [0, 1, 5, 17, 1024, 99999, 200000, V - 1],
        [V - 1, 2, 0, 123456, 7, 15, 248318, 42],
        [3, 4, 6, 8, 9, 10, 11, 12],
    ]
    encoders = [RangeEncoder() for _ in range(B)]
    active_all = [True] * B
    cdf_snap = cdf_builder.build_cdf(z_sharp, is_logits=True).clone()
    for syms in test_steps:
        cdf_builder.encode_batch(encoders, syms, active_all, cdf_snap)
    payloads = [enc.finish() for enc in encoders]

    decoders = [FastRangeDecoder(p) for p in payloads]
    for syms in test_steps:
        got, _ = cdf_builder.decode_batch(decoders, active_all, cdf_snap)
        assert got == syms, f"Batched 248k encode/decode mismatch: got {got} vs expected {syms}"


# ---------------------------------------------------------------------------
# Test 2: Multi-Stream B=1, 4, 8 Bit-Exact SHA-256 Round-Trip (+ P=64 Prefix + Indivisible L!)
# ---------------------------------------------------------------------------


def test_2_multistream_b1_b4_b8_bit_exact_roundtrip_and_edge_cases() -> None:
    torch.manual_seed(202604)
    model = _TinyBatchedCausalLM(vocab_size=128, num_heads=2, head_dim=16).eval()

    # Structured repeating 259-byte ASCII payload (`259 % 4 == 3`, `259 % 8 == 3`, `(259-64)=195 % 8 == 3`!)
    raw_text = (
        "HEADER: schema=telemetry_v2; unit=kPa; mode=strict; node=alpha_01;\n"
        "RECORD[01]: schema=telemetry_v2; unit=kPa; mode=strict; node=alpha_01; val=1024;\n"
        "RECORD[02]: schema=telemetry_v2; unit=kPa; mode=strict; node=alpha_01; val=2048;\n"
        "RECORD[03]: schema=telemetry_v2; unit=kPa; mode=strict; node=alpha_01; val=4096;\n"
    )
    orig_bytes = raw_text.encode("ascii")[:259]
    assert len(orig_bytes) == 259
    orig_tokens = list(orig_bytes)
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    configs = [
        ("b1_indep", FastBatchedCodecConfig(n_streams=1, prefix_len=0, mode="exact_symmetric_cg", use_cudagraph=False)),
        ("b4_indep", FastBatchedCodecConfig(n_streams=4, prefix_len=0, mode="exact_symmetric_cg", use_cudagraph=False)),
        ("b8_indep", FastBatchedCodecConfig(n_streams=8, prefix_len=0, mode="exact_symmetric_cg", use_cudagraph=False)),
        ("b4_p64", FastBatchedCodecConfig(n_streams=4, prefix_len=64, mode="exact_symmetric_cg", use_cudagraph=False)),
        ("b8_p64", FastBatchedCodecConfig(n_streams=8, prefix_len=64, mode="exact_symmetric_cg", use_cudagraph=False)),
        (
            "b8_p64_v2mix",
            FastBatchedCodecConfig(
                n_streams=8,
                prefix_len=64,
                mode="exact_symmetric_cg",
                use_cudagraph=False,
                use_causal_temp=True,
                temp_update_every=16,
                use_suffix_mixer=True,
            ),
        ),
    ]

    compressed_sizes: dict[str, int] = {}
    for label, cfg in configs:
        bs, enc_stats = compress_tokens_batched(model, orig_tokens, cfg, raw_bytes_len=len(orig_bytes))
        dec_tokens, dec_stats = decompress_tokens_batched(model, bs, use_cudagraph=False, raw_bytes_len=len(orig_bytes))
        dec_bytes = bytes(dec_tokens)
        dec_sha = hashlib.sha256(dec_bytes).hexdigest()

        assert dec_tokens == orig_tokens, f"{label}: token mismatch!"
        assert dec_sha == orig_sha, f"{label}: SHA-256 mismatch!"
        assert dec_stats["n_tokens"] == len(orig_tokens)
        assert enc_stats["coding_overhead_pct"] < 5.0, f"{label}: high overhead {enc_stats['coding_overhead_pct']}%"
        compressed_sizes[label] = len(bs)

    # Suffix mixer + causal temperature + shared-prefix warm-start must shrink structured repeating text!
    assert compressed_sizes["b8_p64_v2mix"] < compressed_sizes["b8_p64"], (
        f"Expected v2mix ({compressed_sizes['b8_p64_v2mix']}B) < plain ({compressed_sizes['b8_p64']}B)"
    )

    # Edge cases: L=0, L=3 (< B=8), L=65 with prefix_len=64 (1 body token across 8 streams!), L=32 with prefix_len=64
    for edge_len, edge_pref in ((0, 0), (3, 0), (65, 64), (32, 64)):
        edge_toks = orig_tokens[:edge_len]
        edge_cfg = FastBatchedCodecConfig(
            n_streams=8, prefix_len=edge_pref, mode="exact_symmetric_cg", use_cudagraph=False, use_suffix_mixer=True
        )
        bs_e, _ = compress_tokens_batched(model, edge_toks, edge_cfg)
        dec_e, _ = decompress_tokens_batched(model, bs_e, use_cudagraph=False)
        assert dec_e == edge_toks, f"Edge case (L={edge_len}, P={edge_pref}) failed!"


# ---------------------------------------------------------------------------
# Test 3: fast_prefill_encode_cg_decode & Divergence Diagnostics
# ---------------------------------------------------------------------------


def test_3_fast_prefill_encode_and_divergence_diagnostics() -> None:
    torch.manual_seed(99)
    model = _TinyBatchedCausalLM(vocab_size=128, num_heads=2, head_dim=16).eval()
    tokens = [(i * 13 + 7) % 120 + 1 for i in range(197)]  # prime length 197 (indivisible by 4 and 8)

    # 1. Exact symmetric tiling (`prefill_chunk=1` -> identical GEMV tiling to step decode): 100% bit-exact!
    cfg_sym = FastBatchedCodecConfig(
        n_streams=8,
        prefix_len=32,
        mode="fast_prefill_encode_cg_decode",
        use_cudagraph=False,
        use_causal_temp=True,
        temp_update_every=16,
        use_suffix_mixer=True,
        prefill_chunk=1,
    )
    bs_sym, enc_s = compress_tokens_batched(model, tokens, cfg_sym)
    dec_toks, _ = decompress_tokens_batched(model, bs_sym, use_cudagraph=False)
    assert dec_toks == tokens, "prefill_chunk=1 fast_prefill_encode_cg_decode round-trip mismatch!"
    assert enc_s["mode"] == "fast_prefill_encode_cg_decode"

    diag_exact = diagnose_prefill_vs_cg_divergence(model, tokens, cfg_sym, inject_logit_noise_std=0.0)
    assert diag_exact["end_to_end_exact_match"] is True
    assert diag_exact["first_token_mismatch_idx"] is None
    assert diag_exact["max_logit_abs_diff"] == 0.0
    assert diag_exact["cdf_interval_mismatches"] == 0

    # 2. Batched prefill (`prefill_chunk=32`) vs step decode (`T=1`):
    #    Even tiny ~1e-7 FP32 GEMM-vs-GEMV ULP differences are accurately measured by `diagnose_prefill_vs_cg_divergence`!
    cfg_chunk32 = FastBatchedCodecConfig(
        n_streams=8,
        prefix_len=32,
        mode="fast_prefill_encode_cg_decode",
        use_cudagraph=False,
        prefill_chunk=32,
    )
    diag_chunk32 = diagnose_prefill_vs_cg_divergence(model, tokens, cfg_chunk32, inject_logit_noise_std=0.0)
    assert diag_chunk32["max_logit_abs_diff"] < 1e-4
    assert diag_chunk32["total_body_tokens_checked"] == 197 - 32

    # 3. Perturbed divergence check (simulating BF16 logit drift -> must detect CDF interval mismatches!)
    diag_noisy = diagnose_prefill_vs_cg_divergence(model, tokens, cfg_sym, inject_logit_noise_std=2e-2)
    assert diag_noisy["max_logit_abs_diff"] > 1e-3
    assert diag_noisy["cdf_interval_mismatches"] > 0
    assert diag_noisy["cdf_interval_mismatch_rate"] > 0.0
    assert diag_noisy["first_cdf_mismatch_step"] is not None


# ---------------------------------------------------------------------------
# Test 4: .q35b Multi-Stream Binary Container Pack/Unpack Round-Trip
# ---------------------------------------------------------------------------


def test_4_q35b_container_pack_unpack_roundtrip() -> None:
    tokens = list(range(100, 359))  # 259 tokens
    for B, P in ((1, 0), (4, 0), (8, 0), (8, 64)):
        pref, streams = split_tokens_for_streams(tokens, B, prefix_len=P)
        assert join_streams_to_tokens(pref, streams) == tokens
        slens = [len(s) for s in streams]
        assert max(slens) - min(slens) <= 1

        pref_pay = b"\xAB\xCD" * (P // 4)
        stream_pays = [bytes([(b * 31 + i) & 0xFF for i in range(10 + b)]) for b in range(B)]
        flags = FLAG_B_SYMMETRIC_CG | FLAG_B_CAUSAL_TEMP | FLAG_B_SUFFIX_MIXER | (FLAG_B_SHARED_PREFIX if P > 0 else 0)

        blob = pack_q35b_container(
            flags=flags,
            freq_bits=28,
            n_streams=B,
            total_tokens=len(tokens),
            prefix_tokens=len(pref),
            bos_token_id=151643,
            temp_update_every=64,
            stream_token_lens=slens,
            prefix_payload=pref_pay,
            stream_payloads=stream_pays,
        )
        c = unpack_q35b_container(blob)
        assert c.version == 1
        assert c.flags == flags
        assert c.freq_bits == 28
        assert c.n_streams == B
        assert c.total_tokens == len(tokens)
        assert c.prefix_tokens == len(pref)
        assert c.bos_token_id == 151643
        assert c.temp_update_every == 64
        assert c.stream_token_lens == slens
        assert c.prefix_payload == pref_pay
        assert c.stream_payloads == stream_pays
        assert c.header_bytes == 26 + 8 * B
        assert c.total_bytes == len(blob)

    # Error handling on corrupt / truncated containers
    try:
        unpack_q35b_container(b"NOPE" + b"\x00" * 40)
        raise AssertionError("Expected ValueError on bad magic")
    except ValueError:
        pass
    try:
        unpack_q35b_container(blob[:-3])
        raise AssertionError("Expected ValueError on truncated payload")
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Test 5: py_compile & CLI `--help` Smoke Check (Zero GPU!)
# ---------------------------------------------------------------------------


def test_5_py_compile_and_cli_help_smoke() -> None:
    files = [
        os.path.join(ROOT, "qwen35_fast_batched_decompressor.py"),
        os.path.join(ROOT, "eval_track_c2e_fast_decompression.py"),
        os.path.join(ROOT, "tests", "test_track_c2e_fast_decompression.py"),
    ]
    for fpath in files:
        py_compile.compile(fpath, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    script = os.path.join(ROOT, "eval_track_c2e_fast_decompression.py")
    proc = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, env=env, timeout=30)
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--target-tokens" in proc.stdout and "--prefix-len" in proc.stdout and "--arms" in proc.stdout


if __name__ == "__main__":
    test_1_fast_vectorized_cdf_exactness_overhead_and_speed_248k()
    test_2_multistream_b1_b4_b8_bit_exact_roundtrip_and_edge_cases()
    test_3_fast_prefill_encode_and_divergence_diagnostics()
    test_4_q35b_container_pack_unpack_roundtrip()
    test_5_py_compile_and_cli_help_smoke()
    print("ALL TRACK C-2e CPU UNIT TESTS PASSED!")
