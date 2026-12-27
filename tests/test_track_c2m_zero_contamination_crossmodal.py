"""Pure-CPU unit tests for Stage D-12 (Track C-2m): Zero-Contamination Post-Cutoff (2026) &
Cross-Modality Binary Compression Benchmark (`eval_track_c2m_zero_contamination_crossmodal.py`).

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES='-1'`, zero CUDA calls):
  1. All 3 post-cutoff 2026 corpora load/generate cleanly with deterministic SHA-256 & expected sizes.
  2. All 4 cross-modality binary generators + reversible pre-filters (`delta16`, `delta16_shuf2`,
     `row_delta`, `byte_shuf4`) round-trip bit-exact (`SHA256 == EXACT`) on full 16 KB, 4 KB, and
     odd/unaligned lengths.
  3. `ByteTokenCodec` + `ByteRestrictedLM` + `AdaptiveRawFallbackWrapper` exact round-trip on raw
     binary bytes (both neural-compressed `0x01` and CSPRNG raw-passthrough `0x00` `+1 byte` cap!)
     using a tiny pure-CPU mock causal LM with zero CUDA calls.
  4. `py_compile` + CLI `--help` clean exit.
"""
from __future__ import annotations

import hashlib
import os
import py_compile
import subprocess
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import eval_track_c2m_zero_contamination_crossmodal as m  # noqa: E402
from eval_track_c2c_compression_optimal_6domains import (  # noqa: E402
    AdaptiveRawFallbackWrapper,
    ByteTokenCodec,
)
from qwen35_neural_ppm_compressor import (  # noqa: E402
    NeuralPPMConfig,
    make_kv_config,
    measure_streaming_neural_ppm_bits,
)


# ---------------------------------------------------------------------------
# Pure-CPU Tiny Mock Causal LM & Byte-BPE Tokenizer (Zero CUDA Calls)
# ---------------------------------------------------------------------------


class _MockByteBPETokenizer:
    """Minimal deterministic tokenizer implementing GPT-2 byte-to-unicode single-byte tokens."""

    def __init__(self, offset: int = 17) -> None:
        from eval_track_c2c_compression_optimal_6domains import _gpt2_bytes_to_unicode

        b2u = _gpt2_bytes_to_unicode()
        self.unk_token_id = 0
        self.bos_token_id = 1
        self._tok2id = {b2u[b]: offset + b for b in range(256)}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self.unk_token_id)


class _TinyDeterministicMockLM(nn.Module):
    """Tiny pure-CPU deterministic causal LM (vocab_size=300) for exact round-trip verification."""

    def __init__(self, vocab_size: int = 300, d_model: int = 16, seed: int = 20261226) -> None:
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.vocab_size = vocab_size
        self.emb = nn.Parameter(torch.randn(vocab_size, d_model, generator=g) * 0.25)
        self.w_out = nn.Parameter(torch.randn(d_model, vocab_size, generator=g) * 0.25)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask=None,
        past_key_values=None,
        use_cache: bool = True,
        logits_to_keep: int | None = None,
    ):
        # Strictly causal running EMA state over embeddings (identical for clen=1 and clen>1!)
        B, T = input_ids.shape
        x = self.emb[input_ids]  # [B, T, D]
        state = (
            past_key_values.clone()
            if isinstance(past_key_values, torch.Tensor)
            else torch.zeros((B, x.shape[-1]), dtype=x.dtype, device=x.device)
        )
        outs = []
        for t in range(T):
            state = 0.65 * state + 0.35 * x[:, t, :]
            outs.append(state)
        h = torch.stack(outs, dim=1)  # [B, T, D]
        logits = h @ self.w_out + self.bias
        return SimpleNamespace(logits=logits, past_key_values=state)


# ---------------------------------------------------------------------------
# 1. Part A: Strictly Post-Cutoff 2026 Corpora Determinism & Integrity Tests
# ---------------------------------------------------------------------------


def test_part_a_post_cutoff_2026_code_64k_deterministic():
    t1, b1, m1 = m.build_post_cutoff_2026_code_64k(ROOT, target_bytes=65536)
    t2, b2, m2 = m.build_post_cutoff_2026_code_64k(ROOT, target_bytes=65536)
    assert b1 == b2
    assert t1 == t2
    assert m1["sha256"] == m2["sha256"] == hashlib.sha256(b1).hexdigest()
    assert 58000 <= len(b1) <= 65536
    # All 5 brand-new Dec 2026 scripts must be represented
    assert len(m1["source_files"]) == 5
    for sf in m1["source_files"]:
        assert sf["contributed_bytes"] > 1000
        assert sf["file"] in t1


def test_part_a_post_cutoff_2026_research_report_64k_deterministic():
    t1, b1, m1 = m.build_post_cutoff_2026_research_report_64k(ROOT, target_bytes=65536)
    t2, b2, m2 = m.build_post_cutoff_2026_research_report_64k(ROOT, target_bytes=65536)
    assert b1 == b2
    assert t1 == t2
    assert m1["sha256"] == m2["sha256"] == hashlib.sha256(b1).hexdigest()
    assert 60000 <= len(b1) <= 65536
    assert t1.startswith("## 58.")
    assert m1["report_sections_bytes"] > 15000
    assert m1["json_log_bytes"] > 25000


def test_part_a_post_cutoff_2026_procedural_math_traces_32k_deterministic():
    t1, b1, m1 = m.build_post_cutoff_2026_procedural_math_traces_32k(target_bytes=32768, seed=20261226)
    t2, b2, m2 = m.build_post_cutoff_2026_procedural_math_traces_32k(target_bytes=32768, seed=20261226)
    assert b1 == b2
    assert t1 == t2
    assert m1["sha256"] == m2["sha256"] == hashlib.sha256(b1).hexdigest()
    assert 29000 <= len(b1) <= 32768
    assert m1["n_poly_traces"] >= 5
    assert m1["n_recurrence_traces"] >= 5
    assert m1["n_graph_traces"] >= 5
    assert "SYMBOLIC_POLYNOMIAL_VERIFICATION" in t1
    assert "MODULAR_RECURRENCE_VERIFICATION" in t1
    assert "DIJKSTRA_GRAPH_VERIFICATION" in t1


# ---------------------------------------------------------------------------
# 2. Part B: Cross-Modality Binary Generators + Reversible Pre-Filters (SHA256)
# ---------------------------------------------------------------------------


def test_part_b_all_4_binary_generators_deterministic():
    a1, am1 = m.generate_audio_pcm16_multi_harmonic(n_bytes=16384, seed=20261201)
    a2, am2 = m.generate_audio_pcm16_multi_harmonic(n_bytes=16384, seed=20261201)
    assert a1 == a2 and len(a1) == 16384 and am1["sha256"] == am2["sha256"]

    i1, im1 = m.generate_image_gray8_structured(width=128, height=128, seed=20261202)
    i2, im2 = m.generate_image_gray8_structured(width=128, height=128, seed=20261202)
    assert i1 == i2 and len(i1) == 16384 and im1["sha256"] == im2["sha256"]

    s1, sm1 = m.generate_sensor_fp32_telemetry(n_floats=4096, seed=20261203)
    s2, sm2 = m.generate_sensor_fp32_telemetry(n_floats=4096, seed=20261203)
    assert s1 == s2 and len(s1) == 16384 and sm1["sha256"] == sm2["sha256"]

    r1, rm1 = m.generate_incompressible_csprng(n_bytes=16384)
    r2, rm2 = m.generate_incompressible_csprng(n_bytes=16384)
    assert r1 == r2 and len(r1) == 16384 and rm1["sha256"] == rm2["sha256"]
    assert rm1["empirical_byte_entropy_bpb"] > 7.95


def test_part_b_reversible_prefilters_bit_exact_sha256():
    audio_b, _ = m.generate_audio_pcm16_multi_harmonic(n_bytes=16384)
    image_b, _ = m.generate_image_gray8_structured(width=128, height=128)
    sensor_b, _ = m.generate_sensor_fp32_telemetry(n_floats=4096)

    # Full 16 KB + 4 KB slice + odd/unaligned edge cases
    for payload in (audio_b, audio_b[:4096], audio_b[:137], b"", b"\x7f", b"\x00\x80\xff\x7f\x01\x00"):
        sha = hashlib.sha256(payload).hexdigest()
        enc1 = m.delta16_encode(payload)
        dec1 = m.delta16_decode(enc1)
        assert hashlib.sha256(dec1).hexdigest() == sha and dec1 == payload

        enc2 = m.delta16_shuf2_encode(payload)
        dec2 = m.delta16_shuf2_decode(enc2)
        assert hashlib.sha256(dec2).hexdigest() == sha and dec2 == payload

    for payload in (image_b, image_b[:4096], image_b[:300], b"", b"\xab", bytes(range(256))):
        sha = hashlib.sha256(payload).hexdigest()
        enc = m.row_delta_encode(payload, width=128)
        dec = m.row_delta_decode(enc, width=128)
        assert hashlib.sha256(dec).hexdigest() == sha and dec == payload

    for payload in (sensor_b, sensor_b[:4096], sensor_b[:259], b"", b"\x01\x02\x03"):
        sha = hashlib.sha256(payload).hexdigest()
        enc = m.byte_shuf4_encode(payload)
        dec = m.byte_shuf4_decode(enc)
        assert hashlib.sha256(dec).hexdigest() == sha and dec == payload

    # Classical benchmark helper also verifies SHA-256 on all codecs
    cls_img = m._benchmark_classical_binary_variant(
        image_b,
        pre_name="row_delta",
        pre_encode=lambda x: m.row_delta_encode(x, width=128),
        pre_decode=lambda x: m.row_delta_decode(x, width=128),
        include_zlib=True,
    )
    assert all(v["sha256_exact"] for v in cls_img.values())
    assert "row_delta_zlib_9" in cls_img and "row_delta_lzma_9" in cls_img


# ---------------------------------------------------------------------------
# 3. ByteTokenCodec + ByteRestrictedLM + AdaptiveRawFallbackWrapper Round-Trip
# ---------------------------------------------------------------------------


def test_byte_token_codec_and_adaptive_fallback_exact_roundtrip_cpu():
    mock_tok = _MockByteBPETokenizer(offset=17)
    byte_codec = ByteTokenCodec(mock_tok)
    assert byte_codec.mode == "bpe_byte_tokens"

    # Full 0..255 binary bijection check
    all_bytes = bytes(range(256))
    tids = byte_codec.encode_bytes(all_bytes)
    assert len(set(tids)) == 256
    assert byte_codec.decode_bytes(tids) == all_bytes

    base_lm = _TinyDeterministicMockLM(vocab_size=300, d_model=16)
    byte_lm = m.ByteRestrictedLM(base_lm, byte_codec, bos_token_id_full=mock_tok.bos_token_id)
    kv_cfg = make_kv_config("full_kv")
    nppm_cfg = NeuralPPMConfig(
        use_causal_temp=True,
        use_neural_ppm=True,
        use_lz77_pointer=True,
        use_sparse_logit_bias=True,
    )

    # Case A: Highly structured binary (image row_delta slice) -> compresses via 0x01 neural branch
    img_b, _ = m.generate_image_gray8_structured(width=128, height=16)
    img_slice = img_b[:384]  # 3 rows of 128 bytes
    arch_img, stats_img = m.compress_binary_with_fallback(
        byte_lm,
        img_slice,
        kv_cfg=kv_cfg,
        nppm_cfg=nppm_cfg,
        pre_encode=lambda x: m.row_delta_encode(x, width=128),
        is_hybrid_qwen35=False,
    )
    rec_img, dec_img = m.decompress_binary_with_fallback(
        byte_lm,
        arch_img,
        kv_cfg=kv_cfg,
        nppm_cfg=nppm_cfg,
        pre_decode=lambda x: m.row_delta_decode(x, width=128),
        is_hybrid_qwen35=False,
    )
    assert rec_img == img_slice
    assert hashlib.sha256(rec_img).hexdigest() == hashlib.sha256(img_slice).hexdigest()
    assert stats_img["used_raw_fallback"] is False
    assert arch_img[0] == AdaptiveRawFallbackWrapper.FLAG_NEURAL_COMPRESSED
    assert len(arch_img) < len(img_slice)
    assert dec_img["used_raw_fallback"] is False

    # Verify streaming estimator agrees closely with live arithmetic coding on ByteRestrictedLM
    stream_stats = measure_streaming_neural_ppm_bits(
        byte_lm,
        list(m.row_delta_encode(img_slice, width=128)),
        raw_bytes_len=len(img_slice),
        kv_cfg=kv_cfg,
        nppm_cfg=nppm_cfg,
        bos_token_id=byte_lm.BYTE_BOS_ID,
        prefill_chunk=64,
        is_hybrid_qwen35=False,
    )
    assert abs(stream_stats["shannon_bits"] - stats_img["raw_neural_shannon_bits"]) < 1.0

    # Case B: Incompressible CSPRNG bytes -> triggers 0x00 raw passthrough (+1 byte cap, SHA256 exact!)
    csprng_slice, _ = m.generate_incompressible_csprng(n_bytes=256)
    arch_rnd, stats_rnd = m.compress_binary_with_fallback(
        byte_lm,
        csprng_slice,
        kv_cfg=kv_cfg,
        nppm_cfg=nppm_cfg,
        is_hybrid_qwen35=False,
    )
    rec_rnd, dec_rnd = m.decompress_binary_with_fallback(
        byte_lm,
        arch_rnd,
        kv_cfg=kv_cfg,
        nppm_cfg=nppm_cfg,
        is_hybrid_qwen35=False,
    )
    assert rec_rnd == csprng_slice
    assert hashlib.sha256(rec_rnd).hexdigest() == hashlib.sha256(csprng_slice).hexdigest()
    assert stats_rnd["used_raw_fallback"] is True
    assert arch_rnd[0] == AdaptiveRawFallbackWrapper.FLAG_RAW_PASSTHROUGH
    assert len(arch_rnd) == len(csprng_slice) + 1
    assert stats_rnd["expansion_bytes"] == 1
    assert dec_rnd["used_raw_fallback"] is True


# ---------------------------------------------------------------------------
# 4. Syntax (`py_compile`) + CLI `--help` Smoke Check
# ---------------------------------------------------------------------------


def test_py_compile_and_cli_help():
    script_path = os.path.join(ROOT, "eval_track_c2m_zero_contamination_crossmodal.py")
    py_compile.compile(script_path, doraise=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [sys.executable, script_path, "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"--help failed: stderr={proc.stderr}"
    assert "Zero-Contamination" in proc.stdout
    assert "--out" in proc.stdout
    assert "--only" in proc.stdout
