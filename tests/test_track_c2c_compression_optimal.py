"""100% CPU Unit Tests for Stage D-2 (Track C-2c: Compression-Optimal Trained Salience +
Deep Online TTT + 6-Domain & Random-Entropy Honesty Benchmark)
(`tests/test_track_c2c_compression_optimal.py`).

Tests (strictly CPU-only, zero CUDA):
  1. Strict zero-overlap disjointness between Part 1 training files/records (prose rows >= 128,
     even-indexed Python scripts, train-namespace JSON telemetry, train LaTeX/MD docs) and ALL 7
     Part 2 evaluation corpora — plus negative test confirming leakage raises AssertionError.
  2. `AdaptiveRawFallbackWrapper` on `incompressible_random_8kb`: verifies exact SHA-256 round-trip,
     `0x00` raw-passthrough trigger, worst-case expansion `== +1 byte (+0.012%)`, PLUS true end-to-end
     mock tiny CausalLM round-trip (`0x01` neural compressed on JSON/CSV & `0x00` fallback on random).
  3. All 7 corpora deterministic builder, non-empty byte/schema checks, empirical entropy floor check
     on `incompressible_random_8kb`, and extended classical baseline verification (`gzip -9`, `bz2 -9`,
     `lzma -9`, auto-detected `zstd -19` & `brotli -11`).
  4. `py_compile`, `--help` CLI check (with `CUDA_VISIBLE_DEVICES=''`), atomic merged JSON check,
     and `2.02 MiB` BF16 scorer parameter budget verification (`M_sal=64, M_lat=0`).
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
import py_compile
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest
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

from eval_track_c2c_compression_optimal_6domains import (  # noqa: E402
    AdaptiveRawFallbackWrapper,
    ByteTokenCodec,
    CompressionV2Config,
    STAGE2B_RESERVED_RECORD_IDS,
    _save_merged_atomic,
    benchmark_classical_compressors_extended,
    build_all_7_eval_corpora,
    build_compression_optimal_train_chunks,
    build_incompressible_random_bytes,
    compress_token_stream_lossless_v2,
    compute_empirical_byte_entropy,
    decompress_token_stream_lossless_v2,
    verify_strict_train_eval_disjointness,
)
from qwen35_learned_kv_compressor import KVConsolidatorConfig, Qwen35LearnedKVBank  # noqa: E402
from qwen35_o1_neural_compressor import FULL_LAYERS, StreamingKVConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Fast Lossless 4-Char Mock Tokenizer (~4 bytes/token, Matching Qwen3.5 BPE!)
# ---------------------------------------------------------------------------


class _FastLossless4CharTokenizer:
    """Deterministic lossless ~4-char tokenizer for fast CPU full-scale corpus verification."""

    def __init__(self, chunk_chars: int = 4) -> None:
        self.chunk_chars = max(1, int(chunk_chars))
        self.bos_token_id = 0
        self.eos_token_id = 1
        self._s2i: dict[str, int] = {"<bos>": 0, "<eos>": 1}
        self._i2s: list[str] = ["<bos>", "<eos>"]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        step = self.chunk_chars
        ids: list[int] = []
        s2i = self._s2i
        i2s = self._i2s
        for i in range(0, len(text), step):
            piece = text[i : i + step]
            tid = s2i.get(piece)
            if tid is None:
                tid = len(i2s)
                s2i[piece] = tid
                i2s.append(piece)
            ids.append(tid)
        return ids

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        i2s = self._i2s
        return "".join(i2s[t] for t in token_ids if 0 <= t < len(i2s))


# ---------------------------------------------------------------------------
# Tiny CPU Mock CausalLM (for End-to-End AdaptiveRawFallbackWrapper Proof)
# ---------------------------------------------------------------------------


class _MockKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v
        self.is_initialized = True
        self.device = k.device
        self.dtype = k.dtype


class _MockCache:
    def __init__(self, layers: list[Any]) -> None:
        self.layers = layers

    def get_seq_length(self) -> int:
        for lyr in self.layers:
            ks = getattr(lyr, "keys", None)
            if isinstance(ks, torch.Tensor) and ks.ndim == 4:
                return int(ks.shape[-2])
        return 0


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 256, num_kv_heads: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.V = vocab_size
        self.H = num_kv_heads
        self.D = head_dim
        self.d_model = num_kv_heads * head_dim
        self.emb = nn.Embedding(vocab_size, self.d_model)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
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
        x = self.emb(input_ids)
        q = self.wq(x).view(B, T, self.H, self.D).transpose(1, 2)
        k_new = self.wk(x).view(B, T, self.H, self.D).transpose(1, 2)
        v_new = self.wv(x).view(B, T, self.H, self.D).transpose(1, 2)
        if past_key_values is not None and len(past_key_values.layers) > 0:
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
        causal = torch.arange(S, device=input_ids.device).view(1, S) <= (
            past_len + torch.arange(T, device=input_ids.device).view(T, 1)
        )
        scores = scores.masked_fill(~causal.view(1, 1, T, S), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).reshape(B, T, self.d_model)
        return SimpleNamespace(last_hidden_state=self.norm(ctx + x), past_key_values=cache_out)


class _TinyMockCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 256, num_kv_heads: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab_size=vocab_size, num_kv_heads=num_kv_heads, head_dim=head_dim)
        self.lm_head = nn.Linear(num_kv_heads * head_dim, vocab_size, bias=True)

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
# Test 1: Strict Zero-Overlap Disjointness (Part 1 Train vs All 7 Part 2 Eval)
# ---------------------------------------------------------------------------


def test_1_strict_zero_overlap_train_vs_eval_disjointness() -> None:
    tok = _FastLossless4CharTokenizer(chunk_chars=4)
    eval_corpora = build_all_7_eval_corpora(tok, root=ROOT)
    eval_prose_reserved = set(eval_corpora[0]["provenance"]["record_ids"]) | set(
        eval_corpora[5]["provenance"]["mid_record_ids"]
    )
    train_chunks, train_prov = build_compression_optimal_train_chunks(
        tok,
        root=ROOT,
        chunks_per_domain=16,
        target_toks=2048,
        min_prose_start_row=400,
        excluded_prose_record_ids=eval_prose_reserved,
    )

    # Exact chunk geometry: 64 chunks = 4 x 16, each 2,048 tokens
    assert len(train_chunks) == 64
    assert all(tuple(ch.shape) == (1, 2048) for ch in train_chunks)
    assert train_prov["domain_counts"] == {
        "prose": 16,
        "python": 16,
        "json_telemetry": 16,
        "latex_md": 16,
    }
    assert train_prov["prose_min_row_actual"] >= 400
    assert train_prov["prose_min_row_actual"] >= 128
    assert train_prov["verified_zero_needle_strings"] is True

    # Verify strict zero overlap across ALL domains
    audit = verify_strict_train_eval_disjointness(train_prov, eval_corpora)
    assert audit["strictly_disjoint"] is True
    assert audit["prose_record_overlap"] == 0
    assert audit["prose_row_overlap"] == 0
    assert audit["python_file_overlap"] == 0
    assert audit["latex_md_file_overlap"] == 0
    assert audit["json_service_overlap"] == 0
    assert audit["json_uuid_overlap"] == 0

    # Explicit Stage 2b reserved IDs must never appear in Part 1 prose training
    assert STAGE2B_RESERVED_RECORD_IDS.isdisjoint(set(train_prov["prose_record_ids"]))

    # Negative tests: deliberate leakage in any domain MUST raise AssertionError!
    leaked_py = copy.deepcopy(train_prov)
    leaked_py["python_files"].append(eval_corpora[1]["provenance"]["python_files"][0])
    with pytest.raises(AssertionError, match="Python file overlap"):
        verify_strict_train_eval_disjointness(leaked_py, eval_corpora)

    leaked_doc = copy.deepcopy(train_prov)
    leaked_doc["latex_md_files"].append(eval_corpora[3]["provenance"]["latex_md_files"][0])
    with pytest.raises(AssertionError, match="LaTeX/MD file overlap"):
        verify_strict_train_eval_disjointness(leaked_doc, eval_corpora)

    leaked_json = copy.deepcopy(train_prov)
    leaked_json["json_services"].append(eval_corpora[2]["provenance"]["services"][0])
    with pytest.raises(AssertionError, match="JSON telemetry overlap"):
        verify_strict_train_eval_disjointness(leaked_json, eval_corpora)

    leaked_prose = copy.deepcopy(train_prov)
    leaked_prose["prose_record_ids"].append(next(iter(STAGE2B_RESERVED_RECORD_IDS)))
    with pytest.raises(AssertionError, match="Prose leakage"):
        verify_strict_train_eval_disjointness(leaked_prose, eval_corpora)


# ---------------------------------------------------------------------------
# Test 2: AdaptiveRawFallbackWrapper on incompressible_random_8kb + Mock LM
# ---------------------------------------------------------------------------


def test_2a_adaptive_raw_fallback_incompressible_random_8kb() -> None:
    rand_8kb = build_incompressible_random_bytes(8192)
    assert len(rand_8kb) == 8192
    orig_sha = hashlib.sha256(rand_8kb).hexdigest()
    emp_h = compute_empirical_byte_entropy(rand_8kb)
    assert emp_h >= 7.95, f"Expected near-8.0 bpb entropy on SHA-256 stream, got {emp_h}"

    # Simulate an honest neural compressor on incompressible data (slight expansion > 8,192 B)
    def _mock_expanding_neural_enc(b: bytes) -> tuple[bytes, dict[str, Any]]:
        expanded = b"NEURAL_HDR" + b + b"\xAA\xBB\xCC\xDD"
        return expanded, {"shannon_bits": len(b) * 8.05}

    def _mock_neural_dec(_bs: bytes) -> tuple[bytes, dict[str, Any]]:
        raise AssertionError("Neural decoder must NOT be called when raw passthrough (0x00) triggered!")

    archive, enc_stats = AdaptiveRawFallbackWrapper.compress(rand_8kb, _mock_expanding_neural_enc)
    assert archive[0] == AdaptiveRawFallbackWrapper.FLAG_RAW_PASSTHROUGH
    assert enc_stats["used_raw_fallback"] is True
    assert enc_stats["header_flag"] == 0x00
    assert enc_stats["raw_bytes"] == 8192
    assert enc_stats["raw_neural_bytes"] > 8192
    assert enc_stats["guarded_archive_bytes"] == 8193
    assert enc_stats["expansion_bytes"] == 1
    assert abs(enc_stats["expansion_pct"] - (100.0 / 8192.0)) < 1e-3
    assert round(enc_stats["expansion_pct"], 3) == 0.012

    recovered, dec_stats = AdaptiveRawFallbackWrapper.decompress(archive, _mock_neural_dec)
    assert recovered == rand_8kb
    assert hashlib.sha256(recovered).hexdigest() == orig_sha
    assert dec_stats["used_raw_fallback"] is True
    assert dec_stats["header_flag"] == 0x00

    # Streaming guard helper check on exact same 8,192 B random stream
    g_est = AdaptiveRawFallbackWrapper.guard_streaming_estimate(8192, neural_est_bytes=8245, neural_shannon_bits=65900.0)
    assert g_est["used_raw_fallback"] is True
    assert g_est["guarded_archive_bytes"] == 8193
    assert g_est["guarded_expansion_bytes"] == 1
    assert round(g_est["guarded_expansion_pct"], 3) == 0.012


def test_2b_adaptive_raw_fallback_end_to_end_mock_lm_compressible_and_random() -> None:
    torch.manual_seed(2026)
    V, H, D = 256, 2, 16
    model = _TinyMockCausalLM(vocab_size=V, num_kv_heads=H, head_dim=D).eval()
    kv_bank = Qwen35LearnedKVBank(
        KVConsolidatorConfig(
            full_attn_layer_indices=(0,),
            num_kv_heads=H,
            num_q_heads=H,
            head_dim=D,
            rot_dim=4,
            m_salience=8,
            m_latent=0,
            scorer_hidden=16,
            latent_hidden=16,
        )
    ).eval()
    kv_cfg = StreamingKVConfig(
        mode="o1_salience_v2_dedup",
        sink=8,
        window=24,
        m_sal=8,
        fold_trigger=8,
        use_dedup_nms=True,
        rot_dim=4,
        full_layers=(0,),
    )
    v2_cfg = CompressionV2Config(
        use_causal_temp=True,
        temp_update_every=32,
        use_suffix_mixer=True,
        use_cache_bias=True,
        use_postnorm_ttt=True,
        ttt_rank=8,
        ttt_update_every=64,
        ttt_steps=1,
    )
    codec = ByteTokenCodec(None)

    def _enc_fn(raw_b: bytes) -> tuple[bytes, dict[str, Any]]:
        tids = codec.encode_bytes(raw_b)
        return compress_token_stream_lossless_v2(
            model, tids, kv_cfg=kv_cfg, kv_bank=kv_bank, v2_cfg=v2_cfg, bos_token_id=0, is_hybrid_qwen35=False
        )

    def _dec_fn(bs: bytes) -> tuple[bytes, dict[str, Any]]:
        tids, dmeta = decompress_token_stream_lossless_v2(
            model, bs, kv_cfg=kv_cfg, kv_bank=kv_bank, v2_cfg=v2_cfg, is_hybrid_qwen35=False
        )
        return codec.decode_bytes(tids), dmeta

    # Case A: Highly structured compressible JSON log snippet -> triggers 0x01 neural compression & SHA-256 == EXACT!
    comp_sample = (
        b'{"service":"auth-gateway","status":200,"ok":true,"dc":"prod-us-va-1"}\n'
    ) * 5
    arch_c, st_c = AdaptiveRawFallbackWrapper.compress(comp_sample, _enc_fn)
    dec_c, dst_c = AdaptiveRawFallbackWrapper.decompress(arch_c, _dec_fn)
    assert dec_c == comp_sample
    assert hashlib.sha256(dec_c).hexdigest() == hashlib.sha256(comp_sample).hexdigest()
    assert st_c["used_raw_fallback"] is False
    assert arch_c[0] == AdaptiveRawFallbackWrapper.FLAG_NEURAL_COMPRESSED
    assert len(arch_c) < len(comp_sample)
    assert dst_c["header_flag"] == 0x01

    # Case B: Incompressible random binary slice -> triggers 0x00 raw passthrough, strictly +1 byte, SHA-256 == EXACT!
    rand_sample = build_incompressible_random_bytes(192)
    arch_r, st_r = AdaptiveRawFallbackWrapper.compress(rand_sample, _enc_fn)
    dec_r, dst_r = AdaptiveRawFallbackWrapper.decompress(arch_r, _dec_fn)
    assert dec_r == rand_sample
    assert hashlib.sha256(dec_r).hexdigest() == hashlib.sha256(rand_sample).hexdigest()
    assert st_r["used_raw_fallback"] is True
    assert arch_r[0] == AdaptiveRawFallbackWrapper.FLAG_RAW_PASSTHROUGH
    assert len(arch_r) == len(rand_sample) + 1
    assert st_r["expansion_bytes"] == 1
    assert dst_r["header_flag"] == 0x00


# ---------------------------------------------------------------------------
# Test 3: All 7 Corpora Determinism, Non-Empty Schema & Classical Baselines
# ---------------------------------------------------------------------------


def test_3_all_7_corpora_deterministic_schema_and_classical_baselines() -> None:
    tok1 = _FastLossless4CharTokenizer(chunk_chars=4)
    tok2 = _FastLossless4CharTokenizer(chunk_chars=4)
    corpora_a = build_all_7_eval_corpora(tok1, root=ROOT)
    corpora_b = build_all_7_eval_corpora(tok2, root=ROOT)

    expected_names = [
        "unseen_prose_32k",
        "python_codebase_32k",
        "structured_json_logs_24k",
        "latex_math_paper_24k",
        "tabular_csv_metrics_24k",
        "long_range_crossref_24k",
        "incompressible_random_8kb",
    ]
    assert [c["name"] for c in corpora_a] == expected_names
    assert [c["name"] for c in corpora_b] == expected_names

    # 1. Exact determinism across builds
    for ca, cb in zip(corpora_a, corpora_b):
        assert ca["sha256"] == cb["sha256"], f"Non-deterministic corpus: {ca['name']}"
        assert ca["raw_bytes"] == cb["raw_bytes"]
        assert ca["n_tokens"] == cb["n_tokens"]
        assert len(ca["raw_bytes"]) >= 8192

    by_name = {c["name"]: c for c in corpora_a}

    # 2. Domain-specific schema & token-length checks
    assert len(by_name["unseen_prose_32k"]["segments"]) == 4
    assert by_name["unseen_prose_32k"]["n_tokens"] == 32768
    assert by_name["python_codebase_32k"]["n_tokens"] == 32768
    assert "def " in by_name["python_codebase_32k"]["text"]
    assert "import " in by_name["python_codebase_32k"]["text"]

    # JSON logs: every complete line parses as valid JSON with expected telemetry keys
    json_lines = [ln for ln in by_name["structured_json_logs_24k"]["text"].splitlines() if ln.strip()]
    assert len(json_lines) >= 50
    for ln in json_lines[:-1]:  # last line may be truncated at exact 24,576t boundary
        obj = json.loads(ln)
        assert obj["schema_ver"] == "audit.v3"
        assert "event_uuid" in obj and "http" in obj and "audit" in obj
    assert by_name["structured_json_logs_24k"]["n_tokens"] == 24576

    # LaTeX math paper: contains real equations/tables/sections
    latex_txt = by_name["latex_math_paper_24k"]["text"]
    assert by_name["latex_math_paper_24k"]["n_tokens"] == 24576
    assert ("\\section" in latex_txt) or ("\\begin{" in latex_txt)

    # Tabular CSV metrics: valid CSV header + consistent 18 columns across complete rows
    csv_lines = [ln for ln in by_name["tabular_csv_metrics_24k"]["text"].splitlines() if ln.strip()]
    assert len(csv_lines) >= 100
    rows_parsed = list(csv.reader(io.StringIO("\n".join(csv_lines[:-1]))))
    n_cols = len(rows_parsed[0])
    assert n_cols == 18
    assert all(len(r) == n_cols for r in rows_parsed[1:50])
    assert by_name["tabular_csv_metrics_24k"]["n_tokens"] == 24576

    # Long-range cross-ref: exact 4k + 16k + 4k = 24,576t with SCHEMA_DEF and AUDIT_PASS
    lr = by_name["long_range_crossref_24k"]
    assert lr["tail_window_tokens"] == 4096
    assert "SCHEMA_DEF[" in lr["text"]
    assert "AUDIT_PASS_" in lr["text"]

    # Incompressible random 8 KB
    rnd = by_name["incompressible_random_8kb"]
    assert rnd["is_binary"] is True
    assert len(rnd["raw_bytes"]) == 8192
    assert rnd["n_tokens"] == 8192
    assert rnd["empirical_byte_entropy"] >= 7.95

    # 3. Classical baseline verification across all 7 corpora
    for corpus in corpora_a:
        cl = benchmark_classical_compressors_extended(corpus["raw_bytes"])
        for req_codec in ("gzip_9", "bz2_9", "lzma_9"):
            assert cl[req_codec]["available"] is True
            assert cl[req_codec]["bit_exact"] is True
        assert "zstd_19" in cl and "available" in cl["zstd_19"]
        assert "brotli_11" in cl and "available" in cl["brotli_11"]
        assert "best_classical" in cl
        if corpus["name"] == "incompressible_random_8kb":
            # Shannon's theorem: no lossless compressor can shrink cryptographic random bytes!
            assert cl["gzip_9"]["compressed_bytes"] > 8192
            assert cl["lzma_9"]["compressed_bytes"] > 8192
        else:
            assert cl["gzip_9"]["compression_ratio"] > 1.8
            assert cl["lzma_9"]["compression_ratio"] > 2.0


# ---------------------------------------------------------------------------
# Test 4: py_compile, --help CLI Check, Atomic JSON & 2.02 MiB Scorer Budget
# ---------------------------------------------------------------------------


def test_4_py_compile_cli_help_atomic_json_and_scorer_budget() -> None:
    script_path = os.path.join(ROOT, "eval_track_c2c_compression_optimal_6domains.py")
    py_compile.compile(script_path, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, script_path, "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--ckpt-out" in proc.stdout
    assert "--out" in proc.stdout
    assert "--only" in proc.stdout

    # Atomic merged JSON verification
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "sub", "c2c_out.json")
        _save_merged_atomic(p, "part1", {"ok": True, "score": 1.23})
        _save_merged_atomic(p, "part2", {"domains": 7})
        with open(p, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["part1"]["ok"] is True
        assert loaded["part2"]["domains"] == 7
        assert "last_updated" in loaded

    # Exact 2.02 MiB BF16 salience scorer budget check (M_sal=64, M_lat=0 on Qwen3.5-4B geometry)
    cfg = KVConsolidatorConfig(
        full_attn_layer_indices=FULL_LAYERS,
        num_kv_heads=4,
        num_q_heads=16,
        head_dim=256,
        rot_dim=64,
        m_salience=64,
        m_latent=0,
    )
    bank = Qwen35LearnedKVBank(cfg)
    scorer_params = sum(p.numel() for n, p in bank.named_parameters() if "scorer_" in n)
    scorer_bf16_mib = (scorer_params * 2) / (1024 ** 2)
    assert scorer_params == 1_056_800, f"Unexpected scorer param count: {scorer_params}"
    assert abs(scorer_bf16_mib - 2.016) < 0.01, f"Expected ~2.02 MiB BF16 scorer, got {scorer_bf16_mib:.3f} MiB"
