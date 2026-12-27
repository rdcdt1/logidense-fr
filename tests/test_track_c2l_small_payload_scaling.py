"""100% CPU Unit Tests for Stage D-11 (`Track C-2l`: Small-Payload Scaling Law +
`B=64` Micro-Packet Batching + Exact Self-Contained Model+Data Break-Even Amortization)
(`tests/test_track_c2l_small_payload_scaling.py`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES='-1'`, zero GPU/CUDA calls!):
  1. `compute_breakeven_amortization` exact closed-form math, break-even identity, monotonicity
     in corpus size & model size, non-beating edge case, and full `run_exp3_breakeven_amortization`.
  2. 8-scale payload slicing (`64 B -> 256 KB` + `1 MB` verified Stage D-7 anchor) across all
     4 real domains + `SHA256 == True` classical verification (`gzip -9`, `bz2 -9`, `lzma -9`) on
     every scale + live `evaluate_scale_point` (`full_kv` bit-exact AND `chunk_reset_4k` streaming)
     on a CPU mock CausalLM verifying `20 B` container header vs raw payload accounting.
  3. 64-packet micro-batch packing/unpacking (`pack_packet_tarball`, `benchmark_batch_classical_baselines`,
     and full `B = 64` simultaneous `compress_micro_packet_batch_turbo` /
     `decompress_micro_packet_batch_turbo` via `TurboBatchedQwen35Codec` on a CPU mock CausalLM)
     verifying `SHA256 == True` on ALL 64 independent variable-length packets simultaneously!
  4. `py_compile`, `--help` CLI smoke test, and pure-CPU `--only exp3` atomic JSON output test.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import py_compile
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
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

import eval_track_c2l_small_payload_scaling as c2l  # noqa: E402
from qwen35_neural_ppm_compressor import NeuralPPMConfig  # noqa: E402
from qwen35_turbo_codec import TurboBatchedQwen35Codec, TurboCodecConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Tiny CPU Mock CausalLM & Byte Tokenizer (Zero CUDA, Supports B = 1..64)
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


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int = 24, num_heads: int = 2, d_ff: int = 48) -> None:
        super().__init__()
        self.H = num_heads
        self.D = d_model // num_heads
        self.d_model = d_model
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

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
        h = self.norm2(h + self.fc2(F.silu(self.fc1(h))))
        return h, out_layer


class _TinyMockBackbone(nn.Module):
    def __init__(self, vocab_size: int = 257, d_model: int = 24, n_layers: int = 1) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(512, d_model)
        self.layers = nn.ModuleList([_TinyDecoderLayer(d_model=d_model) for _ in range(n_layers)])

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
        h = self.emb(input_ids) + self.pos_emb(position_ids.clamp(max=511))
        new_layers: list[_MockKVLayer] = []
        for idx, lyr in enumerate(self.layers):
            past_l = past_key_values.layers[idx] if (past_key_values is not None and idx < len(past_key_values.layers)) else None
            h, out_l = lyr(h, past_layer=past_l, use_cache=use_cache)
            if out_l is not None:
                new_layers.append(out_l)
        cache_out = past_key_values if (past_key_values is not None and use_cache) else (_MockCache(new_layers) if use_cache else None)
        return SimpleNamespace(last_hidden_state=h, past_key_values=cache_out)


class _TinyMockCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 257, d_model: int = 24, n_layers: int = 1) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, hidden_size=d_model, num_hidden_layers=n_layers)
        self.model = _TinyMockBackbone(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers)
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


class _ExactByteTokenizer:
    """Bijective UTF-8 byte tokenizer (`0..255` + `bos_token_id = 256`) for CPU end-to-end tests."""

    bos_token_id: int = 256
    eos_token_id: int = 256

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        return bytes(int(x) for x in ids if 0 <= int(x) <= 255).decode("utf-8")


# ---------------------------------------------------------------------------
# Test 1: `compute_breakeven_amortization` Exact Math & Monotonicity
# ---------------------------------------------------------------------------


def test_1_breakeven_amortization_exact_math_and_monotonicity() -> None:
    MIB = 1024 ** 2
    model_mb = 1142.13
    model_bytes = int(round(model_mb * MIB))
    r_nn = 12.2678
    r_lz = 3.4401

    res = c2l.compute_breakeven_amortization(
        model_bytes=model_bytes,
        r_neural=r_nn,
        r_classical=r_lz,
        corpus_sizes_mb=(100, 500, 1024, 10240, 102400),
    )

    # 1. Exact closed-form break-even formula: M / (1/R_lz - 1/R_nn)
    expected_be_bytes = model_bytes / ((1.0 / r_lz) - (1.0 / r_nn))
    expected_be_mb = expected_be_bytes / MIB
    assert res["beats_classical"] is True
    assert abs(res["breakeven_mb"] - expected_be_mb) < 0.02
    assert abs(res["breakeven_gb"] - (expected_be_mb / 1024.0)) < 0.001

    # 2. Exact break-even identity: at N_raw == N_breakeven, R_self_contained == r_classical!
    at_be = c2l.compute_breakeven_amortization(
        model_bytes=model_bytes,
        r_neural=r_nn,
        r_classical=r_lz,
        corpus_sizes_mb=(expected_be_mb,),
    )
    only_pt = next(iter(at_be["curve_by_corpus_size"].values()))
    assert abs(only_pt["self_contained_ratio"] - r_lz) < 1e-3
    assert abs(only_pt["net_savings_mb"]) < 0.05

    # 3. Strict monotonicity across corpus sizes: ratio increases, model_share decreases!
    labels = ("100MB", "500MB", "1GB", "10GB", "100GB")
    ratios = [res["curve_by_corpus_size"][k]["self_contained_ratio"] for k in labels]
    shares = [res["curve_by_corpus_size"][k]["model_share_pct"] for k in labels]
    for i in range(len(labels) - 1):
        assert ratios[i] < ratios[i + 1], f"Expected strictly increasing ratio: {ratios}"
        assert shares[i] > shares[i + 1], f"Expected strictly decreasing model share: {shares}"
    assert ratios[-1] < r_nn  # approaches r_nn asymptotically from below
    assert res["curve_by_corpus_size"]["100MB"]["beats_classical"] is False
    assert res["curve_by_corpus_size"]["10GB"]["beats_classical"] is True
    assert res["curve_by_corpus_size"]["100GB"]["beats_classical"] is True

    # 4. Strict monotonicity in model_bytes: smaller model -> smaller break-even & higher ratio!
    res_small = c2l.compute_breakeven_amortization(
        model_bytes=model_bytes // 2,
        r_neural=r_nn,
        r_classical=r_lz,
    )
    assert abs(res_small["breakeven_mb"] - (res["breakeven_mb"] / 2.0)) < 0.05
    for k in labels:
        assert (
            res_small["curve_by_corpus_size"][k]["self_contained_ratio"]
            > res["curve_by_corpus_size"][k]["self_contained_ratio"]
        )

    # 5. Non-beating edge case: r_neural <= r_classical -> no break-even!
    res_worse = c2l.compute_breakeven_amortization(
        model_bytes=model_bytes,
        r_neural=3.0,
        r_classical=3.5,
    )
    assert res_worse["beats_classical"] is False
    assert res_worse["breakeven_mb"] is None
    assert res_worse["breakeven_gb"] is None
    for pt in res_worse["curve_by_corpus_size"].values():
        assert pt["beats_classical"] is False

    # 6. Invalid inputs rejected cleanly
    with pytest.raises(ValueError):
        c2l.compute_breakeven_amortization(model_bytes=-1, r_neural=10.0, r_classical=3.0)
    with pytest.raises(ValueError):
        c2l.compute_breakeven_amortization(model_bytes=100, r_neural=0.0, r_classical=3.0)

    # 7. Full Exp 3 multi-model, multi-domain sweep consistency check
    exp3 = c2l.run_exp3_breakeven_amortization()
    assert set(exp3["models"].keys()) == {
        "full_4b_keep100",
        "logic_only_keep075",
        "logic_only_keep050",
        "logic_only_keep015",
    }
    # Verify expected exact physical INT4 body sizes (`1842, 1551, 1260, 852 MB`) & packed `~1142 MB`
    assert abs(exp3["models"]["full_4b_keep100"]["footprint_mb"]["body_int4_uncompressed"] - 1842.15) < 0.5
    assert abs(exp3["models"]["full_4b_keep100"]["footprint_mb"]["body_int4_byte_shuf4_lzma9"] - 1142.13) < 1.0
    assert abs(exp3["models"]["logic_only_keep075"]["footprint_mb"]["body_int4_uncompressed"] - 1551.05) < 0.5
    assert abs(exp3["models"]["logic_only_keep050"]["footprint_mb"]["body_int4_uncompressed"] - 1259.96) < 0.5
    assert abs(exp3["models"]["logic_only_keep015"]["footprint_mb"]["body_int4_uncompressed"] - 852.38) < 0.5

    for m_name, mv in exp3["models"].items():
        for dom in c2l.DEFAULT_DOMAINS:
            pk = mv["domains"][dom]["by_weight_packing"]["body_int4_byte_shuf4_lzma9"]
            un = mv["domains"][dom]["by_weight_packing"]["body_int4_uncompressed"]
            assert pk["beats_classical"] is True, f"{m_name}/{dom} should beat lzma-9"
            assert pk["breakeven_mb"] < un["breakeven_mb"], "Packed model must break even earlier than uncompressed!"
            assert set(pk["curve_by_corpus_size"].keys()) == {"100MB", "500MB", "1GB", "10GB", "100GB"}


# ---------------------------------------------------------------------------
# Test 2: 8-Scale Payload Slicing, Classical SHA-256 Verification & Mock Live Eval
# ---------------------------------------------------------------------------


def test_2_eight_scale_payload_slicing_classical_sha256_and_mock_scale_eval() -> None:
    sources = c2l.build_domain_source_texts(min_bytes=270_000)
    assert set(sources.keys()) == set(c2l.DEFAULT_DOMAINS)

    # Verify all 7 live scales (64 B .. 256 KB) across all 4 real domains
    for dom in c2l.DEFAULT_DOMAINS:
        src = sources[dom]
        assert len(src.encode("utf-8")) >= 262_144, f"{dom} source text too short!"
        for S in c2l.PAYLOAD_SCALES_BYTES:
            txt, raw_b, tids = c2l.slice_utf8_payload_exact_bytes(src, S, tok=None)
            assert tids is None
            assert 0 < len(raw_b) <= S
            assert len(raw_b) >= S - 3  # at most 3 bytes trimmed for multi-byte UTF-8 boundary
            assert txt.encode("utf-8") == raw_b

            # Classical baselines (`gzip -9`, `bz2 -9`, `lzma -9`) with strict SHA256 == True
            cls = c2l.benchmark_classical_verified(raw_b)
            assert cls["sha256"] == hashlib.sha256(raw_b).hexdigest()
            for cname in ("gzip_9", "bz2_9", "lzma_9"):
                assert cls[cname]["available"] is True
                assert cls[cname]["bit_exact"] is True
                assert cls[cname]["compressed_bytes"] > 0

            # Cold-start check at 64 B: lzma-9 suffers severe header + cold dict overhead (< 1.5x)!
            if S == 64:
                assert cls["lzma_9"]["compression_ratio"] < 1.5, (
                    f"Expected lzma-9 cold-start overhead at 64B on {dom}, got {cls['lzma_9']['compression_ratio']}"
                )

    # Verify the 8th scale anchor: Stage D-7 1,000,000 B enwik8 (`81,514 B`, `12.27x`, `0.652 bpb`)
    anchor = c2l.load_verified_stage_d7_enwik8_anchor()
    assert anchor["scale_bytes_target"] == 1_000_000
    assert anchor["raw_bytes"] == 1_000_000
    assert anchor["total_compressed_bytes"] == 81_514
    assert anchor["header_bytes"] == 20
    assert anchor["payload_bytes"] == 81_494
    assert abs(anchor["total_compression_ratio"] - 12.2678) < 0.01
    assert abs(anchor["total_bits_per_byte"] - 0.6521) < 0.002

    # End-to-end CPU mock CausalLM check of BOTH live bit-exact round-trip (`full_kv`) AND streaming (`chunk_reset_4k`)
    torch.manual_seed(202611)
    mock_lm = _TinyMockCausalLM(vocab_size=257, d_model=24, n_layers=1).eval()
    byte_tok = _ExactByteTokenizer()
    nppm_cfg = NeuralPPMConfig(
        use_causal_temp=True,
        use_neural_ppm=True,
        use_lz77_pointer=True,
        use_sparse_logit_bias=True,
    )

    pt_live = c2l.evaluate_scale_point(
        mock_lm,
        byte_tok,
        domain="structured_json_logs",
        source_text=sources["structured_json_logs"],
        target_bytes=64,
        nppm_cfg=nppm_cfg,
        bos_token_id=byte_tok.bos_token_id,
        live_roundtrip_max_bytes=64,
        is_hybrid_qwen35=False,
    )
    assert pt_live["method"] == "live_bit_exact_full_kv"
    assert pt_live["sha256_exact"] is True
    assert pt_live["folds"] == 0
    assert pt_live["header_bytes"] == 20
    assert pt_live["total_compressed_bytes"] == pt_live["header_bytes"] + pt_live["payload_bytes"]
    assert pt_live["payload_compression_ratio"] > pt_live["total_compression_ratio"]
    assert pt_live["header_overhead_pct"] > 0.0

    pt_stream = c2l.evaluate_scale_point(
        mock_lm,
        byte_tok,
        domain="structured_json_logs",
        source_text=sources["structured_json_logs"],
        target_bytes=128,
        nppm_cfg=nppm_cfg,
        bos_token_id=byte_tok.bos_token_id,
        live_roundtrip_max_bytes=64,
        prefill_chunk=64,
        is_hybrid_qwen35=False,
    )
    assert pt_stream["method"] == "chunk_reset_4k_streaming"
    assert pt_stream["header_bytes"] == 20
    assert pt_stream["total_compressed_bytes"] == pt_stream["header_bytes"] + pt_stream["payload_bytes"]

    # Cross-domain summary helper works cleanly
    summary_rows = c2l.summarize_exp1_scaling_curve({"structured_json_logs": [pt_live, pt_stream]})
    assert [r["scale_bytes"] for r in summary_rows] == [64, 128]


# ---------------------------------------------------------------------------
# Test 3: 64-Packet Micro-Batch Packing/Unpacking `SHA256 == True` on Mock LM
# ---------------------------------------------------------------------------


def test_3_b64_micro_packet_batch_packing_and_mock_lm_sha256_exact() -> None:
    sources = c2l.build_domain_source_texts(min_bytes=120_000)
    byte_tok = _ExactByteTokenizer()

    # 1. Tarball pack/unpack round-trip & corruption checks
    raw_pkts_small = [f"pkt-{i:02d}:payload-{i*17}".encode("utf-8") for i in range(64)]
    tar = c2l.pack_packet_tarball(raw_pkts_small)
    assert c2l.unpack_packet_tarball(tar) == raw_pkts_small
    with pytest.raises(ValueError):
        c2l.unpack_packet_tarball(b"BAD!" + tar[4:])
    with pytest.raises(ValueError):
        c2l.unpack_packet_tarball(tar[:-3])

    # 2. Build 64 independent packets for BOTH json_telemetry and mixed_telemetry_code
    for mode in ("json_telemetry", "mixed_telemetry_code"):
        pkts = c2l.build_micro_packet_batch(
            sources, n_packets=64, packet_bytes=256, mode=mode, tok=byte_tok
        )
        assert len(pkts) == 64
        assert len({p["sha256"] for p in pkts}) == 64, f"Expected 64 unique packets in {mode}!"
        cls_batch = c2l.benchmark_batch_classical_baselines([p["raw_bytes"] for p in pkts])
        assert cls_batch["n_packets"] == 64
        for cname in ("gzip_9", "bz2_9", "lzma_9"):
            assert cls_batch["per_packet"][cname]["all_packets_sha256_exact"] is True
            assert cls_batch["per_packet"][cname]["exact_packets"] == 64
            assert cls_batch["concatenated_batch"][cname]["all_packets_sha256_exact"] is True
            assert cls_batch["concatenated_batch"][cname]["exact_packets"] == 64
        # Concatenated-batch classical MUST beat per-packet classical on repetitive JSON/code!
        assert (
            cls_batch["concatenated_batch"]["lzma_9"]["total_compressed_bytes"]
            < cls_batch["per_packet"]["lzma_9"]["total_compressed_bytes"]
        )

    # 3. Full B = 64 simultaneous micro-packet batch encode + decode on CPU mock CausalLM!
    # Use variable-length packets (18..42 bytes each) AND top_k = 16 (forcing genuine out-of-top-K escapes!)
    torch.manual_seed(202612)
    mock_lm = _TinyMockCausalLM(vocab_size=257, d_model=24, n_layers=1).eval()

    var_pkts: list[dict[str, Any]] = []
    js_src = sources["structured_json_logs"]
    py_src = sources["python_codebase"]
    for i in range(64):
        p_len = 18 + (i % 25)  # genuine variable lengths 18..42 bytes across the 64 streams!
        src = js_src if (i % 2 == 0) else py_src
        txt, raw_b, tids = c2l.slice_utf8_payload_exact_bytes(src, p_len, tok=byte_tok, byte_offset=i * 317)
        assert tids is not None and len(tids) > 0
        var_pkts.append({
            "text": txt,
            "raw_bytes": raw_b,
            "sha256": hashlib.sha256(raw_b).hexdigest(),
            "token_ids": tids,
        })

    tok_lists = [p["token_ids"] for p in var_pkts]
    total_raw_b = sum(len(p["raw_bytes"]) for p in var_pkts)

    for top_k in (16, 64):
        cfg = TurboCodecConfig(
            n_streams=64,
            top_k=top_k,
            prefix_len=0,
            mode="exact_symmetric_cg",
            use_cudagraph=False,
            bos_token_id=byte_tok.bos_token_id,
        )
        codec = TurboBatchedQwen35Codec(mock_lm, byte_tok, cfg=cfg)
        bitstream, enc_stats = c2l.compress_micro_packet_batch_turbo(
            codec, tok_lists, raw_bytes_total=total_raw_b
        )
        dec_lists, dec_stats = c2l.decompress_micro_packet_batch_turbo(
            codec, bitstream, raw_bytes_total=total_raw_b
        )

        assert enc_stats["n_packets"] == 64
        assert dec_stats["n_packets"] == 64
        assert enc_stats["header_bytes"] == 32 + 8 * 64  # exact .q35t container header = 544 B
        assert len(dec_lists) == 64
        if top_k == 16:
            assert enc_stats["escape_count"] > 0, "Expected genuine top-K escape events at top_k=16!"
            assert dec_stats["escape_count"] == enc_stats["escape_count"]

        for i in range(64):
            assert dec_lists[i] == tok_lists[i], f"Packet {i} token mismatch at top_k={top_k}!"
            dec_txt = byte_tok.decode(dec_lists[i])
            assert hashlib.sha256(dec_txt.encode("utf-8")).hexdigest() == var_pkts[i]["sha256"], (
                f"Packet {i} SHA-256 mismatch at top_k={top_k}!"
            )


# ---------------------------------------------------------------------------
# Test 4: `py_compile`, `--help`, and Pure-CPU `--only exp3` CLI Smoke Test
# ---------------------------------------------------------------------------


def test_4_py_compile_cli_help_and_cpu_exp3_smoke(tmp_path: Path) -> None:
    script_path = os.path.join(ROOT, "eval_track_c2l_small_payload_scaling.py")
    py_compile.compile(script_path, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    proc_help = subprocess.run(
        [sys.executable, script_path, "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc_help.returncode == 0, f"--help failed: {proc_help.stderr}"
    assert "Stage D-11" in proc_help.stdout
    assert "--batch-packets" in proc_help.stdout

    # Run pure-CPU `--only exp3` end-to-end and verify atomic JSON output!
    out_json = tmp_path / "c2l_exp3_smoke.json"
    proc_e3 = subprocess.run(
        [sys.executable, script_path, "--only", "exp3", "--out", str(out_json)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc_e3.returncode == 0, f"--only exp3 failed: {proc_e3.stderr}"
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"]["status"] == "complete"
    assert "exp3_breakeven_amortization" in data
    assert "full_4b_keep100" in data["exp3_breakeven_amortization"]["models"]
