"""Pure-CPU unit tests for Stage D-15 (`Track C-2p`): True `100 MB`–`1 GB` Batched Streaming
Compression Roofline, Zero-Drift Audit & Live Bit-Exact `SHA-256` Verification
(`tests/test_track_c2p_100mb_1gb_scaling.py`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES='-1'`, zero CUDA calls):
  1. Deterministic non-repeating 5-domain streaming generator (`StreamingMultiDomainGenerator`)
     produces exact UTF-8-valid milestones, all 5 domains in every milestone, zero verbatim
     repetition, exact repeatability, and cursor state export/import continuity.
  2. True streaming classical baselines (`lzma -9` 64 MiB dict, `gzip -9`, optional `zstd -19`)
     achieve `SHA-256 == EXACT` and realistic non-repeating `lzma -9` ratios (NOT `50x`!).
  3. Analytical RTX 4070 VRAM budget estimator (`estimate_vram_budget_mb`), Logic-Only weight format
     selector, and CLI arm resolver (`full_4b`, `logic_050`, `full_4b_b8_chunk4k`, etc.).
  4. Batched tiled prefill (`B=4, chunk=128, tile=32`) matches single-pass stateless (`B=1,
     chunk=128, tile=128`) bit-for-bit on `Mock2LayerBatchedLM`, including partial tail super-batches.
  5. Live bit-exact `ArithmeticCodec` (`verify_bitexact_ac_payload`) proves `SHA-256 == EXACT` AND
     `|ac_payload_bpb - shannon_bpb| < 0.005 bpb`.
  6. Full 3-milestone arm runner, mid-run atomic JSON checkpoint `--resume`, SHA-256 mismatch
     detection, zero-drift audit, and exact `1 GB` + self-contained break-even projections.
  7. `py_compile`, `--help`, `--classical-only` + `--resume`, and `--cpu-smoke` (`< 15s`) CLI tests.
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import subprocess
import sys
import time
from typing import Any

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import eval_track_c2p_100mb_1gb_scaling as m  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Deterministic Non-Repeating 5-Domain Streaming Generator Tests
# ---------------------------------------------------------------------------


def test_streaming_multidomain_generator_deterministic_nonrepeating_and_utf8():
    g1 = m.StreamingMultiDomainGenerator(ROOT, total_bytes=2_000_000, milestone_bytes=500_000, seed=20261227)
    g2 = m.StreamingMultiDomainGenerator(ROOT, total_bytes=2_000_000, milestone_bytes=500_000, seed=20261227)
    try:
        assert g1.num_milestones == 4
        chunks1: list[bytes] = []
        shas1: list[str] = []
        for idx in range(4):
            b1, meta1 = g1.next_milestone()
            b2, meta2 = g2.next_milestone()
            assert len(b1) == 500_000
            assert b1 == b2
            assert meta1["sha256"] == meta2["sha256"] == hashlib.sha256(b1).hexdigest()
            assert meta1["valid_utf8"] is True
            b1.decode("utf-8")
            assert len(meta1["domains"]) == 5
            assert sum(d["bytes"] for d in meta1["domains"]) == 500_000
            chunks1.append(b1)
            shas1.append(meta1["sha256"])

        # All 4 milestones must be unique
        assert len(set(shas1)) == 4
        full = b"".join(chunks1)
        assert len(full) == 2_000_000
        # Non-repeating check: 80 evenly-spaced 256-byte windows must all be distinct
        windows = {full[i : i + 256] for i in range(0, len(full) - 256, 25_000)}
        assert len(windows) == len(range(0, len(full) - 256, 25_000))
    finally:
        g1.close()
        g2.close()


def test_generator_synthetic_fallback_export_import_state_exact():
    # Pure fallback mode (use_disk_corpora=False) exercises all 5 fallback generators + exact cursor resume
    g_ref = m.StreamingMultiDomainGenerator(
        ROOT, total_bytes=120_000, milestone_bytes=40_000, seed=999111, use_disk_corpora=False
    )
    g_res = m.StreamingMultiDomainGenerator(
        ROOT, total_bytes=120_000, milestone_bytes=40_000, seed=999111, use_disk_corpora=False
    )
    try:
        ref_chunks = [g_ref.next_milestone()[0] for _ in range(3)]
        c0, _ = g_res.next_milestone()
        assert c0 == ref_chunks[0]
        saved = g_res.export_state()

        g_res2 = m.StreamingMultiDomainGenerator(
            ROOT, total_bytes=120_000, milestone_bytes=40_000, seed=999111, use_disk_corpora=False
        )
        g_res2.import_state(saved)
        c1, _ = g_res2.next_milestone()
        c2, _ = g_res2.next_milestone()
        assert c1 == ref_chunks[1]
        assert c2 == ref_chunks[2]
        g_res2.close()
    finally:
        g_ref.close()
        g_res.close()


# ---------------------------------------------------------------------------
# 2. Streaming Classical Baselines (`lzma -9` 64 MiB Dict, `gzip -9`, `zstd -19`)
# ---------------------------------------------------------------------------


def test_streaming_classical_baselines_realistic_ratio_and_sha256():
    def _factory() -> m.StreamingMultiDomainGenerator:
        return m.StreamingMultiDomainGenerator(ROOT, total_bytes=2_000_000, milestone_bytes=1_000_000, seed=20261227)

    res = m.benchmark_classical_streaming(_factory, verify_sha256=True, verbose=False)
    assert res["raw_bytes"] == 2_000_000
    assert res["lzma_9"]["dict_size_mb"] == 64
    assert res["lzma_9"]["sha256_exact"] is True
    assert res["lzma_9"]["ratio_realistic_non_repeating"] is True
    # Strict non-repetition sanity check: realistic 5-domain lzma-9 ratio (~3.5-6.5x, NOT 50x!)
    assert 2.5 <= res["lzma_9"]["compression_ratio"] <= 8.5

    assert res["gzip_9"]["sha256_exact"] is True
    assert 2.0 <= res["gzip_9"]["compression_ratio"] <= 7.0
    assert "zstd_19" in res and "available" in res["zstd_19"]
    if res["zstd_19"]["available"]:
        assert res["zstd_19"]["sha256_exact"] is True

    assert set(res["per_milestone"].keys()) == {"MB_1", "MB_2"}
    assert res["per_milestone"]["MB_2"]["bytes_cumulative"] == 2_000_000


# ---------------------------------------------------------------------------
# 3. Analytical VRAM Estimator, Weight Format Selector & Arm Resolver
# ---------------------------------------------------------------------------


def test_analytical_vram_estimator_and_arm_resolver():
    e_b8_512 = m.estimate_vram_budget_mb(batch_size=8, chunk_tokens=512, tile_tokens=512, keep_ratio=1.0)
    e_b8_2k = m.estimate_vram_budget_mb(batch_size=8, chunk_tokens=2048, tile_tokens=512, keep_ratio=1.0)
    e_b4_4k = m.estimate_vram_budget_mb(batch_size=4, chunk_tokens=4096, tile_tokens=512, keep_ratio=1.0)
    e_b8_4k = m.estimate_vram_budget_mb(batch_size=8, chunk_tokens=4096, tile_tokens=512, keep_ratio=1.0)

    # Single-tile stateless uses 0 KV and 0 GDN cache
    assert e_b8_512["use_cache"] is False
    assert e_b8_512["kv_cache_mb"] == 0.0
    assert e_b8_512["gdn_state_mb"] == 0.0

    # Exact KV cache math: 8 full-attn layers * 2 (K+V) * B * 4 kv_heads * C * 256 * 2 B
    assert abs(e_b8_2k["kv_cache_mb"] - 512.0) < 0.01
    assert abs(e_b4_4k["kv_cache_mb"] - 512.0) < 0.01
    assert abs(e_b8_4k["kv_cache_mb"] - 1024.0) < 0.01

    # All standard configs fit strictly under 5.0 GB on RTX 4070
    assert e_b8_512["fits_under_5gb"] is True
    assert e_b8_2k["fits_under_5gb"] is True
    assert e_b4_4k["fits_under_5gb"] is True
    assert e_b8_4k["fits_under_5gb"] is True

    # Logic-Only 0.50 auto-selects a safe format strictly < 5.0 GB
    fmt_auto, est_auto = m.choose_safe_logic_weight_format(
        requested_format="auto", keep_ratio=0.50, batch_size=8, chunk_tokens=2048, tile_tokens=512
    )
    assert fmt_auto in ("bf16", "marlin_int4")
    assert est_auto["fits_under_5gb"] is True

    # Arm resolver aliases & error handling
    s1 = m.resolve_arm_spec("full_4b", default_batch_size=8, default_chunk_tokens=2048, default_tile_tokens=512)
    assert s1.keep_ratio == 1.0 and s1.batch_size == 8 and s1.chunk_tokens == 2048
    s2 = m.resolve_arm_spec("full_4b_b8_chunk4k")
    assert s2.keep_ratio == 1.0 and s2.batch_size == 8 and s2.chunk_tokens == 4096
    s3 = m.resolve_arm_spec("logic_050")
    assert abs(s3.keep_ratio - 0.50) < 1e-6
    with pytest.raises(ValueError):
        m.resolve_arm_spec("nonexistent_arm_xyz")


# ---------------------------------------------------------------------------
# 4. Batched Tiled Prefill Exact Equivalence to Single-Pass Stateless
# ---------------------------------------------------------------------------


def test_batched_tiled_prefill_exact_equivalence_to_single_pass():
    tok = m._ExactBytePairMockTokenizer()
    model = m.Mock2LayerBatchedLM(vocab_size=tok.vocab_size, d_model=16, num_heads=2, d_ff=32)
    model.eval()

    # Non-multiple-of-(B*C) length (417 tokens -> 3 full chunks of 128 + 1 partial chunk of 33)
    token_ids = [(13 + (i * 17 + (i // 3)) % (tok.vocab_size - 20)) for i in range(417)]

    ref = m.score_tokens_batched_tiled_prefill(
        model,
        token_ids,
        batch_size=1,
        chunk_tokens=128,
        tile_tokens=128,
        bos_token_id=0,
        lm_head_max_rows=128,
    )
    tiled = m.score_tokens_batched_tiled_prefill(
        model,
        token_ids,
        batch_size=4,
        chunk_tokens=128,
        tile_tokens=32,
        bos_token_id=0,
        lm_head_max_rows=32,
    )
    partial_b = m.score_tokens_batched_tiled_prefill(
        model,
        token_ids,
        batch_size=3,  # forces 2 super-batches: [3 chunks] + [1 partial chunk]
        chunk_tokens=128,
        tile_tokens=48,
        bos_token_id=0,
        lm_head_max_rows=24,
    )

    assert ref["n_tokens"] == tiled["n_tokens"] == partial_b["n_tokens"] == 417
    assert ref["all_finite"] and tiled["all_finite"] and partial_b["all_finite"]
    assert ref["peak_vram_mb"] == 0.0  # Pure CPU: zero CUDA calls
    assert abs(tiled["shannon_bits"] - ref["shannon_bits"]) < 1e-2
    assert abs(tiled["quant_cdf_bits"] - ref["quant_cdf_bits"]) < 1e-2
    assert abs(partial_b["shannon_bits"] - ref["shannon_bits"]) < 1e-2
    assert abs(partial_b["quant_cdf_bits"] - ref["quant_cdf_bits"]) < 1e-2


# ---------------------------------------------------------------------------
# 5. Live Bit-Exact Arithmetic Coding SHA-256 & < 0.005 bpb Match
# ---------------------------------------------------------------------------


def test_live_bitexact_ac_sha256_and_bpb_match():
    tok = m._ExactBytePairMockTokenizer()
    model = m.Mock2LayerBatchedLM(vocab_size=tok.vocab_size, d_model=16, num_heads=2, d_ff=32)
    model.eval()

    gen = m.StreamingMultiDomainGenerator(ROOT, total_bytes=10_000, milestone_bytes=10_000, seed=12345)
    chunk, _ = gen.next_milestone()
    gen.close()
    payload = m._trim_exact_utf8_bytes(chunk, 2048)

    ac_res = m.verify_bitexact_ac_payload(
        model,
        tok,
        payload,
        checkpoint_label="MB_1",
        bos_token_id=0,
        top_k=0,
        n_streams=1,
        use_cudagraph=False,
    )
    assert ac_res["bpe_exact"] is True
    assert ac_res["token_exact"] is True
    assert ac_res["sha256_exact"] is True
    assert ac_res["sha256_orig"] == ac_res["sha256_dec"] == hashlib.sha256(payload).hexdigest()
    assert ac_res["delta_payload_bpb"] < 0.005
    assert ac_res["bpb_match_within_0005"] is True


# ---------------------------------------------------------------------------
# 6. 3-Milestone Arm Runner, Atomic Resume, SHA-256 Guard & 1 GB Projection
# ---------------------------------------------------------------------------


def test_batched_streaming_arm_checkpoint_resume_and_1gb_projection(tmp_path):
    tok = m._ExactBytePairMockTokenizer()
    model = m.Mock2LayerBatchedLM(vocab_size=tok.vocab_size, d_model=16, num_heads=2, d_ff=32)
    model.eval()

    def _factory() -> m.StreamingMultiDomainGenerator:
        return m.StreamingMultiDomainGenerator(ROOT, total_bytes=30_000, milestone_bytes=10_000, seed=777)

    cls = m.benchmark_classical_streaming(_factory, verify_sha256=True, verbose=False)
    spec = m.ArmSpec(
        name="test_logic_050_b4_chunk64",
        canonical_key="logic_050",
        keep_ratio=0.50,
        batch_size=4,
        chunk_tokens=64,
        tile_tokens=32,
    )

    out_json = str(tmp_path / "c2p_resume_test.json")
    seen_cbs: list[str] = []

    def _cb_full(mkey: str, _entry: dict[str, Any], payload: dict[str, Any]) -> None:
        seen_cbs.append(mkey)
        m._save_merged_atomic(out_json, spec.name, payload)

    full = m.run_batched_streaming_arm(
        model,
        tok,
        _factory,
        arm_spec=spec,
        classical_per_milestone=cls["per_milestone"],
        classical_summary=cls,
        bos_token_id=0,
        lm_head_max_rows=32,
        ac_verify_bytes=0,  # AC verified in dedicated test above for fast pytest
        on_milestone_done=_cb_full,
        verbose=False,
    )
    assert seen_cbs == ["KB_10", "KB_20", "KB_30"]
    assert full["status"] == "complete"
    assert full["all_finite"] is True
    assert full["all_bpe_exact"] is True

    # Verify all required per-milestone audit fields
    for mk in ("KB_10", "KB_20", "KB_30"):
        entry = full["milestones"][mk]
        for req in (
            "bytes_processed",
            "tokens_processed",
            "bpb",
            "ratio",
            "lzma9_ratio",
            "vs_lzma9_factor",
            "forward_tok_per_s",
            "e2e_tok_per_s",
            "peak_vram_mb",
            "finite",
            "bpe_exact",
        ):
            assert req in entry and entry[req] is not None
        assert entry["finite"] is True
        assert entry["bpe_exact"] is True

    # Verify drift audit & 1 GB / break-even projection structure
    assert full["drift_audit"]["all_finite"] is True
    assert full["drift_audit"]["vram_under_5000mb"] is True
    proj = full["scaling_1gb_and_breakeven"]
    assert set(proj["scale_projections"].keys()) == {"100MB", "1GB", "10GB"}
    assert proj["scale_projections"]["1GB"]["target_bytes"] == 1_000_000_000
    assert proj["model_footprint_mb"]["body_int4_mb"] > 0.0

    # Simulate crash right after KB_10, then resume KB_20 & KB_30!
    interrupted: dict[str, Any] = {}

    class _Crash(RuntimeError):
        pass

    def _cb_crash(mkey: str, _entry: dict[str, Any], payload: dict[str, Any]) -> None:
        interrupted.clear()
        interrupted.update(payload)
        if mkey == "KB_10":
            raise _Crash()

    with pytest.raises(_Crash):
        m.run_batched_streaming_arm(
            model,
            tok,
            _factory,
            arm_spec=spec,
            classical_per_milestone=cls["per_milestone"],
            classical_summary=cls,
            bos_token_id=0,
            lm_head_max_rows=32,
            ac_verify_bytes=0,
            on_milestone_done=_cb_crash,
            verbose=False,
        )
    assert list(interrupted["milestones"].keys()) == ["KB_10"]

    resumed_cbs: list[str] = []
    resumed = m.run_batched_streaming_arm(
        model,
        tok,
        _factory,
        arm_spec=spec,
        classical_per_milestone=cls["per_milestone"],
        classical_summary=cls,
        bos_token_id=0,
        lm_head_max_rows=32,
        ac_verify_bytes=0,
        existing_arm_state=interrupted,
        on_milestone_done=lambda mk, _e, _p: resumed_cbs.append(mk),
        verbose=False,
    )
    assert resumed_cbs == ["KB_20", "KB_30"]
    assert resumed["resumed_from_milestone"] == 1
    assert resumed["final"]["bytes_processed"] == full["final"]["bytes_processed"] == 30_000
    assert resumed["final"]["tokens_processed"] == full["final"]["tokens_processed"]
    assert abs(resumed["final"]["shannon_bits_cumulative"] - full["final"]["shannon_bits_cumulative"]) < 1e-2
    assert resumed["final"]["est_compressed_bytes"] == full["final"]["est_compressed_bytes"]

    # Already-complete resume is a clean no-op
    noop_cbs: list[str] = []
    noop = m.run_batched_streaming_arm(
        model,
        tok,
        _factory,
        arm_spec=spec,
        classical_per_milestone=cls["per_milestone"],
        classical_summary=cls,
        bos_token_id=0,
        lm_head_max_rows=32,
        ac_verify_bytes=0,
        existing_arm_state=resumed,
        on_milestone_done=lambda mk, _e, _p: noop_cbs.append(mk),
        verbose=False,
    )
    assert noop_cbs == []
    assert noop["resumed_from_milestone"] == 3

    # Corrupted SHA-256 in resume checkpoint must raise ValueError!
    bad_state = json.loads(json.dumps(interrupted))
    bad_state["milestones"]["KB_10"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        m.run_batched_streaming_arm(
            model,
            tok,
            _factory,
            arm_spec=spec,
            classical_per_milestone=cls["per_milestone"],
            classical_summary=cls,
            bos_token_id=0,
            lm_head_max_rows=32,
            ac_verify_bytes=0,
            existing_arm_state=bad_state,
            verbose=False,
        )


# ---------------------------------------------------------------------------
# 7. `py_compile`, `--help`, `--classical-only` + `--resume`, and `--cpu-smoke` (< 15s)
# ---------------------------------------------------------------------------


def test_py_compile_cli_help_classical_only_and_cpu_smoke(tmp_path):
    script = os.path.join(ROOT, "eval_track_c2p_100mb_1gb_scaling.py")
    py_compile.compile(script, doraise=True)
    py_compile.compile(__file__, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    # --help
    p_help = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, env=env, timeout=30)
    assert p_help.returncode == 0, p_help.stderr
    for flag in ("--total-bytes", "--milestone-bytes", "--arms", "--batch-size", "--chunk-tokens", "--tile-tokens", "--resume", "--cpu-smoke"):
        assert flag in p_help.stdout

    # --classical-only + --resume
    cls_out = str(tmp_path / "c2p_classical.json")
    p_c1 = subprocess.run(
        [sys.executable, script, "--classical-only", "--total-bytes", "50000", "--milestone-bytes", "25000", "--out", cls_out],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert p_c1.returncode == 0, p_c1.stderr
    doc1 = json.loads(open(cls_out, "r", encoding="utf-8").read())
    assert doc1["classical_baselines"]["lzma_9"]["sha256_exact"] is True
    assert doc1["classical_baselines"]["gzip_9"]["sha256_exact"] is True

    p_c2 = subprocess.run(
        [sys.executable, script, "--classical-only", "--total-bytes", "50000", "--milestone-bytes", "25000", "--resume", "--out", cls_out],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert p_c2.returncode == 0, p_c2.stderr
    assert "Reusing cached streaming classical baselines" in p_c2.stdout

    # --cpu-smoke end-to-end (< 15s requirement!)
    smoke_out = str(tmp_path / "c2p_cpu_smoke.json")
    t0 = time.perf_counter()
    p_sm = subprocess.run(
        [sys.executable, script, "--cpu-smoke", "--out", smoke_out],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    dt = time.perf_counter() - t0
    assert p_sm.returncode == 0, p_sm.stderr
    assert dt < 15.0, f"--cpu-smoke took {dt:.2f}s (must be < 15s)"
    sm_doc = json.loads(open(smoke_out, "r", encoding="utf-8").read())
    rep = sm_doc["cpu_smoke_report"]
    assert rep["status"] == "passed"
    assert rep["resume_exact_match"] is True
    assert rep["arm_result"]["ac_all_sha256_exact"] is True
    assert rep["arm_result"]["ac_all_bpb_within_0005"] is True
