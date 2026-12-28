"""Pure-CPU Verification Suite (`tests/test_compression_arena.py`) for the
Compression Optimization Arena (`bench_compression_arena.py` & `compression_lab/candidate_codec.py`).

CRITICAL: Runs 100% on pure CPU (`CUDA_VISIBLE_DEVICES=-1`) with ZERO CUDA calls!

Verifies:
  1. `py_compile` cleanly passes on `bench_compression_arena.py` and `compression_lab/candidate_codec.py`
  2. Locked `1.00 MiB` (`4 x 262,144 B`) 4-domain real corpus builder (exact sizes, UTF-8 validity,
     realistic `lzma -9` & `gzip -9`, deterministic SHA-256 cache reload, 3 x `16,384 B` prefixes)
  3. Anti-gaming gates:
       - Rejects corrupted bitstream / mismatched recovery (`SHA256 = False`)
       - Rejects `peak_vram_mb >= 6200.0`
       - Rejects inflated/cheating `shannon_bpb` mismatch (`|ac_bpb - shannon_bpb| > 0.01`)
       - Rejects fake/cheating `score_domain_tokens` returning bogus tiny bpb inconsistent with
         the real bit-exact `16 KB` bitstream
  4. Leaderboard TSV + History JSONL + Automatic Pareto Snapshotter (`mode=quick` never pollutes
     `mode=full` Pareto records; `mode=full` PASS records create `snapshots/iter_XXX_<tag>_candidate_codec.py`)
  5. Exact signature compatibility between `candidate_codec.py` and `qwen35_ssac_codec.py` /
     `eval_track_c2q_self_healed_logic_compressor.py` / `eval_track_c2p_100mb_1gb_scaling.py`
  6. `--cpu-smoke` CLI subprocess exits 0 cleanly under `CUDA_VISIBLE_DEVICES=-1`!
"""
from __future__ import annotations

import copy
import inspect
import json
import os
import py_compile
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import bench_compression_arena as arena  # noqa: E402
from compression_lab import candidate_codec  # noqa: E402
from eval_track_c2p_100mb_1gb_scaling import (  # noqa: E402
    _ExactBytePairMockTokenizer,
    score_tokens_batched_tiled_prefill,
)
from eval_track_c2q_self_healed_logic_compressor import (  # noqa: E402
    MarlinSlicedSwiGLUMLP,
    MockSwiGLULM,
    apply_healed_logic_mlp_checkpoint,
)
from qwen35_ssac_codec import (  # noqa: E402
    SSACConfig,
    compress_tokens_ssac,
    decompress_tokens_ssac,
)


# ---------------------------------------------------------------------------
# Shared Pure-CPU Fixtures (Fast Mock Model + Small Corpus Slice)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cpu_mock_model_and_tok() -> tuple[MockSwiGLULM, _ExactBytePairMockTokenizer]:
    tok = _ExactBytePairMockTokenizer()
    model = MockSwiGLULM(vocab_size=tok.vocab_size, d_model=32, num_heads=2, d_ff=64, num_layers=2)
    model.eval()
    return model, tok


@pytest.fixture(scope="module")
def locked_full_corpus(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    cache_dir = str(tmp_path_factory.mktemp("arena_corpus_cache"))
    return arena.build_or_load_arena_corpus(
        root_dir=ROOT,
        cache_dir=cache_dir,
        domain_bytes=arena.DOMAIN_TARGET_BYTES,
        bitexact_bytes=arena.BITEXACT_TARGET_BYTES,
        force_rebuild=True,
    )


@pytest.fixture(scope="module")
def tiny_smoke_corpus(locked_full_corpus: dict[str, Any]) -> dict[str, Any]:
    return arena.slice_corpus_for_mode(
        locked_full_corpus,
        domain_bytes=1_024,
        bitexact_bytes=512,
    )


# ---------------------------------------------------------------------------
# 1. `py_compile` Preflight Verification
# ---------------------------------------------------------------------------


def test_py_compile_all_arena_files() -> None:
    targets = [
        os.path.join(ROOT, "bench_compression_arena.py"),
        os.path.join(ROOT, "compression_lab", "__init__.py"),
        os.path.join(ROOT, "compression_lab", "candidate_codec.py"),
    ]
    for path in targets:
        assert os.path.isfile(path), f"Missing required file: {path}"
        py_compile.compile(path, doraise=True)

    ok, err = arena.preflight_compile_candidate(os.path.join(ROOT, "compression_lab", "candidate_codec.py"))
    assert ok and err is None


# ---------------------------------------------------------------------------
# 2. Locked 1.00 MiB 4-Domain Real Corpus Builder & Deterministic Cache
# ---------------------------------------------------------------------------


def test_locked_1mib_4domain_corpus_builder_and_cache(
    locked_full_corpus: dict[str, Any],
    tmp_path: Path,
) -> None:
    meta = locked_full_corpus["cache_meta"]
    assert meta["schema"] == arena.CORPUS_SCHEMA_VERSION
    assert meta["domain_target_bytes"] == 262_144
    assert meta["total_bytes"] == 1_048_576
    assert meta["bitexact_target_bytes"] == 16_384

    # Verify exact 262,144 B per domain, UTF-8 validity, and realistic classical lzma-9 / gzip-9
    for dom in arena.DOMAIN_ORDER:
        raw = locked_full_corpus["domains"][dom]
        assert len(raw) == 262_144
        raw.decode("utf-8")
        c = meta["domains"][dom]["classical"]
        assert 1.3 <= c["lzma9_ratio"] <= 20.0, f"Unrealistic lzma-9 ratio on {dom}: {c}"
        assert 1.2 <= c["gzip9_ratio"] <= 15.0, f"Unrealistic gzip-9 ratio on {dom}: {c}"
        assert 0.4 <= c["lzma9_bpb"] <= 6.5

    # Verify exact 16,384 B bit-exact payloads match parent domain prefixes
    for be_name, parent_dom in arena.BITEXACT_DOMAINS:
        be_raw = locked_full_corpus["bitexact_payloads"][be_name]
        assert len(be_raw) == 16_384
        be_raw.decode("utf-8")
        assert meta["bitexact_payloads"][be_name]["parent_domain"] == parent_dom

    # Verify cache reload returns rebuilt=False with byte-identical SHA-256
    cache_dir = os.path.dirname(locked_full_corpus["cache_path"])
    reloaded = arena.build_or_load_arena_corpus(
        root_dir=ROOT,
        cache_dir=cache_dir,
        domain_bytes=arena.DOMAIN_TARGET_BYTES,
        bitexact_bytes=arena.BITEXACT_TARGET_BYTES,
        force_rebuild=False,
    )
    assert reloaded["rebuilt"] is False
    assert reloaded["cache_meta"]["total_sha256"] == meta["total_sha256"]
    for dom in arena.DOMAIN_ORDER:
        assert reloaded["domains"][dom] == locked_full_corpus["domains"][dom]

    # Verify independent fresh rebuild into a second dir produces IDENTICAL SHA-256 (100% deterministic!)
    rebuilt2 = arena.build_or_load_arena_corpus(
        root_dir=ROOT,
        cache_dir=str(tmp_path / "fresh_cache"),
        domain_bytes=arena.DOMAIN_TARGET_BYTES,
        bitexact_bytes=arena.BITEXACT_TARGET_BYTES,
        force_rebuild=True,
    )
    assert rebuilt2["rebuilt"] is True
    assert rebuilt2["cache_meta"]["total_sha256"] == meta["total_sha256"]
    for dom in arena.DOMAIN_ORDER:
        assert rebuilt2["cache_meta"]["domains"][dom]["sha256"] == meta["domains"][dom]["sha256"]


# ---------------------------------------------------------------------------
# 3. Anti-Gaming Gate Verification (SHA-256, Peak VRAM, AC/Shannon, Prefix)
# ---------------------------------------------------------------------------


def _make_wrapper_module(
    *,
    corrupt_recovery: bool = False,
    corrupt_standalone_decode: bool = False,
    fake_shannon_bpb: float | None = None,
    raw_non_q35s_bitstream: bool = False,
    fake_scored_bpb: float | None = None,
) -> types.SimpleNamespace:
    def _prep(model: Any, tok: Any) -> dict[str, Any]:
        return candidate_codec.prepare_codec_state(model, tok)

    def _score(model: Any, tok: Any, token_ids: Any, raw_bytes: bytes, domain_name: str, state: dict[str, Any]) -> dict[str, Any]:
        res = candidate_codec.score_domain_tokens(model, tok, token_ids, raw_bytes, domain_name, state)
        if fake_scored_bpb is not None:
            res = dict(res)
            res["effective_bpb"] = float(fake_scored_bpb)
            res["shannon_bpb"] = float(fake_scored_bpb)
        return res

    def _bitexact(model: Any, tok: Any, raw_bytes: bytes, domain_name: str, state: dict[str, Any]) -> dict[str, Any]:
        res = candidate_codec.encode_and_decode_bitexact(model, tok, raw_bytes, domain_name, state)
        res = dict(res)
        if corrupt_recovery:
            ba = bytearray(res["recovered_bytes"])
            ba[0] ^= 0x01
            res["recovered_bytes"] = bytes(ba)
        if raw_non_q35s_bitstream:
            # Non-Q35S raw bitstream (e.g., zlib/fake wrapper) with mismatched shannon_bpb
            res["bitstream"] = b"RAW1" + bytes(len(raw_bytes) // 2)
        if fake_shannon_bpb is not None:
            res["shannon_bpb"] = float(fake_shannon_bpb)
        return res

    def _decode(model: Any, tok: Any, bitstream: bytes, domain_name: str, state: dict[str, Any]) -> dict[str, Any]:
        if raw_non_q35s_bitstream:
            return {"recovered_bytes": b"", "dec_tok_s": 100.0, "n_tokens": 1}
        res = candidate_codec.decode_bitexact(model, tok, bitstream, domain_name, state)
        if corrupt_standalone_decode:
            res = dict(res)
            ba = bytearray(res["recovered_bytes"])
            ba[-1] ^= 0xFF
            res["recovered_bytes"] = bytes(ba)
        return res

    ns = types.SimpleNamespace(
        prepare_codec_state=_prep,
        score_domain_tokens=_score,
        encode_and_decode_bitexact=_bitexact,
    )
    if not raw_non_q35s_bitstream:
        ns.decode_bitexact = _decode
    return ns


def test_anti_gaming_rejects_corrupted_bitstream_sha256_false(
    cpu_mock_model_and_tok: tuple[MockSwiGLULM, _ExactBytePairMockTokenizer],
    tiny_smoke_corpus: dict[str, Any],
    tmp_path: Path,
) -> None:
    model, tok = cpu_mock_model_and_tok
    bad_mod = _make_wrapper_module(corrupt_recovery=True)
    res = arena.evaluate_candidate(
        model,
        tok,
        bad_mod,
        tiny_smoke_corpus,
        mode="full",
        tag="bad_sha",
        out_dir=str(tmp_path),
        record_results=True,
        verbose=False,
    )
    assert res["status"] == "FAIL"
    assert "sha256_mismatch" in res["fail_reason"]
    assert res["bitexact_pass"] == "0/3"


def test_anti_gaming_rejects_peak_vram_ge_6200(
    cpu_mock_model_and_tok: tuple[MockSwiGLULM, _ExactBytePairMockTokenizer],
    tiny_smoke_corpus: dict[str, Any],
    tmp_path: Path,
) -> None:
    model, tok = cpu_mock_model_and_tok
    res = arena.evaluate_candidate(
        model,
        tok,
        candidate_codec,
        tiny_smoke_corpus,
        mode="full",
        tag="vram_oom_cliff",
        out_dir=str(tmp_path),
        vram_limit_mb=6200.0,
        peak_vram_probe=lambda: (5900.0, 6250.5),
        record_results=True,
        verbose=False,
    )
    assert res["status"] == "FAIL"
    assert "peak_vram_exceeded" in res["fail_reason"]
    assert res["peak_vram_mb"] == pytest.approx(6250.5, abs=0.2)


def test_anti_gaming_rejects_cheating_shannon_bpb_mismatch(
    cpu_mock_model_and_tok: tuple[MockSwiGLULM, _ExactBytePairMockTokenizer],
    tiny_smoke_corpus: dict[str, Any],
    tmp_path: Path,
) -> None:
    model, tok = cpu_mock_model_and_tok

    # Direct validator check for non-Q35S exact 0.01 threshold
    ok_exact, _, _ = arena.validate_ac_shannon_parity(
        bitstream=b"CUSTOM" + b"\x00" * 1994,  # 2000 B -> 8 * 2000 / 16000 = 1.0000 bpb
        raw_bytes_len=16_000,
        shannon_bpb=1.005,
        base_tol_bpb=0.01,
    )
    assert ok_exact is True

    ok_cheat, _, err_cheat = arena.validate_ac_shannon_parity(
        bitstream=b"CUSTOM" + b"\x00" * 1994,  # 1.0000 bpb
        raw_bytes_len=16_000,
        shannon_bpb=0.975,  # delta = 0.025 > 0.01 -> MUST REJECT!
        base_tol_bpb=0.01,
    )
    assert ok_cheat is False
    assert err_cheat is not None and "ac_shannon_mismatch" in err_cheat

    # End-to-end gatekeeper check with inflated/cheating shannon_bpb
    cheat_mod = _make_wrapper_module(raw_non_q35s_bitstream=True, fake_shannon_bpb=1.25)
    res = arena.evaluate_candidate(
        model,
        tok,
        cheat_mod,
        tiny_smoke_corpus,
        mode="full",
        tag="cheat_shannon",
        out_dir=str(tmp_path),
        record_results=True,
        verbose=False,
    )
    assert res["status"] == "FAIL"
    assert "ac_shannon_mismatch" in res["fail_reason"]


def test_anti_gaming_rejects_cheating_score_domain_tokens(
    cpu_mock_model_and_tok: tuple[MockSwiGLULM, _ExactBytePairMockTokenizer],
    tiny_smoke_corpus: dict[str, Any],
    tmp_path: Path,
) -> None:
    model, tok = cpu_mock_model_and_tok
    cheat_scorer = _make_wrapper_module(fake_scored_bpb=0.10)
    res = arena.evaluate_candidate(
        model,
        tok,
        cheat_scorer,
        tiny_smoke_corpus,
        mode="full",
        tag="cheat_prefix_scorer",
        out_dir=str(tmp_path),
        record_results=True,
        verbose=False,
    )
    assert res["status"] == "FAIL"
    assert "causal_prefix" in res["fail_reason"]


# ---------------------------------------------------------------------------
# 4. Leaderboard TSV, History JSONL, & Automatic Pareto Snapshotter
# ---------------------------------------------------------------------------


def test_leaderboard_history_and_pareto_snapshotter(tmp_path: Path) -> None:
    out_dir = str(tmp_path / "arena_records")
    cand_path = os.path.join(ROOT, "compression_lab", "candidate_codec.py")

    def _mk_entry(
        *,
        mode: str,
        tag: str,
        status: str,
        overall_bpb: float,
        dec_tok_s: float,
        enc_tok_s: float,
    ) -> dict[str, Any]:
        comp = arena.compute_composite_score(
            overall_bpb=overall_bpb, dec_tok_s=dec_tok_s, enc_tok_s=enc_tok_s
        ) if status == "PASS" else 0.0
        return {
            "timestamp_utc": "2026-12-28T00:00:00Z",
            "mode": mode,
            "tag": tag,
            "status": status,
            "variant": "self_healed_keep050",
            "composite_score": round(comp, 5),
            "overall_bpb": overall_bpb,
            "overall_ratio": round(8.0 / overall_bpb, 4) if overall_bpb > 0 else 0.0,
            "vs_lzma9_x": 2.5,
            "enwik8_bpb": overall_bpb,
            "python_bpb": overall_bpb,
            "json_bpb": overall_bpb,
            "prose_bpb": overall_bpb,
            "enc_tok_s": enc_tok_s,
            "dec_tok_s": dec_tok_s,
            "enc_ac_tok_s": dec_tok_s,
            "bitexact_pass": "3/3" if status == "PASS" else "0/3",
            "peak_vram_mb": 5400.0,
            "peak_vram_alloc_mb": 5200.0,
            "peak_vram_res_mb": 5400.0,
            "wall_s": 65.0,
            "fail_reason": "" if status == "PASS" else "sha256_mismatch",
        }

    # Iter 0: quick mode MUST NEVER set Pareto records or create snapshots!
    e0 = arena.record_arena_result(
        _mk_entry(mode="quick", tag="proto_fast", status="PASS", overall_bpb=0.50, dec_tok_s=5000.0, enc_tok_s=9000.0),
        out_dir=out_dir,
        candidate_path=cand_path,
    )
    assert e0["iter"] == 0
    assert e0["records_set"] == []
    assert e0["snapshot_file"] == ""

    # Iter 1: first full PASS sets all 4 Pareto records and creates snapshot!
    e1 = arena.record_arena_result(
        _mk_entry(mode="full", tag="iter0_baseline", status="PASS", overall_bpb=1.00, dec_tok_s=950.0, enc_tok_s=2900.0),
        out_dir=out_dir,
        candidate_path=cand_path,
    )
    assert e1["iter"] == 1
    assert set(e1["records_set"]) == {"best_composite", "best_bpb", "best_dec_tok_s", "best_enc_tok_s"}
    assert e1["snapshot_file"] == "snapshots/iter_001_iter0_baseline_candidate_codec.py"
    assert os.path.isfile(os.path.join(out_dir, e1["snapshot_file"]))

    # Iter 2: FAIL run sets zero records and creates no snapshot
    e2 = arena.record_arena_result(
        _mk_entry(mode="full", tag="broken_exp", status="FAIL", overall_bpb=0.40, dec_tok_s=2000.0, enc_tok_s=4000.0),
        out_dir=out_dir,
        candidate_path=cand_path,
    )
    assert e2["records_set"] == []
    assert e2["snapshot_file"] == ""

    # Iter 3: PASS with faster decode only -> sets ONLY best_dec_tok_s (and maybe best_composite)
    e3 = arena.record_arena_result(
        _mk_entry(mode="full", tag="turbo_b96", status="PASS", overall_bpb=1.05, dec_tok_s=1400.0, enc_tok_s=2800.0),
        out_dir=out_dir,
        candidate_path=cand_path,
    )
    assert "best_dec_tok_s" in e3["records_set"]
    assert "best_bpb" not in e3["records_set"]
    assert "best_enc_tok_s" not in e3["records_set"]
    assert e3["snapshot_file"] == "snapshots/iter_003_turbo_b96_candidate_codec.py"
    assert os.path.isfile(os.path.join(out_dir, e3["snapshot_file"]))

    # Verify leaderboard.tsv has header + 4 rows and history.jsonl has 4 JSON objects
    tsv_lines = Path(out_dir, "leaderboard.tsv").read_text(encoding="utf-8").strip().splitlines()
    assert len(tsv_lines) == 5
    assert tsv_lines[0].split("\t") == list(arena.LEADERBOARD_COLUMNS)

    hist_lines = Path(out_dir, "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(hist_lines) == 4

    pareto = json.loads(Path(out_dir, "pareto_best.json").read_text(encoding="utf-8"))
    assert pareto["best_bpb"]["tag"] == "iter0_baseline"
    assert pareto["best_dec_tok_s"]["tag"] == "turbo_b96"
    assert pareto["best_enc_tok_s"]["tag"] == "iter0_baseline"


# ---------------------------------------------------------------------------
# 5. Exact Signature Compatibility with Upstream Codecs & Live CPU Round-Trip
# ---------------------------------------------------------------------------


def test_exact_signature_compatibility_and_cpu_roundtrip(
    cpu_mock_model_and_tok: tuple[MockSwiGLULM, _ExactBytePairMockTokenizer],
    tiny_smoke_corpus: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Verify required upstream API signatures match what candidate_codec invokes
    sig_score = inspect.signature(score_tokens_batched_tiled_prefill)
    for kw in ("batch_size", "chunk_tokens", "tile_tokens", "bos_token_id", "lm_head_max_rows", "freq_bits"):
        assert kw in sig_score.parameters, f"Missing {kw} in score_tokens_batched_tiled_prefill"

    sig_ckpt = inspect.signature(apply_healed_logic_mlp_checkpoint)
    for kw in ("model", "ckpt_path", "device"):
        assert kw in sig_ckpt.parameters, f"Missing {kw} in apply_healed_logic_mlp_checkpoint"
    assert hasattr(MarlinSlicedSwiGLUMLP, "forward")

    sig_ssac_cfg = inspect.signature(SSACConfig)
    for kw in ("n_streams", "spec_k", "top_k", "prefix_len", "mode", "use_cudagraph", "freq_bits", "bos_token_id", "cache_margin", "logic_pruned"):
        assert kw in sig_ssac_cfg.parameters, f"Missing {kw} in SSACConfig"

    sig_comp = inspect.signature(compress_tokens_ssac)
    for kw in ("model", "token_ids", "cfg", "raw_bytes_len"):
        assert kw in sig_comp.parameters
    sig_decomp = inspect.signature(decompress_tokens_ssac)
    for kw in ("model", "bitstream", "use_cudagraph", "raw_bytes_len", "cache_margin"):
        assert kw in sig_decomp.parameters

    # Verify candidate_codec contract signatures
    assert list(inspect.signature(candidate_codec.prepare_codec_state).parameters) == ["model", "tok"]
    assert list(inspect.signature(candidate_codec.score_domain_tokens).parameters) == [
        "model", "tok", "token_ids", "raw_bytes", "domain_name", "state"
    ]
    assert list(inspect.signature(candidate_codec.encode_and_decode_bitexact).parameters) == [
        "model", "tok", "raw_bytes", "domain_name", "state"
    ]

    # Live full gatekeeper PASS on pure CPU with starter candidate_codec!
    model, tok = cpu_mock_model_and_tok
    res = arena.evaluate_candidate(
        model,
        tok,
        candidate_codec,
        tiny_smoke_corpus,
        mode="full",
        tag="cpu_contract_pass",
        out_dir=str(tmp_path / "pass_run"),
        record_results=True,
        verbose=False,
    )
    assert res["status"] == "PASS", f"Unexpected FAIL: {res['fail_reason']}"
    assert res["bitexact_pass"] == "3/3"
    assert res["overall_bpb"] > 0.0
    assert res["composite_score"] > 0.0
    assert res["enc_tok_s"] > 0.0
    assert res["dec_tok_s"] > 0.0
    assert res["peak_vram_mb"] == 0.0
    assert set(res["records_set"]) == {"best_composite", "best_bpb", "best_dec_tok_s", "best_enc_tok_s"}


# ---------------------------------------------------------------------------
# 6. `--cpu-smoke` CLI Subprocess End-to-End Verification
# ---------------------------------------------------------------------------


def test_cpu_smoke_cli_subprocess(tmp_path: Path) -> None:
    env = copy.deepcopy(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DEACTIVATE_ASYNC_LOAD"] = "1"

    out_dir = str(tmp_path / "cli_smoke_out")
    cache_dir = str(tmp_path / "cli_smoke_cache")
    cmd = [
        sys.executable,
        os.path.join(ROOT, "bench_compression_arena.py"),
        "--cpu-smoke",
        "--tag",
        "pytest_cpu_smoke",
        "--out-dir",
        out_dir,
        "--cache-dir",
        cache_dir,
    ]
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "[ARENA PASS]" in proc.stdout
    assert "bitexact=3/3" in proc.stdout
    assert os.path.isfile(os.path.join(out_dir, "leaderboard.tsv"))
    assert os.path.isfile(os.path.join(out_dir, "history.jsonl"))
    assert os.path.isfile(os.path.join(cache_dir, "arena_corpus_cache.json"))
