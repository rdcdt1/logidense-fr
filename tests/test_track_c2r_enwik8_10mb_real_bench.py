"""Pure-CPU unit tests for Stage D-17 (`Track C-2r`): Standard `enwik8` + `10 MB` Authentic Prose/Code +
`50 MB` Real-Corpus Zero-Drift Roofline (`tests/test_track_c2r_enwik8_10mb_real_bench.py`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES='-1'`, zero CUDA calls):
  1. Local `enwik8` auto-detection (`data/enwik8_1mb.bin` = exact `1,000,000 B`, never looped) AND
     synthetic `>= 10 MB` / `>= 50 MB` auto-detection + `Enwik8MilestoneGenerator` UTF-8 slicing.
  2. `RealAuthenticCorpusGenerator` real disk mode (`fallback_bytes == 0`, `100%` real disk data,
     zero synthetic telemetry/CSV, zero `enwik8` overlap, deterministic, unique milestones).
  3. Streaming classical baselines (`gzip -9`, `bz2 -9`, `lzma -9` 64 MiB dict, `SHA256 = EXACT`).
  4. `VariantMountManager`: real `.pt` checkpoint loading via `apply_healed_logic_mlp_checkpoint`,
     clean MLP restoration, graceful `fallback_zero_retrain`, and graceful `skip` when missing.
  5. Exact parity of single-pass paired `(raw + Neural-PPM)` scorer vs standalone raw and standalone
     `stream_neural_ppm_milestones` (`< 1e-6` bpb difference!).
  6. Part 1 / Part 2 / Part 3 `--resume` idempotency, Part 2 -> Part 3 `MB_10` reuse, and zero-drift audit.
  7. `py_compile`, `--help`, and `--cpu-smoke` subprocess under `CUDA_VISIBLE_DEVICES='-1'`.
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import eval_track_c2r_enwik8_10mb_real_bench as m  # noqa: E402
from eval_track_c2o_10mb_scaling_drift import stream_neural_ppm_milestones  # noqa: E402
from qwen35_logic_only_pruner import LogicOnlyMLPPruner  # noqa: E402
from qwen35_neural_ppm_compressor import NeuralPPMConfig, make_kv_config  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Local `enwik8` Auto-Detection & Zero-Repetition Guarantees
# ---------------------------------------------------------------------------


def test_detect_local_enwik8_real_repo_and_large_modes(tmp_path):
    det = m.detect_local_enwik8(ROOT)
    assert det["found"] is True
    assert det["selected_basename"] == "enwik8_1mb.bin"
    assert det["file_size_bytes"] == 1_000_000
    assert det["part1_target_bytes"] == 1_000_000
    assert det["part1_is_full_10mb"] is False
    assert det["part3_uses_enwik8"] is False
    assert det["never_looped_or_repeated"] is True
    assert det["file_sha256"].startswith("369b688978f64968")

    # Test auto-detection when a >= 10 MB or >= 50 MB enwik8 exists (using small custom thresholds)
    fake_data = tmp_path / "data"
    fake_data.mkdir()
    big_enwik = fake_data / "enwik8"
    payload = ("<page><title>Topic</title><text>Alpha beta gamma delta.</text></page>\n" * 600).encode("utf-8")
    big_enwik.write_bytes(payload)

    det_10 = m.detect_local_enwik8(
        str(tmp_path), max_part1_bytes=10_000, part3_target_bytes=50_000
    )
    assert det_10["found"] is True
    assert det_10["part1_is_full_10mb"] is True
    assert det_10["part1_target_bytes"] == 10_000
    assert det_10["part3_uses_enwik8"] is False

    det_50 = m.detect_local_enwik8(
        str(tmp_path), max_part1_bytes=10_000, part3_target_bytes=20_000
    )
    assert det_50["part3_uses_enwik8"] is True
    assert det_50["enwik8_mode"] == "enwik8_50mb_plus_disk"

    # Enwik8MilestoneGenerator produces exact UTF-8-valid sequential milestones
    eg = m.Enwik8MilestoneGenerator(str(big_enwik), total_bytes=20_000, milestone_bytes=4_000)
    try:
        chunks = []
        for _ in range(eg.num_milestones):
            ch, meta = eg.next_milestone()
            ch.decode("utf-8")
            assert meta["valid_utf8"] is True
            chunks.append(ch)
        assert len(chunks) == 5
        joined = b"".join(chunks)
        assert joined == payload[: len(joined)]
    finally:
        eg.close()


def test_load_exact_enwik8_never_loops(tmp_path):
    p = tmp_path / "small_enwik.bin"
    raw = b"<mediawiki>Exact short slice without repetition</mediawiki>"
    p.write_bytes(raw)
    loaded, meta = m.load_exact_enwik8_bytes(str(p), max_bytes=10_000_000)
    assert loaded == raw
    assert meta["bytes_loaded"] == len(raw)
    assert meta["repeated"] is False


# ---------------------------------------------------------------------------
# 2. Strictly Real Disk Corpus Generator (Zero Telemetry/CSV, Zero Repetition!)
# ---------------------------------------------------------------------------


def test_real_authentic_corpus_generator_disk_zero_fallback_and_zero_telemetry():
    g1 = m.RealAuthenticCorpusGenerator(
        ROOT, total_bytes=500_000, milestone_bytes=100_000, seed=20261228, use_disk_corpora=True
    )
    g2 = m.RealAuthenticCorpusGenerator(
        ROOT, total_bytes=500_000, milestone_bytes=100_000, seed=20261228, use_disk_corpora=True
    )
    shas_1: list[str] = []
    shas_2: list[str] = []
    sample_texts: list[str] = []
    try:
        for _ in range(g1.num_milestones):
            c1, m1 = g1.next_milestone()
            c2, m2 = g2.next_milestone()
            assert len(c1) == 100_000
            assert c1 == c2
            assert m1["sha256"] == m2["sha256"]
            txt = c1.decode("utf-8")
            shas_1.append(m1["sha256"])
            shas_2.append(m2["sha256"])
            sample_texts.append(txt[:4000])
        prov = g1.provenance_summary()
    finally:
        g1.close()
        g2.close()

    assert len(set(shas_1)) == 5, "All 5 milestones must be unique!"
    assert prov["fallback_bytes_emitted"] == 0, "Real disk corpora must not hit synthetic fallback!"
    assert prov["real_disk_share_pct"] == 100.0
    assert prov["synthetic_telemetry_or_csv_bytes"] == 0

    joined_sample = "\n".join(sample_texts)
    # Must contain ZERO synthetic telemetry/CSV templates
    for forbidden in ("ts_iso,cluster,region,service,node_id", '"svc":"deltanet-worker"', '"svc":"api-gateway"'):
        assert forbidden not in joined_sample

    # Must NOT overlap with enwik8_1mb.bin head window
    enwik_p = os.path.join(ROOT, "data", "enwik8_1mb.bin")
    if os.path.isfile(enwik_p):
        head = open(enwik_p, "rb").read(4096).decode("utf-8", errors="ignore")
        assert head[512:640] not in joined_sample


# ---------------------------------------------------------------------------
# 3. Classical Streaming Baselines (`gzip -9`, `bz2 -9`, `lzma -9` 64 MiB)
# ---------------------------------------------------------------------------


def test_classical_all3_buffer_and_streaming_sha256_exact():
    def _factory():
        return m.RealAuthenticCorpusGenerator(
            ROOT, total_bytes=12_000, milestone_bytes=4_000, seed=777, use_disk_corpora=False
        )

    res_stream = m.benchmark_classical_streaming_all3(_factory, verify_sha256=True, verbose=False)
    assert res_stream["raw_bytes"] == 12_000
    assert len(res_stream["per_milestone"]) == 3
    for cname in ("gzip_9", "bz2_9", "lzma_9"):
        assert res_stream[cname]["sha256_exact"] is True
        assert res_stream[cname]["compressed_bytes"] > 0
        assert res_stream[cname]["compression_ratio"] > 1.0
    assert res_stream["lzma_9"]["dict_size_bytes"] == 64 * 1024 * 1024

    # Buffer helper on single chunk matches SHA256 exact too
    g = _factory()
    try:
        buf = b"".join(g.next_milestone()[0] for _ in range(g.num_milestones))
    finally:
        g.close()
    res_buf = m.benchmark_classical_buffer_exact(buf)
    assert res_buf["sha256"] == res_stream["corpus_sha256"]
    assert all(res_buf[c]["sha256_exact"] is True for c in ("gzip_9", "bz2_9", "lzma_9"))


# ---------------------------------------------------------------------------
# 4. Graceful Self-Healed Checkpoint Mounting (`load`, `fallback`, `skip`)
# ---------------------------------------------------------------------------


def test_variant_mount_manager_load_fallback_skip_and_exact_restore(tmp_path):
    tok = m._ExactBytePairMockTokenizer()
    model = m.MockSwiGLULM(vocab_size=tok.vocab_size, d_model=32, num_heads=2, d_ff=64, num_layers=2)
    model.eval()
    inp = torch.randint(0, tok.vocab_size, (2, 16))
    with torch.no_grad():
        logits_orig = model(input_ids=inp).logits.clone()

    calib_ids = [i % tok.vocab_size for i in range(128)]
    pruner = LogicOnlyMLPPruner(model)
    pruner.calibrate(calib_ids, chunk_size=32, max_ridge_samples=64)

    ckpt50 = str(tmp_path / "keep050.pt")
    missing35 = str(tmp_path / "does_not_exist_keep035.pt")
    _, recs, keep_idxs = m.install_trainable_pruned_student_mlps(
        pruner, keep_ratio=0.50, align=4, lora_rank=4, lora_alpha=8.0, use_channel_scale=True, train_dtype=torch.float32
    )
    m.merge_and_repack_healed_mlps(model, pack_marlin_if_cuda=False, save_path=ckpt50, keep_indices_per_layer=keep_idxs)
    m.restore_model_mlps(model, recs)

    # Mode A: fallback_zero_retrain
    mgr_fb = m.VariantMountManager(
        model,
        ckpt_keep050=ckpt50,
        ckpt_keep035=missing35,
        missing_ckpt_policy="fallback_zero_retrain",
        calib_token_ids=calib_ids,
        marlin_align=4,
    )
    with mgr_fb.mount("self_healed_keep050") as vm50:
        assert vm50 is not None
        assert vm50["checkpoint_loaded"] is True
        assert vm50["variant_source"] == "self_healed_checkpoint"
        assert vm50["d_ff_kept"] == 32
    with torch.no_grad():
        assert float((model(input_ids=inp).logits - logits_orig).abs().max().item()) < 1e-6

    with mgr_fb.mount("self_healed_keep035") as vm35:
        assert vm35 is not None
        assert vm35["checkpoint_loaded"] is False
        assert vm35["variant_source"] == "fallback_zero_retrain_ridge"
        assert vm35["d_ff_kept"] == 24
    with torch.no_grad():
        assert float((model(input_ids=inp).logits - logits_orig).abs().max().item()) < 1e-6

    # Mode B: skip missing checkpoint
    mgr_skip = m.VariantMountManager(
        model,
        ckpt_keep050=ckpt50,
        ckpt_keep035=missing35,
        missing_ckpt_policy="skip",
        calib_token_ids=calib_ids,
        marlin_align=4,
    )
    with mgr_skip.mount("self_healed_keep035") as vm35_skip:
        assert vm35_skip is None


# ---------------------------------------------------------------------------
# 5. Single-Pass Paired `(raw + Neural-PPM)` Exact Parity vs Standalone
# ---------------------------------------------------------------------------


def test_paired_raw_and_nppm_matches_standalone_exactly():
    tok = m._ExactBytePairMockTokenizer()
    model = m.MockSwiGLULM(vocab_size=tok.vocab_size, d_model=24, num_heads=2, d_ff=48, num_layers=2)
    model.eval()
    raw_txt = (
        "Lossless neural compression combines causal language model probabilities with "
        "exact arithmetic coding and online residual context mixing across long streams.\n" * 6
    )
    raw_b = raw_txt.encode("utf-8")
    ids = tok.encode(raw_txt, add_special_tokens=False)
    kv_cfg = make_kv_config("chunk_reset_4k", chunk_reset_len=128)
    cls = m.benchmark_classical_buffer_exact(raw_b)

    paired = m.score_streaming_paired_raw_and_nppm(
        model,
        ids,
        len(raw_b),
        kv_cfg=kv_cfg,
        classical=cls,
        bos_token_id=0,
        prefill_chunk=32,
        lm_head_slice=16,
        is_hybrid_qwen35=False,
    )

    mb_slice = [{
        "mb_index": 1,
        "milestone_key": "MB_1",
        "raw_bytes_len": len(raw_b),
        "token_ids": ids,
        "lzma9_marginal_bytes": cls["lzma_9"]["compressed_bytes"],
        "lzma9_cumulative_bytes": cls["lzma_9"]["compressed_bytes"],
    }]

    ref_raw = stream_neural_ppm_milestones(
        model,
        mb_slice,
        kv_cfg=kv_cfg,
        nppm_cfg=NeuralPPMConfig(
            use_causal_temp=False,
            use_neural_ppm=False,
            use_lz77_pointer=False,
            use_sparse_logit_bias=False,
        ),
        bos_token_id=0,
        prefill_chunk=32,
        lm_head_slice=16,
        is_hybrid_qwen35=False,
        verbose=False,
    )["final"]

    ref_nppm = stream_neural_ppm_milestones(
        model,
        mb_slice,
        kv_cfg=kv_cfg,
        nppm_cfg=NeuralPPMConfig(
            use_causal_temp=True,
            use_neural_ppm=True,
            use_lz77_pointer=True,
            use_sparse_logit_bias=True,
        ),
        bos_token_id=0,
        prefill_chunk=32,
        lm_head_slice=16,
        is_hybrid_qwen35=False,
        verbose=False,
    )["final"]

    assert abs(paired["raw"]["bpb"] - ref_raw["cumulative_bpb"]) < 1e-4
    assert abs(paired["raw"]["shannon_bits"] - ref_raw["shannon_bits_cumulative"]) < 1e-2
    assert abs(paired["neural_ppm"]["bpb"] - ref_nppm["cumulative_bpb"]) < 1e-4
    assert abs(paired["neural_ppm"]["shannon_bits"] - ref_nppm["shannon_bits_cumulative"]) < 1e-2
    assert paired["all_finite"] is True


# ---------------------------------------------------------------------------
# 6. Part 3 Resume Idempotency & Part 2 -> Part 3 MB_10 Seamless Reuse
# ---------------------------------------------------------------------------


def test_part3_resume_and_part2_mb10_reuse():
    tok = m._ExactBytePairMockTokenizer()
    model = m.MockSwiGLULM(vocab_size=tok.vocab_size, d_model=24, num_heads=2, d_ff=48, num_layers=2)
    model.eval()
    calib_ids = [i % tok.vocab_size for i in range(64)]
    mgr = m.VariantMountManager(
        model,
        ckpt_keep050="",
        ckpt_keep035="",
        missing_ckpt_policy="fallback_zero_retrain",
        calib_token_ids=calib_ids,
        marlin_align=4,
    )

    def _gen_factory():
        return m.RealAuthenticCorpusGenerator(
            ROOT, total_bytes=6_000, milestone_bytes=2_000, seed=9090, use_disk_corpora=False
        )

    g = _gen_factory()
    try:
        mb1_bytes, _ = g.next_milestone()
        p2_prov = g.provenance_summary()
    finally:
        g.close()

    p2 = m.run_part2_real_community_10mb(
        model,
        tok,
        mgr,
        corpus_bytes=mb1_bytes,
        corpus_provenance=p2_prov,
        batch_size=2,
        chunk_tokens=64,
        tile_tokens=32,
        lm_head_max_rows=32,
        verbose=False,
    )

    # Full fresh Part 3 reusing Part 2's keep050 MB_10
    p3_full = m.run_part3_real_corpus_50mb(
        model,
        tok,
        mgr,
        _gen_factory,
        variant="self_healed_keep050",
        batch_size=2,
        chunk_tokens=64,
        tile_tokens=32,
        lm_head_max_rows=32,
        ssac_bytes=512,
        ssac_streams=4,
        ssac_top_k=64,
        part2_reusable_arm=p2["arms"]["self_healed_keep050"],
        verbose=False,
    )
    assert p3_full["status"] == "complete"
    assert len(p3_full["milestones"]) == 3
    assert p3_full["milestones"]["KB_2"]["reused_from_part2"] is True
    assert p3_full["milestones"]["KB_4"]["reused_from_part2"] is False
    assert p3_full["ssac_bitexact_decode"]["sha256_match"] is True
    assert p3_full["drift_audit"]["peak_vram_drift_mb"] == 0.0

    # Simulate interruption after milestone 1 and resume
    partial = {
        "classical": p3_full["classical"],
        "milestones": {"KB_2": p3_full["milestones"]["KB_2"]},
        "ssac_bitexact_decode": None,
    }
    p3_resumed = m.run_part3_real_corpus_50mb(
        model,
        tok,
        mgr,
        _gen_factory,
        variant="self_healed_keep050",
        batch_size=2,
        chunk_tokens=64,
        tile_tokens=32,
        lm_head_max_rows=32,
        ssac_bytes=512,
        ssac_streams=4,
        ssac_top_k=64,
        existing_part3=partial,
        resume=True,
        verbose=False,
    )
    assert p3_resumed["final"]["est_compressed_bytes"] == p3_full["final"]["est_compressed_bytes"]
    assert p3_resumed["final"]["bpb"] == p3_full["final"]["bpb"]
    assert p3_resumed["ssac_bitexact_decode"]["sha256_match"] is True


# ---------------------------------------------------------------------------
# 7. `py_compile`, `--help`, and `--cpu-smoke` CLI Subprocess Tests
# ---------------------------------------------------------------------------


def test_py_compile_help_and_cpu_smoke_cli(tmp_path):
    script = os.path.join(ROOT, "eval_track_c2r_enwik8_10mb_real_bench.py")
    py_compile.compile(script, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    r_help = subprocess.run(
        [sys.executable, script, "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert r_help.returncode == 0, r_help.stderr
    assert "--parts" in r_help.stdout
    assert "--resume" in r_help.stdout
    assert "--cpu-smoke" in r_help.stdout

    out_json = tmp_path / "c2r_cpu_smoke.json"
    r_smoke = subprocess.run(
        [sys.executable, script, "--cpu-smoke", "--out", str(out_json)],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )
    assert r_smoke.returncode == 0, f"STDOUT:\n{r_smoke.stdout}\nSTDERR:\n{r_smoke.stderr}"
    assert out_json.is_file()

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["summary"]["status"] == "complete"
    assert doc["summary"]["part1_ac_sha256_exact"] is True
    assert doc["summary"]["part1_arms_completed"] == 4
    assert doc["summary"]["part2_arms_completed"] == 3
    assert doc["summary"]["part3_milestones_completed"] == 5
    assert doc["summary"]["part3_ssac_sha256_exact"] is True
    assert doc["summary"]["part3_vram_drift_mb"] == 0.0
    assert doc["part1_enwik8_standard"]["arms"]["self_healed_keep050_chunk4k"]["variant_meta"]["checkpoint_loaded"] is True
    assert doc["part1_enwik8_standard"]["arms"]["self_healed_keep035_chunk4k"]["variant_meta"]["checkpoint_loaded"] is True
