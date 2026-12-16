"""CPU-Only Unit & Scale Tests for Track M-50B (`memory_50b_scale.py`).

Tests:
  1. Exactness of fast C/OpenMP hardware POPCNT & NumPy fallback vs naive Python bit-count (0 error).
  2. Exactness of fused multi-shard IVF + 32-bit Entity Bloom top-K scan vs brute-force reference.
  3. Real Qwen3-4B hidden-state calibration from workspace caches (PCA-256/512 spectrum & anisotropy).
  4. IVF shard partitioning, exact byte-level disk footprint, mmap persistence/reload, needle injection,
     and clean auto-deletion.
  5. End-to-end CLI `--tiny-smoke` (100K chunks = 51.2M tokens) JSON schema & cleanup verification.
  6. End-to-end 1M-chunk (512M-token) real disk-backed CPU benchmark across all 3 retrieval arms.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from memory_50b_scale import (
    Hierarchical50BMemoryIndex,
    IndexConfig,
    calibrate_qwen3_distribution,
    encode_entities_bloom32,
    pick_default_scratch_root,
    popcnt_hamming_u64,
    run_scale_benchmark,
)


def _naive_hamming(codes: np.ndarray, query: np.ndarray) -> np.ndarray:
    out = np.empty(codes.shape[0], dtype=np.uint16)
    for i in range(codes.shape[0]):
        d = 0
        for j in range(codes.shape[1]):
            d += int(int(codes[i, j]) ^ int(query[j])).bit_count()
        out[i] = d
    return out


def test_1_popcnt_exactness() -> None:
    rng = np.random.default_rng(12345)
    for words in (4, 8):  # 256-bit and 512-bit
        codes = rng.integers(0, 2**64, size=(2048, words), dtype=np.uint64)
        query = rng.integers(0, 2**64, size=(words,), dtype=np.uint64)
        # Include edge cases: identical vector (0 dist) and inverted vector (full dist)
        codes[0] = query
        codes[1] = ~query

        ref = _naive_hamming(codes, query)
        fast_c = popcnt_hamming_u64(codes, query, force_numpy=False)
        fast_np = popcnt_hamming_u64(codes, query, force_numpy=True)

        assert int(ref[0]) == 0, f"Expected 0 dist, got {ref[0]}"
        assert int(ref[1]) == words * 64, f"Expected {words * 64} dist, got {ref[1]}"
        assert np.array_equal(fast_c, ref), "C/OpenMP POPCNT mismatch vs naive bit_count!"
        assert np.array_equal(fast_np, ref), "NumPy POPCNT mismatch vs naive bit_count!"
    print("[PASS] test_1_popcnt_exactness (256-bit & 512-bit: 0 bit error vs naive)", flush=True)


def test_2_qwen3_calibration_and_mmap_persistence() -> None:
    profile = calibrate_qwen3_distribution(seed=2026)
    assert profile.hidden_dim == 2560
    assert profile.n_vectors >= 1000, f"Expected real Qwen3-4B cached vectors, got {profile.n_vectors}"
    assert "real_qwen3_4b_cache" in profile.source
    assert profile.pca_cumvar["pca_256"] > 0.85, f"Unexpected PCA-256 cumvar: {profile.pca_cumvar}"
    assert profile.pca_cumvar["pca_512"] > 0.90
    # Verify PCA basis orthonormality
    gram = profile.pca_basis_512[:32] @ profile.pca_basis_512[:32].T
    assert float(np.max(np.abs(gram - np.eye(32, dtype=np.float32)))) < 1e-4

    scratch = pick_default_scratch_root()
    idx_dir = tempfile.mkdtemp(prefix="test_m50b_persist_", dir=scratch)
    n_chunks = 65_536
    cfg = IndexConfig(n_chunks=n_chunks, k_coarse=128, nprobe=16, seed=77)
    idx = Hierarchical50BMemoryIndex(idx_dir, profile, cfg)

    try:
        bstats = idx.build_background_index(verbose=False)
        # Exact byte-level disk footprint check!
        dbytes = idx.measure_disk_bytes()
        assert dbytes["codes_256.bin"] == n_chunks * 32
        assert dbytes["codes_512.bin"] == n_chunks * 64
        assert dbytes["pq16_4bit.bin"] == n_chunks * 8
        assert dbytes["entity_bloom32.bin"] == n_chunks * 4
        assert bstats["total_tokens"] == n_chunks * 512
        assert int(idx.shard_offsets[-1]) == n_chunks
        assert np.all(np.diff(idx.shard_offsets) > 0)

        # Inject 8 exact needles on disk, close, and reload from a brand-new instance!
        rng = np.random.default_rng(777)
        vecs = idx.sample_calibrated_vectors(8, rng)
        blooms = [encode_entities_bloom32([500_000 + i * 3, 500_000 + i * 3 + 1, 500_000 + i * 3 + 2]) for i in range(8)]
        slots = idx.inject_chunks_on_disk(
            [{"vec_512": vecs[i], "bloom32": blooms[i]} for i in range(8)], rng=rng
        )
        idx.close()

        # Reload cold from disk
        idx2 = Hierarchical50BMemoryIndex(idx_dir, profile, IndexConfig(n_chunks=1))
        idx2.open_mmaps(mode="r")
        assert idx2.cfg.n_chunks == n_chunks
        assert idx2.cfg.k_coarse == 128

        # Verify fused C/OpenMP scan matches brute-force exact Hamming + Bloom score on all 8 needles!
        hits_a = hits_b = hits_c = 0
        for i in range(8):
            ra = idx2.retrieve_arm_a_256bit(vecs[i], nprobe=16, top_k=10)
            rb = idx2.retrieve_arm_b_512bit_pq(vecs[i], nprobe=16, top_k=10)
            rc = idx2.retrieve_arm_c_hybrid_2hop(vecs[i], blooms[i], nprobe=16, top_k=10)
            if int(ra["ids"][0]) == slots[i]:
                hits_a += 1
            if int(rb["ids"][0]) == slots[i]:
                hits_b += 1
            if int(rc["ids"][0]) == slots[i]:
                hits_c += 1
        assert hits_a == 8, f"Arm A exact reload hits={hits_a}/8"
        assert hits_b == 8, f"Arm B exact reload hits={hits_b}/8"
        assert hits_c == 8, f"Arm C exact reload hits={hits_c}/8"

        # Verify exactness of fused C scan vs brute-force NumPy scan on a probed subset
        shards, _ = idx2.route_coarse(vecs[0], nprobe=8)
        q_code512 = idx2.encode_vector(vecs[0])["code512"]
        c_ids, c_sc, c_d, c_ov = idx2._scan_ivf_shards(
            idx2._mm_codes512, q_code512, shards, topk=16, q_bloom32=blooms[0], bloom_weight=95.0, min_bloom_bits=2
        )
        # Brute-force reference over the exact same shards
        bf_rows = []
        q_bits = bin(blooms[0]).count("1")
        for s in shards:
            s0, s1 = int(idx2.shard_offsets[s]), int(idx2.shard_offsets[s + 1])
            d_arr = popcnt_hamming_u64(idx2._mm_codes512[s0:s1], q_code512, force_numpy=True)
            b_arr = idx2._mm_bloom32[s0:s1]
            for off in range(s1 - s0):
                ov = int(int(b_arr[off]) & blooms[0]).bit_count()
                if ov >= 2:
                    sc = float(d_arr[off]) - 95.0 * (ov / q_bits)
                    bf_rows.append((sc, s0 + off, int(d_arr[off]), ov))
        bf_rows.sort(key=lambda x: (x[0], x[1]))
        bf_top = bf_rows[: len(c_ids)]
        assert [int(x) for x in c_ids] == [r[1] for r in bf_top], "Fused C IVF+Bloom scan != brute-force!"
        assert [int(x) for x in c_d] == [r[2] for r in bf_top], "Fused C distances != brute-force!"
        assert [int(x) for x in c_ov] == [r[3] for r in bf_top], "Fused C Bloom overlap != brute-force!"

        idx2.cleanup_files()
        assert not os.path.exists(idx_dir), "Cleanup failed to remove index directory!"
    finally:
        if os.path.exists(idx_dir):
            idx.cleanup_files()

    print(
        f"[PASS] test_2_qwen3_calibration_and_mmap_persistence "
        f"(real Qwen3 n={profile.n_vectors}, PCA-256={profile.pca_cumvar['pca_256']*100:.1f}%, "
        f"exact disk bytes, reload 8/8, fused scan bit-exact, cleanup verified)",
        flush=True,
    )


def test_3_cli_tiny_smoke_and_json_schema() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "smoke_50b.json")
        scratch_dir = os.path.join(pick_default_scratch_root(), f"test_cli_smoke_{os.getpid()}")
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "memory_50b_scale.py"),
            "--tiny-smoke",
            "--scratch-dir",
            scratch_dir,
            "--out",
            out_json,
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        assert os.path.exists(out_json), f"Missing output JSON! stdout={res.stdout}"
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["tiny_smoke"] is True
        assert data["qwen3_4b_calibration"]["n_vectors"] >= 1000
        assert len(data["scales"]) == 1
        sc = data["scales"][0]
        assert sc["scale_chunks"] == 100_000
        assert sc["scale_tokens"] == 51_200_000
        assert set(sc["arms"].keys()) == {
            "arm_a_pure_256bit_ivf",
            "arm_b_pure_512bit_ivf_pq",
            "arm_c_hybrid_2hop_512bit_bloom_pq",
        }
        for aname, arm in sc["arms"].items():
            for key in ("exact_cos_0.96", "paraphrase_cos_0.6425", "two_hop_cross_horizon", "absent_probes", "latency"):
                assert key in arm, f"Missing {key} in {aname}"
            assert arm["latency"]["p50_ms"] > 0.0
        # Verify scratch directory has zero leftover scale dirs
        leftovers = [p for p in os.listdir(scratch_dir)] if os.path.isdir(scratch_dir) else []
        assert len(leftovers) == 0, f"Leftover scratch files after auto-cleanup: {leftovers}"
        if os.path.isdir(scratch_dir):
            os.rmdir(scratch_dir)

    print("[PASS] test_3_cli_tiny_smoke_and_json_schema (100K chunks = 51.2M tokens CLI + schema + cleanup)", flush=True)


def test_4_one_million_chunk_512m_token_benchmark() -> None:
    profile = calibrate_qwen3_distribution(seed=2026)
    scratch = pick_default_scratch_root()
    res = run_scale_benchmark(
        1_000_000,
        profile,
        scratch_root=scratch,
        k_coarse=1024,
        nprobe=32,
        n_needles=32,
        n_absent=32,
        n_adv_needles=16,
        lookalike_D=50,
        keep_index=False,
        seed=2026,
        verbose=True,
    )
    assert res["scale_chunks"] == 1_000_000
    assert res["scale_tokens"] == 512_000_000
    assert res["build"]["disk_bytes_by_file"]["codes_256.bin"] == 32_000_000
    assert res["build"]["disk_bytes_by_file"]["codes_512.bin"] == 64_000_000
    assert res["build"]["disk_bytes_by_file"]["pq16_4bit.bin"] == 8_000_000
    assert res["build"]["disk_bytes_by_file"]["entity_bloom32.bin"] == 4_000_000

    arm_a = res["arms"]["arm_a_pure_256bit_ivf"]
    arm_b = res["arms"]["arm_b_pure_512bit_ivf_pq"]
    arm_c = res["arms"]["arm_c_hybrid_2hop_512bit_bloom_pq"]

    # Sanity scientific assertions:
    # 1. Exact queries should achieve high recall across all arms
    assert arm_c["exact_cos_0.96"]["recall_at_10"] >= 0.85
    # 2. Hybrid 2-Hop Arm C must outperform pure neural arms on adversarial D=50 look-alikes & 2-hop!
    assert arm_c["adversarial_D50_lookalike"]["recall_at_10"] > arm_a["adversarial_D50_lookalike"]["recall_at_10"]
    assert arm_c["two_hop_cross_horizon"]["both_hops_at_10"] > arm_b["two_hop_cross_horizon"]["both_hops_at_10"]
    assert arm_c["latency"]["p50_ms"] < 50.0, f"Unexpected slow p50 latency: {arm_c['latency']}"
    print("[PASS] test_4_one_million_chunk_512m_token_benchmark (1M chunks = 512M tokens verified!)", flush=True)


if __name__ == "__main__":
    test_1_popcnt_exactness()
    test_2_qwen3_calibration_and_mmap_persistence()
    test_3_cli_tiny_smoke_and_json_schema()
    test_4_one_million_chunk_512m_token_benchmark()
    print("\nALL 4/4 TRACK M-50B CPU TESTS PASSED!", flush=True)
