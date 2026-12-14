"""0-GPU CPU unit & end-to-end smoke tests for `eval_verified_skill_compilation.py`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_lockbox_v2 import load_sealed_lockbox_v2
from eval_verified_skill_compilation import (
    build_tiny_smoke_model_and_cache,
    extract_t1_disagreement_pivots,
    filter_verified_traces,
    load_and_verify_cached_before_t1,
    mcnemar_exact_two_sided,
)


def test_verified_only_filtering_and_exact_t1_pivot_extraction() -> None:
    """Verify strict `correct == True` filtering, deduplication, and bit-exact chunked T=1 pivots."""
    model, tok, cache = build_tiny_smoke_model_and_cache(seed=2026)

    # 1. Strict verified-only filtering with max_per_problem=2
    ver_traces, stats = filter_verified_traces(cache, max_per_problem=2, max_traces=24, only_correct=True)
    assert stats["total_cached_records"] == 8
    assert stats["n_correct_in_cache"] == 5
    assert stats["n_incorrect_in_cache"] == 3
    assert stats["n_dropped_by_grade"] == 3
    # Problem 1 had 3 correct (capped to 2 shortest: sample_idx 0 & 1), Problem 2 had 1, Problem 3 had 1, Problem 4 had 0
    assert len(ver_traces) == 4, f"Expected 4 deduplicated verified traces, got {len(ver_traces)}"
    assert all(tr["correct"] is True for tr in ver_traces), "Non-verified trace leaked into verified set!"
    assert all(tr["id"] != "smoke-auth-04" for tr in ver_traces), "All-incorrect problem leaked!"
    # Shortest 2 verified traces for smoke-auth-01 must be sample_idx 0 (24t) and 1 (30t), NOT 2 (42t)
    p1_samples = sorted(tr["sample_idx"] for tr in ver_traces if tr["id"] == "smoke-auth-01")
    assert p1_samples == [0, 1], f"Expected shortest 2 traces [0, 1] for smoke-auth-01, got {p1_samples}"

    # Verify round-robin diversity when max_traces=3 (should pick 1 trace from each of the 3 verified problems)
    ver_3, stats_3 = filter_verified_traces(cache, max_per_problem=2, max_traces=3, only_correct=True)
    assert len(ver_3) == 3
    assert stats_3["n_selected_unique_problems"] == 3

    # Verify unverified ablation mode strictly picks ONLY correct=False traces
    unver_traces, u_stats = filter_verified_traces(cache, max_per_problem=2, max_traces=24, only_correct=False)
    assert len(unver_traces) == 3
    assert all(tr["correct"] is False for tr in unver_traces)
    assert u_stats["n_dropped_by_grade"] == 5

    # Verify non-boolean truthy/falsy values (e.g., 1, "true", None) are NOT treated as verified True
    noisy_cache = {
        "items": [{"id": "q1", "gold": "1", "question": "What is 1+0?"}],
        "sampled": [
            {"item_idx": 0, "sample_idx": 0, "id": "q1", "correct": False, "n_tokens": 5, "response": "wrong"},
            {"item_idx": 0, "sample_idx": 1, "id": "q1", "correct": None, "n_tokens": 5, "response": "missing"},
            {"item_idx": 0, "sample_idx": 2, "id": "q1", "correct": True, "n_tokens": 5, "response": ""},
            {"item_idx": 0, "sample_idx": 3, "id": "q1", "correct": True, "n_tokens": 8, "response": "\\boxed{1}"},
        ],
    }
    clean_tr, clean_st = filter_verified_traces(noisy_cache, max_per_problem=2, max_traces=10, only_correct=True)
    assert len(clean_tr) == 1 and clean_tr[0]["sample_idx"] == 3
    assert clean_st["n_empty_dropped"] == 1

    # 2. Exact T=1 disagreement pivot extraction: chunked lm_head (chunk=5) MUST match full T=1 logits bit-for-bit!
    harvested_small_chunk, p_stats = extract_t1_disagreement_pivots(
        model, tok, ver_traces, lm_head_chunk=5, max_seq_len=512, max_compile_len=96
    )
    assert len(harvested_small_chunk) == len(ver_traces)
    assert p_stats["n_verified_traces"] == len(ver_traces)
    assert p_stats["total_tokens"] > 0
    assert p_stats["total_pivots_found"] > 0
    assert 0.0 < p_stats["pivot_rate"] <= 1.0

    with torch.no_grad():
        for htr in harvested_small_chunk:
            seq = htr["seq_ids"]  # [1, L]
            L0 = int(htr["prompt_len"])
            L_tot = int(seq.shape[1])
            ref_logits = model(input_ids=seq, use_cache=False, num_passes=1)["logits"]
            ref_preds = ref_logits[0, L0 - 1 : L_tot - 1].argmax(dim=-1)
            ref_tgts = seq[0, L0:L_tot]
            expected_pivots = [
                int(L0 + j) for j in range(L_tot - L0) if int(ref_preds[j].item()) != int(ref_tgts[j].item())
            ]
            assert htr["pivots"] == expected_pivots, (
                f"Chunked T=1 pivot mismatch on {htr['id']}: got {len(htr['pivots'])} vs ref {len(expected_pivots)}"
            )


def test_mcnemar_exact_and_cached_baseline_alignment() -> None:
    """Verify exact two-sided McNemar p-values and strict cached BEFORE T=1 alignment checks."""
    # Exact binomial test cases
    r_eq = mcnemar_exact_two_sided([1, 0, 1, 0], [1, 0, 1, 0])
    assert r_eq["wins"] == 0 and r_eq["losses"] == 0 and r_eq["p_value"] == 1.0 and r_eq["delta_pp"] == 0.0

    # 6 wins, 0 losses -> two-sided exact p = 2 * (0.5^6) = 0.03125
    r_60 = mcnemar_exact_two_sided([0, 0, 0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1])
    assert r_60["wins"] == 6 and r_60["losses"] == 0 and r_60["net_gain"] == 6
    assert abs(r_60["p_value"] - 0.03125) < 1e-6, f"Expected 0.03125, got {r_60['p_value']}"
    assert r_60["delta_pp"] == 75.0

    # 5 wins, 1 loss -> two-sided exact p = 2 * (C(6,0) + C(6,1)) * 0.5^6 = 14/64 = 0.21875
    r_51 = mcnemar_exact_two_sided([0, 0, 0, 0, 0, 1], [1, 1, 1, 1, 1, 0])
    assert r_51["wins"] == 5 and r_51["losses"] == 1 and r_51["discordant"] == 6
    assert abs(r_51["p_value"] - 0.21875) < 1e-6, f"Expected 0.21875, got {r_51['p_value']}"

    # Symmetric 3 wins, 3 losses -> p = 1.0
    r_33 = mcnemar_exact_two_sided([0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0])
    assert r_33["wins"] == 3 and r_33["losses"] == 3 and r_33["p_value"] == 1.0

    # Length mismatch must raise ValueError
    try:
        mcnemar_exact_two_sided([1, 0], [1])
        raise AssertionError("Expected ValueError for mismatched lengths")
    except ValueError:
        pass

    # Cached baseline alignment tests
    fake_items = [{"id": "math-1"}, {"id": "math-2"}, {"id": "math-3"}]
    with tempfile.TemporaryDirectory() as td:
        # Case A: Exact order match
        p_ok = os.path.join(td, "ok.jsonl")
        with open(p_ok, "w", encoding="utf-8") as f:
            for rid, ok, nt in (("math-1", True, 500), ("math-2", False, 2048), ("math-3", True, 900)):
                f.write(json.dumps({"id": rid, "suite": "math_l5", "correct": ok, "ans_key": "42", "n_tokens": nt}) + "\n")
        res_ok = load_and_verify_cached_before_t1(p_ok, fake_items, max_new_tokens=2048)
        assert res_ok["n"] == 3 and res_ok["ok"] == 2
        assert res_ok["correct_vec"] == [1, 0, 1]
        assert res_ok["exact_prefix_order_match"] is True
        assert res_ok["reused_cache"] is True

        # Case B: Reordered JSONL aligns strictly by ID
        p_reord = os.path.join(td, "reord.jsonl")
        with open(p_reord, "w", encoding="utf-8") as f:
            for rid, ok, nt in (("math-3", True, 900), ("math-1", False, 500), ("math-2", True, 800)):
                f.write(json.dumps({"id": rid, "suite": "math_l5", "correct": ok, "ans_key": "7", "n_tokens": nt}) + "\n")
        res_reord = load_and_verify_cached_before_t1(p_reord, fake_items, max_new_tokens=2048)
        assert res_reord["correct_vec"] == [0, 1, 1]
        assert res_reord["exact_prefix_order_match"] is False

        # Case C: Missing ID must raise ValueError
        p_miss = os.path.join(td, "miss.jsonl")
        with open(p_miss, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "math-1", "suite": "math_l5", "correct": True, "n_tokens": 100}) + "\n")
        try:
            load_and_verify_cached_before_t1(p_miss, fake_items)
            raise AssertionError("Expected ValueError for missing test ID")
        except ValueError:
            pass

        # Case D: Duplicate ID must raise ValueError
        p_dup = os.path.join(td, "dup.jsonl")
        with open(p_dup, "w", encoding="utf-8") as f:
            for rid in ("math-1", "math-1", "math-2", "math-3"):
                f.write(json.dumps({"id": rid, "suite": "math_l5", "correct": True, "n_tokens": 100}) + "\n")
        try:
            load_and_verify_cached_before_t1(p_dup, fake_items)
            raise AssertionError("Expected ValueError for duplicate ID")
        except ValueError:
            pass

    # Case E: Real cached Lockbox V2 T=1 file (if present on disk) must strictly align with sealed Lockbox V2 math_l5!
    real_cache = os.path.join(ROOT, "results", "lockbox_v2_n50", "base_marlin_t1_2048_n50_math_l5_preds.jsonl")
    if os.path.exists(real_cache):
        lb_math = load_sealed_lockbox_v2(verify_seal=True)["math_l5"]
        real_res = load_and_verify_cached_before_t1(real_cache, lb_math, max_new_tokens=2048)
        assert real_res["n"] == 50
        assert real_res["exact_prefix_order_match"] is True
        assert real_res["ok"] == 23


def test_end_to_end_cpu_tiny_smoke() -> None:
    """End-to-end 0-GPU CPU execution of `eval_verified_skill_compilation.py --tiny-smoke`."""
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "verified_skill_smoke.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_verified_skill_compilation.py"),
            "--tiny-smoke",
            "--out",
            out_json,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, (
            f"--tiny-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert os.path.exists(out_json), "Expected JSON report file to be written!"

        data = json.load(open(out_json, encoding="utf-8"))
        assert data["tiny_smoke"] is True
        assert data["zero_leakage_audit"]["exact_matches"] == 0

        tf = data["trace_filter"]
        assert tf["n_selected_traces"] == 4
        assert tf["n_dropped_by_grade"] == 3

        ph = data["pivot_harvest"]
        assert ph["n_verified_traces"] == 4
        assert ph["total_tokens"] > 0
        assert ph["total_pivots_found"] > 0
        assert 0.0 < ph["pivot_rate"] <= 1.0

        comp = data["compilation"]
        assert comp["kl_before"] == 0.0
        assert comp["kl_after_int8"] <= comp["max_kl_anchor"]
        assert comp["within_safe_kl"] is True
        assert comp["svd_rank_after"] > 0
        assert comp["archive_mb"] > 0.0
        assert comp["total_pivots_compiled"] > 0

        assert data["before"]["t1"]["n"] == 3
        assert data["after"]["t1"]["n"] == 3
        assert data["before"]["self_spec"]["n"] == 2
        assert data["after"]["self_spec"]["n"] == 2

        mc = data["mcnemar_t1"]
        assert mc["n"] == 3
        assert 0.0 <= mc["p_value"] <= 1.0
        assert "spec_acceptance_delta_pp" in data["deltas"]
        assert "spec_speedup_ratio" in data["deltas"]

        # Also test --tiny-smoke with --reuse-cached-before-t1 pointing at a matching JSONL
        cached_jsonl = os.path.join(td, "cached_before.jsonl")
        lb_first3 = load_sealed_lockbox_v2(verify_seal=True)["math_l5"][:3]
        with open(cached_jsonl, "w", encoding="utf-8") as f:
            for idx, it in enumerate(lb_first3):
                f.write(
                    json.dumps(
                        {
                            "id": it["id"],
                            "suite": "math_l5",
                            "correct": (idx == 0),
                            "ans_key": "1",
                            "n_tokens": 12,
                        }
                    )
                    + "\n"
                )
        out_json_2 = os.path.join(td, "verified_skill_smoke_cached.json")
        cmd2 = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_verified_skill_compilation.py"),
            "--tiny-smoke",
            "--reuse-cached-before-t1",
            cached_jsonl,
            "--n-spec-eval",
            "0",
            "--out",
            out_json_2,
        ]
        proc2 = subprocess.run(cmd2, env=env, capture_output=True, text=True, timeout=120)
        assert proc2.returncode == 0, f"cached smoke failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        data2 = json.load(open(out_json_2, encoding="utf-8"))
        assert data2["before"]["t1"]["reused_cache"] is True
        assert data2["before"]["t1"]["ok"] == 1
        assert data2["before"]["t1"]["exact_prefix_order_match"] is True


if __name__ == "__main__":
    for fn in (
        test_verified_only_filtering_and_exact_t1_pivot_extraction,
        test_mcnemar_exact_and_cached_baseline_alignment,
        test_end_to_end_cpu_tiny_smoke,
    ):
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print("\nALL VERIFIED SKILL COMPILATION CPU TESTS PASSED!", flush=True)
