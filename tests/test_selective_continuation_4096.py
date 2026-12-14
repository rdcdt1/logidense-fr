"""0-GPU CPU unit & end-to-end smoke tests for Track I-3 (`eval_selective_continuation_4096.py`)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_lockbox_v2 import load_sealed_lockbox_v2
from eval_selective_continuation_4096 import (
    DEFAULT_CACHED_BASELINES,
    build_continuation_prefix_ids,
    build_head_to_head_comparison,
    build_pooled_head_to_head,
    compute_arm_suite_metrics,
    load_and_verify_cached_2048_baseline,
    run_selective_continuation_suite,
    stitch_continuation_response,
)
from eval_verified_skill_compilation import _eos_and_pad, build_tiny_smoke_model_and_cache


# ---------------------------------------------------------------------------
# Test 1: Exact 50/50 ID Alignment, 0 Regrade Mismatch & Truncation Counts
#         Across ALL 4 Real Cached 2,048t Baselines
# ---------------------------------------------------------------------------
def test_real_cached_2048_baselines_alignment_regrade_and_trunc_counts() -> None:
    by_suite = load_sealed_lockbox_v2(verify_seal=True)

    expected = {
        ("coda_t3", "math_l5"): {
            "ok": 31,
            "n_truncated": 19,
            "n_trunc_ok": 2,
            "n_trunc_wrong": 17,
            "n_finished": 31,
            "n_finished_ok": 29,
        },
        ("coda_t3", "mmlu_pro_stem"): {
            "ok": 29,
            "n_truncated": 14,
            "n_trunc_ok": 1,
            "n_trunc_wrong": 13,
            "n_finished": 36,
            "n_finished_ok": 28,
        },
        ("base_t1", "math_l5"): {
            "ok": 23,
            "n_truncated": 25,
            "n_trunc_ok": 2,
            "n_trunc_wrong": 23,
            "n_finished": 25,
            "n_finished_ok": 21,
        },
        ("base_t1", "mmlu_pro_stem"): {
            "ok": 30,
            "n_truncated": 17,
            "n_trunc_ok": 2,
            "n_trunc_wrong": 15,
            "n_finished": 33,
            "n_finished_ok": 28,
        },
    }

    for (arm, suite), exp in expected.items():
        path = os.path.join(ROOT, DEFAULT_CACHED_BASELINES[arm][suite])
        assert os.path.exists(path), f"Missing cached 2048t baseline for {arm}/{suite}: {path}"
        items = list(by_suite[suite])[:50]
        res = load_and_verify_cached_2048_baseline(
            path, items, suite=suite, trunc_threshold=2048, verify_regrade=True
        )
        assert res["n"] == 50, f"{arm}/{suite}: expected n=50, got {res['n']}"
        assert res["exact_prefix_order_match"] is True, f"{arm}/{suite}: prefix ID order mismatch"
        assert res["exact_full_order_match"] is True, f"{arm}/{suite}: full ID order mismatch"
        assert res["regrade_mismatches"] == 0, f"{arm}/{suite}: non-zero regrade mismatches"
        for k, v in exp.items():
            assert res[k] == v, f"{arm}/{suite}: expected {k}={v}, got {res[k]}"

        # Verify threshold sensitivity: zero items sit in [2040, 2047]
        res_2040 = load_and_verify_cached_2048_baseline(
            path, items, suite=suite, trunc_threshold=2040, verify_regrade=False
        )
        assert res_2040["n_truncated"] == exp["n_truncated"], (
            f"{arm}/{suite}: expected identical trunc count at 2040 vs 2048"
        )

    # Negative guard checks: wrong suite, duplicate ID, regrade mismatch must raise ValueError
    coda_math_p = os.path.join(ROOT, DEFAULT_CACHED_BASELINES["coda_t3"]["math_l5"])
    try:
        load_and_verify_cached_2048_baseline(coda_math_p, by_suite["mmlu_pro_stem"][:50], suite="mmlu_pro_stem")
        raise AssertionError("Expected ValueError on suite mismatch")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        it0 = by_suite["math_l5"][0]
        p_dup = os.path.join(td, "dup.jsonl")
        with open(p_dup, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": it0["id"], "suite": "math_l5", "correct": False, "n_tokens": 10, "response": ""}) + "\n")
            f.write(json.dumps({"id": it0["id"], "suite": "math_l5", "correct": False, "n_tokens": 10, "response": ""}) + "\n")
        try:
            load_and_verify_cached_2048_baseline(p_dup, [it0], suite="math_l5")
            raise AssertionError("Expected ValueError on duplicate ID")
        except ValueError:
            pass

        # Regrade mismatch guard: claim correct=True on empty response
        p_bad_grade = os.path.join(td, "bad_grade.jsonl")
        with open(p_bad_grade, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": it0["id"], "suite": "math_l5", "correct": True, "n_tokens": 10, "response": ""}) + "\n")
        try:
            load_and_verify_cached_2048_baseline(p_bad_grade, [it0], suite="math_l5", verify_regrade=True)
            raise AssertionError("Expected ValueError on regrade mismatch")
        except ValueError:
            pass

    print("[PASS] test_real_cached_2048_baselines_alignment_regrade_and_trunc_counts", flush=True)


# ---------------------------------------------------------------------------
# Test 2: Continuation Prefill/Stitching, Zero-Waste Finished Skip, & Exact Math
# ---------------------------------------------------------------------------
def test_continuation_stitching_zero_waste_and_metrics_math() -> None:
    model, tok, _ = build_tiny_smoke_model_and_cache(seed=2026)
    eos_ids, pad_id = _eos_and_pad(tok)
    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    it_math = by_suite["math_l5"][0]

    # 2A. Prefill construction: exact prompt_ids + resp_ids, trailing EOS stripped, zero prompt injection
    cached_resp = "Let us compute carefully:\n- $B ="
    prefix_ids, p_len, r_len = build_continuation_prefix_ids(tok, it_math, "math_l5", cached_resp, eos_ids)
    assert len(prefix_ids) == p_len + r_len
    assert p_len > 10 and r_len > 0

    eos_str = tok.decode([eos_ids[0]], skip_special_tokens=False) if eos_ids else ""
    if eos_str:
        prefix_ids_eos, p_len2, r_len2 = build_continuation_prefix_ids(
            tok, it_math, "math_l5", cached_resp + eos_str, eos_ids
        )
        assert p_len2 == p_len
        assert prefix_ids_eos == prefix_ids, "Trailing EOS should be stripped cleanly before prefill!"

    # 2B. Stitching preserves leading whitespace, stops at EOS, strips EOS, does NOT duplicate prompt
    cont_piece = " (1, 0, 0)$\nTherefore the answer is \\boxed{42}."
    cont_ids = tok.encode(cont_piece, add_special_tokens=False)
    raw_with_eos = cont_ids + ([eos_ids[0], cont_ids[0]] if eos_ids else [])
    stitched = stitch_continuation_response(cached_resp, raw_with_eos, tok, eos_ids=eos_ids, pad_id=pad_id)
    assert stitched["full_response"] == (cached_resp + cont_piece).strip(), (
        f"Unexpected stitched text: {stitched['full_response']!r}"
    )
    assert "- $B = (1, 0, 0)$" in stitched["full_response"], "Boundary space must be preserved!"
    assert it_math["question"] not in stitched["full_response"], "Prompt must NOT be duplicated in response!"
    if eos_ids:
        assert stitched["hit_eos"] is True
        assert stitched["extra_tokens"] == len(cont_ids) + 1
    else:
        assert stitched["extra_tokens"] == len(cont_ids)

    # Without EOS -> hit_eos=False
    stitched_no_eos = stitch_continuation_response(cached_resp, cont_ids, tok, eos_ids=eos_ids, pad_id=pad_id)
    assert stitched_no_eos["hit_eos"] is False
    assert stitched_no_eos["extra_tokens"] == len(cont_ids)

    # 2C. Zero waste check: finished items NEVER call the model (`extra_tokens == 0`, exact response kept)
    call_counter = {"n_calls": 0}
    orig_generate = model.generate

    def _counting_generate(*args: Any, **kwargs: Any) -> Any:
        call_counter["n_calls"] += 1
        return orig_generate(*args, **kwargs)

    model.generate = _counting_generate  # type: ignore[method-assign]
    try:
        items_2 = list(by_suite["math_l5"][:2])
        fin_resp = f"Clean finished solution: \\boxed{{{items_2[0]['gold']}}}."
        trunc_resp = "Mid-thought truncated derivation: x ="
        with tempfile.TemporaryDirectory() as td:
            cache_p = os.path.join(td, "mini_cache.jsonl")
            ckpt_p = os.path.join(td, "mini.ckpt.jsonl")
            preds_p = os.path.join(td, "mini_4096_preds.jsonl")
            with open(cache_p, "w", encoding="utf-8") as f:
                f.write(json.dumps({
                    "id": items_2[0]["id"], "suite": "math_l5", "subfamily": "math_l5",
                    "correct": True, "ans_key": str(items_2[0]["gold"]), "n_tokens": 12, "response": fin_resp,
                }) + "\n")
                f.write(json.dumps({
                    "id": items_2[1]["id"], "suite": "math_l5", "subfamily": "math_l5",
                    "correct": False, "ans_key": "", "n_tokens": 20, "response": trunc_resp,
                }) + "\n")
            bl = load_and_verify_cached_2048_baseline(cache_p, items_2, suite="math_l5", trunc_threshold=20)
            res = run_selective_continuation_suite(
                model, tok, arm="base_t1", suite="math_l5", items=items_2, cached_baseline=bl,
                trunc_threshold=20, extra_tokens=6, use_cudagraph=False,
                ckpt_jsonl=ckpt_p, preds_4096_jsonl=preds_p, resume=False,
            )
            assert call_counter["n_calls"] == 1, (
                f"Expected model.generate called ONLY ONCE (on truncated item), got {call_counter['n_calls']}"
            )
            assert res["n_continued_items"] == 1
            assert res["n_skipped_finished_items"] == 1
            assert res["per_item"][0]["extra_tokens"] == 0
            assert res["per_item"][0]["was_continued"] is False
            assert res["per_item"][1]["extra_tokens"] > 0
            assert res["per_item"][1]["was_continued"] is True

            preds_rows = [json.loads(ln) for ln in open(preds_p, encoding="utf-8") if ln.strip()]
            assert len(preds_rows) == 2
            assert preds_rows[0]["response"] == fin_resp
            assert preds_rows[1]["response"].startswith(trunc_resp)
    finally:
        model.generate = orig_generate  # type: ignore[method-assign]

    # 2D. Exact McNemar, rescue rate, finished precision, cost_vs_2048, and head-to-head math
    synth_items = [{"id": f"item-{i}", "subfamily": "algebra"} for i in range(6)]
    # Coda:
    #   0: finished ok (500t -> 500t)
    #   1: finished wrong (600t -> 600t)
    #   2: trunc wrong -> rescued finished (2048t + 452t = 2500t)  [WIN]
    #   3: trunc wrong -> rescued finished (2048t + 952t = 3000t)  [WIN]
    #   4: trunc wrong -> still trunc wrong (2048t + 2048t = 4096t)
    #   5: trunc ok -> finished ok (2048t + 100t = 2148t)
    coda_recs = [
        {"id": "item-0", "subfamily": "algebra", "orig_tokens": 500, "extra_tokens": 0, "n_tokens": 500,
         "was_truncated_2048": False, "still_truncated_4096": False, "was_continued": False, "hit_eos": True,
         "orig_correct": True, "correct": True},
        {"id": "item-1", "subfamily": "algebra", "orig_tokens": 600, "extra_tokens": 0, "n_tokens": 600,
         "was_truncated_2048": False, "still_truncated_4096": False, "was_continued": False, "hit_eos": True,
         "orig_correct": False, "correct": False},
        {"id": "item-2", "subfamily": "algebra", "orig_tokens": 2048, "extra_tokens": 452, "n_tokens": 2500,
         "was_truncated_2048": True, "still_truncated_4096": False, "was_continued": True, "hit_eos": True,
         "orig_correct": False, "correct": True, "wall_s": 10.0, "n_drafted": 400, "n_accepted_draft": 360, "n_verify_calls": 80},
        {"id": "item-3", "subfamily": "algebra", "orig_tokens": 2048, "extra_tokens": 952, "n_tokens": 3000,
         "was_truncated_2048": True, "still_truncated_4096": False, "was_continued": True, "hit_eos": True,
         "orig_correct": False, "correct": True, "wall_s": 20.0, "n_drafted": 800, "n_accepted_draft": 720, "n_verify_calls": 160},
        {"id": "item-4", "subfamily": "algebra", "orig_tokens": 2048, "extra_tokens": 2048, "n_tokens": 4096,
         "was_truncated_2048": True, "still_truncated_4096": True, "was_continued": True, "hit_eos": False,
         "orig_correct": False, "correct": False, "wall_s": 50.0, "n_drafted": 1600, "n_accepted_draft": 1440, "n_verify_calls": 320},
        {"id": "item-5", "subfamily": "algebra", "orig_tokens": 2048, "extra_tokens": 100, "n_tokens": 2148,
         "was_truncated_2048": True, "still_truncated_4096": False, "was_continued": True, "hit_eos": True,
         "orig_correct": True, "correct": True, "wall_s": 2.0, "n_drafted": 80, "n_accepted_draft": 72, "n_verify_calls": 16},
    ]
    coda_m = compute_arm_suite_metrics(
        arm="coda_t3", suite="math_l5", items=synth_items, per_item_records=coda_recs,
        trunc_threshold=2048, extra_tokens_cap=2048,
    )
    assert coda_m["ok_2048"] == 2 and coda_m["ok_4096"] == 4
    assert coda_m["wins"] == 2 and coda_m["losses"] == 0
    # Exact two-sided binomial McNemar for +2/-0: 2 * (0.5^2) = 0.5
    assert abs(coda_m["mcnemar_p"] - 0.5) < 1e-6
    assert coda_m["n_truncated_2048"] == 4
    assert coda_m["n_trunc_wrong_2048"] == 3
    assert coda_m["n_still_truncated_4096"] == 1
    assert coda_m["n_rescued_from_trunc"] == 2
    assert abs(coda_m["rescue_rate_of_trunc"] - round(2 / 3, 4)) < 1e-6
    assert abs(coda_m["finished_precision_2048"] - 0.5) < 1e-6   # 1/2
    assert abs(coda_m["finished_precision_4096"] - 0.8) < 1e-6   # 4/5
    exp_tot_2048 = 500 + 600 + 4 * 2048
    exp_tot_4096 = 500 + 600 + 2500 + 3000 + 4096 + 2148
    assert coda_m["total_tokens_2048"] == exp_tot_2048
    assert coda_m["total_tokens_4096"] == exp_tot_4096
    assert abs(coda_m["cost_vs_2048"] - round(exp_tot_4096 / exp_tot_2048, 4)) < 1e-6
    assert abs(coda_m["micro_acceptance_rate"] - 0.9) < 1e-6

    # Base: only item-0 correct at both 2048 and 4096 -> Coda vs Base at 4096 is +3/-0 (p = 0.25)
    base_recs = [
        {**r, "orig_correct": (i == 0), "correct": (i == 0), "n_drafted": 0, "n_accepted_draft": 0}
        for i, r in enumerate(coda_recs)
    ]
    base_m = compute_arm_suite_metrics(
        arm="base_t1", suite="math_l5", items=synth_items, per_item_records=base_recs,
        trunc_threshold=2048, extra_tokens_cap=2048,
    )
    h2h = build_head_to_head_comparison(base_m, coda_m, label="math_l5")
    assert h2h["at_4096"]["wins"] == 3 and h2h["at_4096"]["losses"] == 0
    assert abs(h2h["at_4096"]["mcnemar_p"] - (2.0 * (0.5 ** 3))) < 1e-6
    pooled = build_pooled_head_to_head({"math_l5": base_m}, {"math_l5": coda_m}, ["math_l5"])
    assert pooled["at_4096"]["net_gain"] == 3

    print("[PASS] test_continuation_stitching_zero_waste_and_metrics_math", flush=True)


# ---------------------------------------------------------------------------
# Test 3: End-to-End CPU `--tiny-smoke` (Both Arms + Resume + Full JSON Schema)
# ---------------------------------------------------------------------------
def test_end_to_end_cpu_tiny_smoke_both_arms_and_resume() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "sel_cont_smoke.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""

        # 3A. Fresh full run across BOTH arms (coda_t3, base_t1) and BOTH suites (math_l5, mmlu_pro_stem)
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_selective_continuation_4096.py"),
            "--tiny-smoke",
            "--arms",
            "coda_t3,base_t1",
            "--suites",
            "math_l5,mmlu_pro_stem",
            "--n-test",
            "3",
            "--out",
            out_json,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, (
            f"--tiny-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert os.path.exists(out_json), "Expected summary JSON output!"

        data = json.load(open(out_json, encoding="utf-8"))
        assert data["tiny_smoke"] is True
        assert data["arms"] == ["coda_t3", "base_t1"]
        assert data["suites"] == ["math_l5", "mmlu_pro_stem"]

        required_arm_keys = {
            "acc_2048", "acc_4096", "delta_pp", "wins", "losses", "mcnemar_p",
            "n_truncated_2048", "n_still_truncated_4096", "n_rescued_from_trunc",
            "rescue_rate_of_trunc", "finished_precision_2048", "finished_precision_4096",
            "avg_tokens_2048", "avg_tokens_4096", "cost_vs_2048", "agg_tok_per_s", "peak_vram_mb",
            "regrade_mismatches_2048", "ckpt_jsonl", "preds_4096_jsonl",
        }

        for arm in ("coda_t3", "base_t1"):
            for suite in ("math_l5", "mmlu_pro_stem"):
                res = data["results"][arm][suite]
                missing_k = required_arm_keys - set(res.keys())
                assert not missing_k, f"{arm}/{suite} missing keys: {missing_k}"
                assert res["n"] == 3
                assert res["regrade_mismatches_2048"] == 0
                # Smoke creates indices 0,2 finished (2 skipped) and index 1 truncated (1 continued)!
                assert res["n_truncated_2048"] == 1
                assert res["n_continued_items"] == 1
                assert res["n_skipped_finished_items"] == 2
                assert res["per_item"][0]["extra_tokens"] == 0
                assert res["per_item"][1]["extra_tokens"] > 0
                assert res["per_item"][2]["extra_tokens"] == 0
                assert res["cost_vs_2048"] > 1.0
                if arm == "coda_t3":
                    assert res["micro_acceptance_rate"] is not None
                else:
                    assert res["micro_acceptance_rate"] is None

                assert os.path.exists(res["ckpt_jsonl"]), f"Missing ckpt for {arm}/{suite}"
                assert os.path.exists(res["preds_4096_jsonl"]), f"Missing 4096 preds for {arm}/{suite}"
                ckpt_lines = [ln for ln in open(res["ckpt_jsonl"], encoding="utf-8") if ln.strip()]
                pred_lines = [ln for ln in open(res["preds_4096_jsonl"], encoding="utf-8") if ln.strip()]
                assert len(ckpt_lines) == 3 and len(pred_lines) == 3

        # Head-to-head table present for both suites + combined
        h2h = data["head_to_head_coda_vs_base"]
        assert h2h is not None
        for key in ("math_l5", "mmlu_pro_stem", "combined"):
            assert key in h2h, f"Missing '{key}' in head_to_head_coda_vs_base"
            assert "at_2048" in h2h[key] and "at_4096" in h2h[key]
            assert 0.0 <= h2h[key]["at_4096"]["mcnemar_p"] <= 1.0
        assert h2h["combined"]["n"] == 6

        # 3B. Partial checkpoint resume test: truncate coda_t3/math_l5 ckpt to 1 line, then --resume
        ckpt_coda_math = data["results"]["coda_t3"]["math_l5"]["ckpt_jsonl"]
        orig_lines = [ln for ln in open(ckpt_coda_math, encoding="utf-8") if ln.strip()]
        with open(ckpt_coda_math, "w", encoding="utf-8") as f:
            f.write(orig_lines[0] + "\n")

        cmd_resume = cmd + ["--resume"]
        proc2 = subprocess.run(cmd_resume, env=env, capture_output=True, text=True, timeout=180)
        assert proc2.returncode == 0, (
            f"--tiny-smoke --resume failed (rc={proc2.returncode}):\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        )
        data2 = json.load(open(out_json, encoding="utf-8"))
        # coda_t3/math_l5 had 1 resumed + 2 freshly computed; other 3 had all 3 resumed!
        assert data2["results"]["coda_t3"]["math_l5"]["n_resumed_items"] == 1
        assert data2["results"]["coda_t3"]["mmlu_pro_stem"]["n_resumed_items"] == 3
        assert data2["results"]["base_t1"]["math_l5"]["n_resumed_items"] == 3
        assert data2["results"]["base_t1"]["mmlu_pro_stem"]["n_resumed_items"] == 3

        # Deterministic greedy metrics must match bit-for-bit after resume!
        for arm in ("coda_t3", "base_t1"):
            for suite in ("math_l5", "mmlu_pro_stem"):
                assert data2["results"][arm][suite]["correct_vec_4096"] == data["results"][arm][suite]["correct_vec_4096"]
                assert data2["results"][arm][suite]["total_tokens_4096"] == data["results"][arm][suite]["total_tokens_4096"]

    print("[PASS] test_end_to_end_cpu_tiny_smoke_both_arms_and_resume", flush=True)


def main() -> None:
    test_real_cached_2048_baselines_alignment_regrade_and_trunc_counts()
    test_continuation_stitching_zero_waste_and_metrics_math()
    test_end_to_end_cpu_tiny_smoke_both_arms_and_resume()
    print("\nALL 3 TRACK I-3 CPU TEST SUITES PASSED!", flush=True)


if __name__ == "__main__":
    main()
