"""0-GPU CPU unit & end-to-end smoke tests for Track I-5 (`eval_cascade_6144.py`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_cascade_6144 import (
    DEFAULT_CACHED_4096_BASELINES,
    _call_with_oom_fallback,
    evaluate_coda_to_base_cascade,
    evaluate_offline_4096_cascade,
    extract_valid_final_answer,
    load_and_verify_cached_4096_baseline,
    pool_cascade_reports,
    route_coda_to_base_item,
)
from eval_lockbox_v2 import load_sealed_lockbox_v2


# ---------------------------------------------------------------------------
# Test 1: Exact 50/50 Alignment, 0 Regrade Mismatch, Exact >=4096t Truncated
#         Counts (13, 10, 14, 13), AND Real Offline 4,096t Cascade Accuracy
# ---------------------------------------------------------------------------
def test_real_cached_4096_alignment_regrade_trunc_counts_and_offline_cascade() -> None:
    by_suite = load_sealed_lockbox_v2(verify_seal=True)

    expected = {
        ("coda_t3", "math_l5"): {
            "ok_2048": 31,
            "ok_4096": 34,
            "n_truncated_4096": 13,
            "n_finished_4096": 37,
        },
        ("coda_t3", "mmlu_pro_stem"): {
            "ok_2048": 29,
            "ok_4096": 33,
            "n_truncated_4096": 10,
            "n_finished_4096": 40,
        },
        ("base_t1", "math_l5"): {
            "ok_2048": 23,
            "ok_4096": 33,
            "n_truncated_4096": 14,
            "n_finished_4096": 36,
        },
        ("base_t1", "mmlu_pro_stem"): {
            "ok_2048": 30,
            "ok_4096": 34,
            "n_truncated_4096": 13,
            "n_finished_4096": 37,
        },
    }

    suite_items = {s: list(by_suite[s])[:50] for s in ("math_l5", "mmlu_pro_stem")}
    cached_by_arm: dict[str, dict[str, dict[str, Any]]] = {"coda_t3": {}, "base_t1": {}}
    total_trunc = 0

    for (arm, suite), exp in expected.items():
        path = os.path.join(ROOT, DEFAULT_CACHED_4096_BASELINES[arm][suite])
        assert os.path.exists(path), f"Missing cached 4096t baseline for {arm}/{suite}: {path}"
        res = load_and_verify_cached_4096_baseline(
            path, suite_items[suite], suite=suite, trunc_threshold=4096, verify_regrade=True
        )
        assert res["n"] == 50, f"{arm}/{suite}: expected n=50, got {res['n']}"
        assert res["exact_prefix_order_match"] is True, f"{arm}/{suite}: prefix ID order mismatch"
        assert res["exact_full_order_match"] is True, f"{arm}/{suite}: full ID order mismatch"
        assert res["regrade_mismatches"] == 0, f"{arm}/{suite}: non-zero regrade mismatches"
        for k, v in exp.items():
            assert res[k] == v, f"{arm}/{suite}: expected {k}={v}, got {res[k]}"
        cached_by_arm[arm][suite] = res
        total_trunc += int(res["n_truncated_4096"])

    # Exact total truncated across all 4 Track I-3 files: 13 + 10 + 14 + 13 = 50 (150 skipped!)
    assert total_trunc == 50, f"Expected 50 total truncated items across 4 files, got {total_trunc}"

    # Negative guards: suite mismatch, duplicate ID, regrade mismatch must raise ValueError
    coda_math_p = os.path.join(ROOT, DEFAULT_CACHED_4096_BASELINES["coda_t3"]["math_l5"])
    try:
        load_and_verify_cached_4096_baseline(coda_math_p, suite_items["mmlu_pro_stem"], suite="mmlu_pro_stem")
        raise AssertionError("Expected ValueError on suite mismatch")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        it0 = suite_items["math_l5"][0]
        p_dup = os.path.join(td, "dup.jsonl")
        with open(p_dup, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": it0["id"], "suite": "math_l5", "correct": False, "n_tokens": 10, "response": ""}) + "\n")
            f.write(json.dumps({"id": it0["id"], "suite": "math_l5", "correct": False, "n_tokens": 10, "response": ""}) + "\n")
        try:
            load_and_verify_cached_4096_baseline(p_dup, [it0], suite="math_l5")
            raise AssertionError("Expected ValueError on duplicate ID")
        except ValueError:
            pass

        p_bad = os.path.join(td, "bad_grade.jsonl")
        with open(p_bad, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": it0["id"], "suite": "math_l5", "correct": True, "n_tokens": 10, "response": ""}) + "\n")
        try:
            load_and_verify_cached_4096_baseline(p_bad, [it0], suite="math_l5", verify_regrade=True)
            raise AssertionError("Expected ValueError on regrade mismatch")
        except ValueError:
            pass

    # Offline 4,096t Cascade accuracy check on real Track I-3 data!
    casc_4k = evaluate_offline_4096_cascade(
        ["math_l5", "mmlu_pro_stem"], suite_items, cached_by_arm, budget_tokens=4096
    )

    m_res = casc_4k["math_l5"]
    assert m_res["coda_ok"] == 34 and m_res["base_ok"] == 33 and m_res["union_oracle_ok"] == 38
    assert m_res["ok"] == 37, f"Expected math_l5 4096t cascade = 37/50 (74.0%), got {m_res['ok']}/50"
    assert abs(m_res["acc"] - 0.74) < 1e-6
    assert m_res["n_coda_finished"] == 37
    assert m_res["n_coda_trunc_valid_ans"] == 0
    assert m_res["n_fallback_to_base"] == 13
    assert m_res["vs_coda_self"]["wins"] == 3 and m_res["vs_coda_self"]["losses"] == 0
    assert m_res["vs_coda_2048"]["wins"] == 6 and m_res["vs_coda_2048"]["losses"] == 0
    assert abs(m_res["vs_coda_2048"]["p_value"] - 0.03125) < 1e-6
    assert m_res["vs_base_2048"]["wins"] == 14 and m_res["vs_base_2048"]["losses"] == 0
    assert m_res["total_coda_2048_tokens"] == 72246
    assert m_res["total_cascade_tokens"] == 157486
    assert abs(m_res["cost_vs_coda2048"] - round(157486 / 72246, 4)) < 1e-6

    s_res = casc_4k["mmlu_pro_stem"]
    assert s_res["coda_ok"] == 33 and s_res["base_ok"] == 34 and s_res["union_oracle_ok"] == 35
    assert s_res["ok"] == 34, f"Expected mmlu_pro_stem 4096t cascade = 34/50 (68.0%), got {s_res['ok']}/50"
    assert abs(s_res["acc"] - 0.68) < 1e-6
    assert s_res["n_coda_finished"] == 40
    assert s_res["n_coda_trunc_valid_ans"] == 1  # mmlupro-stem-3383 emitted explicit Final Answer: D
    assert s_res["n_fallback_to_base"] == 9
    assert s_res["vs_coda_self"]["wins"] == 1 and s_res["vs_coda_self"]["losses"] == 0
    assert s_res["vs_coda_2048"]["wins"] == 5 and s_res["vs_coda_2048"]["losses"] == 0
    assert abs(s_res["vs_coda_2048"]["p_value"] - 0.0625) < 1e-6

    comb = casc_4k["combined"]
    assert comb["n"] == 100
    assert comb["ok"] == 71 and comb["union_oracle_ok"] == 73
    assert comb["n_fallback_to_base"] == 22
    assert comb["vs_coda_2048"]["wins"] == 11 and comb["vs_coda_2048"]["losses"] == 0
    assert abs(comb["vs_coda_2048"]["p_value"] - (2.0 * (0.5 ** 11))) < 1e-6

    print(
        f"[PASS] test_real_cached_4096_alignment_regrade_trunc_counts_and_offline_cascade "
        f"(math_l5={m_res['ok']}/50={100*m_res['acc']:.1f}%, mmlu={s_res['ok']}/50={100*s_res['acc']:.1f}%, "
        f"combined={comb['ok']}/100={100*comb['acc']:.1f}%, trunc=13+10+14+13=50)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Test 2: Cascade Routing Rule, Token-Cost Accounting & OOM Fallback Guards
# ---------------------------------------------------------------------------
def test_cascade_routing_token_cost_accounting_and_oom_fallback() -> None:
    # 2A. Extractor precision tests (zero false positives on mid-thought prose)
    assert extract_valid_final_answer("Thus \\boxed{42}.", "math_l5") == "42"
    assert extract_valid_final_answer("Therefore => ANS: 17/3", "math_l5") == "17/3"
    assert extract_valid_final_answer("So the answer is unique due to additional constraints", "math_l5") == ""
    assert extract_valid_final_answer("Step 4: x = 2 +", "math_l5") == ""
    assert extract_valid_final_answer("### Final Answer:\n\n**D. -124.53 dBm**", "mmlu_pro_stem", {"valid": "ABCDEFGHIJ"}) == "D"
    assert extract_valid_final_answer("Look at option (G). But wait, in E we have", "mmlu_pro_stem", {"valid": "ABCDEFGHIJ"}) == ""
    assert extract_valid_final_answer("So the answer is \\boxed{C}", "mmlu_pro_stem", {"valid": "ABCDEFGHIJ"}) == "C"

    # 2B. Routing & Token-Cost Accounting (finished Coda NEVER pays Base tokens; truncated without answer DOES)
    items = [
        {"id": "m-0", "valid": "ABCDEFGHIJ"},  # finished Coda correct -> keep Coda, base_tokens_paid == 0
        {"id": "m-1", "valid": "ABCDEFGHIJ"},  # finished Coda wrong (Base right) -> STILL keep Coda, base_tokens_paid == 0!
        {"id": "m-2", "valid": "ABCDEFGHIJ"},  # truncated Coda WITH valid \boxed{} -> keep Coda, base_tokens_paid == 0!
        {"id": "m-3", "valid": "ABCDEFGHIJ"},  # truncated Coda NO answer, Base right -> fallback to Base, adds Base tokens!
        {"id": "m-4", "valid": "ABCDEFGHIJ"},  # truncated Coda NO answer, Base wrong -> fallback to Base, adds Base tokens!
    ]
    coda_rows = [
        {"id": "m-0", "n_tokens": 900, "tokens_2048": 900, "correct_2048": True, "correct": True, "ans_key": "5", "response": "\\boxed{5}"},
        {"id": "m-1", "n_tokens": 2500, "tokens_2048": 2048, "correct_2048": False, "correct": False, "ans_key": "7", "response": "\\boxed{7}"},
        {"id": "m-2", "n_tokens": 6144, "tokens_2048": 2048, "correct_2048": False, "correct": True, "ans_key": "9", "response": "Done: \\boxed{9} extra text..."},
        {"id": "m-3", "n_tokens": 6144, "tokens_2048": 2048, "correct_2048": False, "correct": False, "ans_key": "", "response": "Mid-thought proof x + y ="},
        {"id": "m-4", "n_tokens": 6144, "tokens_2048": 2048, "correct_2048": False, "correct": False, "ans_key": "", "response": "Wait let us check case 3..."},
    ]
    base_rows = [
        {"id": "m-0", "n_tokens": 1100, "tokens_2048": 1100, "correct_2048": False, "correct": False, "ans_key": "1", "response": "\\boxed{1}"},
        {"id": "m-1", "n_tokens": 3000, "tokens_2048": 2048, "correct_2048": True, "correct": True, "ans_key": "8", "response": "\\boxed{8}"},
        {"id": "m-2", "n_tokens": 4000, "tokens_2048": 2048, "correct_2048": False, "correct": False, "ans_key": "0", "response": "\\boxed{0}"},
        {"id": "m-3", "n_tokens": 3200, "tokens_2048": 2048, "correct_2048": False, "correct": True, "ans_key": "11", "response": "\\boxed{11}"},
        {"id": "m-4", "n_tokens": 6144, "tokens_2048": 2048, "correct_2048": False, "correct": False, "ans_key": "", "response": "incomplete"},
    ]

    # Direct single-item checks
    r0 = route_coda_to_base_item(coda_row=coda_rows[0], base_row=base_rows[0], suite="math_l5", item=items[0], budget_tokens=6144)
    assert r0["source"] == "coda_finished" and r0["used_fallback"] is False and r0["base_tokens_paid"] == 0 and r0["total_tokens"] == 900

    r1 = route_coda_to_base_item(coda_row=coda_rows[1], base_row=base_rows[1], suite="math_l5", item=items[1], budget_tokens=6144)
    assert r1["source"] == "coda_finished" and r1["used_fallback"] is False and r1["base_tokens_paid"] == 0 and r1["total_tokens"] == 2500
    assert r1["cascade_correct"] is False and r1["union_oracle_correct"] is True  # Zero-oracle: never peeks at Base on finished Coda!

    r2 = route_coda_to_base_item(coda_row=coda_rows[2], base_row=base_rows[2], suite="math_l5", item=items[2], budget_tokens=6144)
    assert r2["source"] == "coda_trunc_valid_ans" and r2["used_fallback"] is False and r2["base_tokens_paid"] == 0 and r2["total_tokens"] == 6144
    assert r2["cascade_correct"] is True

    r3 = route_coda_to_base_item(coda_row=coda_rows[3], base_row=base_rows[3], suite="math_l5", item=items[3], budget_tokens=6144)
    assert r3["source"] == "base_fallback" and r3["used_fallback"] is True and r3["base_tokens_paid"] == 3200 and r3["total_tokens"] == 6144 + 3200
    assert r3["cascade_correct"] is True

    # Aggregate cascade & token math
    agg = evaluate_coda_to_base_cascade(
        suite="math_l5",
        items=items,
        coda_rows=coda_rows,
        base_rows=base_rows,
        budget_tokens=6144,
        label="test_cascade_6144",
    )
    assert agg["ok"] == 3  # m-0 (coda), m-2 (coda valid boxed), m-3 (base fallback)
    assert agg["coda_ok"] == 2
    assert agg["base_ok"] == 2
    assert agg["union_oracle_ok"] == 4  # m-0, m-1, m-2, m-3
    assert agg["n_coda_finished"] == 2
    assert agg["n_coda_trunc_valid_ans"] == 1
    assert agg["n_fallback_to_base"] == 2
    assert agg["stage_exit_counts"] == {
        "stopped_lt_2048": 1,
        "stopped_2048_to_4096": 1,
        "stopped_4096_to_6144_fin": 0,
        "stopped_trunc_valid_ans": 1,
        "fallback_to_base": 2,
    }
    exp_coda_tok = 900 + 2500 + 6144 + 6144 + 6144
    exp_fb_tok = 3200 + 6144
    exp_coda_2k_tok = 900 + 4 * 2048
    assert agg["total_coda_tokens"] == exp_coda_tok
    assert agg["total_base_fallback_tokens"] == exp_fb_tok
    assert agg["total_cascade_tokens"] == exp_coda_tok + exp_fb_tok
    assert abs(agg["cost_vs_coda2048"] - round((exp_coda_tok + exp_fb_tok) / exp_coda_2k_tok, 4)) < 1e-6
    # vs_coda_2048: before=[1,0,0,0,0], after=[1,0,1,1,0] -> +2/-0, exact McNemar p = 2 * 0.5^2 = 0.5
    assert agg["vs_coda_2048"]["wins"] == 2 and agg["vs_coda_2048"]["losses"] == 0
    assert abs(agg["vs_coda_2048"]["p_value"] - 0.5) < 1e-6

    # Pool check across 1 suite
    pooled = pool_cascade_reports({"math_l5": agg}, ["math_l5"], label="test_pooled")
    assert pooled["ok"] == 3 and pooled["total_cascade_tokens"] == exp_coda_tok + exp_fb_tok

    # 2C. OOM fallback guard unit test (CUDA OOM on StaticCache -> automatic retry with use_cudagraph=False)
    calls: list[bool] = []

    def _flaky_run(enable_cg: bool) -> dict[str, Any]:
        calls.append(enable_cg)
        if enable_cg:
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM at max_cache_len=6900")
        return {"raw_new_ids": [1, 2, 3], "used_cudagraph": False}

    out_fb, did_fb = _call_with_oom_fallback(_flaky_run, use_cudagraph=True, context_label="unit-test")
    assert did_fb is True and calls == [True, False] and out_fb["used_cudagraph"] is False

    # If already dynamic (use_cudagraph=False), OOM must propagate rather than loop infinitely
    try:
        _call_with_oom_fallback(
            lambda _cg: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("Hard OOM")),
            use_cudagraph=False,
            context_label="unit-test-hard-oom",
        )
        raise AssertionError("Expected OutOfMemoryError when use_cudagraph=False")
    except torch.cuda.OutOfMemoryError:
        pass

    print("[PASS] test_cascade_routing_token_cost_accounting_and_oom_fallback", flush=True)


# ---------------------------------------------------------------------------
# Test 3: End-to-End CPU `--tiny-smoke` (Both Arms + Resume + Full Schema)
#         PLUS `--offline-4096-only` CLI Check
# ---------------------------------------------------------------------------
def test_end_to_end_cpu_tiny_smoke_both_arms_resume_and_schema() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "cascade_6144_smoke.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""

        # 3A. Fresh full run across BOTH arms (coda_t3, base_t1) and BOTH suites (math_l5, mmlu_pro_stem)
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_cascade_6144.py"),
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
        assert data["experiment"] == "Track_I5_Cascade_6144"
        assert data["tiny_smoke"] is True
        assert data["arms"] == ["coda_t3", "base_t1"]
        assert data["suites"] == ["math_l5", "mmlu_pro_stem"]
        assert data["total_truncated_items_at_4096"] == 4  # 1 per (arm, suite)

        required_arm_keys = {
            "acc_2048", "acc_4096", "acc_6144", "delta_pp_4096_to_6144", "mcnemar_p_4096_to_6144",
            "n_truncated_4096", "n_still_truncated_6144", "n_rescued_from_4096_trunc",
            "finished_precision_4096", "finished_precision_6144", "avg_tokens_4096", "avg_tokens_6144",
            "cost_vs_2048", "cost_vs_4096", "n_oom_fallbacks", "peak_vram_mb", "max_post_gc_vram_mb",
            "regrade_mismatches_4096", "ckpt_jsonl", "preds_6144_jsonl",
        }
        for arm in ("coda_t3", "base_t1"):
            for suite in ("math_l5", "mmlu_pro_stem"):
                res = data["results"][arm][suite]
                missing_k = required_arm_keys - set(res.keys())
                assert not missing_k, f"{arm}/{suite} missing keys: {missing_k}"
                assert res["n"] == 3
                assert res["regrade_mismatches_4096"] == 0
                assert res["n_truncated_4096"] == 1
                assert res["n_continued_items"] == 1
                assert res["n_skipped_finished_items"] == 2
                assert res["per_item"][0]["extra_tokens_6144"] == 0
                assert res["per_item"][1]["extra_tokens_6144"] > 0
                assert res["per_item"][2]["extra_tokens_6144"] == 0
                assert res["n_oom_fallbacks"] == 0
                if arm == "coda_t3":
                    assert res["micro_acceptance_rate"] is not None
                else:
                    assert res["micro_acceptance_rate"] is None
                assert os.path.exists(res["ckpt_jsonl"])
                assert os.path.exists(res["preds_6144_jsonl"])
                assert len([ln for ln in open(res["ckpt_jsonl"], encoding="utf-8") if ln.strip()]) == 3
                assert len([ln for ln in open(res["preds_6144_jsonl"], encoding="utf-8") if ln.strip()]) == 3

        # Verify ALL cascade blocks + head-to-head are present for both suites + combined
        for block_key in (
            "cascade_4096",
            "cascade_6144",
            "hybrid_cascade_base4096",
            "hybrid_cascade_base6144",
        ):
            blk = data[block_key]
            assert blk is not None, f"Missing {block_key}"
            for sk in ("math_l5", "mmlu_pro_stem", "combined"):
                assert sk in blk, f"Missing {sk} in {block_key}"
                e = blk[sk]
                assert "cost_vs_coda2048" in e and e["cost_vs_coda2048"] >= 1.0
                assert "vs_coda_2048" in e and "vs_base_2048" in e and "union_oracle_ok" in e
                assert e["ok"] <= e["union_oracle_ok"]
            assert blk["combined"]["n"] == 6

        h2h = data["head_to_head_coda_vs_base"]
        assert h2h is not None and "combined" in h2h
        for tag in ("at_2048", "at_4096", "at_6144"):
            assert tag in h2h["combined"]

        # 3B. Partial checkpoint resume test: truncate coda_t3/math_l5 ckpt to 1 line, then --resume
        ckpt_coda_math = data["results"]["coda_t3"]["math_l5"]["ckpt_jsonl"]
        orig_lines = [ln for ln in open(ckpt_coda_math, encoding="utf-8") if ln.strip()]
        with open(ckpt_coda_math, "w", encoding="utf-8") as f:
            f.write(orig_lines[0] + "\n")

        proc2 = subprocess.run(cmd + ["--resume"], env=env, capture_output=True, text=True, timeout=180)
        assert proc2.returncode == 0, (
            f"--tiny-smoke --resume failed (rc={proc2.returncode}):\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        )
        data2 = json.load(open(out_json, encoding="utf-8"))
        assert data2["results"]["coda_t3"]["math_l5"]["n_resumed_items"] == 1
        assert data2["results"]["coda_t3"]["mmlu_pro_stem"]["n_resumed_items"] == 3
        assert data2["results"]["base_t1"]["math_l5"]["n_resumed_items"] == 3
        assert data2["results"]["base_t1"]["mmlu_pro_stem"]["n_resumed_items"] == 3

        # Deterministic greedy metrics & cascade scores must match bit-for-bit after resume!
        for arm in ("coda_t3", "base_t1"):
            for suite in ("math_l5", "mmlu_pro_stem"):
                assert data2["results"][arm][suite]["correct_vec_6144"] == data["results"][arm][suite]["correct_vec_6144"]
                assert data2["results"][arm][suite]["total_tokens_6144"] == data["results"][arm][suite]["total_tokens_6144"]
        assert data2["cascade_6144"]["combined"]["ok"] == data["cascade_6144"]["combined"]["ok"]
        assert data2["cascade_6144"]["combined"]["total_cascade_tokens"] == data["cascade_6144"]["combined"]["total_cascade_tokens"]

        # 3C. --offline-4096-only CLI end-to-end verification on real Track I-3 JSONLs
        out_off = os.path.join(td, "offline_4096.json")
        cmd_off = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_cascade_6144.py"),
            "--offline-4096-only",
            "--out",
            out_off,
        ]
        proc3 = subprocess.run(cmd_off, env=env, capture_output=True, text=True, timeout=120)
        assert proc3.returncode == 0, (
            f"--offline-4096-only failed (rc={proc3.returncode}):\nSTDOUT:\n{proc3.stdout}\nSTDERR:\n{proc3.stderr}"
        )
        off_data = json.load(open(out_off, encoding="utf-8"))
        assert off_data["offline_4096_only"] is True
        assert off_data["total_truncated_items_at_4096"] == 50
        assert off_data["cascade_4096"]["math_l5"]["ok"] == 37
        assert off_data["cascade_4096"]["mmlu_pro_stem"]["ok"] == 34
        assert off_data["cascade_4096"]["combined"]["ok"] == 71

    print("[PASS] test_end_to_end_cpu_tiny_smoke_both_arms_resume_and_schema", flush=True)


def main() -> None:
    test_real_cached_4096_alignment_regrade_trunc_counts_and_offline_cascade()
    test_cascade_routing_token_cost_accounting_and_oom_fallback()
    test_end_to_end_cpu_tiny_smoke_both_arms_resume_and_schema()
    print("\nALL 3 TRACK I-5 CPU TEST SUITES PASSED!", flush=True)


if __name__ == "__main__":
    main()
