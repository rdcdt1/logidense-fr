"""0-GPU CPU unit & end-to-end smoke tests for Track I-10 (`eval_ultra_horizon_8192.py`)."""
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
    _call_with_oom_fallback,
    extract_valid_final_answer,
    route_coda_to_base_item,
)
from eval_lockbox_v2 import load_sealed_lockbox_v2
from eval_ultra_horizon_8192 import (
    DEFAULT_CACHED_INPUTS,
    DEFAULT_CODA_STATIC_CACHE_MAX_LEN,
    SUITE_START_BUDGET,
    build_head_to_head_ultra,
    build_horizon_scaling_table,
    evaluate_ultra_cascade_suite,
    load_and_verify_cached_input,
    pool_ultra_cascade_reports,
    should_enable_cudagraph_for_item,
)


# ---------------------------------------------------------------------------
# Test 1: Exact ID Alignment (50/50, 50/50, 20/20), 0 Regrade Mismatches,
#         and Exact Truncated Counts (6, 9, 6, 7, 14, 14) Across ALL 6 Real JSONLs!
# ---------------------------------------------------------------------------
def test_all_6_real_cached_inputs_alignment_regrade_and_trunc_counts() -> None:
    by_suite = load_sealed_lockbox_v2(verify_seal=True)

    specs: list[tuple[str, str, int, int, int, int]] = [
        # (arm, suite, n, trunc_threshold, expected_ok, expected_trunc)
        ("coda_t3", "math_l5", 50, 6142, 40, 6),
        ("base_t1", "math_l5", 50, 6142, 36, 9),
        ("coda_t3", "mmlu_pro_stem", 50, 6142, 35, 6),
        ("base_t1", "mmlu_pro_stem", 50, 6142, 35, 7),
        ("coda_t3", "aime_24_25", 20, 4094, 5, 14),
        ("base_t1", "aime_24_25", 20, 4094, 7, 14),
    ]

    verified_counts: list[int] = []
    cached_by_arm: dict[str, dict[str, dict[str, Any]]] = {"coda_t3": {}, "base_t1": {}}
    suite_items: dict[str, list[dict[str, Any]]] = {
        "math_l5": list(by_suite["math_l5"])[:50],
        "mmlu_pro_stem": list(by_suite["mmlu_pro_stem"])[:50],
        "aime_24_25": list(by_suite["aime_24_25"])[:20],
    }

    for arm, suite, n, thresh, exp_ok, exp_trunc in specs:
        path = os.path.join(ROOT, DEFAULT_CACHED_INPUTS[arm][suite])
        assert os.path.exists(path), f"Missing cached input for {arm}/{suite}: {path}"
        res = load_and_verify_cached_input(
            path,
            suite_items[suite],
            suite=suite,
            start_budget=SUITE_START_BUDGET[suite],
            trunc_threshold=thresh,
            verify_regrade=True,
        )
        assert res["n"] == n, f"{arm}/{suite}: expected n={n}, got {res['n']}"
        assert res["exact_prefix_order_match"] is True, f"{arm}/{suite}: prefix ID order mismatch"
        assert res["exact_full_order_match"] is True, f"{arm}/{suite}: full ID order mismatch"
        assert res["regrade_mismatches"] == 0, f"{arm}/{suite}: regrade_mismatches={res['regrade_mismatches']}"
        assert res["ok"] == exp_ok, f"{arm}/{suite}: expected ok={exp_ok}, got {res['ok']}"
        assert res["n_truncated"] == exp_trunc, f"{arm}/{suite}: expected trunc={exp_trunc}, got {res['n_truncated']}"
        assert res["n_finished"] == n - exp_trunc
        if suite in ("math_l5", "mmlu_pro_stem"):
            assert res["has_2048"] is True and res["has_4096"] is True
        cached_by_arm[arm][suite] = res
        verified_counts.append(int(res["n_truncated"]))

    assert verified_counts == [6, 9, 6, 7, 14, 14], f"Expected [6, 9, 6, 7, 14, 14], got {verified_counts}"

    # Verify offline extract_valid_final_answer on ALL 40 real AIME 4,096t responses:
    # Finished AIME items must extract their exact integer answer; truncated mid-thought items without
    # explicit \boxed{} or Final Answer must return ""!
    coda_aime_rows = cached_by_arm["coda_t3"]["aime_24_25"]["aligned_rows"]
    for it, r in zip(suite_items["aime_24_25"], coda_aime_rows):
        ext = extract_valid_final_answer(r["response"], "aime_24_25", it)
        if int(r["n_tokens"]) < 4094:
            assert ext == str(r["ans_key"]), f"Finished AIME {r['id']}: ext={ext!r} != ans_key={r['ans_key']!r}"
        else:
            assert ext == "", f"Mid-thought truncated Coda AIME {r['id']} unexpectedly extracted {ext!r}"

    base_aime_rows = cached_by_arm["base_t1"]["aime_24_25"]["aligned_rows"]
    for it, r in zip(suite_items["aime_24_25"], base_aime_rows):
        ext = extract_valid_final_answer(r["response"], "aime_24_25", it)
        if int(r["n_tokens"]) < 4094:
            assert ext == str(r["ans_key"]), f"Finished Base AIME {r['id']}: ext={ext!r} != ans_key={r['ans_key']!r}"
        elif r["id"] == "aime25-16":
            # aime25-16 emitted \boxed{49} right at 4096t!
            assert ext == "49"
        else:
            assert ext == "", f"Mid-thought truncated Base AIME {r['id']} unexpectedly extracted {ext!r}"

    # Negative guards: suite mismatch, duplicate ID, regrade mismatch must raise ValueError
    aime_path = os.path.join(ROOT, DEFAULT_CACHED_INPUTS["coda_t3"]["aime_24_25"])
    try:
        load_and_verify_cached_input(
            aime_path, suite_items["math_l5"][:20], suite="math_l5", start_budget=4096, trunc_threshold=4094
        )
        raise AssertionError("Expected ValueError on suite mismatch")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        it0 = suite_items["aime_24_25"][0]
        p_dup = os.path.join(td, "dup.jsonl")
        with open(p_dup, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": it0["id"], "suite": "aime_24_25", "correct": False, "n_tokens": 100, "response": ""}) + "\n")
            f.write(json.dumps({"id": it0["id"], "suite": "aime_24_25", "correct": False, "n_tokens": 100, "response": ""}) + "\n")
        try:
            load_and_verify_cached_input(p_dup, [it0], suite="aime_24_25", start_budget=4096, trunc_threshold=4094)
            raise AssertionError("Expected ValueError on duplicate ID")
        except ValueError:
            pass

        p_bad = os.path.join(td, "bad_grade.jsonl")
        with open(p_bad, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": it0["id"], "suite": "aime_24_25", "correct": True, "n_tokens": 100, "response": ""}) + "\n")
        try:
            load_and_verify_cached_input(
                p_bad, [it0], suite="aime_24_25", start_budget=4096, trunc_threshold=4094, verify_regrade=True
            )
            raise AssertionError("Expected ValueError on regrade mismatch")
        except ValueError:
            pass

    print(
        f"[PASS] test_all_6_real_cached_inputs_alignment_regrade_and_trunc_counts "
        f"(aligned=50/50, 50/50, 20/20; regrade_mm=0; trunc={verified_counts})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Test 2: StaticCache `> 6800` OOM Guard, AIME Answer Extraction + Cascade
#         Routing, and Horizon Scaling / McNemar Math
# ---------------------------------------------------------------------------
def test_cudagraph_guard_aime_cascade_and_horizon_mcnemar_math() -> None:
    # 2A. StaticCache > 6800 guard for coda_t3 vs base_t1
    assert DEFAULT_CODA_STATIC_CACHE_MAX_LEN == 6800

    # coda_t3 at <= 6800 (e.g., AIME Stage 1 4k -> 6k: 4300 + 2048 = 6348) -> CUDAGraph ENABLED
    assert should_enable_cudagraph_for_item(
        arm="coda_t3", prefix_len=4300, extra_tokens=2048, requested_cudagraph=True, device_type="cuda"
    ) == (True, False)
    # Exact boundary: 4752 + 2048 = 6800 -> still enabled
    assert should_enable_cudagraph_for_item(
        arm="coda_t3", prefix_len=4752, extra_tokens=2048, requested_cudagraph=True, device_type="cuda"
    ) == (True, False)
    # Boundary + 1: 4753 + 2048 = 6801 > 6800 -> forced use_cudagraph=False (LoopedDynamicCache)!
    assert should_enable_cudagraph_for_item(
        arm="coda_t3", prefix_len=4753, extra_tokens=2048, requested_cudagraph=True, device_type="cuda"
    ) == (False, True)
    # Typical 6k -> 8k coda_t3 item: 6600 + 2048 = 8648 > 6800 -> forced dynamic!
    assert should_enable_cudagraph_for_item(
        arm="coda_t3", prefix_len=6600, extra_tokens=2048, requested_cudagraph=True, device_type="cuda"
    ) == (False, True)
    # base_t1 (num_passes=1, single cache) even at 8900t -> stays use_cudagraph=True!
    assert should_enable_cudagraph_for_item(
        arm="base_t1", prefix_len=6852, extra_tokens=2048, requested_cudagraph=True, device_type="cuda"
    ) == (True, False)
    # CPU or requested_cudagraph=False -> always (False, False)
    assert should_enable_cudagraph_for_item(
        arm="coda_t3", prefix_len=6600, extra_tokens=2048, requested_cudagraph=True, device_type="cpu"
    ) == (False, False)
    assert should_enable_cudagraph_for_item(
        arm="base_t1", prefix_len=4300, extra_tokens=2048, requested_cudagraph=False, device_type="cuda"
    ) == (False, False)

    # OOM fallback still works when use_cudagraph=True hits CUDA OOM
    calls: list[bool] = []
    def _oom_once(cg: bool) -> dict[str, Any]:
        calls.append(cg)
        if cg:
            raise torch.cuda.OutOfMemoryError("Simulated OOM")
        return {"ok": True, "used_cudagraph": False}

    res_fb, did_fb = _call_with_oom_fallback(_oom_once, use_cudagraph=True, context_label="track-i10-unit")
    assert did_fb is True and calls == [True, False] and res_fb["used_cudagraph"] is False

    # 2B. AIME `extract_valid_final_answer` precision & edge cases (0..999 exact integers only!)
    assert extract_valid_final_answer("Hence \\boxed{204}.", "aime_24_25") == "204"
    assert extract_valid_final_answer("Therefore \\boxed{042}", "aime_24_25") == "42"
    assert extract_valid_final_answer("So \\boxed{000}", "aime_24_25") == "0"
    assert extract_valid_final_answer("Thus \\boxed{x = 999}", "aime_24_25") == "999"
    assert extract_valid_final_answer("Final Answer: 149", "aime_24_25") == "149"
    assert extract_valid_final_answer("=> ANS: 007", "aime_24_25") == "7"
    # Invalid / out-of-range / mid-thought prose MUST return "" (triggering Base fallback!)
    assert extract_valid_final_answer("We box intermediate \\boxed{1000}", "aime_24_25") == ""
    assert extract_valid_final_answer("Intermediate formula \\boxed{a + b}", "aime_24_25") == ""
    assert extract_valid_final_answer("Case 3: let k = 12 and n = 45, so", "aime_24_25") == ""

    # 2C. Zero-Oracle `Coda@8192 -> Base@8192` Cascade routing on AIME
    items = [
        {"id": "aime-0", "gold": "33"},   # Coda finished right -> keep Coda, base_tokens_paid=0
        {"id": "aime-1", "gold": "149"},  # Coda finished wrong, Base right -> STILL keep Coda (zero-oracle!)
        {"id": "aime-2", "gold": "49"},   # Coda truncated WITH \boxed{049} -> keep Coda, base_tokens_paid=0
        {"id": "aime-3", "gold": "204"},  # Coda truncated NO answer, Base right -> fallback to Base!
        {"id": "aime-4", "gold": "510"},  # Coda truncated with invalid \boxed{a+b}, Base right -> fallback to Base!
    ]
    coda_rows = [
        {"id": "aime-0", "n_tokens": 1700, "hit_eos": True, "correct": True, "ans_key": "33", "response": "\\boxed{33}"},
        {"id": "aime-1", "n_tokens": 3500, "hit_eos": True, "correct": False, "ans_key": "159", "response": "\\boxed{159}"},
        {"id": "aime-2", "n_tokens": 8192, "hit_eos": False, "correct": True, "ans_key": "49", "response": "Done \\boxed{049} ..."},
        {"id": "aime-3", "n_tokens": 8192, "hit_eos": False, "correct": False, "ans_key": "2", "response": "Step 9: k = 2"},
        {"id": "aime-4", "n_tokens": 8192, "hit_eos": False, "correct": False, "ans_key": "", "response": "Recall \\boxed{a+b}"},
    ]
    base_rows = [
        {"id": "aime-0", "n_tokens": 2200, "hit_eos": True, "correct": True, "ans_key": "33", "response": "\\boxed{33}"},
        {"id": "aime-1", "n_tokens": 3900, "hit_eos": True, "correct": True, "ans_key": "149", "response": "\\boxed{149}"},
        {"id": "aime-2", "n_tokens": 8192, "hit_eos": False, "correct": False, "ans_key": "", "response": "incomplete"},
        {"id": "aime-3", "n_tokens": 5100, "hit_eos": True, "correct": True, "ans_key": "204", "response": "\\boxed{204}"},
        {"id": "aime-4", "n_tokens": 6000, "hit_eos": True, "correct": True, "ans_key": "510", "response": "\\boxed{510}"},
    ]

    r2 = route_coda_to_base_item(coda_row=coda_rows[2], base_row=base_rows[2], suite="aime_24_25", item=items[2], budget_tokens=8192)
    assert r2["source"] == "coda_trunc_valid_ans" and r2["coda_extracted_ans"] == "49" and r2["base_tokens_paid"] == 0

    r4 = route_coda_to_base_item(coda_row=coda_rows[4], base_row=base_rows[4], suite="aime_24_25", item=items[4], budget_tokens=8192)
    assert r4["source"] == "base_fallback" and r4["coda_extracted_ans"] == "" and r4["base_tokens_paid"] == 6000 and r4["cascade_correct"] is True

    casc = evaluate_ultra_cascade_suite(
        suite="aime_24_25",
        items=items,
        coda_rows=coda_rows,
        base_rows=base_rows,
        budget_tokens=8192,
        route_trunc_threshold=8190,
        coda_start_correct_vec=[1, 0, 0, 0, 0],
        base_start_correct_vec=[1, 1, 0, 0, 0],
        coda_start_total_tokens=1700 + 3500 + 4096 * 3,
        base_start_total_tokens=2200 + 3900 + 4096 * 3,
        start_budget=4096,
        label="test_aime_8192",
    )
    assert casc["ok"] == 4  # aime-0, aime-2 (coda valid boxed), aime-3 (fb), aime-4 (fb)
    assert casc["coda_ok"] == 2 and casc["base_ok"] == 4 and casc["union_oracle_ok"] == 5
    assert casc["n_coda_finished"] == 2 and casc["n_coda_trunc_valid_ans"] == 1 and casc["n_fallback_to_base"] == 2
    exp_casc_tok = (1700 + 3500 + 8192 * 3) + (5100 + 6000)
    assert casc["total_cascade_tokens"] == exp_casc_tok
    assert casc["vs_coda_start"]["wins"] == 3 and casc["vs_coda_start"]["losses"] == 0
    assert abs(casc["vs_coda_start"]["p_value"] - 0.25) < 1e-6  # 2 * 0.5^3 = 0.25
    pooled = pool_ultra_cascade_reports({"aime_24_25": casc}, ["aime_24_25"], label="pooled_test")
    assert pooled["ok"] == 4 and pooled["total_cascade_tokens"] == exp_casc_tok

    # 2D. Horizon Scaling Table & Exact McNemar Math (4k -> 6k -> 8k)
    ids = [it["id"] for it in items]
    coda_tbl = build_horizon_scaling_table(
        arm="coda_t3",
        suite="aime_24_25",
        ids=ids,
        horizon_data=[
            {"budget": 4096, "label": "4096", "correct_vec": [1, 0, 0, 0, 0], "tokens_vec": [1700, 3500, 4096, 4096, 4096], "trunc_vec": [False, False, True, True, True]},
            {"budget": 6144, "label": "6144", "correct_vec": [1, 0, 1, 0, 0], "tokens_vec": [1700, 3500, 5200, 6144, 6144], "trunc_vec": [False, False, False, True, True]},
            {"budget": 8192, "label": "8192", "correct_vec": [1, 0, 1, 1, 0], "tokens_vec": [1700, 3500, 5200, 7100, 8192], "trunc_vec": [False, False, False, False, True]},
        ],
    )
    p4 = coda_tbl["by_budget"]["4096"]
    p6 = coda_tbl["by_budget"]["6144"]
    p8 = coda_tbl["by_budget"]["8192"]
    assert p4["ok"] == 1 and p4["n_truncated"] == 3 and p4["finished_precision"] == 0.5 and p4["cost_vs_start"] == 1.0
    assert p6["ok"] == 2 and p6["n_truncated"] == 2 and abs(p6["finished_precision"] - round(2 / 3, 4)) < 1e-6
    assert p6["vs_prev"]["wins"] == 1 and p6["vs_prev"]["losses"] == 0 and abs(p6["vs_prev"]["p_value"] - 1.0) < 1e-6
    assert p8["ok"] == 3 and p8["n_truncated"] == 1 and abs(p8["finished_precision"] - 0.75) < 1e-6
    assert p8["vs_start"]["wins"] == 2 and p8["vs_start"]["losses"] == 0 and abs(p8["vs_start"]["p_value"] - 0.5) < 1e-6
    assert abs(p8["cost_vs_start"] - round((1700 + 3500 + 5200 + 7100 + 8192) / (1700 + 3500 + 4096 * 3), 4)) < 1e-6

    base_tbl = build_horizon_scaling_table(
        arm="base_t1",
        suite="aime_24_25",
        ids=ids,
        horizon_data=[
            {"budget": 4096, "label": "4096", "correct_vec": [1, 1, 0, 0, 0], "tokens_vec": [2200, 3900, 4096, 4096, 4096], "trunc_vec": [False, False, True, True, True]},
            {"budget": 6144, "label": "6144", "correct_vec": [1, 1, 0, 0, 0], "tokens_vec": [2200, 3900, 6144, 6144, 6144], "trunc_vec": [False, False, True, True, True]},
            {"budget": 8192, "label": "8192", "correct_vec": [1, 1, 0, 0, 0], "tokens_vec": [2200, 3900, 8192, 8192, 8192], "trunc_vec": [False, False, True, True, True]},
        ],
    )
    h2h = build_head_to_head_ultra(base_tbl, coda_tbl, ids=ids, label="aime_24_25")
    assert h2h["at_8192"]["coda_ok"] == 3 and h2h["at_8192"]["base_ok"] == 2 and h2h["at_8192"]["union_oracle_ok"] == 4
    assert h2h["at_8192"]["wins"] == 2 and h2h["at_8192"]["losses"] == 1

    print("[PASS] test_cudagraph_guard_aime_cascade_and_horizon_mcnemar_math", flush=True)


# ---------------------------------------------------------------------------
# Test 3: End-to-End CPU `--tiny-smoke` Covering ALL 3 Suites + Both Arms
#         (Including Two-Stage AIME 4k->6k->8k) + `--resume` Bit-Exactness!
# ---------------------------------------------------------------------------
def test_end_to_end_cpu_tiny_smoke_all_3_suites_both_arms_and_resume() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "ultra_horizon_8192_smoke.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""

        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_ultra_horizon_8192.py"),
            "--tiny-smoke",
            "--arms",
            "coda_t3,base_t1",
            "--suites",
            "math_l5,mmlu_pro_stem,aime_24_25",
            "--out",
            out_json,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
        assert proc.returncode == 0, (
            f"--tiny-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert os.path.exists(out_json), "Expected summary JSON output!"

        data = json.load(open(out_json, encoding="utf-8"))
        assert data["experiment"] == "Track_I10_Ultra_Horizon_8192"
        assert data["tiny_smoke"] is True
        assert data["arms"] == ["coda_t3", "base_t1"]
        assert data["suites"] == ["math_l5", "mmlu_pro_stem", "aime_24_25"]
        assert data["coda_static_cache_max_len"] == 6800
        # 1 truncated item per (arm, suite) = 6 total
        assert data["total_initial_truncated_items"] == 6

        for arm in ("coda_t3", "base_t1"):
            for s in ("math_l5", "mmlu_pro_stem"):
                tbl = data["horizon_tables"][arm][s]
                assert tbl["horizons"] == [2048, 4096, 6144, 8192]
                assert len(tbl["points"]) == 4
                st = data["stages"][arm][s]["stage_6144_to_8192"]
                assert st["n"] == 3
                assert st["n_continued_items"] == 1
                assert st["n_skipped_finished_items"] == 2
                assert st["per_item"][0]["extra_tokens_stage"] == 0
                assert st["per_item"][1]["extra_tokens_stage"] > 0
                assert st["per_item"][2]["extra_tokens_stage"] == 0
                assert os.path.exists(st["ckpt_jsonl"])
                assert os.path.exists(st["preds_jsonl"])
                assert len([ln for ln in open(st["preds_jsonl"], encoding="utf-8") if ln.strip()]) == 3

            # Two-stage AIME 4k -> 6k -> 8k
            aime_tbl = data["horizon_tables"][arm]["aime_24_25"]
            assert aime_tbl["horizons"] == [4096, 6144, 8192]
            assert len(aime_tbl["points"]) == 3
            st1 = data["stages"][arm]["aime_24_25"]["stage_4096_to_6144"]
            st2 = data["stages"][arm]["aime_24_25"]["stage_6144_to_8192"]
            assert st1["n"] == 3 and st1["n_continued_items"] == 1 and st1["n_skipped_finished_items"] == 2
            assert os.path.exists(st1["ckpt_jsonl"]) and os.path.exists(st1["preds_jsonl"])
            assert st1["preds_jsonl"].endswith("_6144_preds.jsonl")
            assert st2["n"] == 3
            assert os.path.exists(st2["ckpt_jsonl"]) and os.path.exists(st2["preds_jsonl"])
            assert st2["preds_jsonl"].endswith("_8192_preds.jsonl")
            assert len([ln for ln in open(st1["preds_jsonl"], encoding="utf-8") if ln.strip()]) == 3
            assert len([ln for ln in open(st2["preds_jsonl"], encoding="utf-8") if ln.strip()]) == 3
            if arm == "coda_t3":
                assert st1["micro_acceptance_rate"] is not None
            else:
                assert st1["micro_acceptance_rate"] is None

        # Verify head-to-head + cascade blocks cover all 3 suites + pooled totals
        h2h = data["head_to_head_coda_vs_base"]
        assert h2h is not None
        for k in ("math_l5", "mmlu_pro_stem", "aime_24_25", "combined_math_mmlu", "combined_all_3"):
            assert k in h2h and "at_8192" in h2h[k]
        assert h2h["combined_math_mmlu"]["n"] == 6
        assert h2h["combined_all_3"]["n"] == 9

        for blk_name in ("cascade_6144", "cascade_8192"):
            blk = data[blk_name]
            assert blk is not None
            for k in ("math_l5", "mmlu_pro_stem", "aime_24_25", "combined_math_mmlu", "combined_all_3"):
                assert k in blk
                e = blk[k]
                assert e["ok"] <= e["union_oracle_ok"]
                assert "cost_vs_coda_start" in e and e["cost_vs_coda_start"] >= 1.0
                assert "vs_coda_start" in e and "vs_base_start" in e
            assert blk["combined_all_3"]["n"] == 9

        # Partial checkpoint resume test across BOTH 1-stage (math_l5 8192) AND 2-stage (aime_24_25 6144 + 8192)!
        ckpt_math = data["stages"]["coda_t3"]["math_l5"]["stage_6144_to_8192"]["ckpt_jsonl"]
        orig_math_lines = [ln for ln in open(ckpt_math, encoding="utf-8") if ln.strip()]
        with open(ckpt_math, "w", encoding="utf-8") as f:
            f.write(orig_math_lines[0] + "\n")

        ckpt_aime_6k = data["stages"]["coda_t3"]["aime_24_25"]["stage_4096_to_6144"]["ckpt_jsonl"]
        orig_aime_6k_lines = [ln for ln in open(ckpt_aime_6k, encoding="utf-8") if ln.strip()]
        with open(ckpt_aime_6k, "w", encoding="utf-8") as f:
            f.write(orig_aime_6k_lines[0] + "\n")

        ckpt_aime_8k = data["stages"]["coda_t3"]["aime_24_25"]["stage_6144_to_8192"]["ckpt_jsonl"]
        os.remove(ckpt_aime_8k)

        proc2 = subprocess.run(cmd + ["--resume"], env=env, capture_output=True, text=True, timeout=240)
        assert proc2.returncode == 0, (
            f"--tiny-smoke --resume failed (rc={proc2.returncode}):\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        )
        data2 = json.load(open(out_json, encoding="utf-8"))

        assert data2["stages"]["coda_t3"]["math_l5"]["stage_6144_to_8192"]["n_resumed_items"] == 1
        assert data2["stages"]["coda_t3"]["aime_24_25"]["stage_4096_to_6144"]["n_resumed_items"] == 1
        assert data2["stages"]["coda_t3"]["aime_24_25"]["stage_6144_to_8192"]["n_resumed_items"] == 0
        assert data2["stages"]["base_t1"]["math_l5"]["stage_6144_to_8192"]["n_resumed_items"] == 3
        assert data2["stages"]["base_t1"]["mmlu_pro_stem"]["stage_6144_to_8192"]["n_resumed_items"] == 3
        assert data2["stages"]["base_t1"]["aime_24_25"]["stage_4096_to_6144"]["n_resumed_items"] == 3
        assert data2["stages"]["base_t1"]["aime_24_25"]["stage_6144_to_8192"]["n_resumed_items"] == 3

        # Bit-exact determinism after partial --resume across EVERY arm, suite, horizon, and cascade!
        for arm in ("coda_t3", "base_t1"):
            for s in ("math_l5", "mmlu_pro_stem", "aime_24_25"):
                pt1 = data["horizon_tables"][arm][s]["by_budget"]["8192"]
                pt2 = data2["horizon_tables"][arm][s]["by_budget"]["8192"]
                assert pt2["correct_vec"] == pt1["correct_vec"], f"Resume mismatch on {arm}/{s} correct_vec"
                assert pt2["tokens_vec"] == pt1["tokens_vec"], f"Resume mismatch on {arm}/{s} tokens_vec"
                assert pt2["trunc_vec"] == pt1["trunc_vec"], f"Resume mismatch on {arm}/{s} trunc_vec"

        assert data2["cascade_8192"]["combined_all_3"]["ok"] == data["cascade_8192"]["combined_all_3"]["ok"]
        assert (
            data2["cascade_8192"]["combined_all_3"]["total_cascade_tokens"]
            == data["cascade_8192"]["combined_all_3"]["total_cascade_tokens"]
        )

    print("[PASS] test_end_to_end_cpu_tiny_smoke_all_3_suites_both_arms_and_resume", flush=True)


def main() -> None:
    test_all_6_real_cached_inputs_alignment_regrade_and_trunc_counts()
    test_cudagraph_guard_aime_cascade_and_horizon_mcnemar_math()
    test_end_to_end_cpu_tiny_smoke_all_3_suites_both_arms_and_resume()
    print("\nALL 3 TRACK I-10 CPU TEST SUITES PASSED!", flush=True)


if __name__ == "__main__":
    main()
