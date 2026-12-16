"""0-GPU CPU unit & end-to-end smoke tests for Track U-1 (`eval_unlimited_io_ceiling.py`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from transformers import AutoTokenizer

from eval_cascade_6144 import extract_valid_final_answer
from eval_lockbox_v2 import load_sealed_lockbox_v2
from eval_ultra_horizon_8192 import (
    build_head_to_head_ultra,
    build_horizon_scaling_table,
    evaluate_ultra_cascade_suite,
    pool_ultra_cascade_reports,
)
from eval_unlimited_io_ceiling import (
    DEFAULT_CACHED_8192_INPUTS,
    SUMMARY_INSTRUCTION_CORE,
    build_epoch_continuation_prompt_ids,
    build_summary_prompt_ids,
    evaluate_epoch_stopping,
    extract_clean_non_degenerate_prefix,
    load_and_verify_cached_8192_input,
    sanitize_working_summary,
    select_final_epoch_decision,
    should_run_unlimited_epochs,
)
from train_native_rlvr import is_degenerate


# ---------------------------------------------------------------------------
# Test 1: Exact ID Alignment (50/50 math_l5, 20/20 aime_24_25), 0 Regrade
#         Mismatches, and Exact >= 8190t Truncated Counts (5, 6, 8, 10 = 29)!
# ---------------------------------------------------------------------------
def test_all_4_real_8192_cached_inputs_alignment_regrade_and_trunc_counts() -> None:
    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    suite_items: dict[str, list[dict[str, Any]]] = {
        "math_l5": list(by_suite["math_l5"])[:50],
        "aime_24_25": list(by_suite["aime_24_25"])[:20],
    }

    specs: list[tuple[str, str, int, int, int, int]] = [
        # (arm, suite, n, expected_ok, expected_trunc, expected_degen_trunc)
        ("coda_t3", "math_l5", 50, 41, 5, 2),
        ("base_t1", "math_l5", 50, 38, 6, 1),
        ("coda_t3", "aime_24_25", 20, 10, 8, 0),
        ("base_t1", "aime_24_25", 20, 9, 10, 0),
    ]

    trunc_counts: list[int] = []
    degen_counts: list[int] = []
    tot_finished = 0
    for arm, suite, n, exp_ok, exp_trunc, exp_degen in specs:
        path = os.path.join(ROOT, DEFAULT_CACHED_8192_INPUTS[arm][suite])
        assert os.path.exists(path), f"Missing cached 8,192t input for {arm}/{suite}: {path}"
        res = load_and_verify_cached_8192_input(
            path,
            suite_items[suite],
            suite=suite,
            trunc_threshold_8k=8190,
            verify_regrade=True,
        )
        assert res["n"] == n, f"{arm}/{suite}: expected n={n}, got {res['n']}"
        assert res["exact_prefix_order_match"] is True
        assert res["exact_full_order_match"] is True
        assert res["regrade_mismatches"] == 0, f"{arm}/{suite}: regrade_mismatches={res['regrade_mismatches']}"
        assert res["ok"] == exp_ok, f"{arm}/{suite}: expected ok={exp_ok}, got {res['ok']}"
        assert res["n_truncated"] == exp_trunc, f"{arm}/{suite}: expected trunc={exp_trunc}, got {res['n_truncated']}"
        assert res["n_trunc_degenerate"] == exp_degen, (
            f"{arm}/{suite}: expected degen_trunc={exp_degen}, got {res['n_trunc_degenerate']}"
        )
        assert res["n_finished"] == n - exp_trunc
        assert res["has_4096"] is True and res["has_6144"] is True
        if suite == "math_l5":
            assert res["has_2048"] is True
        trunc_counts.append(int(res["n_truncated"]))
        degen_counts.append(int(res["n_trunc_degenerate"]))
        tot_finished += int(res["n_finished"])

        # Verify zero-waste filter counts match exact truncated counts (all 29 truncated are wrong!)
        n_run_default = 0
        n_degen_reset = 0
        for r in res["aligned_rows"]:
            run_it, reason, max_ep, was_deg = should_run_unlimited_epochs(
                r, trunc_threshold_8k=8190, max_epochs=4, degen_reset_epochs=1
            )
            if run_it:
                n_run_default += 1
                if reason == "degen_reset_8k":
                    assert max_ep == 1 and was_deg is True
                    n_degen_reset += 1
                else:
                    assert reason == "truncated_unfinished_8k" and max_ep == 4 and was_deg is False
            else:
                assert reason == "skip_finished_8k" and max_ep == 0
        assert n_run_default == exp_trunc
        assert n_degen_reset == exp_degen

    assert trunc_counts == [5, 6, 8, 10], f"Expected [5, 6, 8, 10], got {trunc_counts}"
    assert sum(trunc_counts) == 29
    assert tot_finished == 111
    assert sum(degen_counts) == 3

    # Also test zero-waste skip on already-correct truncated item & degen_reset_epochs=0
    row_trunc_ok = {"id": "x", "n_tokens": 8192, "hit_eos": False, "correct": True, "response": "\\boxed{42}"}
    assert should_run_unlimited_epochs(row_trunc_ok, trunc_threshold_8k=8190) == (
        False, "skip_already_correct_8k", 0, False
    )
    degen_resp = "Repeat line alpha beta gamma delta epsilon.\n" * 60
    assert is_degenerate(degen_resp)
    row_degen_wrong = {"id": "y", "n_tokens": 8192, "hit_eos": False, "correct": False, "response": degen_resp}
    assert should_run_unlimited_epochs(row_degen_wrong, trunc_threshold_8k=8190, max_epochs=4, degen_reset_epochs=0) == (
        False, "skip_degenerate_8k", 0, True
    )
    assert should_run_unlimited_epochs(row_degen_wrong, trunc_threshold_8k=8190, max_epochs=4, degen_reset_epochs=1) == (
        True, "degen_reset_8k", 1, True
    )

    # Negative guards: suite mismatch, duplicate ID, regrade mismatch must raise ValueError
    aime_path = os.path.join(ROOT, DEFAULT_CACHED_8192_INPUTS["coda_t3"]["aime_24_25"])
    try:
        load_and_verify_cached_8192_input(aime_path, suite_items["math_l5"][:20], suite="math_l5")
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
            load_and_verify_cached_8192_input(p_dup, [it0], suite="aime_24_25")
            raise AssertionError("Expected ValueError on duplicate ID")
        except ValueError:
            pass

        p_bad = os.path.join(td, "bad.jsonl")
        with open(p_bad, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": it0["id"], "suite": "aime_24_25", "correct": True, "n_tokens": 100, "response": ""}) + "\n")
        try:
            load_and_verify_cached_8192_input(p_bad, [it0], suite="aime_24_25", verify_regrade=True)
            raise AssertionError("Expected ValueError on regrade mismatch")
        except ValueError:
            pass

    print(
        f"[PASS] test_all_4_real_8192_cached_inputs_alignment_regrade_and_trunc_counts "
        f"(trunc={trunc_counts}, sum=29, finished_skip=111, degen_at_8k={degen_counts}, regrade_mm=0)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Test 2: Rolling-Epoch Summary Prompts, Early EOS Stopping, Degeneracy Loop-
#         Breaker, Flat-VRAM Prefill Bound (<= 2,048t for e=1..10!), & Cascade
# ---------------------------------------------------------------------------
def test_rolling_epoch_prompts_early_stopping_degen_breaker_flat_prefill_and_cascade_math() -> None:
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    item = {
        "id": "aime-unit-0",
        "question": "Find the remainder when 2^2026 + 3^2026 is divided by 1000.",
        "gold": "113",
    }

    # 2A. Summary prompt & Flat-VRAM bounded prefill length across epochs e=1..10
    huge_trace = " ".join(f"Step {i}: compute intermediate residue r_{i} = {(i * 17) % 997}." for i in range(1, 2000))
    huge_summary = " ".join(f"Verified fact {i}: x_{i} = {i * 3 + 1} mod 1000." for i in range(1, 400))

    prev_summary = ""
    prev_trace = huge_trace
    for ep in range(1, 11):
        sum_ids, sum_str = build_summary_prompt_ids(
            tok,
            item,
            "aime_24_25",
            prev_trace,
            prev_summary=prev_summary,
            trace_tail_tokens=2048,
            summary_tokens=512,
            max_summary_input_tokens=2800,
            is_degen_reset=False,
        )
        assert SUMMARY_INSTRUCTION_CORE in sum_str
        assert len(sum_ids) <= 2800, f"Epoch {ep}: summary prefill {len(sum_ids)} exceeded 2800t!"
        if ep >= 2:
            assert "Previous Verified Working Notes:" in sum_str

        clean_sum = sanitize_working_summary(huge_summary + f" [epoch {ep}]", tok, max_tokens=512)
        assert len(tok.encode(clean_sum, add_special_tokens=False)) <= 512

        ep_ids, ep_str = build_epoch_continuation_prompt_ids(
            tok,
            item,
            "aime_24_25",
            clean_sum,
            max_prefill_tokens=2048,
            is_degen_reset=False,
        )
        assert "[Verified Working Notes from Previous Steps]:" in ep_str
        assert "\\boxed{...}" in ep_str
        # CRITICAL FLAT-VRAM INVARIANT: <= 2,048t REGARDLESS of epoch number e=1..10!
        assert len(ep_ids) <= 2048, f"Epoch {ep}: continuation prefill {len(ep_ids)} > 2048t!"
        prev_summary = clean_sum
        prev_trace = prev_trace + f"\nEpoch {ep} additional reasoning " + ("w = 7 " * 400)

    # Also test extreme oversized problem + huge summary still stays strictly <= 2,048t
    giant_item = {
        "id": "big",
        "category": "math",
        "question": "Let N be defined by " + ("a_k = k^2 + 1, " * 500),
        "gold": "42",
    }
    ep_ids_big, _ = build_epoch_continuation_prompt_ids(
        tok, giant_item, "math_l5", huge_summary, max_prefill_tokens=2048
    )
    assert len(ep_ids_big) <= 2048, f"Giant prompt exceeded 2048t cap: {len(ep_ids_big)}"

    # 2B. Degeneracy clean-prefix extraction for Fresh-Scratchpad Reset Epoch
    degen_trace = (
        "Step 1: Factor 1000 = 8 * 125.\n"
        "Step 2: By Euler's theorem, 3^100 == 1 (mod 125).\n"
        + ("Wait, let me re-verify 1000 = 8 * 125 again and again forever.\n" * 60)
    )
    assert is_degenerate(degen_trace)
    clean_pre = extract_clean_non_degenerate_prefix(degen_trace, tok, max_tokens=512)
    assert not is_degenerate(clean_pre), "Clean prefix extractor must break repetition loop!"
    assert "Factor 1000 = 8 * 125" in clean_pre

    reset_ids, reset_str = build_summary_prompt_ids(
        tok, item, "aime_24_25", degen_trace, is_degen_reset=True, max_summary_input_tokens=2800
    )
    assert "repetition loop" in reset_str and len(reset_ids) <= 2800

    # 2C. Early EOS Stopping & Degeneracy Loop-Breaker rules
    # Rule 1: EOS + valid extracted answer -> stop immediately!
    assert evaluate_epoch_stopping(
        epoch_idx=1, item_max_epochs=4, was_degenerate_at_8k=False, degen_reset_epochs=1,
        hit_eos=True, extracted_ans="113", epoch_is_degenerate=False, prev_consecutive_degen=0,
    ) == (True, "eos_valid_answer", 0)

    # EOS WITHOUT valid extracted answer -> do NOT stop early before max_epochs!
    assert evaluate_epoch_stopping(
        epoch_idx=1, item_max_epochs=4, was_degenerate_at_8k=False, degen_reset_epochs=1,
        hit_eos=True, extracted_ans="", epoch_is_degenerate=False, prev_consecutive_degen=0,
    ) == (False, None, 0)

    # Rule 2: 1st degenerate epoch increments counter to 1 (keeps going); non-degen resets to 0;
    #         2 consecutive degenerate epochs trigger immediate stop!
    assert evaluate_epoch_stopping(
        epoch_idx=1, item_max_epochs=4, was_degenerate_at_8k=False, degen_reset_epochs=1,
        hit_eos=False, extracted_ans="", epoch_is_degenerate=True, prev_consecutive_degen=0,
    ) == (False, None, 1)
    assert evaluate_epoch_stopping(
        epoch_idx=2, item_max_epochs=4, was_degenerate_at_8k=False, degen_reset_epochs=1,
        hit_eos=False, extracted_ans="", epoch_is_degenerate=False, prev_consecutive_degen=1,
    ) == (False, None, 0)
    assert evaluate_epoch_stopping(
        epoch_idx=3, item_max_epochs=4, was_degenerate_at_8k=False, degen_reset_epochs=1,
        hit_eos=False, extracted_ans="", epoch_is_degenerate=True, prev_consecutive_degen=1,
    ) == (True, "two_consecutive_degenerate_epochs", 2)

    # Rule 3: Fresh-Scratchpad Reset cap (1 epoch when was_degenerate_at_8k=True and no EOS+valid)
    assert evaluate_epoch_stopping(
        epoch_idx=1, item_max_epochs=4, was_degenerate_at_8k=True, degen_reset_epochs=1,
        hit_eos=False, extracted_ans="", epoch_is_degenerate=False, prev_consecutive_degen=0,
    ) == (True, "degen_reset_budget_reached", 0)

    # Rule 4: Max epochs ceiling
    assert evaluate_epoch_stopping(
        epoch_idx=4, item_max_epochs=4, was_degenerate_at_8k=False, degen_reset_epochs=1,
        hit_eos=False, extracted_ans="", epoch_is_degenerate=False, prev_consecutive_degen=0,
    ) == (True, "max_epochs_reached", 0)

    # 2D. Zero-Oracle Final Epoch Decision Priority
    # Case 1: Epoch 1 extracted valid answer (no EOS), Epoch 2 truncated without answer -> keep Epoch 1!
    dec_last_valid = select_final_epoch_decision([
        {"epoch_idx": 1, "hit_eos": False, "extracted_ans": "113", "is_degenerate": False, "correct": True, "ans_key": "113", "epoch_text": "\\boxed{113}"},
        {"epoch_idx": 2, "hit_eos": False, "extracted_ans": "", "is_degenerate": True, "correct": False, "ans_key": "", "epoch_text": "loop"},
    ])
    assert dec_last_valid["selected_epoch_idx"] == 1
    assert dec_last_valid["selection_source"] == "last_valid_extracted_epoch"
    assert dec_last_valid["extracted_ans"] == "113" and dec_last_valid["correct"] is True

    # Case 2: Final epoch hit EOS + valid answer -> keep final epoch!
    dec_eos_valid = select_final_epoch_decision([
        {"epoch_idx": 1, "hit_eos": False, "extracted_ans": "100", "is_degenerate": False, "correct": False, "ans_key": "100", "epoch_text": "\\boxed{100}"},
        {"epoch_idx": 2, "hit_eos": True, "extracted_ans": "113", "is_degenerate": False, "correct": True, "ans_key": "113", "epoch_text": "\\boxed{113}"},
    ])
    assert dec_eos_valid["selected_epoch_idx"] == 2
    assert dec_eos_valid["selection_source"] == "final_epoch_eos_valid"
    assert dec_eos_valid["hit_eos"] is True and dec_eos_valid["still_truncated"] is False

    # Case 3: No epoch had EOS or valid answer -> still_truncated=True (triggers Cascade fallback!)
    dec_trunc = select_final_epoch_decision([
        {"epoch_idx": 1, "hit_eos": False, "extracted_ans": "", "is_degenerate": True, "correct": False, "ans_key": "", "epoch_text": "loop1"},
        {"epoch_idx": 2, "hit_eos": False, "extracted_ans": "", "is_degenerate": True, "correct": False, "ans_key": "", "epoch_text": "loop2"},
    ])
    assert dec_trunc["selection_source"] == "final_epoch_truncated"
    assert dec_trunc["hit_eos"] is False and dec_trunc["still_truncated"] is True

    # 2E. Zero-Oracle `Coda@Unlimited -> Base@Unlimited` Cascade + McNemar Math
    items_c = [
        {"id": "u0", "gold": "33"},   # Coda finished at 8k -> keep Coda
        {"id": "u1", "gold": "149"},  # Coda rescued in Epoch 1 (hit_eos=True) -> keep Coda
        {"id": "u2", "gold": "49"},   # Coda stopped truncated WITH valid boxed -> keep Coda
        {"id": "u3", "gold": "204"},  # Coda unresolved after 4 epochs (hit_eos=False, no ans) -> fallback to Base!
    ]
    coda_unlim = [
        {"id": "u0", "n_tokens": 2100, "hit_eos": True, "correct": True, "ans_key": "33", "response": "\\boxed{33}"},
        {"id": "u1", "n_tokens": 11500, "hit_eos": True, "correct": True, "ans_key": "149", "response": "Done \\boxed{149}"},
        {"id": "u2", "n_tokens": 24576, "hit_eos": False, "correct": True, "ans_key": "49", "response": "Thus \\boxed{49}"},
        {"id": "u3", "n_tokens": 24576, "hit_eos": False, "correct": False, "ans_key": "", "response": "still working..."},
    ]
    base_unlim = [
        {"id": "u0", "n_tokens": 2500, "hit_eos": True, "correct": True, "ans_key": "33", "response": "\\boxed{33}"},
        {"id": "u1", "n_tokens": 13000, "hit_eos": True, "correct": False, "ans_key": "150", "response": "\\boxed{150}"},
        {"id": "u2", "n_tokens": 24576, "hit_eos": False, "correct": False, "ans_key": "", "response": "incomplete"},
        {"id": "u3", "n_tokens": 14000, "hit_eos": True, "correct": True, "ans_key": "204", "response": "Found \\boxed{204}"},
    ]
    casc = evaluate_ultra_cascade_suite(
        suite="aime_24_25",
        items=items_c,
        coda_rows=coda_unlim,
        base_rows=base_unlim,
        budget_tokens=24576,
        route_trunc_threshold=0,
        coda_start_correct_vec=[1, 0, 0, 0],
        base_start_correct_vec=[1, 0, 0, 0],
        coda_start_total_tokens=2100 + 8192 * 3,
        base_start_total_tokens=2500 + 8192 * 3,
        start_budget=8192,
        label="cascade_unlimited",
    )
    assert casc["ok"] == 4 and casc["coda_ok"] == 3 and casc["base_ok"] == 2 and casc["union_oracle_ok"] == 4
    assert casc["n_coda_finished"] == 2 and casc["n_coda_trunc_valid_ans"] == 1 and casc["n_fallback_to_base"] == 1
    assert casc["total_base_fallback_tokens"] == 14000
    assert casc["vs_coda_start"]["wins"] == 3 and casc["vs_coda_start"]["losses"] == 0
    assert abs(casc["vs_coda_start"]["p_value"] - 0.25) < 1e-6  # exact 2 * 0.5^3
    pooled = pool_ultra_cascade_reports({"aime_24_25": casc}, ["aime_24_25"], label="pooled")
    assert pooled["ok"] == 4 and pooled["total_base_fallback_tokens"] == 14000

    # Horizon table & head-to-head check
    ids_c = [it["id"] for it in items_c]
    ctbl = build_horizon_scaling_table(
        arm="coda_t3", suite="aime_24_25", ids=ids_c,
        horizon_data=[
            {"budget": 8192, "label": "8192", "correct_vec": [1, 0, 0, 0], "tokens_vec": [2100, 8192, 8192, 8192], "trunc_vec": [False, True, True, True]},
            {"budget": 24576, "label": "24576", "correct_vec": [1, 1, 1, 0], "tokens_vec": [2100, 11500, 24576, 24576], "trunc_vec": [False, False, False, True]},
        ],
    )
    btbl = build_horizon_scaling_table(
        arm="base_t1", suite="aime_24_25", ids=ids_c,
        horizon_data=[
            {"budget": 8192, "label": "8192", "correct_vec": [1, 0, 0, 0], "tokens_vec": [2500, 8192, 8192, 8192], "trunc_vec": [False, True, True, True]},
            {"budget": 24576, "label": "24576", "correct_vec": [1, 0, 0, 1], "tokens_vec": [2500, 13000, 24576, 14000], "trunc_vec": [False, False, True, False]},
        ],
    )
    h2h = build_head_to_head_ultra(btbl, ctbl, ids=ids_c, label="aime_24_25")
    assert h2h["at_24576"]["coda_ok"] == 3 and h2h["at_24576"]["base_ok"] == 2
    assert h2h["at_24576"]["wins"] == 2 and h2h["at_24576"]["losses"] == 1 and h2h["at_24576"]["union_oracle_ok"] == 4

    print("[PASS] test_rolling_epoch_prompts_early_stopping_degen_breaker_flat_prefill_and_cascade_math", flush=True)


# ---------------------------------------------------------------------------
# Test 3: Full CPU `--tiny-smoke` End-to-End Covering BOTH Arms x BOTH Suites,
#         `--resume` Bit-Exactness, Flat Prefill Bound, & Output JSON Schema!
# ---------------------------------------------------------------------------
def test_end_to_end_cpu_tiny_smoke_both_arms_both_suites_and_resume() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "unlimited_io_ceiling_smoke.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""

        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_unlimited_io_ceiling.py"),
            "--tiny-smoke",
            "--arms",
            "coda_t3,base_t1",
            "--suites",
            "math_l5,aime_24_25",
            "--out",
            out_json,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
        assert proc.returncode == 0, (
            f"--tiny-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert os.path.exists(out_json), "Expected summary JSON output!"

        data = json.load(open(out_json, encoding="utf-8"))
        assert data["experiment"] == "Track_U1_Unlimited_IO_Ceiling"
        assert data["tiny_smoke"] is True
        assert data["arms"] == ["coda_t3", "base_t1"]
        assert data["suites"] == ["math_l5", "aime_24_25"]
        assert data["max_epochs"] == 2
        assert data["degen_reset_epochs"] == 1
        # 2 truncated items per (arm, suite) x 4 = 8 total (4 non-degen + 4 degen_at_8k)
        assert data["total_truncated_8k_items"] == 8
        assert data["total_degen_8k_items"] == 4
        assert data["global_vram_summary"]["max_prefill_tokens_observed"] <= data["max_prefill_tokens"]
        assert data["global_vram_summary"]["max_prefill_tokens_observed"] > 0

        for arm in ("coda_t3", "base_t1"):
            for s in ("math_l5", "aime_24_25"):
                st = data["stages"][arm][s]
                assert st["n"] == 4
                assert st["n_truncated_8k"] == 2
                assert st["n_run_items"] == 2
                assert st["n_skipped_items"] == 2
                assert st["max_prefill_tokens_observed"] <= st["max_prefill_tokens_cap"]
                assert st["degen_rescue_breakdown"]["n_degen_at_8k"] == 1
                assert st["degen_rescue_breakdown"]["n_non_degen_trunc_at_8k"] == 1
                assert "vram_profile" in st and "per_epoch_peak_vram_mb" in st["vram_profile"]
                assert "mcnemar_vs_8k" in st

                # Check per-item zero-waste & Fresh-Scratchpad Reset invariants
                pi = st["per_item"]
                assert pi[0]["was_run"] is False and pi[0]["epochs_run"] == 0
                assert pi[1]["was_run"] is True and pi[1]["was_degenerate_at_8k"] is False and pi[1]["epochs_run"] >= 1
                assert pi[2]["was_run"] is True and pi[2]["was_degenerate_at_8k"] is True and pi[2]["epochs_run"] == 1
                assert pi[3]["was_run"] is False and pi[3]["epochs_run"] == 0

                # Check artifacts on disk
                assert os.path.exists(st["ckpt_jsonl"])
                assert os.path.exists(st["preds_jsonl"])
                preds_lines = [ln for ln in open(st["preds_jsonl"], encoding="utf-8") if ln.strip()]
                assert len(preds_lines) == 4

                # Check horizon table includes full curve up to unlimited
                tbl = data["horizon_tables"][arm][s]
                assert "8192" in tbl["by_budget"] and "unlimited" in tbl["by_budget"]
                if s == "math_l5":
                    assert "2048" in tbl["by_budget"] and "4096" in tbl["by_budget"] and "6144" in tbl["by_budget"]
                    assert len(tbl["points"]) == 6  # 2k, 4k, 6k, 8k, E1, E2
                else:
                    assert "4096" in tbl["by_budget"] and "6144" in tbl["by_budget"]
                    assert len(tbl["points"]) == 5  # 4k, 6k, 8k, E1, E2

                if arm == "coda_t3":
                    assert st["micro_acceptance_rate"] is not None
                else:
                    assert st["micro_acceptance_rate"] is None

        # Verify Head-to-Head + Cascade blocks
        h2h = data["head_to_head_coda_vs_base"]
        assert h2h is not None
        for k in ("math_l5", "aime_24_25", "combined_all"):
            assert k in h2h and "at_8192" in h2h[k] and "at_unlimited" in h2h[k]
        assert h2h["combined_all"]["n"] == 8

        for blk_name in ("cascade_8192", "cascade_unlimited"):
            blk = data[blk_name]
            assert blk is not None
            for k in ("math_l5", "aime_24_25", "combined_all"):
                assert k in blk
                e = blk[k]
                assert e["ok"] <= e["union_oracle_ok"]
                assert "vs_coda_start" in e and "vs_base_start" in e
            assert blk["combined_all"]["n"] == 8

        # Partial checkpoint `--resume` bit-exactness test!
        ckpt_coda_math = data["stages"]["coda_t3"]["math_l5"]["ckpt_jsonl"]
        orig_lines = [ln for ln in open(ckpt_coda_math, encoding="utf-8") if ln.strip()]
        with open(ckpt_coda_math, "w", encoding="utf-8") as f:
            f.write(orig_lines[0] + "\n")
            f.write(orig_lines[1] + "\n")  # Keep first 2 items, re-run last 2!

        ckpt_base_aime = data["stages"]["base_t1"]["aime_24_25"]["ckpt_jsonl"]
        os.remove(ckpt_base_aime)  # Full re-run of base_t1/aime_24_25 while others resume!

        proc2 = subprocess.run(cmd + ["--resume"], env=env, capture_output=True, text=True, timeout=240)
        assert proc2.returncode == 0, (
            f"--tiny-smoke --resume failed (rc={proc2.returncode}):\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        )
        data2 = json.load(open(out_json, encoding="utf-8"))

        assert data2["stages"]["coda_t3"]["math_l5"]["n_resumed_items"] == 2
        assert data2["stages"]["coda_t3"]["aime_24_25"]["n_resumed_items"] == 4
        assert data2["stages"]["base_t1"]["math_l5"]["n_resumed_items"] == 4
        assert data2["stages"]["base_t1"]["aime_24_25"]["n_resumed_items"] == 0

        for arm in ("coda_t3", "base_t1"):
            for s in ("math_l5", "aime_24_25"):
                u1 = data["horizon_tables"][arm][s]["by_budget"]["unlimited"]
                u2 = data2["horizon_tables"][arm][s]["by_budget"]["unlimited"]
                assert u2["correct_vec"] == u1["correct_vec"], f"Resume mismatch on {arm}/{s} correct_vec"
                assert u2["tokens_vec"] == u1["tokens_vec"], f"Resume mismatch on {arm}/{s} tokens_vec"
                assert u2["trunc_vec"] == u1["trunc_vec"], f"Resume mismatch on {arm}/{s} trunc_vec"

        assert data2["cascade_unlimited"]["combined_all"]["ok"] == data["cascade_unlimited"]["combined_all"]["ok"]
        assert (
            data2["cascade_unlimited"]["combined_all"]["total_cascade_tokens"]
            == data["cascade_unlimited"]["combined_all"]["total_cascade_tokens"]
        )

    print("[PASS] test_end_to_end_cpu_tiny_smoke_both_arms_both_suites_and_resume", flush=True)


def main() -> None:
    test_all_4_real_8192_cached_inputs_alignment_regrade_and_trunc_counts()
    test_rolling_epoch_prompts_early_stopping_degen_breaker_flat_prefill_and_cascade_math()
    test_end_to_end_cpu_tiny_smoke_both_arms_both_suites_and_resume()
    print("\nALL 3 TRACK U-1 CPU TEST SUITES PASSED!", flush=True)


if __name__ == "__main__":
    main()
