"""CPU unit tests for Frontier-Hard v2 (`build_frontier_v2_tasks.py`) and Frontier-Eval (`eval_frontier_hard.py`)."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import build_frontier_v2_tasks as bf
import build_rlvr_v4_frontier_dataset as bv4
import eval_frontier_hard as ef
from symbolic_alu import check_alu_trigger
from verify_frontier_v2 import score_frontier_v2_native


def test_frontier_v2_dataset_integrity_and_grading() -> None:
    path = os.path.join(ROOT, "data", "frontier_v2_hard.jsonl")
    assert os.path.exists(path), f"Missing {path}"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    assert len(rows) == 250, f"Expected 250 rows, got {len(rows)}"

    sub_counts: dict[str, int] = {}
    for r in rows:
        sf = r["subfamily"]
        sub_counts[sf] = sub_counts.get(sf, 0) + 1
        # Zero ALU prompt triggers
        assert check_alu_trigger(r["prompt"]) is None, f"ALU triggered on prompt {r['id']}"
        # Mode-2 exact gold grading
        g_m2 = bf.grade_frontier_v2(r, f"SOLVE: ok\n=> ANS: {r['gold']} QED")
        assert g_m2["ans_correct"], f"Mode-2 gold failed on {r['id']}: {g_m2}"
        # Plain-CoT gold grading
        g_cot = bf.grade_frontier_v2(r, f"Therefore the final answer is {r['gold']}.")
        assert g_cot["ans_correct"], f"CoT gold failed on {r['id']}: {g_cot}"
        # Negative grading test
        if r["answer_type"] == "choice":
            wrong = "(B)" if r["gold"] != "(B)" else "(A)"
        elif r["answer_type"] == "bool":
            wrong = "FALSE" if r["gold"] == "TRUE" else "TRUE"
        else:
            wrong = str(int(r["gold"]) + 17)
        g_bad = bf.grade_frontier_v2(r, f"=> ANS: {wrong} QED")
        assert not g_bad["ans_correct"], f"Wrong answer accepted on {r['id']}: {wrong} vs {r['gold']}"

    expected_subs = {
        "ordering_csp_hard": 50,
        "graph_waypoint_wsp": 50,
        "arith_inverse_crt": 50,
        "set_inclusion_exclusion": 50,
        "disjunctive_nested_sat": 50,
    }
    assert sub_counts == expected_subs, f"Subfamily counts mismatch: {sub_counts}"

    # Verify balanced TRUE/FALSE on disjunctive_nested_sat
    disj_golds = [r["gold"] for r in rows if r["subfamily"] == "disjunctive_nested_sat"]
    assert disj_golds.count("TRUE") == 25 and disj_golds.count("FALSE") == 25

    # Verify zero prompt overlap with rlvr_tasks_halting.jsonl
    old_path = os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl")
    old_prompts = {json.loads(l).get("prompt", "").strip() for l in open(old_path, encoding="utf-8")}
    assert all(r["prompt"].strip() not in old_prompts for r in rows), "Prompt overlap detected!"
    print("[PASS] test_frontier_v2_dataset_integrity_and_grading (250/250 exact + negative + zero-overlap)")


def test_physics_scalar_parser_and_grader() -> None:
    # Positive parses
    assert ef._parse_physics_scalar(r"16.7\,\text{m/s}") == (16.7, "m/s")
    assert ef._parse_physics_scalar(r"0.1\,\Omega") == (0.1, "ohm")
    assert ef._parse_physics_scalar("10,000 eV") == (10000.0, "eV")
    assert ef._parse_physics_scalar(r"$10^{-3}$ eV") == (1e-3, "eV")
    assert ef._parse_physics_scalar(r"$10^{-26}$") == (1e-26, "")
    assert ef._parse_physics_scalar(r"$\frac{5}{2}$") == (2.5, "")
    assert ef._parse_physics_scalar(r"$2 \times 10^6$ m/s") == (2e6, "m/s")
    # Algebraic expressions must be rejected!
    assert ef._parse_physics_scalar("$2v$") is None
    assert ef._parse_physics_scalar("$2d$") is None
    assert ef._parse_physics_scalar(r"x = \frac{ha}{g}") is None

    # Grader accuracy + tiny-scale strictness (0 must NOT match 1e-26!)
    assert ef.grade_physics_hard(r"So $v = \boxed{16.8\,\text{m/s}}$.", 16.7, r"16.7\,\text{m/s}")[0] is True
    assert ef.grade_physics_hard(r"Answer: \boxed{2.0 \times 10^6\text{ m/s}}", 2e6, r"$2 \times 10^6$ m/s")[0] is True
    assert ef.grade_physics_hard(r"Answer: \boxed{\frac{5}{2}}", 2.5, r"$\frac{5}{2}$")[0] is True
    assert ef.grade_physics_hard(r"Answer: \boxed{10^{-26}}", 1e-26, r"$10^{-26}$")[0] is True
    assert ef.grade_physics_hard(r"Answer: \boxed{0}", 1e-26, r"$10^{-26}$")[0] is False
    assert ef.grade_physics_hard(r"Answer: \boxed{19.0}", 16.7, r"16.7\,\text{m/s}")[0] is False

    # Loader yields >= 50 hardest Olympiad problems
    items = ef.load_physics_hard(limit=50, seed=2026)
    assert len(items) == 50, f"Expected 50 physics_hard items, got {len(items)}"
    assert items[0]["meta"]["difficulty"] >= 8
    print("[PASS] test_physics_scalar_parser_and_grader (50/50 physics_hard + tiny-scale strictness)")


def test_all_six_offline_suite_loaders() -> None:
    counts = {}
    for suite in ef.ALL_SUITES:
        items = ef.load_suite_items(suite, limit=5, seed=2026)
        assert len(items) == 5, f"{suite} returned {len(items)} != 5"
        for it in items:
            msgs = ef._item_messages(it, suite, mode2_symbolic=True)
            assert len(msgs) >= 1 and msgs[-1]["role"] == "user"
        counts[suite] = len(items)
    print(f"[PASS] test_all_six_offline_suite_loaders ({counts})")


def test_verify_frontier_v2_and_rlvr_v4_dataset() -> None:
    v4_path = os.path.join(ROOT, "data", "rlvr_v4_frontier_tasks.jsonl")
    assert os.path.exists(v4_path), f"Missing {v4_path}"
    rows = [json.loads(l) for l in open(v4_path, encoding="utf-8")]
    splits = {}
    for r in rows:
        splits[r["split"]] = splits.get(r["split"], 0) + 1
    assert splits == {"coldstart": 250, "rlvr_train": 1950, "rlvr_val": 250}, f"Unexpected splits: {splits}"

    # Verify zero prompt overlap across splits
    cs_p = {r["prompt"].strip() for r in rows if r["split"] == "coldstart"}
    tr_p = {r["prompt"].strip() for r in rows if r["split"] == "rlvr_train"}
    va_p = {r["prompt"].strip() for r in rows if r["split"] == "rlvr_val"}
    assert len(cs_p & va_p) == 0 and len(tr_p & va_p) == 0 and len(cs_p & tr_p) == 0

    # Positive + anti-hacking negative verification across all 5 frontier_v2 subfamilies
    val_rows = [r for r in rows if r["split"] == "rlvr_val"]
    seen = set()
    for r in val_rows:
        sf = r["subfamily"]
        sc_gold = score_frontier_v2_native(r["prompt"], r["gold_trace_1r"], r)
        assert sc_gold["ans_correct"] and sc_gold["process_valid"] and sc_gold["reward"] >= 0.90, f"{r['id']}: {sc_gold}"
        if sf not in seen:
            seen.add(sf)
            # Degenerate repetition must be strongly penalized
            sc_deg = score_frontier_v2_native(r["prompt"], ("foo bar baz qux " * 10) + f"\n=> ANS: {r['gold']}", r)
            assert not sc_deg["ans_correct"] and sc_deg["reward"] <= 0.0, f"Degen not penalized: {sc_deg}"
            # Bare answer without symbolic process must NOT get process_valid=True
            sc_bare = score_frontier_v2_native(r["prompt"], f"=> ANS: {r['gold']}", r)
            assert sc_bare["ans_correct"] and not sc_bare["process_valid"] and sc_bare["reward"] < 0.60, f"Bare bypass: {sc_bare}"
    assert len(seen) == 5
    print(f"[PASS] test_verify_frontier_v2_and_rlvr_v4_dataset ({len(rows)} tasks, splits={splits}, anti-hack verified)")


if __name__ == "__main__":
    test_frontier_v2_dataset_integrity_and_grading()
    test_physics_scalar_parser_and_grader()
    test_all_six_offline_suite_loaders()
    test_verify_frontier_v2_and_rlvr_v4_dataset()
    print("[ALL FRONTIER-HARD CPU UNIT TESTS PASSED]")
