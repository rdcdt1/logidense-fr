"""0-GPU CPU unit & smoke tests for `eval_plasticity_vs_rag_bench.py`."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_plasticity_vs_rag_bench import (
    BARE_SYSTEM_PROMPT,
    HABIT_TRAIN_TURNS,
    HABIT_UNSEEN_TESTS,
    build_paraphrase_gate_dataset,
    verify_habits,
)


# Generic verbs/adjectives/engineering connectors allowed in both train & test questions
_GENERIC_PROSE_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "by",
    "with", "from", "as", "that", "this", "it", "or", "and", "not", "what", "which", "who", "where",
    "when", "how", "do", "does", "should", "can", "we", "you", "give", "recommend", "concise",
    "technical", "engineering", "engineers", "recommendation", "practice", "strategy", "policy",
    "protocol", "schedule", "setup", "procedure", "prevent", "prevents", "avoid", "stop", "use",
    "used", "using", "during", "across", "inside", "over", "near", "into", "their", "your", "best",
    "modern", "reliable", "safety", "control", "system", "high", "low", "main", "new", "one",
    "two", "multi", "commercial", "industrial", "design", "policy", "tuning", "tune", "safely",
    "against", "under", "between", "within", "through", "about", "after", "before", "when",
    "long", "short", "early", "active", "passive", "drift", "limits", "limiting", "management",
    "maintenance", "verification", "verifying", "power", "thermal", "heat", "steam", "pressure",
    "valve", "sensor", "loop", "pipe", "line", "zone", "rate", "speed", "testing", "test",
    "monitoring", "calibration", "compensation", "protection", "exhaust", "storage", "backup",
    "operators", "technicians", "facility", "field", "unit", "block", "point", "angle", "flow",
    "run", "runs", "operating", "deployed", "exposed", "wrapped", "closed", "open", "top", "bottom",
    "zero", "full", "auto", "automated", "automating", "minimize", "slows", "stabilize", "specify",
    "govern", "routing", "flaw", "decay", "leaks", "fouling", "fatal", "steep", "shallow",
})


def _domain_entity_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z]{4,}", text.lower())
    return {t for t in toks if t not in _GENERIC_PROSE_WORDS}


def test_habit_verifier_determinism_and_edge_cases() -> None:
    """Verify deterministic grading of [RISK], [CHECK], and [VERDICT] (<= 20 words)."""
    good = (
        "[RISK] Sudden valve seizure can overpressurize downstream manifolds.\n"
        "Install a spring-return bypass damper with dual limit switches.\n"
        "[CHECK] Confirm bypass_delta_P <= 0.15 * rated_MAWP during cold bench sweep.\n"
        "[VERDICT] Add a passive bypass damper and verify opening pressure quarterly."
    )
    r1 = verify_habits(good)
    r2 = verify_habits(good)
    assert r1 == r2, "verify_habits must be 100% deterministic"
    assert r1["has_risk_start"] is True
    assert r1["has_check_step"] is True
    assert r1["has_concise_verdict_end"] is True
    assert r1["all_3_habits"] is True
    assert r1["habits_score"] == 1.0
    assert 2 <= r1["verdict_words"] <= 20

    # Preamble before [RISK] must FAIL Habit 1
    bad_start = "Sure, here is my advice:\n" + good
    rb = verify_habits(bad_start)
    assert rb["has_risk_start"] is False
    assert rb["has_check_step"] is True
    assert rb["has_concise_verdict_end"] is True
    assert rb["all_3_habits"] is False

    # Missing [CHECK] must FAIL Habit 2
    no_check = (
        "[RISK] Overheating damages the insulation windings rapidly.\n"
        "[VERDICT] Keep airflow ducts clean and monitor winding temperature."
    )
    rc = verify_habits(no_check)
    assert rc["has_risk_start"] is True
    assert rc["has_check_step"] is False
    assert rc["has_concise_verdict_end"] is True
    assert rc["all_3_habits"] is False

    # Overly long [VERDICT] (> 20 words) must FAIL Habit 3
    long_verdict = (
        "[RISK] Overheating damages the insulation windings rapidly.\n"
        "[CHECK] Confirm T_winding <= 110 C under continuous rated load.\n"
        "[VERDICT] " + " ".join(f"word{i}" for i in range(21))
    )
    rv = verify_habits(long_verdict)
    assert rv["has_concise_verdict_end"] is False
    assert rv["verdict_words"] == 21
    assert rv["all_3_habits"] is False

    # Trailing line after [VERDICT] must FAIL Habit 3 (must END with [VERDICT])
    trailing = good + "\nLet me know if you need more help!"
    assert verify_habits(trailing)["has_concise_verdict_end"] is False

    # Empty string must return 0.0 cleanly
    assert verify_habits("")["all_3_habits"] is False
    assert verify_habits("")["habits_score"] == 0.0


def test_track2a_zero_overlap_and_training_validity() -> None:
    """Verify 24 train turns vs 20 unseen test topics have ZERO overlap and 100% valid training labels."""
    assert len(HABIT_TRAIN_TURNS) == 24
    assert len(HABIT_UNSEEN_TESTS) == 20

    # System prompt must NEVER mention the 3 implicit habits
    sp_low = BARE_SYSTEM_PROMPT.lower()
    for forbidden in ("risk", "check", "verdict", "habit", "format"):
        assert forbidden not in sp_low, f"Bare system prompt leaked '{forbidden}'!"

    # Every single training target must satisfy all 3 habits deterministically
    for tr in HABIT_TRAIN_TURNS:
        ver = verify_habits(tr["answer"])
        assert ver["all_3_habits"] is True, f"Training turn {tr['id']} failed verifier: {ver}"

    train_ids = {t["id"] for t in HABIT_TRAIN_TURNS}
    test_ids = {t["id"] for t in HABIT_UNSEEN_TESTS}
    assert len(train_ids) == 24 and len(test_ids) == 20
    assert train_ids.isdisjoint(test_ids)

    train_domains = {t["domain"] for t in HABIT_TRAIN_TURNS}
    test_domains = {t["domain"] for t in HABIT_UNSEEN_TESTS}
    assert len(train_domains) == 24 and len(test_domains) == 20
    assert train_domains.isdisjoint(test_domains)

    train_qs = {t["question"].strip().lower() for t in HABIT_TRAIN_TURNS}
    test_qs = {t["question"].strip().lower() for t in HABIT_UNSEEN_TESTS}
    assert train_qs.isdisjoint(test_qs)

    # Strict domain-entity keyword zero-overlap between train questions and unseen test questions!
    train_entities: set[str] = set()
    for t in HABIT_TRAIN_TURNS:
        train_entities |= _domain_entity_tokens(t["question"])
    test_entities: set[str] = set()
    for t in HABIT_UNSEEN_TESTS:
        test_entities |= _domain_entity_tokens(t["question"])
    overlap = sorted(train_entities & test_entities)
    assert overlap == [], f"Unexpected domain/entity overlap between train & unseen test topics: {overlap}"


def test_track3_paraphrase_views_zero_overlap() -> None:
    """Verify Track 3 registered 3-views vs 4th UNSEEN test paraphrase & absent probes have ZERO overlap."""
    ds = build_paraphrase_gate_dataset(max_n=512, n_para=64, n_absent=64, n_calib=16)
    v1, v2, v3 = ds["view1"], ds["view2"], ds["view3"]
    v4 = ds["unseen_view4"]
    absent = ds["absent_qs"]
    calib = ds["calib_qs"]

    assert len(v1) == len(v2) == len(v3) == 512
    assert len(v4) == 64
    assert len(absent) == 64
    assert len(calib) == 16

    reg_all = set(v1) | set(v2) | set(v3)
    v4_set = set(v4)
    abs_set = set(absent)
    cal_set = set(calib)

    # Strict zero overlap between unseen 4th paraphrase and ALL registered views
    assert v4_set.isdisjoint(reg_all), "Unseen 4th paraphrase overlapped with registered views!"
    # Strict zero overlap between absent probes and ALL views / calibration prompts
    assert abs_set.isdisjoint(reg_all)
    assert abs_set.isdisjoint(v4_set)
    assert abs_set.isdisjoint(cal_set)
    assert cal_set.isdisjoint(reg_all) and cal_set.isdisjoint(v4_set)

    # Every fact's 4 phrasing views must be pairwise distinct
    for i in range(64):
        views_i = {v1[i], v2[i], v3[i], v4[i]}
        assert len(views_i) == 4, f"Duplicate phrasing view at fact index {i}: {views_i}"


def test_end_to_end_cpu_tiny_smoke_all_3_tracks() -> None:
    """End-to-end 0-GPU CPU execution of all 3 tracks via `--tiny-smoke` (must exit 0 & emit valid JSON)."""
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "smoke_report.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_plasticity_vs_rag_bench.py"),
            "--tiny-smoke",
            "--only",
            "all",
            "--out",
            out_json,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, f"tiny-smoke failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert os.path.exists(out_json), "Expected incremental JSON output file!"

        data = json.load(open(out_json, encoding="utf-8"))
        assert data["tiny_smoke"] is True

        # Track 2A assertions
        t2a = data["track2a_habit_plasticity"]
        assert t2a is not None
        assert t2a["frozen_base_0ctx"]["mean_extra_prompt_tokens"] == 0.0
        assert t2a["living_plastic_0ctx_int8"]["mean_extra_prompt_tokens"] == 0.0
        assert t2a["flat_rag_top3"]["mean_extra_prompt_tokens"] > 50.0
        assert t2a["living_plastic_0ctx_int8"]["archive_mb"] > 0.0

        # Track 2B assertions
        t2b = data["track2b_skill_compilation"]
        assert t2b is not None
        assert t2b["train_trace_summary"]["total_pivots_harvested"] > 0, "Expected real T=3 != T=1 pivots in tiny-smoke!"
        assert t2b["compilation"]["archive_mb"] > 0.0
        assert "t1_acc_delta_pp" in t2b["deltas"]
        assert "spec_acceptance_delta_pp" in t2b["deltas"]
        assert "spec_speedup_ratio" in t2b["deltas"]

        # Track 3 assertions
        t3 = data["track3_paraphrase_gate_fix"]
        assert t3 is not None
        kd_key = next(iter(t3["results_by_key_dim"].keys()))
        schemes = t3["results_by_key_dim"][kd_key]
        for s_name in ("baseline_h_last_1view", "upgrade_a_mean_content_1view", "upgrade_b_mean_content_3view"):
            assert s_name in schemes and len(schemes[s_name]) == 3
            row = schemes[s_name][-1]
            for metric in ("exact_AUROC", "exact_TPR", "unseen_para_AUROC", "unseen_para_TPR", "absent_FPR"):
                assert metric in row
                assert 0.0 <= float(row[metric]) <= 1.0


if __name__ == "__main__":
    for fn in (
        test_habit_verifier_determinism_and_edge_cases,
        test_track2a_zero_overlap_and_training_validity,
        test_track3_paraphrase_views_zero_overlap,
        test_end_to_end_cpu_tiny_smoke_all_3_tracks,
    ):
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print("\nALL PLASTICITY-VS-RAG & PARAPHRASE-GATE CPU TESTS PASSED!", flush=True)

