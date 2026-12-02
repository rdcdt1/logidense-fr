"""CPU-only verification suite for Sealed Virgin Lockbox V2 (`seed=77777`, `n=360`, 7 suites)."""
from __future__ import annotations

import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from build_lockbox_v2 import LOCKBOX_V2_SUITES, collect_excluded_hashes, item_text, norm_text_hashes
from eval_lockbox_v2 import grade_aime_exact, grade_olympiad_physics, load_sealed_lockbox_v2


def test_lockbox_v2_seal_stratification_and_zero_leakage() -> None:
    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    expected_n = {
        "aime_24_25": 60,
        "olympiad_physics": 50,
        "frontier_v2": 50,
        "math_l5": 50,
        "mmlu_pro_stem": 50,
        "code_live": 50,
        "code_hard": 50,
    }
    for s in LOCKBOX_V2_SUITES:
        assert len(by_suite[s]) == expected_n[s], (s, len(by_suite[s]), expected_n[s])

    # Verify exact stratification on frontier_v2 (10x5) and mmlu_pro_stem (10x5)
    fv2_sf = {}
    for x in by_suite["frontier_v2"]:
        fv2_sf[x["subfamily"]] = fv2_sf.get(x["subfamily"], 0) + 1
    assert len(fv2_sf) == 5 and all(v == 10 for v in fv2_sf.values()), fv2_sf

    mp_sf = {}
    for x in by_suite["mmlu_pro_stem"]:
        d = x["meta"]["domain"]
        mp_sf[d] = mp_sf.get(d, 0) + 1
    assert len(mp_sf) == 5 and all(v == 10 for v in mp_sf.values()), mp_sf

    # Verify strict 0-overlap against dev_2026 + lockbox_99999 + ALL training rows
    excluded, _ = collect_excluded_hashes()
    seen = set()
    for s in LOCKBOX_V2_SUITES:
        for it in by_suite[s]:
            h1, h2 = norm_text_hashes(item_text(it))
            assert (h1 not in excluded) and (h2 not in excluded), f"Leakage in {s}: {it['id']}"
            assert (h1 not in seen) and (h2 not in seen), f"Duplicate in {s}: {it['id']}"
            seen.add(h1)
            seen.add(h2)
    print(f"[PASS] test_lockbox_v2_seal_stratification_and_zero_leakage (n={sum(len(v) for v in by_suite.values())}, 0 leaks)")


def test_aime_and_olympiad_physics_graders() -> None:
    # AIME exact integer 0..999 tests
    assert grade_aime_exact("Therefore the answer is \\boxed{042}.", "42") == (True, "42")
    assert grade_aime_exact("Thus \\boxed{204}", "204") == (True, "204")
    assert grade_aime_exact("Final answer: 007", "7") == (True, "7")
    assert grade_aime_exact("Therefore \\boxed{205}", "204") == (False, "205")
    assert grade_aime_exact("Answer is \\boxed{1000}", "0")[0] is False

    # OlympiadBench Physics deterministic tolerance tests
    assert grade_olympiad_physics("Hence \\boxed{2022.25}", 2022.2, abs_tol=0.1)[0] is True
    assert grade_olympiad_physics("Hence \\boxed{2,022.25 \\text{ kg/m}^3}", 2022.2, abs_tol=0.1)[0] is True
    assert grade_olympiad_physics("Hence \\boxed{1.05 \\times 10^{14}}", 1e14, abs_tol=1e13)[0] is True
    assert grade_olympiad_physics("Hence \\boxed{1.05 \\cdot 10^{14}}", 1e14, abs_tol=1e13)[0] is True
    assert grade_olympiad_physics("Hence \\boxed{0.0315}", 0.032, abs_tol=1e-3)[0] is True
    assert grade_olympiad_physics("Hence \\boxed{2500}", 2022.2, abs_tol=0.1)[0] is False
    assert grade_olympiad_physics("Hence \\boxed{10^{-3}}", 0.001, abs_tol=1e-5)[0] is True
    assert grade_olympiad_physics("Hence \\boxed{\\frac{3}{4}}", 0.75, abs_tol=1e-4)[0] is True
    print("[PASS] test_aime_and_olympiad_physics_graders")


if __name__ == "__main__":
    test_lockbox_v2_seal_stratification_and_zero_leakage()
    test_aime_and_olympiad_physics_graders()
    print("ALL LOCKBOX V2 CPU TESTS PASSED!")
