"""CPU-only verification suite for Lever 4 CoT-Preserving Python Math & Physics Verifier (`test_math_phys_verifier.py`)."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from math_phys_verifier import (
    check_python_ast_safety,
    execute_math_python_block,
    select_verified_consensus,
    solve_math_phys_verified,
    verify_and_score_candidate,
)


def test_ast_safety_and_timeout() -> None:
    assert check_python_ast_safety("import math, sympy\nprint(math.gcd(12, 18))")[0] is True
    assert check_python_ast_safety("import os\nos.system('echo hi')")[0] is False
    assert check_python_ast_safety("import subprocess\nsubprocess.run(['dir'])")[0] is False
    assert check_python_ast_safety("open('secret.txt', 'w').write('x')")[0] is False
    assert check_python_ast_safety("def f(:\n  pass")[0] is False

    ev_to = execute_math_python_block("while True:\n  pass", timeout=0.5)
    assert ev_to["ran_ok"] is False and ev_to["error_kind"] == "timeout"
    print("[PASS] test_ast_safety_and_timeout")


def test_sympy_execution_and_truncated_boxed_rescue() -> None:
    # 1. SymPy AIME computation WITH truncated \boxed{} (no \boxed at all!) -> rescued by Python stdout!
    raw_aime = (
        "Let's solve 3*x + 7 = 619 using sympy:\n"
        "```python\n"
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        "sol = sp.solve(3*x + 7 - 619, x)[0]\n"
        "print(int(sol))\n"
        "```\n"
        "So the final answer is..."
    )
    c1 = verify_and_score_candidate("aime_24_25", raw_aime)
    assert c1["exec_ok"] is True and c1["chosen_ans"] == "204" and c1["weight"] == 2.0
    assert "\\boxed{204}" in c1["verified_text"]

    # 2. Consistent Python + \boxed{} gets full trust weight 3.0
    raw_phys = (
        "Using T = 2*pi*sqrt(L/g):\n"
        "```python\n"
        "import math\n"
        "print(2 * math.pi * math.sqrt(2.0 / 9.81))\n"
        "```\n"
        "Therefore \\boxed{2.838}"
    )
    c2 = verify_and_score_candidate("olympiad_physics", raw_phys)
    assert c2["exec_ok"] is True and c2["consistent"] is True and c2["weight"] == 3.0

    # 3. Mental arithmetic slip in \boxed{} overridden by exact Python stdout!
    raw_slip = (
        "```python\n"
        "print(17 * 23)\n"
        "```\n"
        "Hence 17 * 23 = \\boxed{381}"
    )
    c3 = verify_and_score_candidate("aime_24_25", raw_slip)
    assert c3["exec_ok"] is True and c3["chosen_ans"] == "391" and c3["consistent"] is False and c3["weight"] == 2.0

    # 4. Pure CoT fallback preserved cleanly when no code block is present
    raw_cot = "By Vieta's formulas, the sum is 42. Therefore \\boxed{42}."
    c4 = verify_and_score_candidate("aime_24_25", raw_cot)
    assert c4["exec_ok"] is False and c4["cot_ok"] is True and c4["chosen_ans"] == "42" and c4["weight"] == 1.0
    print("[PASS] test_sympy_execution_and_truncated_boxed_rescue")


def test_verifier_weighted_consensus_and_crash_repair() -> None:
    # Consensus: 1 verified+matched candidate (weight 3.0) beats 2 unverified wrong CoT candidates (weight 1.0 + 1.0 = 2.0)!
    c_good = verify_and_score_candidate("aime_24_25", "```python\nprint(144)\n```\n\\boxed{144}")
    c_bad1 = verify_and_score_candidate("aime_24_25", "I guess \\boxed{120}")
    c_bad2 = verify_and_score_candidate("aime_24_25", "Probably \\boxed{120}")
    pick = select_verified_consensus([c_bad1, c_good, c_bad2], "aime_24_25")
    assert pick["chosen_ans"] == "144"

    # Physics tolerance clustering: 2.837 and 2.840 cluster together within 1.5%
    p1 = verify_and_score_candidate("olympiad_physics", "```python\nprint(2.837)\n```\n\\boxed{2.837}")
    p2 = verify_and_score_candidate("olympiad_physics", "```python\nprint(2.840)\n```\n\\boxed{2.840}")
    p3 = verify_and_score_candidate("olympiad_physics", "```python\nprint(5.100)\n```\n\\boxed{5.100}")
    pick_p = select_verified_consensus([p1, p3, p2], "olympiad_physics")
    assert abs(float(pick_p["chosen_ans"]) - 2.8385) < 0.01

    # End-to-end crash-only repair rescue on Wave 0
    calls = []
    def mock_gen(msgs, temp, max_new):
        calls.append(len(calls))
        if len(calls) == 1:
            return "```python\nprint(1 / 0)\n```\n\\boxed{999}"  # crashes ZeroDivisionError
        if len(calls) == 2:
            return "```python\nprint(505)\n```\n\\boxed{505}"    # repaired!
        return "```python\nprint(505)\n```\n\\boxed{505}"        # Wave 1 agrees -> fast-exit!

    res = solve_math_phys_verified(mock_gen, {"question": "Compute 505"}, "aime_24_25", K=4)
    assert res["chosen_ans"] == "505" and res["n_calls"] == 3  # W0 + repair + W1 fast-exit!
    print("[PASS] test_verifier_weighted_consensus_and_crash_repair")


if __name__ == "__main__":
    test_ast_safety_and_timeout()
    test_sympy_execution_and_truncated_boxed_rescue()
    test_verifier_weighted_consensus_and_crash_repair()
    print("ALL LEVER 4 MATH & PHYSICS VERIFIER CPU TESTS PASSED!")
