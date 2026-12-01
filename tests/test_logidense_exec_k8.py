"""CPU unit tests for `run_code_exec_k8_loop` and Hybrid routing in `logidense_infer.py` (0 GPU)."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from logidense_infer import _looks_like_code_prompt, run_code_exec_k8_loop

SAMPLE_STDIN_PROMPT = """\
Given two integers A and B on one line, print A + B.

Sample Input 1
2 3

Sample Output 1
5

Sample Input 2
10 25

Sample Output 2
35
"""


def test_exec_k8_wave0_fast_exit() -> None:
    calls: list[float] = []

    def mock_gen(msgs, temp, max_new):
        calls.append(temp)
        return "```python\na, b = map(int, input().split())\nprint(a + b)\n```"

    res = run_code_exec_k8_loop(mock_gen, SAMPLE_STDIN_PROMPT, K=8, temp=0.70)
    assert res["public_all_passed"] is True
    assert res["public_passed"] == 2 and res["public_total"] == 2
    assert res["n_llm_calls"] == 1, f"Expected fast-exit in 1 call, got {res['n_llm_calls']}"
    assert res["win_wave"] == 0
    assert res["repaired"] is False
    assert calls == [0.0]


def test_exec_k8_diverse_exploration_wins() -> None:
    outputs = [
        "```python\na, b = map(int, input().split())\nprint(a * b)\n```",  # Wave 0: wrong algo
        "```python\na, b = map(int, input().split())\nprint(1 // 0)\n```",  # Wave 1: runtime crash
        "```python\na, b = map(int, input().split())\nprint(a + b)\n```",  # Wave 2: exact pass
    ]
    idx = {"i": 0}

    def mock_gen(msgs, temp, max_new):
        out = outputs[idx["i"]]
        idx["i"] += 1
        return out

    res = run_code_exec_k8_loop(mock_gen, SAMPLE_STDIN_PROMPT, K=8, temp=0.70)
    assert res["public_all_passed"] is True
    assert res["n_llm_calls"] == 3
    assert res["win_wave"] == 2
    assert res["repaired"] is False


def test_exec_k8_crash_only_repair_rescues() -> None:
    seen_repair = {"flag": False}

    def mock_gen(msgs, temp, max_new):
        user_txt = msgs[-1]["content"]
        if "Previous Python attempt crashed" in user_txt:
            seen_repair["flag"] = True
            return "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
        return "```python\na, b = map(int, input().split())\nprint(a + b\n```"  # SyntaxError

    res = run_code_exec_k8_loop(mock_gen, SAMPLE_STDIN_PROMPT, K=3, temp=0.70, crash_repair=True)
    assert seen_repair["flag"] is True
    assert res["public_all_passed"] is True
    assert res["repaired"] is True
    assert res["n_llm_calls"] == 4  # 3 waves + 1 crash repair


def test_exec_k8_skips_repair_on_wrong_algo() -> None:
    def mock_gen(msgs, temp, max_new):
        assert "Previous Python attempt crashed" not in msgs[-1]["content"], "Should NOT crash-repair mismatch!"
        return "```python\na, b = map(int, input().split())\nprint(a - b)\n```"

    res = run_code_exec_k8_loop(mock_gen, SAMPLE_STDIN_PROMPT, K=3, temp=0.70, crash_repair=True)
    assert res["public_all_passed"] is False
    assert res["repaired"] is False
    assert res["n_llm_calls"] == 3  # Strictly skips repair when best error_kind == mismatch


def test_hybrid_routing_classification() -> None:
    assert _looks_like_code_prompt(SAMPLE_STDIN_PROMPT) is True
    assert _looks_like_code_prompt("Write a Python function to reverse a linked list.") is True
    assert _looks_like_code_prompt("Find the value of x if 3x + 7 = 28.") is False
    assert _looks_like_code_prompt("A 2 kg block slides down a 30 degree frictionless incline. Find acceleration.") is False


if __name__ == "__main__":
    test_exec_k8_wave0_fast_exit()
    test_exec_k8_diverse_exploration_wins()
    test_exec_k8_crash_only_repair_rescues()
    test_exec_k8_skips_repair_on_wrong_algo()
    test_hybrid_routing_classification()
    print("ALL LOGIDENSE EXEC-K8 & HYBRID ROUTING CPU TESTS PASSED!")
