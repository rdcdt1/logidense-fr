"""Pure-CPU unit tests for `code_prose_guard.py`."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from code_prose_guard import CODE_PHASE_BRIDGE, generate_code_with_prose_cap, needs_code_bridge
from eval.code_tasks import extract_code


def test_needs_code_bridge_classification() -> None:
    assert needs_code_bridge("Short prose\n```python\nprint(1)\n```", 120, 640) == "done"
    assert needs_code_bridge("Short prose without code", 300, 640) == "done"
    assert needs_code_bridge("Long planning prose without any fence...", 640, 640) == "inject_bridge"
    assert needs_code_bridge("Brief plan\n```python\ndef solve():\n    x = 1", 640, 640) == "continue_code"
    assert needs_code_bridge("Brief plan\n```python\nprint(1)\n```\nExtra notes", 640, 640) == "done"
    print("  [PASS] needs_code_bridge classification verified")


def test_two_stage_controller() -> None:
    prompts = ["P0:", "P1:", "P2:"]
    calls: list[tuple[list[str], int]] = []

    def fake_gen(ps: list[str], cap: int) -> tuple[list[str], list[int]]:
        calls.append((list(ps), cap))
        if len(calls) == 1:
            return (
                [
                    "Plan.\n```python\nprint(42)\n```",
                    "Rambling essay about AtCoder DP states and transitions...",
                    "Plan.\n```python\ndef main():\n",
                ],
                [80, 640, 640],
            )
        # Stage B receives P1 (bridged) and P2 (continued)
        assert len(ps) == 2
        assert ps[0].endswith(CODE_PHASE_BRIDGE)
        assert "def main():" in ps[1] and not ps[1].endswith(CODE_PHASE_BRIDGE)
        return (
            [
                "import sys\nprint(sum(map(int, sys.stdin.read().split())))\n```",
                "    print(99)\nmain()\n```",
            ],
            [40, 20],
        )

    outs, lens, stats = generate_code_with_prose_cap(fake_gen, prompts, max_new=1600, prose_cap=640)
    assert stats == {"done_stage_a": 1, "continued_code": 1, "bridged_prose": 1}
    assert lens == [80, 680, 660]
    assert extract_code(outs[0]).strip() == "print(42)"
    assert "sys.stdin.read()" in extract_code(outs[1])
    assert "print(99)" in extract_code(outs[2])
    assert calls[0][1] == 640 and calls[1][1] == 960
    print("  [PASS] generate_code_with_prose_cap two-stage routing & code extraction verified")


if __name__ == "__main__":
    test_needs_code_bridge_classification()
    test_two_stage_controller()
    print("[ALL PASS] test_code_prose_guard.py")
