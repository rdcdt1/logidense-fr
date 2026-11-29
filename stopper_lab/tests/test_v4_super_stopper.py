"""CPU unit tests for Blind Code/Frontier Auditor (`blind_code_audit.py`) and Stopper v4 (`train_stopper_v4_super.py`)."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

from stopper_lab.blind_code_audit import audit_super_draft_blind, blind_audit_penalty_weight


def test_blind_code_audit_zero_fpr_and_catch_rate() -> None:
    # 1. Zero FPR across all 3,610 gold traces in rlvr_v4_super_tasks.jsonl
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "rlvr_v4_super_tasks.jsonl"), encoding="utf-8")]
    assert len(rows) == 3610
    fpr_hits = []
    for r in rows:
        tr = r.get("gold_trace_1r") or r.get("gold_trace") or ""
        aud = audit_super_draft_blind(tr, mode="mode2")
        if not aud["clean"]:
            fpr_hits.append((r["id"], r["subfamily"], aud["violations"]))
    assert len(fpr_hits) == 0, f"Non-zero FPR on gold traces: {fpr_hits[:10]}"

    # 2. Catch synthetic corrupted Python code & SSA traces (zero-gold!)
    bad_syntax = "GIVEN: BUGGY foo\n```python\ndef foo(x):\n    return x +\n```\n=> ANS: PATCHED"
    a1 = audit_super_draft_blind(bad_syntax, mode="mode2")
    assert "python_syntax_error" in a1["violations"] and blind_audit_penalty_weight(a1) <= 0.05

    bad_unclosed = "GIVEN: CODE_MOD Engine\n```python\nclass Engine:\n    def run(self): return 1\n"
    a2 = audit_super_draft_blind(bad_unclosed, mode="mode2")
    assert "unclosed_code_fence" in a2["violations"] and blind_audit_penalty_weight(a2) <= 0.05

    bad_stub = "GIVEN: BUGGY bar\n```python\ndef bar(x):\n    raise NotImplementedError()\n```\n=> ANS: PATCHED"
    a3 = audit_super_draft_blind(bad_stub, mode="mode2")
    assert "stub_code_only" in a3["violations"] and blind_audit_penalty_weight(a3) <= 0.05

    bad_missing_code = "GIVEN: BUGGY baz\nSTEP: fix loop\n=> ANS: PATCHED"
    a4 = audit_super_draft_blind(bad_missing_code, mode="mode2")
    assert "missing_code_block" in a4["violations"] and blind_audit_penalty_weight(a4) <= 0.05

    bad_ssa = "GIVEN: INT a := 17 ; b := 29\nSTEP: c := a + b = 99\n=> ANS: 99"
    a5 = audit_super_draft_blind(bad_ssa, mode="mode2")
    assert any(v.startswith("ssa_mismatch:") for v in a5["violations"]) and blind_audit_penalty_weight(a5) < 0.50

    bad_split = "GIVEN: p0\nSPLIT: p0 -> p1 | p2\nCASE: p1 -> p3\n=> ANS: TRUE"
    a6 = audit_super_draft_blind(bad_split, mode="mode2")
    assert "split_missing_cases" in a6["violations"]

    good_cot_code = "Here is the solution:\n```python\ndef solve(nums):\n    return sum(nums)\n```\n"
    a7 = audit_super_draft_blind(good_cot_code, mode="code_cot")
    assert a7["clean"] and blind_audit_penalty_weight(a7) == 1.0

    bad_cot_code = "Here is the solution:\n```python\ndef solve(nums):\n    return sum(\n"
    a8 = audit_super_draft_blind(bad_cot_code, mode="code_cot")
    assert not a8["clean"] and "unclosed_code_fence" in a8["violations"]

    # Giant exponent chain must NEVER raise ValueError (4300-digit int->str limit)
    huge_ssa = "GIVEN: INT x := 999999\nSTEP: y := x ** 12 = 1\nSTEP: z := y ** 12 = 2\n=> ANS: 2"
    a9 = audit_super_draft_blind(huge_ssa, mode="mode2")
    assert isinstance(a9["violations"], list)

    print("[PASS] test_blind_code_audit_zero_fpr_and_catch_rate (0/3610 gold FPR + 9/9 edge/defect catches)")


if __name__ == "__main__":
    test_blind_code_audit_zero_fpr_and_catch_rate()
    print("[ALL STOPPER V4 CPU TESTS PASSED]")
