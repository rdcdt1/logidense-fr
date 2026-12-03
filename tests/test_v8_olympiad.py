"""CPU-only verification suite for V8 AIME-Style Olympiad Math + Olympiad Physics (`test_v8_olympiad.py`)."""
from __future__ import annotations

import json
import os
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from build_v8_olympiad_tasks import collect_all_eval_hashes, _norm_hash
from verify_v8_olympiad import (
    V8_AIME_SUBFAMILIES,
    V8_ALL_SUBFAMILIES,
    V8_OLY_PHYSICS_SUBFAMILIES,
    build_v8_plain_messages,
    grade_v8_rollout,
    is_v8_task,
)


def test_v8_dataset_integrity_and_zero_leakage() -> None:
    p = os.path.join(ROOT, "data", "v8_olympiad_math_physics_tasks.jsonl")
    assert os.path.exists(p), f"Missing {p}"
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    assert len(rows) == 1200, len(rows)

    eval_hashes = collect_all_eval_hashes()
    seen = set()
    by_sf: dict[str, int] = {}
    n_train = n_val = 0
    for r in rows:
        assert is_v8_task(r)
        sf = r["subfamily"]
        by_sf[sf] = by_sf.get(sf, 0) + 1
        h = _norm_hash(r["prompt"])
        assert h not in eval_hashes, f"Eval leakage in {r['id']}"
        assert h not in seen, f"Duplicate prompt in {r['id']}"
        seen.add(h)
        if r["split"] == "rlvr_train":
            n_train += 1
        elif r["split"] == "rlvr_val":
            n_val += 1
        else:
            raise AssertionError(f"Bad split {r['split']}")

        # Verify gold formatting and positive/negative grading on every single row!
        if sf in V8_AIME_SUBFAMILIES:
            assert re.fullmatch(r"\d{1,3}", str(r["gold"])), r
            g_ok = grade_v8_rollout(r, f"Step by step derivation... Therefore \\boxed{{{r['gold']}}}.")
            assert g_ok["ans_ok"] is True and g_ok["reward"] == 1.0, (r["id"], g_ok)
            wrong = str((int(r["gold"]) + 13) % 1000)
            g_no = grade_v8_rollout(r, f"Therefore \\boxed{{{wrong}}}.")
            assert g_no["ans_ok"] is False and g_no["reward"] < 0, (r["id"], g_no)
        else:
            assert sf in V8_OLY_PHYSICS_SUBFAMILIES
            val = float(r["gold_scalar"])
            g_ok = grade_v8_rollout(r, f"Derivation complete. \\boxed{{{val:.4f}}}")
            assert g_ok["ans_ok"] is True and g_ok["reward"] == 1.0, (r["id"], g_ok)
            wrong_val = val * 1.35 + 5.0
            g_no = grade_v8_rollout(r, f"Therefore \\boxed{{{wrong_val:.4f}}}")
            assert g_no["ans_ok"] is False and g_no["reward"] < 0, (r["id"], g_no)

        # Verify repeat-loop penalty & message builder
        msgs = build_v8_plain_messages(r)
        assert len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"

    assert len(by_sf) == 10 and all(v == 120 for v in by_sf.values()), by_sf
    assert n_train == 1000 and n_val == 200, (n_train, n_val)
    # Test repeat-loop guard explicitly
    g_rep = grade_v8_rollout(rows[0], "wait " * 120 + f" \\boxed{{{rows[0]['gold']}}}")
    assert g_rep["ans_ok"] is False and g_rep["reason"] == "repeat_loop"
    print(f"[PASS] test_v8_dataset_integrity_and_zero_leakage (1,200/1,200 tasks dual-verified, 0 leaks vs {len(eval_hashes)} eval items)")


if __name__ == "__main__":
    test_v8_dataset_integrity_and_zero_leakage()
    print("ALL V8 OLYMPIAD MATH & PHYSICS CPU TESTS PASSED!")
