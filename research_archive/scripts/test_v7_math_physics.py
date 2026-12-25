"""CPU-only unit tests for V7 Procedural Competition Math & Quantitative Physics Suite."""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from train_lever2_plain_rlvr import clean_plain_prompt, grade_plain_rollout
from verify_v7_math_physics import (
    V7_MATH_PHYSICS_SUBFAMILIES,
    grade_v7_math_physics_plain,
    parse_exact_rational,
)


def main() -> None:
    # 1. Exact rational & LaTeX parser equivalence checks
    for expr in ["-3/4", "\\frac{-3}{4}", "-\\frac{3}{4}", "-\\dfrac{3}{4}", "-0.75", "x = -6/8", "(-3/4)", "-3/4 m/s"]:
        val = parse_exact_rational(expr)
        assert val == Fraction(-3, 4), f"Failed parsing {expr!r}: got {val!r}"
    assert parse_exact_rational("12,345") == Fraction(12345, 1)
    assert parse_exact_rational("\\frac{5}{0}") is None
    assert parse_exact_rational("5/0") is None
    assert parse_exact_rational("nonsense") is None
    print("[test_v7] 1/4 Exact rational & LaTeX parser tests passed")

    # 2. Dataset integrity & 21/21 template coverage
    p = os.path.join(ROOT, "data", "v7_math_physics_tasks.jsonl")
    assert os.path.exists(p), f"Missing {p}"
    rows = [json.loads(ln) for ln in open(p, encoding="utf-8")]
    assert len(rows) == 1080, f"Expected 1080 rows, got {len(rows)}"
    assert sum(1 for r in rows if r["split"] == "rlvr_train") == 960
    assert sum(1 for r in rows if r["split"] == "holdout_eval") == 120

    seen_fams: set[str] = set()
    seen_tpls: set[str] = set()
    for r in rows:
        sf = r["subfamily"]
        tpl = r["template"]
        if tpl in seen_tpls:
            continue
        seen_tpls.add(tpl)
        seen_fams.add(sf)

        u_txt, msgs = clean_plain_prompt(r)
        assert len(msgs) == 2 and "\\boxed" in u_txt

        # Gold passes via both direct verifier AND train_lever2_plain_rlvr dispatch
        gold_s = r["gold"]
        g_dir = grade_v7_math_physics_plain(r, f"Derivation complete. Final answer: \\boxed{{{gold_s}}}")
        assert g_dir["ans_ok"] and g_dir["reward"] >= 1.0, f"Direct gold failed on {tpl}: {g_dir}"
        g_l2 = grade_plain_rollout(r, f"Derivation complete. Final answer: \\boxed{{{gold_s}}}")
        assert g_l2["ans_ok"] and g_l2["reward"] >= 1.0, f"L2 gold failed on {tpl}: {g_l2}"

        # Unreduced equivalent fraction also passes!
        gv = parse_exact_rational(gold_s)
        assert gv is not None
        unred = f"\\frac{{{gv.numerator * 3}}}{{{gv.denominator * 3}}}"
        g_eq = grade_plain_rollout(r, f"Therefore \\boxed{{{unred}}}.")
        assert g_eq["ans_ok"], f"Equivalent fraction failed on {tpl}: {unred}"

        # Wrong value fails cleanly
        wrong_val = gv + Fraction(1, 7)
        g_bad = grade_plain_rollout(r, f"Therefore \\boxed{{{wrong_val.numerator}/{wrong_val.denominator}}}.")
        assert not g_bad["ans_ok"] and g_bad["reward"] < 0.0, f"Wrong value passed on {tpl}"

        # Degenerate fails cleanly
        g_deg = grade_plain_rollout(r, "wait " * 120)
        assert not g_deg["ans_ok"] and g_deg["degen"]

    assert seen_fams == V7_MATH_PHYSICS_SUBFAMILIES, f"Missing families: {V7_MATH_PHYSICS_SUBFAMILIES - seen_fams}"
    assert len(seen_tpls) == 21, f"Expected 21 templates, got {len(seen_tpls)}"
    print(f"[test_v7] 2/4 Verified all {len(seen_fams)}/8 families and {len(seen_tpls)}/21 templates")

    # 3. Fallback `Answer:` extraction without \boxed
    r0 = rows[0]
    g_fb = grade_v7_math_physics_plain(r0, f"Calculation done.\nFinal Answer: {r0['gold']}\n")
    assert g_fb["ans_ok"], f"Fallback Answer: extraction failed: {g_fb}"
    print("[test_v7] 3/4 Fallback Answer: extraction verified")

    # 4. Zero empty / invalid gold across all 1080 tasks
    for r in rows:
        assert parse_exact_rational(r["gold"]) is not None
    print("[test_v7] 4/4 All 1080/1080 golds verified valid exact rationals")
    print("[test_v7] ALL TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
