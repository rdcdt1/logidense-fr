"""Pure-CPU verification of `--anti-rush` contrastive selection and V7 prompt fix for `Base-Looped` RLVR."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from train_lever2_plain_rlvr import SYS_V7_PLAIN, clean_plain_prompt
from train_looped_rlvr import select_contrastive_unit


def test_anti_rush_prefers_finished_error_over_truncated_clean() -> None:
    """When a task has BOTH a finished wrong answer (-0.15) and a clean truncated chain (-0.35),
    `anti_rush=True` MUST contrast against the finished wrong answer (not the truncated chain!)."""
    outs = [
        "Clean finished derivation... \\boxed{42}",
        "Finished wrong derivation... \\boxed{41}",
        "Clean unfinished long derivation that hit budget mid-algebra...",
    ]
    lens = [950, 1100, 2048]
    grades = [
        {"ans_ok": True, "reward": 1.0, "reason": "ok", "degen": False},
        {"ans_ok": False, "reward": -0.15, "reason": "wrong_answer", "degen": False},
        {"ans_ok": False, "reward": -0.35, "reason": "no_parseable_answer", "degen": False},
    ]

    # Legacy mode picks the -0.35 truncated chain
    u_legacy = select_contrastive_unit("P", outs, lens, grades, "v8_aime_nt_order", max_new=2048, anti_rush=False)
    assert u_legacy is not None and u_legacy["lose_text"] == outs[2] and u_legacy["use_simpo"] is True

    # Anti-rush mode picks the genuine finished wrong derivation (-0.15)
    u_ar = select_contrastive_unit("P", outs, lens, grades, "v8_aime_nt_order", max_new=2048, anti_rush=True)
    assert u_ar is not None
    assert u_ar["win_text"] == outs[0]
    assert u_ar["lose_text"] == outs[1], f"Expected finished error, got {u_ar['lose_text']!r}"
    assert u_ar["use_simpo"] is True
    assert u_ar["win_trunc"] is False and u_ar["lose_trunc"] is False


def test_anti_rush_disables_simpo_when_all_negs_are_clean_truncations() -> None:
    """When EVERY failing rollout is a clean non-degenerate truncation, `anti_rush=True`
    sets `use_simpo=False` (positive-only PG + KL, zero negative pushdown on clean chains)."""
    outs = [
        "Clean solved derivation \\boxed{7}",
        "Clean unfinished derivation A...",
        "Clean unfinished derivation B...",
    ]
    lens = [1400, 2048, 2046]
    grades = [
        {"ans_ok": True, "reward": 1.0, "reason": "ok", "degen": False},
        {"ans_ok": False, "reward": -0.35, "reason": "no_parseable_answer", "degen": False},
        {"ans_ok": False, "reward": -0.35, "reason": "no_parseable_answer", "degen": False},
    ]
    u = select_contrastive_unit("P", outs, lens, grades, "v8_aime_algebra_poly", max_new=2048, anti_rush=True)
    assert u is not None
    assert u["use_simpo"] is False
    assert u["win_trunc"] is False and u["lose_trunc"] is True


def test_anti_rush_still_penalizes_degenerate_truncated_loops() -> None:
    """A truncated repetition loop (`reason='repeat_loop'` or `degen=True`) IS a genuine failure
    and MUST still receive SimPO contrast even under `anti_rush=True`."""
    outs = [
        "Clean solved derivation \\boxed{13}",
        "wait wait wait wait " * 200,
    ]
    lens = [1200, 2048]
    grades = [
        {"ans_ok": True, "reward": 1.0, "reason": "ok", "degen": False},
        {"ans_ok": False, "reward": -0.60, "reason": "repeat_loop", "degen": False},
    ]
    u = select_contrastive_unit("P", outs, lens, grades, "v8_aime_combinatorics", max_new=2048, anti_rush=True)
    assert u is not None
    assert u["use_simpo"] is True
    assert u["lose_text"] == outs[1]


def test_v7_prompt_uses_non_integer_system_msg() -> None:
    task = {"subfamily": "v7_physics_circuits_thermo", "prompt": "Find the exact focal length as a simplified fraction."}
    _, msgs = clean_plain_prompt(task)
    assert msgs[0]["content"] == SYS_V7_PLAIN
    assert "integer" not in msgs[0]["content"].lower()


if __name__ == "__main__":
    test_anti_rush_prefers_finished_error_over_truncated_clean()
    test_anti_rush_disables_simpo_when_all_negs_are_clean_truncations()
    test_anti_rush_still_penalizes_degenerate_truncated_loops()
    test_v7_prompt_uses_non_integer_system_msg()
    print("ALL 4 ANTI-RUSH & V7 PROMPT TESTS PASSED!")
