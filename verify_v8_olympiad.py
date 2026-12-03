"""Deterministic Grader & Prompt Formatter for V8 Olympiad Math (AIME 0..999) + Olympiad Physics (`verify_v8_olympiad.py`).

100% pure-CPU, zero LLM judge, zero external dependencies:
  - `v8_aime_*` subfamilies: exact integer (`0..999`) extraction from `\\boxed{...}` or final answer line
    (identical to `eval_lockbox_v2.grade_aime_exact`, plus length/degeneracy guard).
  - `v8_oly_*`  subfamilies: exact scalar / scientific-notation / fraction numeric grading within
    `max(abs_tol, rel_tol * |gold|)` (`rel_tol = 0.015` = 1.5%, matching `eval_lockbox_v2.grade_olympiad_physics`).
"""
from __future__ import annotations

import math
import os
import re
import sys
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_lockbox_v2 import grade_aime_exact, grade_olympiad_physics

V8_AIME_SUBFAMILIES = frozenset({
    "v8_aime_nt_order",
    "v8_aime_combinatorics",
    "v8_aime_algebra_poly",
    "v8_aime_geometry_exact",
    "v8_aime_prob_markov",
})

V8_OLY_PHYSICS_SUBFAMILIES = frozenset({
    "v8_oly_mech_rot_osc",
    "v8_oly_em_induction",
    "v8_oly_thermo_cycles",
    "v8_oly_modern_relativity",
    "v8_oly_optics_waves",
})

V8_ALL_SUBFAMILIES = V8_AIME_SUBFAMILIES | V8_OLY_PHYSICS_SUBFAMILIES


def is_v8_task(task: dict[str, Any]) -> bool:
    return str(task.get("subfamily", "")) in V8_ALL_SUBFAMILIES


def build_v8_plain_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    """Return clean Plain-CoT chat messages matching Virgin Lockbox V2 AIME / Olympiad Physics prompts."""
    sf = str(task.get("subfamily", ""))
    prompt = str(task.get("prompt") or task.get("question") or "").strip()
    if sf in V8_AIME_SUBFAMILIES:
        sys_msg = (
            "You are an expert competition mathematician. Solve carefully step by step "
            "and put your final integer answer (0 to 999) inside \\boxed{...}."
        )
    else:
        sys_msg = (
            "You are an expert Olympiad physicist. Solve carefully step by step "
            "and put your final numerical answer in the requested units inside \\boxed{...}."
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt},
    ]


def grade_v8_rollout(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Deterministic RLVR reward & accuracy grader for all 10 V8 subfamilies."""
    sf = str(task.get("subfamily", ""))
    txt = raw_text or ""
    if not txt.strip():
        return {"ans_ok": False, "reward": -0.5, "pred": "", "reason": "empty"}

    # Basic anti-spam / repetition guard
    if len(txt) > 300:
        tail = txt[-180:]
        if len(set(tail.split())) <= 4 and len(tail.split()) >= 20:
            return {"ans_ok": False, "reward": -0.6, "pred": "", "reason": "repeat_loop"}

    if sf in V8_AIME_SUBFAMILIES:
        ok, pred = grade_aime_exact(txt, str(task["gold"]))
    elif sf in V8_OLY_PHYSICS_SUBFAMILIES:
        gold_val = float(task["gold_scalar"])
        abs_tol = float(task.get("abs_tol", 0.0))
        ok, pred = grade_olympiad_physics(txt, gold_val, abs_tol=abs_tol)
    else:
        raise ValueError(f"Unknown V8 subfamily: {sf!r}")

    has_boxed = ("\\boxed{" in txt)
    if ok:
        reward = 1.0 if has_boxed else 0.85
        reason = "ok"
    else:
        reward = -0.15 if (has_boxed and pred) else -0.35
        reason = "wrong_answer" if pred else "no_parseable_answer"
    return {
        "ans_ok": bool(ok),
        "reward": float(reward),
        "pred": pred,
        "reason": reason,
    }
