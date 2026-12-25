"""Deterministic Exact-Rational & LaTeX Verifier for V7 Competition Math & Physics (`verify_v7_math_physics.py`).

100% procedural, zero external benchmark contamination.
Supports exact integers, exact reduced fractions (`p/q`, `\\frac{p}{q}`, `\\dfrac{p}{q}`, `-\\frac{p}{q}`),
and exact terminating decimal representations extracted from `\\boxed{...}` (or fallback `ANS:` / final value).
"""
from __future__ import annotations

import os
import re
import sys
from fractions import Fraction
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.datasets import _extract_boxed
from reward_symbolic import is_degenerate_text

V7_MATH_PHYSICS_SUBFAMILIES = frozenset({
    "v7_algebra_systems_vieta",
    "v7_counting_prob_exact",
    "v7_geometry_analytic",
    "v7_sequences_series_poly",
    "v7_number_theory_olympiad",
    "v7_trig_complex_matrices",
    "v7_physics_mechanics_energy",
    "v7_physics_circuits_thermo",
})

_FRAC_TEX_RE = re.compile(
    r"^\s*([+-]?)\s*\\(?:d|t)?frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}\s*$"
)
_FRAC_SLASH_RE = re.compile(r"^\s*([+-]?\d+)\s*/\s*([+-]?\d+)\s*$")
_INT_RE = re.compile(r"^\s*([+-]?\d+)\s*$")
_DEC_RE = re.compile(r"^\s*([+-]?\d+\.\d+)\s*$")
_ANS_FALLBACK_RE = re.compile(
    r"(?:=>\s*ANS:|Final\s+Answer\s*:|Answer\s*:)\s*([^\n]+)",
    re.IGNORECASE,
)


def parse_exact_rational(expr: str) -> Fraction | None:
    """Parse a clean LaTeX or plain rational/integer/decimal expression into an exact `Fraction`."""
    if not expr:
        return None
    s = expr.strip()
    # Strip surrounding $, \( \), \left \right, commas in numbers, trailing punctuation/units
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{[^}]*\}", "", s)
    s = re.sub(r"\\[,;! ]", "", s)
    s = s.strip().rstrip(".")
    # Remove simple trailing unit letters after whitespace (e.g., "12/5 m/s", "30 C")
    if " " in s and not s.startswith("\\"):
        first = s.split()[0]
        if re.fullmatch(r"[+-]?\d+(?:/\d+|\.\d+)?", first):
            s = first
    # Strip thousands commas like 12,345
    if re.search(r"\d,\d{3}", s):
        s = s.replace(",", "")
    # Handle `x = <val>` or `T = <val>` inside \boxed{...}
    if "=" in s:
        s = s.split("=")[-1].strip()
    # Handle outer parentheses like (-3/4)
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()

    m = _FRAC_TEX_RE.match(s)
    if m:
        sign, num_s, den_s = m.group(1), m.group(2), m.group(3)
        den = int(den_s)
        if den == 0:
            return None
        val = Fraction(int(num_s), den)
        return -val if sign == "-" else val

    m = _FRAC_SLASH_RE.match(s)
    if m:
        den = int(m.group(2))
        if den == 0:
            return None
        return Fraction(int(m.group(1)), den)

    m = _INT_RE.match(s)
    if m:
        return Fraction(int(m.group(1)), 1)

    m = _DEC_RE.match(s)
    if m:
        try:
            return Fraction(m.group(1))
        except ValueError:
            return None

    return None


def extract_pred_rational(raw_text: str) -> tuple[Fraction | None, str]:
    """Extract predicted rational from `\\boxed{...}` (preferred) or final `ANS:` line."""
    raw = (raw_text or "").strip()
    if not raw:
        return None, ""
    bx = _extract_boxed(raw)
    if bx is not None:
        val = parse_exact_rational(bx)
        if val is not None:
            return val, bx
    # Fallback: last `Answer:` / `=> ANS:` line
    matches = list(_ANS_FALLBACK_RE.finditer(raw))
    if matches:
        tail = matches[-1].group(1).strip()
        val = parse_exact_rational(tail)
        if val is not None:
            return val, tail
    return None, bx or ""


def format_gold_str(val: Fraction) -> str:
    """Canonical canonical string (`n` if integer else `p/q`)."""
    val = Fraction(val)
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def grade_v7_math_physics_plain(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Grade a Plain-CoT completion strictly by exact rational equality (zero format tax!)."""
    raw = (raw_text or "").strip()
    if not raw or is_degenerate_text(raw):
        return {
            "ans_ok": False,
            "reward": -0.50,
            "reason": "degenerate",
            "pred": None,
            "degen": True,
        }
    gold_val = parse_exact_rational(str(task["gold"]))
    assert gold_val is not None, f"Invalid gold rational in task {task.get('id')}: {task.get('gold')!r}"

    pred_val, pred_raw = extract_pred_rational(raw)
    ok = pred_val is not None and pred_val == gold_val
    # Gentle conciseness bonus matching Lever 2 / Lever 3B
    concise_bonus = 0.05 if len(raw.split()) <= 450 else 0.0
    if ok:
        return {
            "ans_ok": True,
            "reward": round(1.0 + concise_bonus, 4),
            "reason": f"v7_exact({format_gold_str(pred_val)})",
            "pred": format_gold_str(pred_val),
            "degen": False,
        }
    # Small distinction: extracted valid rational vs unparseable
    rew = -0.15 if pred_val is not None else -0.25
    return {
        "ans_ok": False,
        "reward": rew,
        "reason": f"v7_wrong(pred={pred_raw[:40]!r},gold={format_gold_str(gold_val)})",
        "pred": format_gold_str(pred_val) if pred_val is not None else None,
        "degen": False,
    }
