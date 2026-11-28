"""Scoring helpers for each eval category."""
from __future__ import annotations

import math

from .extract import extract_choice, extract_last_number


def numbers_equal(a, b, rel_tol: float = 1e-4, abs_tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def gsm8k_correct(pred_text: str, gold_number: float) -> bool:
    return numbers_equal(extract_last_number(pred_text), gold_number)


def choice_correct(pred_text: str, gold_letter: str, valid: str = "ABCD") -> bool:
    pred = extract_choice(pred_text, valid=valid)
    return pred is not None and pred == gold_letter.upper()


def score_item(item: dict, pred_text: str) -> bool:
    cat = item["category"]
    if cat == "math":
        return gsm8k_correct(pred_text, item["gold"])
    if cat == "niah":
        from .code_tasks import niah_correct

        return niah_correct(pred_text, item["gold"])
    if cat == "code_comprehension":
        from .code_tasks import comprehension_correct

        return comprehension_correct(pred_text, item["gold"])
    if cat in ("code_creation", "code_debug"):
        from .code_tasks import code_passes

        return code_passes(item, pred_text)
    if cat == "code_hard":
        from .code_tasks import apps_passes

        return apps_passes(item, pred_text)
    if cat == "code_live":
        from .code_tasks import code_live_passes

        return code_live_passes(item, pred_text)
    if cat == "arith":
        from .diverse_tasks import verify_arithmetic_trace

        return verify_arithmetic_trace(pred_text, item["gold"])
    if cat == "comparative":
        from .diverse_tasks import verify_comparative

        return verify_comparative(item, pred_text)
    if cat == "negation":
        from .diverse_tasks import verify_negation

        return verify_negation(item, pred_text)
    if cat == "disjunctive":
        return choice_correct(pred_text, item["gold"], valid=item.get("valid", "AB"))
    if cat in ("mmlu_pro", "logiqa"):
        return choice_correct(pred_text, item["gold"], valid=item.get("valid", "ABCD"))
    if cat == "mbpp":
        from .code_tasks import extract_code, run_code

        code = extract_code(pred_text)
        meta = item["meta"]
        setup = meta.get("test_setup_code", "")
        tests = "\n".join(meta.get("test_list", []))
        full = (setup + "\n" if setup else "") + code + "\n" + tests
        ok, _, _ = run_code(full)
        return ok
    if cat == "bbh":
        return bbh_correct(pred_text, item["gold"])
    if cat == "arc":
        return choice_correct(pred_text, item["gold"], valid=item.get("valid", "ABCD"))
    if cat == "math_bench":
        return math_bench_correct(pred_text, item["gold"])
    valid = item.get("valid", "ABCD")
    return choice_correct(pred_text, item["gold"], valid=valid)


def _norm_math(s):
    import re

    if s is None:
        return ""
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace(" ", "").replace("\\,", "").replace("$", "")
    s = s.rstrip(".")
    return s


def math_bench_correct(pred_text, gold):
    from .datasets import _extract_boxed

    if not pred_text:
        return False
    pred_boxed = _extract_boxed(pred_text)
    if pred_boxed is None:
        # fall back to last line / 'answer is'
        import re

        m = re.search(r"(?:answer\s*(?:is|:|=))\s*(.+)$", pred_text, re.IGNORECASE | re.MULTILINE)
        pred_boxed = m.group(1).strip() if m else pred_text.strip().splitlines()[-1]
    return _norm_math(pred_boxed) == _norm_math(gold)


def bbh_correct(pred_text: str, gold: str) -> bool:
    import re

    if not pred_text:
        return False
    m = re.search(r"\(([A-Z])\)", gold)
    gold_letter = m.group(1) if m else gold.strip()
    pm = re.findall(r"\(([A-Z])\)", pred_text)
    if pm:
        return pm[-1] == gold_letter
    pm2 = re.search(r"answer\s*(?:is|:)?\s*\(?([A-Z])\)?", pred_text, re.IGNORECASE)
    if pm2:
        return pm2.group(1).upper() == gold_letter
    return gold_letter in pred_text