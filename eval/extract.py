"""Answer extraction from model generations."""
from __future__ import annotations

import re

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _clean_num(s: str):
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def extract_last_number(text: str | None):
    """Return the final numeric answer in a generation (GSM8K style).

    Prefers an explicit ``####`` marker, otherwise the last number in the text.
    """
    if not text:
        return None
    if "####" in text:
        tail = text.split("####")[-1]
        nums = _NUM_RE.findall(tail)
        if nums:
            return _clean_num(nums[-1])
    nums = _NUM_RE.findall(text)
    if not nums:
        return None
    return _clean_num(nums[-1])


def extract_choice(text: str | None, valid: str = "ABCD"):
    """Return the chosen option letter for a multiple-choice generation.

    Verbose reasoning mentions option letters throughout, so we must read the
    FINAL answer, not the first letter that appears. Priority: last explicit
    answer phrase (handles markdown bold ``**B**``), then a standalone letter
    line near the end, then the last parenthesized letter, then the last bare
    letter. Backward-compatible with concise "Answer: X" / "(X)" outputs.
    """
    if not text:
        return None
    valid = valid.upper()
    pattern = "[" + valid + "]"
    norm = text.replace("**", "").replace("__", "")
    norm = re.sub(r"[\u2705\u2713\u2714\u2728\U0001f3af\U0001f525]", "", norm)
    phrase = re.compile(
        r"(?:final\s+answer|answer\s+choice|correct\s+answer|best\s+answer|answer)"
        r"\s*(?:is|:|=)?\s*\(?(" + pattern + r")\)?(?![a-z])",
        re.IGNORECASE,
    )
    matches = phrase.findall(norm)
    if matches:
        return matches[-1].upper()
    for line in reversed(norm.splitlines()):
        s = line.strip().strip("().: ").strip()
        if len(s) == 1 and s.upper() in valid:
            return s.upper()
    paren = re.findall(r"\((" + pattern + r")\)", norm, re.IGNORECASE)
    if paren:
        return paren[-1].upper()
    bare = re.findall(r"\b(" + pattern + r")\b", norm)
    if bare:
        return bare[-1].upper()
    return None