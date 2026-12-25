"""Audit BBH/ARC regressions (base correct -> adapter wrong) for grading
artifacts vs genuine reasoning errors. CPU-only; reads the n=150 results.

Strict graders (eval/score.py):
  bbh: LAST parenthesized letter anywhere; else FIRST 'answer is X'; else substring.
  arc: FIRST 'answer is X'; else FIRST standalone valid letter (matches article 'A'!);
       else first parenthesized letter.
Lenient audit extractor: LAST explicit answer marker / boxed / bare final line /
last 'option X' / last paren in the final 200 chars. Negated markers skipped.

Classifies every discordant pair both ways and writes results/regression_audit.md.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import sys
from collections import defaultdict

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

ROOT = os.path.dirname(os.path.abspath(__file__))
CATS = ["bbh", "arc"]


def load(path):
    by_cat = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_cat[r["category"]][r["id"]] = r
    return by_cat


def lenient_letter(text, valid):
    if not text:
        return None, "empty"
    pat = "[" + valid.upper() + "]"
    ms = list(re.finditer(
        r"answer\s*(?:is|:|=)\s*(?!\bnot\b)\(?\b(" + pat + r")\b\)?",
        text, re.IGNORECASE))
    if ms:
        return ms[-1].group(1).upper(), "answer-marker-last"
    ms = list(re.finditer(r"\\boxed\{\s*\(?\b(" + pat + r")\b\)?\s*\}", text))
    if ms:
        return ms[-1].group(1).upper(), "boxed-last"
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        m = re.fullmatch(r"\(?(" + pat + r")\)?[\.\):]?", lines[-1], re.IGNORECASE)
        if m:
            return m.group(1).upper(), "bare-final-line"
    ms = list(re.finditer(r"(?:option|choice)\s+\(?(" + pat + r")\b\)?",
                          text, re.IGNORECASE))
    if ms:
        return ms[-1].group(1).upper(), "option-last"
    ms = list(re.finditer(r"\((" + pat + r")\)", text[-200:], re.IGNORECASE))
    if ms:
        return ms[-1].group(1).upper(), "tail-paren"
    return None, "none"


def strict_bbh_letter(pred):
    pm = re.findall(r"\(([A-Z])\)", pred)
    if pm:
        return pm[-1], "last-paren"
    m = re.search(r"answer\s*(?:is|:)?\s*\(?([A-Z])\)?", pred, re.IGNORECASE)
    if m:
        return m.group(1).upper(), "first-answer-is"
    return None, "substring-fallback"


def strict_arc_letter(pred, valid):
    pat = "[" + valid.upper() + "]"
    m = re.search(r"answer\s*(?:is|:)?\s*\(?\b(" + pat + r")\b\)?",
                  pred, re.IGNORECASE)
    if m:
        return m.group(1).upper(), "first-answer-is"
    m = re.search(r"\b(" + pat + r")\b", pred)
    if m:
        return m.group(1).upper(), "first-standalone-letter"
    m = re.search(r"\((" + pat + r")\)", pred, re.IGNORECASE)
    if m:
        return m.group(1).upper(), "first-paren"
    return None, "none"


def classify(pred, gold_letter, valid, cat):
    ll, how = lenient_letter(pred, valid)
    if ll == gold_letter:
        return "FORMAT_ARTIFACT", ll, how
    if ll is not None:
        return "GENUINE_WRONG", ll, how
    if len(pred) >= 2400:
        return "LIKELY_TRUNCATED", None, how
    return "NO_ANSWER", None, how


def main():
    base = load(os.path.join(ROOT, "results", "base_big_cot.jsonl"))
    adapter = load(os.path.join(ROOT, "results", "adapter_big_cot.jsonl"))

    from eval import datasets as D
    arc_items = {it["id"]: it for it in D.load_arc(limit=150, seed=999)}

    report = ["# BBH/ARC regression audit (n=150, seed 999, CoT)", ""]
    for c in CATS:
        ids = sorted(set(base[c]) & set(adapter[c]))
        losses, gains = [], []
        blens, alens = [], []
        for i in ids:
            b, a = base[c][i], adapter[c][i]
            blens.append(len(b["pred"]))
            alens.append(len(a["pred"]))
            if b["correct"] and not a["correct"]:
                losses.append((i, b, a))
            elif a["correct"] and not b["correct"]:
                gains.append((i, b, a))

        if c == "bbh":
            valid = "ABCDE"
            gold_of = lambda r: re.search(r"\(([A-Z])\)", r["gold"]).group(1)
            strict_of = lambda pred, v: strict_bbh_letter(pred)
        else:
            gold_of = lambda r: r["gold"].strip().upper()
            strict_of = lambda pred, v: strict_arc_letter(pred, v)

        report += [
            f"## {c}: {len(losses)} losses, {len(gains)} gains "
            f"(net {len(gains) - len(losses):+d} of {len(ids)})",
            f"Pred length chars — base median {statistics.median(blens):.0f}, "
            f"adapter median {statistics.median(alens):.0f}; "
            f"adapter >=2400 chars: {sum(1 for x in alens if x >= 2400)}/{len(alens)}",
            "",
            "### Losses (base correct, adapter wrong) — adapter side",
        ]
        counts = defaultdict(int)
        examples = defaultdict(list)
        for i, b, a in losses:
            v = arc_items[i].get("valid", "ABCD") if c == "arc" else valid
            g = gold_of(a)
            cls, ll, how = classify(a["pred"], g, v, c)
            sl, sbranch = strict_of(a["pred"], v)
            counts[cls] += 1
            if len(examples[cls]) < 4:
                examples[cls].append(
                    f"- `{i}` gold={g} strict_took={sl} ({sbranch}) "
                    f"lenient={ll} ({how}) len={len(a['pred'])}\n"
                    f"  tail: ...{a['pred'][-260:].strip()!r}"
                )
        for cls in ("FORMAT_ARTIFACT", "GENUINE_WRONG",
                    "LIKELY_TRUNCATED", "NO_ANSWER"):
            report.append(f"- {cls}: {counts[cls]}")
            report += examples[cls]
        report.append("")

        report.append("### Gains (adapter correct, base wrong) — base side regrade")
        gcounts = defaultdict(int)
        gex = []
        for i, b, a in gains:
            v = arc_items[i].get("valid", "ABCD") if c == "arc" else valid
            g = gold_of(b)
            cls, ll, how = classify(b["pred"], g, v, c)
            gcounts[cls] += 1
            if cls == "FORMAT_ARTIFACT" and len(gex) < 4:
                gex.append(f"- `{i}` gold={g} lenient={ll} ({how}) "
                           f"len={len(b['pred'])}\n  tail: ...{b['pred'][-200:].strip()!r}")
        report.append(f"- base actually correct under lenient regrade "
                      f"(gain artifacts): {gcounts['FORMAT_ARTIFACT']}")
        report.append(f"- base genuinely wrong/missing: "
                      f"{gcounts['GENUINE_WRONG'] + gcounts['LIKELY_TRUNCATED'] + gcounts['NO_ANSWER']}")
        report += gex
        report.append("")

        # whole-category lenient sensitivity
        for name, side in (("base", base), ("adapter", adapter)):
            strict_k = sum(int(side[c][i]["correct"]) for i in ids)
            len_k = 0
            for i in ids:
                r = side[c][i]
                v = arc_items[i].get("valid", "ABCD") if c == "arc" else valid
                ll, _ = lenient_letter(r["pred"], v)
                len_k += int(ll == gold_of(r))
            report.append(f"{name} {c}: strict {strict_k}/{len(ids)} "
                          f"({strict_k / len(ids):.1%}), lenient {len_k}/{len(ids)} "
                          f"({len_k / len(ids):.1%})")
        report.append("")

    out = os.path.join(ROOT, "results", "regression_audit.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print("\n".join(l for l in report if not l.startswith("  tail")))
    print(f"full audit -> {out}")


if __name__ == "__main__":
    main()
