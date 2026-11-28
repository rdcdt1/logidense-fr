"""Paired analysis of the big real-benchmark CoT runs (base vs diverse_5fam).

Checkpoint view: the original n=150/category wave, paired by (category, id).
Final view: the union of the n=150 wave and the limit=450 resume extension.
The extension reuses index-based ids (bbh-{i}, math-{i}, arc-{i}) that map to
DIFFERENT questions than the first wave, so records are mapped back to question
text via the deterministic loaders (seed=999, cached data) and deduplicated:
  * first 150 records per category -> load_category(c, 150, 999)
  * later records (index >= 150)   -> load_category(c, 450, 999)
  * code_creation ids are content-based (humaneval-{task_id}) -> direct map
Both files share the identical structure, so pairing by question is exact.

Usage:
    python analyze_big_paired.py checkpoint
    python analyze_big_paired.py final
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

# Console on Windows defaults to cp1252, which cannot encode the arrows/Δ used
# in the printed summary; force UTF-8 so reporting never crashes the pipeline.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

ROOT = os.path.dirname(os.path.abspath(__file__))
CATS = ["mmlu_pro", "math_bench", "bbh", "arc", "code_creation"]
SEED = 999
Z = 1.96


def load_records(path):
    by_cat = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_cat[r["category"]].append(r)
    return by_cat


def wilson(k, n):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def paired_stats(pairs):
    """pairs: list of (base_correct, adapter_correct)."""
    n = len(pairs)
    kb = sum(b for b, _ in pairs)
    ka = sum(a for _, a in pairs)
    b = sum(1 for x, y in pairs if y and not x)  # adapter gains
    c = sum(1 for x, y in pairs if x and not y)  # adapter losses
    delta = (ka - kb) / n if n else 0.0
    if n:
        var = (b + c - (b - c) ** 2 / n) / (n * n)
        half = Z * math.sqrt(max(0.0, var))
    else:
        half = 0.0
    return {
        "n": n, "base": kb / n if n else 0.0, "adapter": ka / n if n else 0.0,
        "delta": delta, "ci_half": half, "gains": b, "losses": c,
        "base_ci": wilson(kb, n), "adapter_ci": wilson(ka, n),
    }


def question_maps():
    """category -> {id: question} for the union of both waves."""
    from eval import datasets as D

    maps = {}
    for c in CATS:
        items150 = D.load_category(c, limit=150, seed=SEED)
        items450 = D.load_category(c, limit=450, seed=SEED)
        m = {}
        if c == "code_creation":
            for it in items450:
                m[it["id"]] = it["question"]
        else:
            for i, it in enumerate(items150):
                m[it["id"]] = it["question"]
            for i, it in enumerate(items450):
                if i >= 150:
                    m[it["id"]] = it["question"]
        maps[c] = m
    return maps


def checkpoint_pairs(base, adapter):
    per_cat = {}
    for c in CATS:
        b = {r["id"]: int(r["correct"]) for r in base[c][:150]}
        a = {r["id"]: int(r["correct"]) for r in adapter[c][:150]}
        keys = sorted(set(b) & set(a))
        per_cat[c] = paired_stats([(b[k], a[k]) for k in keys])
    return per_cat


def final_pairs(base, adapter):
    maps = question_maps()
    per_cat, dups = {}, {}
    for c in CATS:
        m = maps[c]
        uniq = {}
        for name, recs in (("base", base), ("adapter", adapter)):
            seen = {}
            for r in recs[c]:
                q = m.get(r["id"])
                if q is None:
                    raise KeyError(f"unmapped id {r['id']} in {c}")
                if q not in seen:
                    seen[q] = int(r["correct"])
            uniq[name] = seen
        dups[c] = (len(base[c]) - len(uniq["base"]),
                   len(adapter[c]) - len(uniq["adapter"]))
        keys = sorted(set(uniq["base"]) & set(uniq["adapter"]))
        per_cat[c] = paired_stats(
            [(uniq["base"][k], uniq["adapter"][k]) for k in keys]
        )
    return per_cat, dups


def fmt_row(c, s):
    return (
        f"| {c} | {s['n']} | {s['base']:.1%} | {s['adapter']:.1%} | "
        f"{s['delta'] * 100:+.1f} | ±{s['ci_half'] * 100:.1f} | "
        f"{s['gains']}/{s['losses']} |"
    )


def render(title, per_cat, notes):
    lines = [
        f"## {title}",
        "",
        "| category | n | base | adapter | Δ pp | 95% CI (paired) | gains/losses |",
        "|---|---|---|---|---|---|---|",
    ]
    allpairs_n = sum(s["n"] for s in per_cat.values())
    kb = sum(s["base"] * s["n"] for s in per_cat.values())
    ka = sum(s["adapter"] * s["n"] for s in per_cat.values())
    for c in CATS:
        lines.append(fmt_row(c, per_cat[c]))
    lines.append(
        f"| overall | {allpairs_n} | {kb / allpairs_n:.1%} | "
        f"{ka / allpairs_n:.1%} | {(ka - kb) / allpairs_n * 100:+.1f} | — | — |"
    )
    lines += ["", *notes, ""]
    return "\n".join(lines)


def summary_line(per_cat):
    parts = []
    for c in CATS:
        s = per_cat[c]
        parts.append(
            f"{c}: {s['base']:.0%}→{s['adapter']:.0%} "
            f"({s['delta'] * 100:+.1f}±{s['ci_half'] * 100:.1f}pp, n={s['n']})"
        )
    return "\n".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("view", choices=["checkpoint", "final"])
    p.add_argument("--base", default=os.path.join(ROOT, "results", "base_big_cot.jsonl"))
    p.add_argument("--adapter", default=os.path.join(ROOT, "results", "adapter_big_cot.jsonl"))
    p.add_argument("--out", default=os.path.join(ROOT, "results", "big_cot_report.md"))
    args = p.parse_args()

    base = load_records(args.base)
    adapter = load_records(args.adapter)

    header = (
        "# Big real-benchmark CoT eval — base vs diverse_5fam adapter\n\n"
        "Qwen3-4B-Instruct-2507, 4-bit, CoT mode, seed=999, max_new_tokens=768, "
        "batch 8. Identical items for base and adapter. Paired 95% CI from "
        "discordant pairs (McNemar); per-accuracy CIs are Wilson.\n\n"
    )
    cp = checkpoint_pairs(base, adapter)
    cp_notes = [
        "Checkpoint = original wave, n=150/category (code_creation n=150 of 164).",
    ]
    body = render("Checkpoint (n=150 wave)", cp, cp_notes)

    if args.view == "final":
        fp, dups = final_pairs(base, adapter)
        dup_note = ", ".join(f"{c}: {dups[c][0]}" for c in CATS)
        fp_notes = [
            "Final = deduplicated union of the n=150 wave and the limit=450 "
            "resume extension, paired by question text.",
            f"Duplicate records removed per category (base side): {dup_note}.",
            "Pool caps: bbh logical_deduction_five_objects test = 250 items; "
            "HumanEval = 164 items. mmlu_pro/math_bench/arc extend to 450.",
            "The extension sample is not a superset of the first wave for "
            "bbh/math/arc (index ids rebind); dedup makes the union exact.",
        ]
        body += "\n" + render("Final (scaled union)", fp, fp_notes)
        print("FINAL")
        print(summary_line(fp))
    else:
        print("CHECKPOINT")
        print(summary_line(cp))

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(header + body)
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
