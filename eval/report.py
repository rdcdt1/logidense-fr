"""Aggregate eval JSONL results into a summary (JSON + markdown)."""
from __future__ import annotations

import collections
import json


def summarize(path):
    agg = collections.defaultdict(lambda: [0, 0])  # (cat, mode) -> [correct, total]
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                k = (r["category"], r["mode"])
            except (json.JSONDecodeError, KeyError):
                # Skip malformed/partial records (e.g. a tail truncated by a crash).
                continue
            agg[k][1] += 1
            agg[k][0] += int(bool(r.get("correct", False)))
    rows = []
    for (cat, mode), (c, t) in sorted(agg.items()):
        rows.append(
            {
                "category": cat,
                "mode": mode,
                "correct": c,
                "total": t,
                "accuracy": round(c / t, 4) if t else 0.0,
            }
        )
    return rows


def to_markdown(rows, title="Gate 0 baselines"):
    lines = [
        f"# {title}",
        "",
        "| Category | Mode | Correct | Total | Accuracy |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['category']} | {r['mode']} | {r['correct']} | "
            f"{r['total']} | {r['accuracy'] * 100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Summarize eval results")
    p.add_argument("results")
    p.add_argument("--md", default=None)
    a = p.parse_args(argv)
    rows = summarize(a.results)
    print(json.dumps(rows, indent=2))
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(to_markdown(rows))


if __name__ == "__main__":
    main()