"""Re-score saved old-base/old-adapter choice predictions with the corrected
extract_choice (final-answer parsing, bold/emoji normalized) so old and new
bases are scored identically. Only choice categories are touched; BBH (paren
letter), code (execution) and math (boxed) scorers are unchanged. Predictions
are preserved; only the 'correct' flag is recomputed. Prints before/after.
"""
import json
import os
from collections import defaultdict

from eval.extract import extract_choice

ROOT = os.path.dirname(os.path.abspath(__file__))
VALID = {"mmlu_pro": "ABCDEFGHIJ", "arc": "ABCD", "disjunctive": "AB", "logiqa": "ABCD"}
FILES = ["results/base_big_cot.jsonl", "results/coding_ood_big.jsonl",
         "results/coding_ood_disj150.jsonl", "results/base_ood.jsonl"]

for rel in FILES:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        continue
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    before = defaultdict(lambda: [0, 0])
    after = defaultdict(lambda: [0, 0])
    changed = 0
    for r in rows:
        c = r["category"]
        if c not in VALID:
            continue
        old = bool(r["correct"])
        new = extract_choice(r["pred"], VALID[c]) == r["gold"]
        before[c][0] += old; before[c][1] += 1
        after[c][0] += new; after[c][1] += 1
        if old != new:
            changed += 1
        r["correct"] = new
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{rel}: {changed} flags updated")
    for c in before:
        b, n = before[c]
        a, _ = after[c]
        print(f"  {c}: {100*b/n:.1f}% -> {100*a/n:.1f}% (n={n})")
