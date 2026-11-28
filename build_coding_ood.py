"""Build the new verified coding-reasoning + harder-OOD families.

code_exec (execution-verified) + conjunctive (Z3-verified), compact symbolic
traces. Disjunctive remains the held-out OOD probe. Output: data/coding_ood.jsonl
"""
import json
import os
from collections import Counter

from eval.coding_ood_tasks import make_coding_ood_dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")


def main():
    ex = make_coding_ood_dataset(n_per_family=400, seed=7)
    for e in ex:
        e.setdefault("meta", {})["origin"] = "synthetic-verified"
        e["category"] = "coding_ood"
    path = os.path.join(DATA, "coding_ood.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for e in ex:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print("verified examples:", len(ex))
    print("by family:", dict(Counter(e["meta"]["family"] for e in ex)))
    print("saved", path)


if __name__ == "__main__":
    main()
