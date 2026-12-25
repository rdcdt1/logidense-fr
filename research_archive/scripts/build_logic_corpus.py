"""Scale the Z3-verified symbolic reasoning families for the authentic mix.
Uses make_diverse_dataset (MC-endpoint logic, binary logic, arithmetic,
comparative, negation) — every trace is machine-verified. Disjunctive is NOT
included (it stays the held-out OOD probe). Output: data/verified_logic.jsonl
"""
import json
import os
from collections import Counter

from eval.diverse_tasks import make_diverse_dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")


def fam(exid):
    for p in ("logicmc", "logic", "arith", "comp", "neg"):
        if str(exid).startswith(p):
            return p
    return "other"


def main():
    ex = make_diverse_dataset(n_per_family=700, seed=42)
    print("verified examples:", len(ex))
    for i, e in enumerate(ex):
        e.setdefault("meta", {})
        e["meta"]["origin"] = "synthetic-z3-verified"
        e["meta"]["family"] = fam(e.get("id"))
        e["category"] = "verified_logic"
    path = os.path.join(DATA, "verified_logic.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for e in ex:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print("saved", path, len(ex))
    print("by family:", dict(Counter(e["meta"]["family"] for e in ex)))


if __name__ == "__main__":
    main()
