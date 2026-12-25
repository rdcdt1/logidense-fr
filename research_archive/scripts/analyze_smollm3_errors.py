"""Paired error analysis: SmolLM3 base vs recipe adapter.

Per benchmark 2x2: both-correct / base-only (recipe REGRESSED) /
adapter-only (recipe GAINED) / both-wrong (hard for both = headroom).
Prints regression examples to diagnose HOW the adapter fails.
"""
import collections
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(f):
    return {r["id"]: r for r in
            (json.loads(l) for l in open(os.path.join(R, f), encoding="utf-8")
             if l.strip())}


def analyze(base_f, ad_f, label):
    base, ad = load(base_f), load(ad_f)
    ids = [i for i in base if i in ad]
    cells = collections.defaultdict(lambda: collections.Counter())
    regress, gain, bothwrong = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for i in ids:
        b, a = base[i], ad[i]
        c = b["category"]
        bc, ac = int(b["correct"]), int(a["correct"])
        key = ("both_correct" if bc and ac else "base_only" if bc else
               "adapter_only" if ac else "both_wrong")
        cells[c][key] += 1
        if key == "base_only":
            regress[c].append((b, a))
        elif key == "adapter_only":
            gain[c].append((b, a))
        elif key == "both_wrong":
            bothwrong[c].append((b, a))
    print(f"\n===== {label} =====")
    print(f"{'bench':14} {'both+':>6} {'REGRESS':>8} {'GAIN':>6} {'both-':>6}")
    for c, ct in cells.items():
        print(f"{c:14} {ct['both_correct']:6} {ct['base_only']:8} "
              f"{ct['adapter_only']:6} {ct['both_wrong']:6}")
    return regress, gain, bothwrong


reg, gain, bw = analyze("smollm3_base_big.jsonl", "smollm3_adapter_big.jsonl",
                        "Big-5 hard")
analyze("smollm3_base_disj.jsonl", "smollm3_adapter_disj.jsonl",
        "Disjunctive OOD")

print("\n===== REGRESSION examples (base correct -> adapter wrong) =====")
for c in ["math_bench", "bbh", "code_creation"]:
    for b, a in reg[c][:2]:
        print(f"\n[{c}] id={b['id']} gold={b['gold']!r}")
        print("  BASE tail :", repr(b["pred"][-160:]))
        print("  ADAPT tail:", repr(a["pred"][-160:]))