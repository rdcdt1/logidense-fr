import json
from collections import defaultdict

def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

base = load(r"results/base_big_cot.jsonl")
ad = load(r"results/adapter_big_cot.jsonl")
bmap = {(r["category"], r["id"]): r for r in base}
matched = gold_ok = 0
for r in ad:
    b = bmap.get((r["category"], r["id"]))
    if b is not None:
        matched += 1
        if str(b["gold"]) == str(r["gold"]):
            gold_ok += 1
print(f"adapter items matching base by (cat,id): {matched}/{len(ad)}")
print(f"  of those, gold identical: {gold_ok}/{matched}")

bc, ac = defaultdict(set), defaultdict(set)
for r in base:
    bc[r["category"]].add(r["id"])
for r in ad:
    ac[r["category"]].add(r["id"])
for c in sorted(ac):
    print(f"  {c}: base_n={len(bc[c])} adapter_n={len(ac[c])} "
          f"adapter_ids_subset_of_base={ac[c].issubset(bc[c])}")
