import json
import sys
from collections import defaultdict


def acc(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    d = defaultdict(lambda: [0, 0])
    for r in recs:
        d[r["category"]][1] += 1
        d[r["category"]][0] += int(r["correct"])
    tot = sum(v[0] for v in d.values())
    n = sum(v[1] for v in d.values())
    per = {k: f"{v[0]}/{v[1]}={v[0]/v[1]:.1%}" for k, v in sorted(d.items())}
    return per, f"{tot}/{n}={tot/n:.1%}"


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else r"results/base_big_cot.jsonl"
    per, tot = acc(path)
    print(path)
    for k, v in per.items():
        print(f"  {k}: {v}")
    print("  overall:", tot)