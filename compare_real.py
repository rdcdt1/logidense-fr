import json
from collections import defaultdict


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def acc(recs):
    d = defaultdict(lambda: [0, 0])
    for r in recs:
        d[r["category"]][1] += 1
        d[r["category"]][0] += int(r["correct"])
    tot = sum(v[0] for v in d.values())
    n = sum(v[1] for v in d.values())
    per = {k: f"{v[0]}/{v[1]}={v[0]/v[1]:.0%}" for k, v in sorted(d.items())}
    return per, f"{tot}/{n}={tot/n:.0%}"


for name, p in [
    ("BASE direct(reasons)", r"results/base_real_bench_v2.jsonl"),
    ("ADAPTER direct", r"results/diverse5fam_real_bench.jsonl"),
    ("ADAPTER cot", r"results/diverse5fam_real_cot.jsonl"),
]:
    a, t = acc(load(p))
    print(name, a, "overall", t)