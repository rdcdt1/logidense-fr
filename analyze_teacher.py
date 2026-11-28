"""Paired base vs teacher-adapter comparison (works on partial results)."""
import collections
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(f):
    p = os.path.join(R, f)
    if not os.path.exists(p):
        return {}
    return {r["id"]: r for r in
            (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}


def paired(base_f, ad_f, label):
    b, a = load(base_f), load(ad_f)
    ids = [i for i in a if i in b]
    d = collections.defaultdict(lambda: [0, 0, 0, 0])
    for i in ids:
        bc, tc = int(b[i]["correct"]), int(a[i]["correct"])
        c = a[i]["category"]
        if bc and tc:
            d[c][0] += 1
        elif bc:
            d[c][1] += 1
        elif tc:
            d[c][2] += 1
        else:
            d[c][3] += 1
    print(f"\n===== {label} (n paired={len(ids)}) =====")
    print(f"{'bench':14}{'n':>4}{'base%':>8}{'teach%':>8}{'regress':>9}{'gain':>6}{'both-':>7}")
    tb = ta = tn = 0
    for c, (x0, x1, x2, x3) in d.items():
        n = x0 + x1 + x2 + x3
        bp, tp = 100*(x0+x1)/n, 100*(x0+x2)/n
        tb += x0+x1; ta += x0+x2; tn += n
        print(f"{c:14}{n:4}{bp:8.1f}{tp:8.1f}{x1:9}{x2:6}{x3:7}")
    if tn:
        print(f"{'OVERALL':14}{tn:4}{100*tb/tn:8.1f}{100*ta/tn:8.1f}")


paired("smollm3_base_big.jsonl", "smollm3_teacher_big.jsonl", "Big-5 hard")
paired("smollm3_base_disj.jsonl", "smollm3_teacher_disj.jsonl", "Disjunctive OOD")