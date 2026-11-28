import json
from collections import defaultdict
from eval.datasets import load_mmlu_pro

recs = [json.loads(l) for l in open(r"results/base_real_bench_v2.jsonl", encoding="utf-8") if l.strip()]
by_cat = defaultdict(lambda: [0, 0])
for r in recs:
    by_cat[r["category"]][1] += 1
    by_cat[r["category"]][0] += int(r["correct"])
print("=== Base accuracy by benchmark (direct mode) ===")
for c, (ok, tot) in sorted(by_cat.items()):
    print(f"{c}: {ok}/{tot} = {ok/tot:.1%}")

# MMLU-Pro per-domain breakdown
items = {it["id"]: it for it in load_mmlu_pro(50, seed=999)}
dom = defaultdict(lambda: [0, 0])
for r in recs:
    if r["category"] != "mmlu_pro":
        continue
    it = items.get(r["id"])
    if not it:
        continue
    d = it["meta"].get("domain", "?")
    dom[d][1] += 1
    dom[d][0] += int(r["correct"])
print("\n=== MMLU-Pro base accuracy by domain ===")
for d, (ok, tot) in sorted(dom.items(), key=lambda x: x[1][0]/x[1][1]):
    print(f"{d}: {ok}/{tot} = {ok/tot:.1%}")