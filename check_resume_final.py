import json, collections, os
R = r"C:\Users\Iphone\logidense-fr\results"
p = os.path.join(R, "authresume_ood.jsonl")
if os.path.exists(p):
    recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    d = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        d[r["category"]][1] += 1; d[r["category"]][0] += int(r["correct"])
    print("authresume OOD:", {k: f"{v[0]}/{v[1]}={v[0]/v[1]:.0%}" for k, v in sorted(d.items())})
else:
    print("authresume_ood missing")
ad = r"C:\Users\Iphone\logidense-fr\adapters\diverse_5fam"
print("diverse_5fam files:", os.listdir(ad) if os.path.isdir(ad) else "MISSING")
