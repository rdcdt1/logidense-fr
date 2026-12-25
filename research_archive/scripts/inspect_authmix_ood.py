import json, collections, os
R = r"C:\Users\Iphone\logidense-fr\results"
for f in ["base_ood", "f5fam_ood", "authmix_ood"]:
    p = os.path.join(R, f + ".jsonl")
    if not os.path.exists(p):
        print(f, "MISSING"); continue
    recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    d = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        d[r["category"]][1] += 1
        d[r["category"]][0] += int(r["correct"])
    tot = sum(v[0] for v in d.values()); n = sum(v[1] for v in d.values())
    print(f, {k: f"{v[0]}/{v[1]}={v[0]/v[1]:.0%}" for k, v in sorted(d.items())},
          f"overall={tot}/{n}={tot/n:.1%}")
