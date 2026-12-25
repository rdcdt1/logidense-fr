import json, collections, os
R = r"C:\Users\Iphone\logidense-fr\results"
for f in ["base_ood", "f5fam_ood"]:
    p = os.path.join(R, f + ".jsonl")
    recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    print(f, "n=", len(recs),
          "cats=", dict(collections.Counter(r["category"] for r in recs)),
          "modes=", dict(collections.Counter(r["mode"] for r in recs)))
    acc = sum(int(r["correct"]) for r in recs)
    print("   acc:", f"{acc}/{len(recs)}={acc/len(recs):.1%}")
    print("   sample id:", recs[0]["id"], "| meta:", recs[0].get("meta"))
