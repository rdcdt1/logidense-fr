import requests, time
from collections import Counter
from huggingface_hub import HfApi

ds = "ByteDance-Seed/ScienceOlympiad"
try:
    r = requests.get("https://datasets-server.huggingface.co/size",
                     params={"dataset": ds}, timeout=40)
    print("SIZE:", str(r.json())[:400])
except Exception as e:
    print("size ERR", repr(e)[:120])
disc = Counter()
phys_sample = None
try:
    for off in (0, 100, 200):
        rr = requests.get("https://datasets-server.huggingface.co/rows",
                          params={"dataset": ds, "config": "default",
                                  "split": "test", "offset": off, "length": 100},
                          timeout=40)
        for row in rr.json().get("rows", []):
            d = row["row"]
            disc[d.get("discipline")] += 1
            if d.get("discipline") == "Physics" and phys_sample is None:
                phys_sample = d
        time.sleep(1.5)
except Exception as e:
    print("rows ERR", repr(e)[:120])
print("disciplines (sampled):", dict(disc))
if phys_sample:
    p = phys_sample.get("problem")
    print("PHYSICS sample:", str(p)[:500])
    print("PHYSICS answer:", str(phys_sample.get("answer"))[:200])

print("\n== more HF searches ==")
api = HfApi()
for term in ["physics solutions", "A-level physics", "AP physics",
             "chemistry problems solutions", "physics reasoning"]:
    print("SEARCH:", term)
    try:
        for d in list(api.list_datasets(search=term, limit=8)):
            print(f"   {d.id}  (dl={getattr(d,'downloads',None)})")
    except Exception as e:
        print("   ERR", repr(e)[:100])
