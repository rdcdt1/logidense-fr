import requests, time
from huggingface_hub import HfApi

api = HfApi()
info = api.repo_info("open-r1/OpenR1-Math-220k", repo_type="dataset",
                     files_metadata=True)
tot = 0
print("== files ==")
for s in info.siblings:
    sz = getattr(s, "size", None) or 0
    tot += sz
    if s.rfilename.endswith(".parquet") or sz > 1e6:
        print(f"  {s.rfilename}  {sz/1e6:.1f} MB")
print(f"TOTAL ~{tot/1e9:.2f} GB")

# source distribution over a spread of offsets
print("\n== source / question_type sample ==")
from collections import Counter
src, qt = Counter(), Counter()
for off in (0, 20000, 45000, 70000, 90000):
    try:
        r = requests.get("https://datasets-server.huggingface.co/rows",
                         params={"dataset": "open-r1/OpenR1-Math-220k",
                                 "config": "default", "split": "train",
                                 "offset": off, "length": 100}, timeout=40)
        for row in r.json().get("rows", []):
            d = row["row"]
            src[d.get("source")] += 1
            qt[d.get("question_type")] += 1
    except Exception as e:
        print("off", off, "ERR", repr(e)[:100])
    time.sleep(2)
print("sources:", dict(src))
print("question_types:", dict(qt))
