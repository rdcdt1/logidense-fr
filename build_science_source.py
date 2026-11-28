"""Download authentic English physics problems (TOFI) with official numeric
answers. These become science training data via answer-verified reasoning
generation (keep only traces whose final number matches the official answer).
Output: data/tofi_physics.jsonl  (source, NOT yet training traces)
"""
import json
import os
import time
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
DS = "hafidhsoekma/physics-olympiad-multilingual-train"

rows = []
off = 0
while True:
    r = requests.get("https://datasets-server.huggingface.co/rows",
                     params={"dataset": DS, "config": "tofi", "split": "english",
                             "offset": off, "length": 100}, timeout=40)
    j = r.json()
    batch = j.get("rows", [])
    if not batch:
        break
    rows.extend(b["row"] for b in batch)
    off += 100
    if off >= (j.get("num_rows_total") or 0):
        break
    time.sleep(1.5)

print("fetched:", len(rows))
out = []
for i, d in enumerate(rows):
    q = str(d.get("question") or "").strip()
    a = str(d.get("answer") or "").strip()
    if not q or not a:
        continue
    out.append({"id": f"tofi-{i}", "question": q, "answer": a,
                "difficulty": d.get("difficulty")})
path = os.path.join(DATA, "tofi_physics.jsonl")
with open(path, "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print("saved", path, len(out))
import collections
print("difficulty dist:", dict(collections.Counter(o["difficulty"] for o in out)))
print("sample answers:", [o["answer"] for o in out[:12]])
