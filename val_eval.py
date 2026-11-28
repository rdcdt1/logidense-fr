"""Quick mode-2 rlvr_val eval at a given max_new (truncation / true-skill check).

  python val_eval.py --adapter adapters/native_mg_v2_final --max-new 512 --label val512
"""
import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from train_native_rlvr import load_native_model, evaluate, load_tasks

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--tasks", default=os.path.join(ROOT, "data/rlvr_tasks_native_v2.jsonl"))
ap.add_argument("--max-new", type=int, default=512)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--label", default="val512")
a = ap.parse_args()

model, tok = load_native_model(a.model, adapter_dir=a.adapter, load_in_4bit=True)
ts = load_tasks(a.tasks)
val = [t for t in ts if t["split"] == "rlvr_val"]
m, det = evaluate(model, tok, val, "mode2", 1, a.max_new, a.bs, greedy=True)
print(f"=== {a.label} (max_new={a.max_new}, n={len(val)}) ===", flush=True)
print("OVERALL", json.dumps(m), flush=True)
by = defaultdict(lambda: [0, 0])
for t, ds in zip(val, det):
    d = ds[0]
    sf = t["subfamily"]
    by[sf][0] += 1
    by[sf][1] += int(d["process_score"] == 1.0 and d["ans_correct"])
for sf, (n, ok) in sorted(by.items()):
    print(f"  {sf}: {ok}/{n} = {100*ok/n:.1f}%", flush=True)
out = os.path.join(ROOT, "results", f"{a.label}_val.txt")
with open(out, "w", encoding="utf-8") as f:
    f.write(f"max_new={a.max_new} n={len(val)}\n" + json.dumps(m) + "\n")
    for sf, (n, ok) in sorted(by.items()):
        f.write(f"{sf}: {ok}/{n} = {100*ok/n:.1f}%\n")
print("verdict ->", out, flush=True)
