import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from eval_metatoken import load_model, gen
from eval import datasets as D
from eval.prompts import build_messages
from eval.score import score_item

p = argparse.ArgumentParser()
p.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "smollm3_metatoken"))
args = p.parse_args()
model, tok, meta = load_model(args.adapter)
bbh = D.load_category("bbh", limit=4, seed=999, difficulty="hard")
for it in bbh:
    pred = gen(model, tok, build_messages(it, "cot"), 1024)
    print("ID", it["id"], "gold", it["gold"], "scored", score_item(it, pred))
    print("PRED:", repr(pred[:600]))
    print("---", flush=True)