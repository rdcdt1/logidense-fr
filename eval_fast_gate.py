"""FAST post-training gate (~10-15 min): quick check for NO BLEED + GAIN before
the full eval. Small n, short budget, batch-4. Compares adapter vs base on the
IDENTICAL items (matched by id).

Bleed-sensitive: bbh, mmlu_pro (drop => bleed).
Gain indicators: math_bench, code_creation, disjunctive (skill retention).

Run: ~/ldf-venv/bin/python eval_fast_gate.py --adapter adapters/smollm3_frontier
Writes results/fast_gate_verdict.txt.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from eval_metatoken import load_model
from eval_mode1 import batch_gen
from eval import datasets as D
from eval.prompts import build_messages
from eval.score import score_item

CATS = ["bbh", "mmlu_pro", "math_bench", "code_creation"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "smollm3_frontier"))
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--max-new", type=int, default=1536)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--label", default="adapter")
    p.add_argument("--verdict", default=os.path.join(ROOT, "results", "fast_gate_verdict.txt"))
    args = p.parse_args()
    model, tok, meta = load_model(args.adapter)

    base_by_id = {}
    bp = os.path.join(ROOT, "results", "smollm3_base_big.jsonl")
    if os.path.exists(bp):
        for r in (json.loads(l) for l in open(bp, encoding="utf-8")):
            base_by_id[r["id"]] = int(r["correct"])

    lines = [f"FAST GATE (n={args.n}, max-new={args.max_new}, bs={args.bs}) — {args.label}"]
    deltas = {}
    for cat in CATS:
        items = D.load_category(cat, limit=args.n, seed=999, difficulty="hard")
        preds = batch_gen(model, tok, [build_messages(it, "cot") for it in items],
                          args.max_new, bs=args.bs)
        c = sum(int(score_item(it, pr)) for it, pr in zip(items, preds))
        bc = sum(base_by_id.get(it["id"], 0) for it in items)
        n = len(items)
        deltas[cat] = 100 * (c - bc) / n
        lines.append(f"{cat}: base {bc}/{n} ({100*bc/n:.0f}%) -> {args.label} {c}/{n} "
                     f"({100*c/n:.0f}%)  delta {100*(c-bc)/n:+.0f}pp")
        print(lines[-1], flush=True)

    dj = D.load_category("disjunctive", limit=args.n, seed=999, difficulty="standard")
    preds = batch_gen(model, tok, [build_messages(it, "symbolic") for it in dj],
                      1024, bs=args.bs)
    dc = sum(int(score_item(it, pr)) for it, pr in zip(dj, preds))
    lines.append(f"disjunctive: base {len(dj)}/{len(dj)} (100%) -> {args.label} {dc}/{len(dj)} "
                 f"({100*dc/len(dj):.0f}%)")
    print(lines[-1], flush=True)

    bleed = [c for c in ("bbh", "mmlu_pro") if deltas.get(c, 0) < -10]
    gain = [c for c in ("math_bench", "code_creation") if deltas.get(c, 0) > 3]
    lines.append("")
    lines.append(f"BLEED check (BBH/MMLU-Pro drop >10pp): {'YES -> ' + ', '.join(bleed) if bleed else 'no significant bleed'}")
    lines.append(f"GAIN check (MATH/code up >3pp): {', '.join(gain) if gain else 'no clear gain yet'}")
    lines.append(f"Skill (disjunctive): {100*dc/len(dj):.0f}% {'(retained)' if dc/len(dj) >= 0.8 else '(DEGRADED)'}")
    print("\n".join(lines[-3:]), flush=True)
    with open(args.verdict, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()