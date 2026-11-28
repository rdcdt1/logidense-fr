"""Distill authentic math prose solutions into compact verified step traces.

Format-alignment fix for catastrophic forgetting: rewrite each worked prose
solution into the compact symbolic step style (one inference per line), then
KEEP it only if the final answer matches the official key. The resulting SFT
pairs are problem -> compact trace, matching the reasoning skill's format so
authentic knowledge can be added without the prose-format conflict.

Mirrors science_rft.py answer-verified generation. Numeric-answer items only
(robust verification). Output: data/distilled_math.jsonl + manifest.

Usage: python distill_math.py --n 400
"""
import argparse
import json
import os
import re
from collections import Counter

from eval.backends import HFBackend

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
REL_TOL = 0.02
SYS = "You are a careful, precise reasoning assistant."
TRAIN_SUFFIX = ("\n\nReason in compact steps, one inference per line, citing "
                "premises. No prose. End with 'Answer: <value>'.")
PROMPT = (
    "Rewrite the worked solution below as a COMPACT chain of inference steps.\n"
    "Rules: output ONLY the steps, one per line; each line a single equation or "
    "deduction; no prose or explanations; keep the key equations; be brief.\n"
    "End with a line 'Answer: <value>'.\n\n"
    "Problem: {problem}\n\nWorked solution:\n{solution}\n\nCompact steps:"
)


def first_num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group(0)) if m else None


def is_numeric_answer(a):
    return re.match(r"^\s*[\(\$]*\s*-?\d", str(a)) is not None


def stated_answer(text):
    m = None
    for m in re.finditer(r"Answer:\s*(.+)", text):
        pass
    if m:
        return first_num(m.group(1))
    return None


def close(a, b):
    if a is None or b is None:
        return False
    return abs(a - b) <= max(REL_TOL * abs(b), 0.01)


def split_item(it):
    user = it["messages"][1]["content"]
    asst = it["messages"][2]["content"]
    problem = user.split("\n\nThink step by step")[0].strip()
    m = re.search(r"\\boxed\{(.+)\}\s*$", asst, re.S)
    answer = m.group(1).strip() if m else None
    solution = asst[:m.start()].strip() if m else asst.strip()
    return problem, solution, answer


def compact_ok(out, solution):
    return (len(out) >= 40 and out.count("\n") >= 2
            and len(out) < 0.7 * max(len(solution), 1)
            and stated_answer(out) is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", default=os.path.join(DATA, "distilled_math.jsonl"))
    args = ap.parse_args()

    items = [json.loads(l) for l in
             open(os.path.join(DATA, "authentic_math.jsonl"), encoding="utf-8")
             if l.strip()]
    cand = []
    for it in items:
        problem, solution, answer = split_item(it)
        if answer is None or not is_numeric_answer(answer):
            continue
        gold = first_num(answer)
        if gold is None or not (80 <= len(solution) <= 4000):
            continue
        cand.append({"it": it, "problem": problem, "solution": solution,
                     "answer": answer, "gold": gold})
    print(f"numeric-answer candidates: {len(cand)}/{len(items)}", flush=True)
    cand = cand[:args.n]
    print(f"medium batch: {len(cand)}", flush=True)

    be = HFBackend("Qwen/Qwen3-4B-Instruct-2507", quant="4bit",
                   max_memory={0: "7GiB"})
    kept = []
    stats = Counter()
    comp = []
    for i in range(0, len(cand), args.batch):
        chunk = cand[i:i + args.batch]
        msgs = [[{"role": "system", "content": SYS},
                 {"role": "user", "content": PROMPT.format(
                     problem=c["problem"], solution=c["solution"])}]
                for c in chunk]
        try:
            outs = be.batch_generate(msgs, max_new_tokens=args.max_new_tokens,
                                     temperature=0.0)
        except Exception as e:
            print("batch err", repr(e)[:120], flush=True)
            stats["batch_err"] += len(chunk)
            continue
        for c, out in zip(chunk, outs):
            out = out.strip()
            pred = stated_answer(out)
            if not close(pred, c["gold"]):
                stats["answer_mismatch"] += 1
                continue
            if not compact_ok(out, c["solution"]):
                stats["not_compact"] += 1
                continue
            it = c["it"]
            kept.append({
                "id": it["id"] + "-dist", "category": "distilled_math",
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": c["problem"] + TRAIN_SUFFIX},
                    {"role": "assistant", "content": out},
                ],
                "meta": {"source": it["meta"].get("source"),
                         "problem_type": it["meta"].get("problem_type"),
                         "domain": "math", "gold": c["answer"],
                         "verified_pred": pred, "origin": "distilled"},
            })
            comp.append((len(c["solution"]), len(out)))
            stats["kept"] += 1
        print(f"{min(i+args.batch,len(cand))}/{len(cand)} done, "
              f"kept={len(kept)}", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    manifest = {"candidates": len(cand), "kept": len(kept),
                "stats": dict(stats),
                "avg_solution_chars": round(sum(a for a, _ in comp) / max(1, len(comp))),
                "avg_compact_chars": round(sum(b for _, b in comp) / max(1, len(comp)))}
    with open(args.out + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("saved", args.out, len(kept), flush=True)
    print("manifest", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
