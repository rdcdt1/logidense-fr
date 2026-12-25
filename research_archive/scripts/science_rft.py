"""Answer-verified science reasoning traces (authentic TOFI physics).

Generate a step-by-step solution with the base model, then KEEP it only if the
final numeric answer matches the official answer key (relative tolerance). This
turns authentic exam problems + official answers into verified reasoning traces
without fabricating unverified solutions. Output: data/authentic_science.jsonl
"""
import json
import os
import re

from eval.backends import HFBackend

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
REL_TOL = 0.02
BATCH = 8
SYS = "You are a careful, precise reasoning assistant."
SUFFIX = ("\n\nThink step by step, then give the final numeric answer after "
          "'Answer:'.")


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


def main():
    items = [json.loads(l) for l in
             open(os.path.join(DATA, "tofi_physics.jsonl"), encoding="utf-8")]
    cand = [it for it in items if is_numeric_answer(it["answer"])]
    for it in cand:
        it["gold_num"] = first_num(it["answer"])
    cand = [it for it in cand if it["gold_num"] is not None]
    print(f"numeric-answer candidates: {len(cand)}/{len(items)}")

    be = HFBackend("Qwen/Qwen3-4B-Instruct-2507", quant="4bit",
                   max_memory={0: "7GiB"})
    kept = []
    for i in range(0, len(cand), BATCH):
        chunk = cand[i:i + BATCH]
        msgs = [[{"role": "system", "content": SYS},
                 {"role": "user", "content": it["question"] + SUFFIX}]
                for it in chunk]
        try:
            outs = be.batch_generate(msgs, max_new_tokens=640, temperature=0.0)
        except Exception as e:
            print("batch err", repr(e)[:120])
            continue
        for it, out in zip(chunk, outs):
            pred = stated_answer(out)
            if close(pred, it["gold_num"]) and len(out) >= 120:
                kept.append({
                    "id": it["id"], "category": "authentic_science",
                    "messages": [
                        {"role": "system", "content": SYS},
                        {"role": "user", "content": it["question"] + SUFFIX},
                        {"role": "assistant", "content": out.strip()},
                    ],
                    "meta": {"source": "tofi-physics", "domain": "physics",
                             "gold": it["answer"], "verified_pred": pred,
                             "difficulty": it.get("difficulty")},
                })
        print(f"{min(i+BATCH,len(cand))}/{len(cand)} done, verified kept={len(kept)}",
              flush=True)

    path = os.path.join(DATA, "authentic_science.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("saved", path, len(kept))


if __name__ == "__main__":
    main()
