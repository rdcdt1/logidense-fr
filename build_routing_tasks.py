"""Build negative-routing NL tasks (SciQ + OpenBookQA) — teach when NOT to symbolize.

These are non-symbolic science knowledge MC questions. Trained with an INVERTED
channel reward (reward correct NL answer, penalize any meta-token use), they give
the MLP-LoRA a crisp routing boundary: formal multi-hop -> symbolic; factual MC -> NL.
Contamination-guarded against the eval benchmark fingerprints.

  python build_routing_tasks.py
"""
import ast
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from eval.datasets import _fetch_rows
from build_mode1_traces import fingerprint_set, is_contaminated
from build_rlvr_tasks import SYS_MODE1


def mc_prompt(q, options):
    letters = "ABCD"
    opts = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(options))
    return f"{q}\n{opts}\nAnswer with the option letter in parentheses, e.g. (A)."


def make_task(tid, source, q, options, gold):
    p = mc_prompt(q, options)
    return {"id": tid, "family": "routing", "source": source, "prompt": p,
            "gold": gold, "answer_type": "choice", "valid_choices": "ABCD",
            "messages": [{"role": "system", "content": SYS_MODE1},
                         {"role": "user", "content": p}],
            "target": f"Answer: ({gold})"}


def main():
    rng = random.Random(999)
    fps = fingerprint_set()
    tasks = []
    sciq = _fetch_rows("allenai/sciq", "default", "train", 1500)
    for i, r in enumerate(sciq):
        opts = [r.get("correct_answer"), r.get("distractor1"),
                r.get("distractor2"), r.get("distractor3")]
        if any(not o for o in opts) or not r.get("question"):
            continue
        if is_contaminated(r["question"], fps):
            continue
        order = list(range(4))
        rng.shuffle(order)
        shuffled = [opts[j] for j in order]
        gold = "ABCD"[order.index(0)]
        tasks.append(make_task(f"sciq-{i}", "sciq", r["question"], shuffled, gold))
    obqa = _fetch_rows("allenai/openbookqa", "main", "train", 600)
    for i, r in enumerate(obqa):
        ch = ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else r["choices"]
        texts, labels = ch.get("text", []), ch.get("label", [])
        if len(texts) != 4 or not r.get("question_stem"):
            continue
        if is_contaminated(r["question_stem"], fps):
            continue
        gold = r.get("answerKey")
        order = list(range(4))
        rng.shuffle(order)
        shuffled = [texts[j] for j in order]
        newlabels = [labels[j] for j in order]
        if gold not in newlabels:
            continue
        goldnew = "ABCD"[newlabels.index(gold)]
        tasks.append(make_task(f"obqa-{i}", "openbookqa", r["question_stem"], shuffled, goldnew))
    rng.shuffle(tasks)
    out = os.path.join(ROOT, "data", "routing_tasks.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"routing tasks: {len(tasks)} -> {out}", flush=True)
    print("sources:", {s: sum(1 for t in tasks if t["source"] == s)
                       for s in ("sciq", "openbookqa")}, flush=True)


if __name__ == "__main__":
    main()
