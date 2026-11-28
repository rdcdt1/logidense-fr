"""Transpile rlvr_tasks.jsonl to native-vocab notation + verify reward equivalence.

  python build_native_tasks.py            # write data/rlvr_tasks_native.jsonl
  python build_native_tasks.py --check    # + grade all 2000 golds both ways

The decisive invariant: score_native(prompt, to_ascii(gold), task) must equal
score_completion(prompt, gold, task) on EVERY task — the native experiment then
trains on ASCII while reusing the fully verified Z3/AST/frozenset reward.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from native_symbolic import SYS_MODE2_NATIVE, to_ascii, to_meta
from reward_symbolic import score_completion

# Strict invariant: verification/answer/penalty signals identical. Reward may
# differ by <=0.002 (compactness len_units counts literal parens differently
# than meta open/close tokens — cosmetic, far below r_win/r_lose granularity).
KEYS = ("process_score", "ans_correct", "ans_consistent", "format_score",
        "hallucination_penalty", "spam_penalty", "bypass_penalty")
REWARD_TOL = 0.002


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "rlvr_tasks_native.jsonl"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8")]
    out = []
    for t in tasks:
        n = dict(t)
        n["gold_trace"] = to_ascii(t["gold_trace"])
        # Transpile the Mode-2 instruction too, so the trigger prompt and the
        # native target use the SAME notation (was: meta-token syntax instructing
        # an ASCII target — inconsistent for the native tokenizer).
        n["messages_mode2"] = [
            {"role": "system", "content": SYS_MODE2_NATIVE},
            {"role": "user", "content": to_ascii(t["messages_mode2"][-1]["content"])},
        ]
        n["prompt_mode2"] = to_ascii(t.get("prompt_mode2", t["messages_mode2"][-1]["content"]))
        out.append(n)
    with open(args.out, "w", encoding="utf-8") as f:
        for n in out:
            f.write(json.dumps(n, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} native tasks -> {args.out}", flush=True)

    if not args.check:
        return
    bad, nonidentity = [], 0
    for t, n in zip(tasks, out):
        if to_meta(n["gold_trace"]) != t["gold_trace"]:
            nonidentity += 1
        a = score_completion(t["prompt"], t["gold_trace"], t)
        b = score_completion(t["prompt"], to_meta(n["gold_trace"]), t)
        diff = {k: (a[k], b[k]) for k in KEYS if a[k] != b[k]}
        if abs(a["reward"] - b["reward"]) > REWARD_TOL:
            diff["reward"] = (a["reward"], b["reward"])
        if diff:
            bad.append({"id": t["id"], "family": t["family"], "diff": diff,
                        "orig": t["gold_trace"][:300], "rt": to_meta(n["gold_trace"])[:300]})
    print(f"round-trip string non-identity (functional if reward equal): {nonidentity}/{len(tasks)}")
    print(f"REWARD EQUIVALENCE: {len(tasks) - len(bad)}/{len(tasks)} identical", flush=True)
    if bad:
        with open(os.path.join(ROOT, "results", "native_equivalence_failures.json"), "w",
                  encoding="utf-8") as f:
            json.dump(bad[:50], f, ensure_ascii=False, indent=1)
        for b in bad[:10]:
            print("MISMATCH", b["id"], b["family"], b["diff"])
        raise SystemExit(1)
    print("all gold rewards identical under native round-trip OK", flush=True)


if __name__ == "__main__":
    main()
