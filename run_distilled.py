"""Unattended forgetting-fix pipeline: continue diverse_5fam on the high-replay
distilled mix (low LR), then eval-gate on BBH/MATH (CoT) + disjunctive (symbolic).

diverse_5fam is loaded as a trainable resume base and saved to a NEW adapter
(adapters/distilled_resume); the original deliverable is never modified.
"""
import collections
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def log(m):
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)


def run(cmd, name):
    log("launch " + name)
    rc = subprocess.call(cmd, cwd=ROOT)
    log(f"{name} exit={rc}")
    return rc


def summary():
    for f in ["results/distilled_gate.jsonl", "results/distilled_ood.jsonl"]:
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            continue
        by = collections.defaultdict(lambda: [0, 0])
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                by[r["category"]][0] += r["correct"]
                by[r["category"]][1] += 1
        for c, (k, t) in by.items():
            log(f"GATE {c}: {k}/{t} = {100 * k / t:.1f}%")


def main():
    log("=== distilled forgetting-fix pipeline started ===")
    rc = run([PY, "-u", "-m", "eval.train_sft",
              "--data", "data/distilled_mix.jsonl",
              "--out", "adapters/distilled_resume",
              "--resume-adapter", "adapters/diverse_5fam",
              "--epochs", "1", "--lr", "5e-5", "--max-len", "2048"],
             "train distilled_resume (lr 5e-5, 1 epoch)")
    if rc != 0:
        log("train failed; aborting")
        sys.exit(rc)
    run([PY, "-u", "-m", "eval.run_eval", "--backend", "hf", "--model", MODEL,
         "--adapter", "adapters/distilled_resume", "--quant", "4bit",
         "--max-memory", "7GiB", "--categories", "bbh,math_bench",
         "--limit", "40", "--modes", "cot", "--seed", "999",
         "--max-new-tokens", "768", "--keep-awake", "--batch-size", "8",
         "--out", "results/distilled_gate.jsonl"], "gate BBH+MATH (cot)")
    run([PY, "-u", "-m", "eval.run_eval", "--backend", "hf", "--model", MODEL,
         "--adapter", "adapters/distilled_resume", "--quant", "4bit",
         "--max-memory", "7GiB", "--categories", "disjunctive",
         "--limit", "40", "--modes", "symbolic", "--seed", "999",
         "--keep-awake", "--batch-size", "8",
         "--out", "results/distilled_ood.jsonl"], "gate disjunctive OOD")
    summary()
    log("=== distilled forgetting-fix pipeline done ===")


if __name__ == "__main__":
    main()
