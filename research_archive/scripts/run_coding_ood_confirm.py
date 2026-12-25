"""Full n=150 confirmation of coding_ood_resume (no training).

Replicates the big-CoT paired benchmark (bbh/mmlu_pro/math_bench/code_creation/arc)
plus coding breadth (comprehension/debug) and held-out disjunctive OOD, all at
n=150 seed=999, to confirm the n=40 gate with proper large-sample statistics.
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
ADAPTER = "adapters/coding_ood_resume"


def log(m):
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)


def run(cmd, name):
    log("launch " + name)
    rc = subprocess.call(cmd, cwd=ROOT)
    log(f"{name} exit={rc}")
    return rc


def base_eval(categories, modes, out, limit=150):
    return [PY, "-u", "-m", "eval.run_eval", "--backend", "hf", "--model", MODEL,
            "--adapter", ADAPTER, "--quant", "4bit", "--max-memory", "7GiB",
            "--categories", categories, "--limit", str(limit), "--modes", modes,
            "--seed", "999", "--max-new-tokens", "768", "--keep-awake",
            "--batch-size", "8", "--out", out]


def summary():
    for f in ["results/coding_ood_big.jsonl", "results/coding_ood_code150.jsonl",
              "results/coding_ood_disj150.jsonl"]:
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
            log(f"n150 {c}: {k}/{t} = {100 * k / t:.1f}%")


def main():
    log("=== coding_ood_resume n=150 confirmation started ===")
    run(base_eval("bbh,mmlu_pro,math_bench,code_creation,arc", "cot",
                  "results/coding_ood_big.jsonl"), "big-CoT paired (5 benchmarks)")
    run(base_eval("code_comprehension,code_debug", "cot",
                  "results/coding_ood_code150.jsonl"), "coding breadth")
    run(base_eval("disjunctive", "symbolic",
                  "results/coding_ood_disj150.jsonl"), "disjunctive OOD")
    summary()
    log("=== coding_ood_resume n=150 confirmation done ===")


if __name__ == "__main__":
    main()
