"""Completion check for watchdog_smollm3_eval.ps1: OK when all four SmolLM3
eval result files have their full record counts, else MORE."""
import os

r = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def c(f):
    p = os.path.join(r, f)
    if not os.path.exists(p):
        return 0
    return sum(1 for l in open(p, encoding="utf-8") if l.strip())


ok = (c("smollm3_base_big.jsonl") >= 250 and c("smollm3_base_disj.jsonl") >= 50
      and c("smollm3_adapter_big.jsonl") >= 250
      and c("smollm3_adapter_disj.jsonl") >= 50)
print("OK" if ok else "MORE")