"""Completion check for watchdog_wsl_eval.ps1: prints OK when all four
Qwen3.5 eval result files have their full record counts, else MORE."""
import os

r = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def c(f):
    p = os.path.join(r, f)
    if not os.path.exists(p):
        return 0
    return sum(1 for l in open(p, encoding="utf-8") if l.strip())


ok = (c("qwen35_base_big.jsonl") >= 250 and c("qwen35_base_disj.jsonl") >= 50
      and c("qwen35_adapter_big.jsonl") >= 250
      and c("qwen35_adapter_disj.jsonl") >= 50)
print("OK" if ok else "MORE")