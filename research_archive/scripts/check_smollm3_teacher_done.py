"""Completion check for the teacher-adapter eval: OK when both files complete."""
import os

r = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def c(f):
    p = os.path.join(r, f)
    if not os.path.exists(p):
        return 0
    return sum(1 for l in open(p, encoding="utf-8") if l.strip())


print("OK" if c("smollm3_teacher_big.jsonl") >= 250
      and c("smollm3_teacher_disj.jsonl") >= 50 else "MORE")