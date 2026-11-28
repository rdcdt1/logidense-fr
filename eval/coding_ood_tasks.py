"""New verified reasoning families: coding-reasoning + harder OOD logic.

  * code_exec   — predict a small Python program's output; gold trace is a compact
                  symbolic-execution log; verified by actually running the program.
  * conjunctive — Every a is b AND c; b->d; c->e; is every a both d and target?
                  Harder case-analysis structure; verified with Z3.

Both follow the diverse_tasks make/gold/verify pattern and emit compact symbolic
traces (the format that transfers). Disjunctive stays the held-out OOD probe.
"""
from __future__ import annotations

import random
import re

from .diverse_tasks import _cterm

SYS = "You are a careful, precise reasoning assistant."


# --------------------------------------------------------------------------- #
# Safe program execution (restricted builtins; template-generated code only)
# --------------------------------------------------------------------------- #
def run_program(code: str) -> str:
    out = []

    def pr(*a):
        out.append(" ".join(str(x) for x in a))

    env = {"__builtins__": {"range": range, "print": pr, "len": len, "int": int,
                            "max": max, "min": min, "abs": abs, "sum": sum}}
    exec(compile(code, "<prog>", "exec"), env)  # noqa: S102 - restricted, generated
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# code_exec — execution prediction
# --------------------------------------------------------------------------- #
def _ce_linear(rng):
    a = rng.randint(2, 9)
    b = rng.randint(2, 6)
    c = rng.randint(1, 9)
    d = rng.randint(1, 9)
    v2 = a * b + c
    v3 = v2 - d
    prog = f"a = {a}\nb = a * {b} + {c}\nc = b - {d}\nprint(c)"
    trace = (f"a = {a}\nb = a * {b} + {c} = {v2}\n"
             f"c = b - {d} = {v3}\nAnswer: {v3}")
    return prog, trace, v3


def _ce_loop(rng):
    n = rng.randint(3, 6)
    prog = f"s = 0\nfor i in range({n}):\n    s = s + i\nprint(s)"
    lines = ["s = 0"]
    s = 0
    for i in range(n):
        s = s + i
        lines.append(f"i={i}: s = s + {i} = {s}")
    trace = "\n".join(lines) + f"\nAnswer: {s}"
    return prog, trace, s


def _ce_cond(rng):
    x = rng.randint(1, 20)
    y = rng.randint(1, 20)
    while y == x:
        y = rng.randint(1, 20)
    m = max(x, y)
    cond = "true" if x > y else "false"
    prog = f"x = {x}\ny = {y}\nif x > y:\n    m = x\nelse:\n    m = y\nprint(m)"
    trace = f"x = {x}\ny = {y}\nx > y is {cond} -> m = {m}\nAnswer: {m}"
    return prog, trace, m


_CE_TEMPLATES = [_ce_linear, _ce_loop, _ce_cond]

CODE_EXEC_PROMPT = (
    "What does this Python program print? Track the variables in compact form, "
    "one step per line as 'name = expression = value'. No prose. End with "
    "'Answer: <output>'.\n\nProgram:\n{program}\n\nCompact trace:"
)


def make_code_exec(n=400, seed=0):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        prog, trace, gold = rng.choice(_CE_TEMPLATES)(rng)
        items.append({
            "id": f"codeexec-{seed}-{i}", "category": "code_exec",
            "program": prog, "question": prog, "gold": str(gold), "trace": trace,
            "meta": {"source": "synthetic-code-exec"},
        })
    return items


def verify_code_exec(item, pred) -> bool:
    if not pred:
        return False
    try:
        true_out = run_program(item["program"]).strip()
    except Exception:
        return False
    am = None
    for am in re.finditer(r"answer\s*[:=]\s*(-?\d+)", pred, re.IGNORECASE):
        pass
    if not am:
        return False
    return am.group(1).strip() == true_out


# --------------------------------------------------------------------------- #
# conjunctive — harder OOD logic (Z3-verified)
# --------------------------------------------------------------------------- #
def _z3_conj(a, b, c, d, e, target):
    import z3
    U = z3.DeclareSort("U")
    P = {t: z3.Function(t, U, z3.BoolSort()) for t in [a, b, c, d, e, target]}
    s = z3.Solver()
    x = z3.Const("x1", U)
    s.add(z3.ForAll([x], z3.Implies(P[a](x), z3.And(P[b](x), P[c](x)))))
    s.add(z3.ForAll([x], z3.Implies(P[b](x), P[d](x))))
    s.add(z3.ForAll([x], z3.Implies(P[c](x), P[e](x))))
    x = z3.Const("xq", U)
    s.add(z3.Exists([x], z3.And(P[a](x),
                                z3.Not(z3.And(P[d](x), P[target](x))))))
    return s.check() == z3.unsat


def make_conjunctive(n=400, seed=0):
    rng = random.Random(seed)
    items = []
    counter = 0
    i = 0
    while len(items) < n:
        ts = []
        for _ in range(5):
            counter += 1
            ts.append(_cterm(rng, counter))
        a, b, c, d, e = ts
        positive = rng.random() < 0.5
        counter += 1
        f = _cterm(rng, counter)
        target = e if positive else f
        question = (f"Facts: Every {a} is a {b} and a {c}. Every {b} is a {d}. "
                    f"Every {c} is a {e}.\nQuestion: Is every {a} both a {d} "
                    f"and a {target}?")
        entailed = _z3_conj(a, b, c, d, e, target)
        gold = "A" if entailed else "B"
        items.append({
            "id": f"conj-{seed}-{i}", "category": "conjunctive",
            "question": question, "choices": ["Yes", "No"], "valid": "AB",
            "gold": gold,
            "meta": {"source": "synthetic-conjunctive", "positive": positive,
                     "a": a, "b": b, "c": c, "d": d, "e": e, "target": target},
        })
        i += 1
    return items


def gold_conjunctive_trace(item):
    m = item["meta"]
    a, b, c, d, e, target = m["a"], m["b"], m["c"], m["d"], m["e"], m["target"]
    body = f"{a} -> {b} ∧ {c}\n{b} -> {d}\n{c} -> {e}\n"
    if item["gold"] == "A":
        return body + f"{a} -> {d} ∧ {e}\nAnswer: A"
    return body + f"{a} -> {d} ∧ {e}, not {target}\nAnswer: B"


def verify_conjunctive(item, pred) -> bool:
    if not pred:
        return False
    m = item["meta"]
    am = re.search(r"answer\s*[:=]\s*([AB])", pred, re.IGNORECASE)
    if not am:
        return False
    # premises must be the real given facts (faithfulness)
    for need in [f"{m['b']} -> {m['d']}", f"{m['c']} -> {m['e']}"]:
        if need not in pred:
            return False
    entailed = _z3_conj(m["a"], m["b"], m["c"], m["d"], m["e"], m["target"])
    correct = "A" if entailed else "B"
    return am.group(1).upper() == correct


CONJ_PROMPT = (
    "{q}\n\nSolve by case analysis on the conjunction. Output ONLY the compact "
    "chain, one implication per line as 'a -> b' (use '∧' for 'and'). No prose. "
    "End with 'Answer: A' for Yes or 'Answer: B' for No."
)


# --------------------------------------------------------------------------- #
# Combined verified SFT dataset
# --------------------------------------------------------------------------- #
def make_coding_ood_dataset(n_per_family=400, seed=0):
    examples = []
    for it in make_code_exec(n_per_family, seed):
        if verify_code_exec(it, it["trace"]):
            examples.append({
                "id": it["id"],
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": CODE_EXEC_PROMPT.format(program=it["program"])},
                    {"role": "assistant", "content": it["trace"]},
                ],
                "meta": {**it["meta"], "family": "code_exec"},
            })
    for it in make_conjunctive(n_per_family, seed):
        trace = gold_conjunctive_trace(it)
        if verify_conjunctive(it, trace):
            examples.append({
                "id": it["id"],
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": CONJ_PROMPT.format(q=it["question"])},
                    {"role": "assistant", "content": trace},
                ],
                "meta": {**it["meta"], "family": "conjunctive"},
            })
    return examples
