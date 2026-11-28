"""Diverse verified-trace generators for the multi-domain SFT/RFT mix.

Task families (all with solver/computation-verified gold traces):
  * MC-endpoint logic  (reuse datasets.make_logic_mc + symbolic.gold_forward_chain)
  * binary yes/no logic (forward chain; reachability decides Yes/No)
  * multi-step arithmetic (word problems; each trace step re-evaluated exactly)

Every gold trace is verified before inclusion, so the mix teaches faithful,
correct reasoning across formats rather than a single task.
"""
from __future__ import annotations

import random
import re

from .datasets import make_logic, make_logic_mc
from .prompts import build_messages
from .symbolic import (
    gold_forward_chain,
    parse_logic,
    parse_logic_mc,
    parse_symbolic_chain,
    verify_symbolic_chain,
)

_ARITH_LINE = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*=\s*(-?\d+\.?\d*)\s*$")
_ARITH_ANS = re.compile(r"answer\s*[:=]\s*(-?\d+\.?\d*)", re.IGNORECASE)


def _arith_eval(expr: str, env: dict):
    # Restricted to arithmetic over already-defined integer variables.
    code = compile(expr, "<arith>", "eval")
    return eval(code, {"__builtins__": {}}, dict(env))  # noqa: S307 - restricted


# --------------------------------------------------------------------------- #
# Multi-step arithmetic
# --------------------------------------------------------------------------- #
def _t_shopping(rng):
    n, p = rng.randint(2, 9), rng.randint(2, 12)
    d = rng.randint(2, 5)
    sub = n * p
    disc = sub // d
    total = sub - disc
    q = (f"A shop sells {n} items at ${p} each. A discount removes 1/{d} of the "
         f"subtotal. What is the final total in dollars?")
    steps = [("subtotal", f"{n} * {p}", sub),
             ("discount", f"{sub} // {d}", disc),
             ("total", f"{sub} - {disc}", total)]
    return q, steps, total


def _t_distance(rng):
    s1, t1 = rng.randint(20, 80), rng.randint(2, 6)
    s2, t2 = rng.randint(20, 80), rng.randint(2, 6)
    d1, d2 = s1 * t1, s2 * t2
    total = d1 + d2
    q = (f"A car travels at {s1} km/h for {t1} hours, then at {s2} km/h for "
         f"{t2} hours. What is the total distance in km?")
    steps = [("leg1", f"{s1} * {t1}", d1),
             ("leg2", f"{s2} * {t2}", d2),
             ("total", f"{d1} + {d2}", total)]
    return q, steps, total


def _t_rectangle(rng):
    w = rng.randint(3, 15)
    l = w + rng.randint(2, 10)
    per = 2 * (l + w)
    area = l * w
    q = (f"A rectangle has width {w} and length {l}. What is its area?")
    steps = [("perimeter", f"2 * ({l} + {w})", per),
             ("area", f"{l} * {w}", area)]
    return q, steps, area


def _t_age(rng):
    child = rng.randint(4, 15)
    mult = rng.randint(2, 5)
    parent = child * mult
    years = rng.randint(2, 8)
    future = parent + years
    q = (f"A parent is {mult} times as old as their child, who is {child}. "
         f"How old will the parent be in {years} years?")
    steps = [("parent_now", f"{child} * {mult}", parent),
             ("parent_future", f"{parent} + {years}", future)]
    return q, steps, future


_ARITH_TEMPLATES = [_t_shopping, _t_distance, _t_rectangle, _t_age]


def make_arithmetic(n=120, seed=0):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        q, steps, gold = rng.choice(_ARITH_TEMPLATES)(rng)
        trace = "\n".join(f"{lab} = {expr} = {val}" for lab, expr, val in steps)
        trace += f"\nAnswer: {gold}"
        items.append({
            "id": f"arith-{seed}-{i}",
            "category": "arith",
            "question": q,
            "gold": gold,
            "trace": trace,
            "meta": {"source": "synthetic-arith"},
        })
    return items


def verify_arithmetic_trace(pred: str, gold) -> bool:
    if not pred:
        return False
    env = {}
    for line in pred.splitlines():
        m = _ARITH_LINE.match(line)
        if m:
            lab, expr, val = m.group(1), m.group(2), float(m.group(3))
            try:
                got = _arith_eval(expr, env)
            except Exception:
                return False
            if abs(got - val) > 1e-6:
                return False
            env[lab] = got
    am = _ARITH_ANS.search(pred)
    if not am:
        return False
    try:
        return abs(float(am.group(1)) - float(gold)) < 1e-6
    except (TypeError, ValueError):
        return False


ARITH_PROMPT = (
    "{q}\n\nSolve with a short symbolic computation. One assignment per line as "
    "'name = expression = value', using only +, -, *, // and numbers. No prose. "
    "End with 'Answer: <number>'.\n\n"
    "Example:\n"
    "A box has 3 rows of 4 apples. 2 apples are eaten. How many remain?\n"
    "total = 3 * 4 = 12\n"
    "left = 12 - 2 = 10\n"
    "Answer: 10\n\n"
    "Now solve the given problem in the same compact format."
)


# --------------------------------------------------------------------------- #
# Binary yes/no logic
# --------------------------------------------------------------------------- #
def _reachable(pairs, start):
    adj = {}
    for a, b in pairs:
        adj.setdefault(a, []).append(b)
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def gold_binary_trace(item):
    facts, query = parse_logic(item["question"])
    if query is None:
        return None
    start, target = query
    pairs = facts
    chain = gold_forward_chain(pairs, start, target)
    if chain is None:
        # negative: show the reachable chain from start (may be short), answer No
        chain = []
        body = ""
    else:
        body = "\n".join(f"{a} -> {b}" for a, b in chain) + "\n"
    ans = "A" if chain else "B"
    return (body + f"Answer: {ans}") if body else f"Answer: {ans}"


def verify_binary_trace(item, pred) -> bool:
    facts, query = parse_logic(item["question"])
    if query is None or not pred:
        return False
    start, target = query
    steps, ans = parse_symbolic_chain(pred)
    if ans not in ("A", "B"):
        return False
    fact_set = set(facts)
    for (a, b) in steps:
        if (a, b) not in fact_set:
            return False
    if steps:
        if steps[0][0] != start:
            return False
        for i in range(1, len(steps)):
            if steps[i][0] != steps[i - 1][1]:
                return False
    reachable = _reachable(facts, start)
    correct = "A" if target in reachable else "B"
    return ans == correct


# --------------------------------------------------------------------------- #
# Comparative / transitive reasoning  (a > b > c)
# --------------------------------------------------------------------------- #
_CMP_FACT = re.compile(r"(\w+) is greater than (\w+)\.")
_CMP_QUERY = re.compile(r"Is (\w+) greater than (\w+)\?")
_SYLL2 = ["ka", "zo", "mi", "tu", "bel", "nor", "sha", "vi", "dro", "len", "qu", "fa"]


def _cterm(rng, n):
    return rng.choice(_SYLL2) + rng.choice(_SYLL2) + "us" + str(n)


def make_comparative(n=120, seed=0, max_depth=8, distractors=4):
    rng = random.Random(seed)
    items = []
    counter = 0
    i = 0
    while len(items) < n:
        depth = rng.randint(max(2, max_depth // 2), max_depth)
        terms = []
        for _ in range(depth + 1):
            counter += 1
            terms.append(_cterm(rng, counter))
        facts = [(terms[j], terms[j + 1]) for j in range(depth)]
        for _ in range(distractors):
            counter += 1
            a = _cterm(rng, counter)
            counter += 1
            b = _cterm(rng, counter)
            facts.append((a, b))
        rng.shuffle(facts)
        positive = rng.random() < 0.5
        start = terms[0]
        if positive:
            target = terms[-1]
            gold = "A"
        else:
            counter += 1
            target = _cterm(rng, counter)
            gold = "B"
        facts_str = " ".join(f"{a} is greater than {b}." for a, b in facts)
        question = f"Facts: {facts_str}\nQuestion: Is {start} greater than {target}?"
        items.append({
            "id": f"comp-{seed}-{i}", "category": "comparative",
            "question": question, "choices": ["Yes", "No"], "valid": "AB", "gold": gold,
            "meta": {"source": "synthetic-comparative", "depth": depth, "positive": positive},
        })
        i += 1
    return items


def gold_comparative_trace(item):
    facts = _CMP_FACT.findall(item["question"])
    m = _CMP_QUERY.search(item["question"])
    start, target = m.group(1), m.group(2)
    path = gold_forward_chain(facts, start, target)
    if path:
        return "\n".join(f"{a} > {b}" for a, b in path) + "\nAnswer: A"
    return "Answer: B"


def verify_comparative(item, pred):
    if not pred:
        return False
    facts = _CMP_FACT.findall(item["question"])
    m = _CMP_QUERY.search(item["question"])
    start, target = m.group(1), m.group(2)
    steps = re.findall(r"(\w+)\s*>\s*(\w+)", pred)
    am = re.search(r"answer\s*[:=]\s*([AB])", pred, re.IGNORECASE)
    if not am:
        return False
    ans = am.group(1).upper()
    fact_set = set(facts)
    for (a, b) in steps:
        if (a, b) not in fact_set:
            return False
    if steps:
        if steps[0][0] != start:
            return False
        for i in range(1, len(steps)):
            if steps[i][0] != steps[i - 1][1]:
                return False
    reachable = _reachable(facts, start)
    correct = "A" if target in reachable else "B"
    return ans == correct


# --------------------------------------------------------------------------- #
# Negation logic  (Every a is b ... No mid is target  =>  No a is target)
# --------------------------------------------------------------------------- #
def make_negation(n=120, seed=0, max_depth=6, distractors=3):
    rng = random.Random(seed)
    items = []
    counter = 0
    i = 0
    while len(items) < n:
        depth = rng.randint(max(2, max_depth // 2), max_depth)
        terms = []
        for _ in range(depth + 1):
            counter += 1
            terms.append(_cterm(rng, counter))
        pos_facts = [(terms[j], terms[j + 1]) for j in range(depth)]
        mid = terms[-1]
        counter += 1
        target = _cterm(rng, counter)
        dist = []
        for _ in range(distractors):
            counter += 1
            a = _cterm(rng, counter)
            counter += 1
            b = _cterm(rng, counter)
            dist.append((a, b))
        rng.shuffle(pos_facts)
        pos_str = " ".join(f"Every {a} is a {b}." for a, b in pos_facts)
        dist_str = " ".join(f"Every {a} is a {b}." for a, b in dist)
        question = (f"Facts: {pos_str} No {mid} is a {target}. {dist_str}\n"
                    f"Question: Is every {terms[0]} a {target}?")
        items.append({
            "id": f"neg-{seed}-{i}", "category": "negation",
            "question": question, "choices": ["Yes", "No"], "valid": "AB", "gold": "B",
            "meta": {"source": "synthetic-negation", "depth": depth,
                     "start": terms[0], "mid": mid, "target": target},
        })
        i += 1
    return items


def gold_negation_trace(item):
    meta = item["meta"]
    facts = re.findall(r"Every (\w+) is a (\w+)\.", item["question"])
    path = gold_forward_chain(facts, meta["start"], meta["mid"])
    if path is None:
        return None
    body = "\n".join(f"{a} -> {b}" for a, b in path)
    return f"{body}\nNo {meta['mid']} is a {meta['target']}\nAnswer: B"


def _z3_disjoint(pos_facts, mid, target, start):
    import z3
    U = z3.DeclareSort("U")
    preds = {}

    def P(t):
        if t not in preds:
            preds[t] = z3.Function(t, U, z3.BoolSort())
        return preds[t]

    s = z3.Solver()
    for (a, b) in pos_facts:
        x = z3.Const(f"x_{a}_{b}", U)
        s.add(z3.ForAll([x], z3.Implies(P(a)(x), P(b)(x))))
    x = z3.Const("xn", U)
    s.add(z3.ForAll([x], z3.Implies(P(mid)(x), z3.Not(P(target)(x)))))
    x = z3.Const("xq", U)
    s.add(z3.Exists([x], z3.And(P(start)(x), P(target)(x))))
    return s.check() == z3.unsat


def verify_negation(item, pred):
    if not pred:
        return False
    meta = item["meta"]
    start, mid, target = meta["start"], meta["mid"], meta["target"]
    pos_steps = re.findall(r"(\w+)\s*->\s*(\w+)", pred)
    neg_present = re.search(r"No\s+" + re.escape(mid) + r"\s+is a\s+" + re.escape(target), pred)
    am = re.search(r"answer\s*[:=]\s*([AB])", pred, re.IGNORECASE)
    if not am or am.group(1).upper() != "B" or not neg_present:
        return False
    pos_facts = re.findall(r"Every (\w+) is a (\w+)\.", item["question"])
    fact_set = set(pos_facts)
    for (a, b) in pos_steps:
        if (a, b) not in fact_set:
            return False
    if not pos_steps or pos_steps[0][0] != start:
        return False
    for i in range(1, len(pos_steps)):
        if pos_steps[i][0] != pos_steps[i - 1][1]:
            return False
    if pos_steps[-1][1] != mid:
        return False
    return _z3_disjoint(pos_facts, mid, target, start)


# --------------------------------------------------------------------------- #
# Disjunctive reasoning (OOD probe — NOT used in training)
#   Every a is b or c; Every b is d; Every c is d  =>  Every a is d (case analysis)
# --------------------------------------------------------------------------- #
def make_disjunctive(n=40, seed=0):
    import z3
    rng = random.Random(seed)
    items = []
    counter = 0
    i = 0
    while len(items) < n:
        ts = []
        for _ in range(4):
            counter += 1
            ts.append(_cterm(rng, counter))
        a, b, c, d = ts
        positive = rng.random() < 0.5
        # positive: b->d and c->d  => a->d entailed
        # negative: b->d and c->e  => a->d NOT entailed
        counter += 1
        e = _cterm(rng, counter)
        second_target = d if positive else e
        question = (f"Facts: Every {a} is a {b} or a {c}. Every {b} is a {d}. "
                    f"Every {c} is a {second_target}.\nQuestion: Is every {a} a {d}?")
        U = z3.DeclareSort("U")
        P = {t: z3.Function(t, U, z3.BoolSort()) for t in [a, b, c, d, second_target]}
        s = z3.Solver()
        x = z3.Const("x1", U)
        s.add(z3.ForAll([x], z3.Implies(P[a](x), z3.Or(P[b](x), P[c](x)))))
        s.add(z3.ForAll([x], z3.Implies(P[b](x), P[d](x))))
        s.add(z3.ForAll([x], z3.Implies(P[c](x), P[second_target](x))))
        x = z3.Const("xq", U)
        s.add(z3.Exists([x], z3.And(P[a](x), z3.Not(P[d](x)))))
        entailed = s.check() == z3.unsat
        gold = "A" if entailed else "B"
        items.append({
            "id": f"disj-{seed}-{i}", "category": "disjunctive",
            "question": question, "choices": ["Yes", "No"], "valid": "AB", "gold": gold,
            "meta": {"source": "synthetic-disjunctive", "positive": positive},
        })
        i += 1
    return items


# --------------------------------------------------------------------------- #
# Diverse mixed SFT dataset
# --------------------------------------------------------------------------- #
def make_diverse_dataset(n_per_family=120, seed=0):
    examples = []
    # MC-endpoint logic
    for it in make_logic_mc(n_per_family, seed, max_depth=16, distractors=6, branching=8):
        facts, start = parse_logic_mc(it["question"])
        target = it["choices"][it["valid"].index(it["gold"])]
        path = gold_forward_chain(facts, start, target)
        if path is None:
            continue
        trace = "\n".join(f"{a} -> {b}" for a, b in path) + f"\nAnswer: {it['gold']}"
        steps, _ = parse_symbolic_chain(trace)
        ok, _ = verify_symbolic_chain(facts, steps, start, target)
        if ok:
            examples.append({"id": it["id"], "messages": build_messages(it, "symbolic")
                             + [{"role": "assistant", "content": trace}]})
    # binary logic
    for it in make_logic(n_per_family, seed, max_depth=10, distractors=4, branching=4):
        trace = gold_binary_trace(it)
        if trace is not None and verify_binary_trace(it, trace):
            examples.append({"id": it["id"], "messages": build_messages(it, "symbolic")
                             + [{"role": "assistant", "content": trace}]})
    # arithmetic
    for it in make_arithmetic(n_per_family, seed):
        if verify_arithmetic_trace(it["trace"], it["gold"]):
            user = ARITH_PROMPT.format(q=it["question"])
            examples.append({"id": it["id"], "messages": [
                {"role": "system", "content": "You are a careful, precise reasoning assistant."},
                {"role": "user", "content": user},
                {"role": "assistant", "content": it["trace"]},
            ]})
    # comparative / transitive
    for it in make_comparative(n_per_family, seed):
        trace = gold_comparative_trace(it)
        if verify_comparative(it, trace):
            examples.append({"id": it["id"], "messages": build_messages(it, "symbolic")
                             + [{"role": "assistant", "content": trace}]})
    # negation logic
    for it in make_negation(n_per_family, seed):
        trace = gold_negation_trace(it)
        if trace is not None and verify_negation(it, trace):
            examples.append({"id": it["id"], "messages": build_messages(it, "symbolic")
                             + [{"role": "assistant", "content": trace}]})
    return examples


# --------------------------------------------------------------------------- #
# Multi-step arithmetic (GSM8K-style, 4-6 steps) — targets the real-math gap
# --------------------------------------------------------------------------- #
def _ta_shopping(rng):
    n1, p1 = rng.randint(2, 9), rng.randint(2, 12)
    n2, p2 = rng.randint(2, 9), rng.randint(2, 12)
    sub1, sub2 = n1 * p1, n2 * p2
    total = sub1 + sub2
    d = rng.randint(2, 5)
    disc = total // d
    final = total - disc
    q = (f"A store sells {n1} shirts at ${p1} each and {n2} hats at ${p2} each. "
         f"A coupon takes 1/{d} off the total. What is the final price in dollars?")
    steps = [("shirts", f"{n1} * {p1}", sub1), ("hats", f"{n2} * {p2}", sub2),
             ("subtotal", f"{sub1} + {sub2}", total),
             ("discount", f"{total} // {d}", disc), ("final", f"{total} - {disc}", final)]
    return q, steps, final


def _ta_production(rng):
    rate = rng.randint(3, 12)
    h1, h2 = rng.randint(2, 6), rng.randint(2, 6)
    day1, day2 = rate * h1, rate * h2
    total = day1 + day2
    defect = rng.randint(2, 9)
    good = total - defect
    boxes = rng.randint(2, 6)
    per_box = good // boxes
    q = (f"A machine makes {rate} parts per hour. It runs {h1} hours on Monday and "
         f"{h2} hours on Tuesday. {defect} parts are defective. The good parts are "
         f"packed equally into {boxes} boxes. How many parts per box?")
    steps = [("monday", f"{rate} * {h1}", day1), ("tuesday", f"{rate} * {h2}", day2),
             ("total", f"{day1} + {day2}", total), ("good", f"{total} - {defect}", good),
             ("per_box", f"{good} // {boxes}", per_box)]
    return q, steps, per_box


def _ta_distance(rng):
    s1, t1 = rng.randint(20, 70), rng.randint(2, 5)
    s2, t2 = rng.randint(20, 70), rng.randint(2, 5)
    d1, d2 = s1 * t1, s2 * t2
    total = d1 + d2
    target = total + rng.randint(10, 60)
    remaining = target - total
    q = (f"A car drives {s1} km/h for {t1} hours, then {s2} km/h for {t2} hours. "
         f"The destination is {target} km away. How many km remain?")
    steps = [("leg1", f"{s1} * {t1}", d1), ("leg2", f"{s2} * {t2}", d2),
             ("covered", f"{d1} + {d2}", total), ("remaining", f"{target} - {total}", remaining)]
    return q, steps, remaining


def _ta_savings(rng):
    allowance = rng.randint(4, 12)
    weeks = rng.randint(4, 8)
    earned = allowance * weeks
    spent = rng.randint(5, earned - 5)
    left = earned - spent
    goal = left + rng.randint(10, 50)
    needed = goal - left
    q = (f"Sam earns ${allowance} a week for {weeks} weeks and spends ${spent}. "
         f"He wants to buy a game costing ${goal}. How much more does he need?")
    steps = [("earned", f"{allowance} * {weeks}", earned),
             ("left", f"{earned} - {spent}", left), ("needed", f"{goal} - {left}", needed)]
    return q, steps, needed


def _ta_distribution(rng):
    boxes = rng.randint(3, 9)
    per_box = rng.randint(4, 12)
    total = boxes * per_box
    given = rng.randint(5, total - 5)
    left = total - given
    people = rng.randint(2, 6)
    each = left // people
    q = (f"There are {boxes} boxes with {per_box} apples each. {given} apples are "
         f"given away. The rest are shared equally among {people} people. How many each?")
    steps = [("total", f"{boxes} * {per_box}", total), ("left", f"{total} - {given}", left),
             ("each", f"{left} // {people}", each)]
    return q, steps, each


_ARITH_ADV_TEMPLATES = [_ta_shopping, _ta_production, _ta_distance, _ta_savings, _ta_distribution]


def make_arithmetic_advanced(n=400, seed=0):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        q, steps, gold = rng.choice(_ARITH_ADV_TEMPLATES)(rng)
        trace = "\n".join(f"{lab} = {expr} = {val}" for lab, expr, val in steps)
        trace += f"\nAnswer: {gold}"
        items.append({
            "id": f"arithadv-{seed}-{i}", "category": "arith",
            "question": q, "gold": gold, "trace": trace,
            "meta": {"source": "synthetic-arith-advanced", "steps": len(steps)},
        })
    return items


def make_math_focus_dataset(n_per_family=300, n_adv=500, seed=0):
    """5 logic/arith families + a heavy dose of multi-step GSM8K-style arithmetic."""
    examples = make_diverse_dataset(n_per_family, seed)
    for it in make_arithmetic_advanced(n_adv, seed):
        if verify_arithmetic_trace(it["trace"], it["gold"]):
            user = ARITH_PROMPT.format(q=it["question"])
            examples.append({"id": it["id"], "messages": [
                {"role": "system", "content": "You are a careful, precise reasoning assistant."},
                {"role": "user", "content": user},
                {"role": "assistant", "content": it["trace"]},
            ]})
    return examples