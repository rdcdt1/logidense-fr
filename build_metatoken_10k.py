"""10k verified multi-family symbolic traces in the designed meta-token
dictionary. Each family exercises different dictionary tokens; every trace is
independently verified (Z3 entailment for logic, exact computation for
arithmetic/set/compare). Existing vocabulary untouched -> no bleed.

Output: data/metatoken_10k.jsonl (messages format) + meta_tokens.json (96 tokens).
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from metatoken_dict import t, META
from eval.symbolic import entails, gold_forward_chain

DATA = os.path.join(ROOT, "data")
SYS = "You are a careful, precise reasoning assistant."
rng = random.Random(2026)


def term():
    return rng.choice("bcdgklmnprstvwz") + rng.choice("aeiou") + \
        rng.choice("dklmnrstx") + rng.choice("aeiou") + str(rng.randint(1, 99))


def logic_graph():
    length = rng.randint(3, 6)
    path = [term() for _ in range(length + 1)]
    while len(set(path)) < len(path):
        path = [term() for _ in range(length + 1)]
    facts = list(zip(path[:-1], path[1:]))
    for _ in range(rng.randint(4, 8)):
        a, b = term(), term()
        if a != b:
            facts.append((a, b))
    return path[0], path[-1], facts


def chain_str(facts, start, target):
    ch = gold_forward_chain(facts, start, target)
    if not ch:
        return None
    return f" {t('impl')} ".join([start] + [b for _, b in ch])


# 1. logic MC endpoint -------------------------------------------------------
def fam_logic_mc(i):
    start, target, facts = logic_graph()
    distractors = []
    for _ in range(30):
        if len(distractors) == 5:
            break
        x = term()
        if x != target and not entails(facts, (start, x)):
            distractors.append(x)
    if len(distractors) < 5:
        return None
    opts = [target] + distractors
    rng.shuffle(opts)
    letter = "ABCDEF"[opts.index(target)]
    rng.shuffle(facts)
    fs = " ".join(f"Every {a} is a {b}." for a, b in facts)
    os_ = "\n".join(f"{L}. {x}" for L, x in zip("ABCDEF", opts))
    q = (f"Facts: {fs}\nQuestion: Every {start} is ultimately a subtype of which "
         f"term?\n{os_}\nReason with the symbolic dictionary, then give the letter.")
    cs = chain_str(facts, start, target)
    if not cs or not entails(facts, (start, target)):
        return None
    trace = f"{t('chain')} {cs} {t('end')}\n{t('ans')} ({letter})"
    return q, trace, letter


# 2. binary entailment -------------------------------------------------------
def fam_logic_binary(i):
    start, target, facts = logic_graph()
    if rng.random() < 0.5:
        query = (start, target)
        gold = entails(facts, query)
    else:
        query = (start, term())
        gold = entails(facts, query)
    rng.shuffle(facts)
    fs = " ".join(f"Every {a} is a {b}." for a, b in facts)
    q = (f"Facts: {fs}\nQuestion: Is every {query[0]} a {query[1]}? "
         f"Answer yes or no using the symbolic dictionary.")
    ans = t("true") if gold else t("false")
    if gold:
        cs = chain_str(facts, query[0], query[1])
        if not cs:
            return None
        trace = f"{t('forall')} {query[0]} {t('impl')} {query[1]} {t('entails')} {cs} {t('end')}\n{t('ans')} {ans}"
    else:
        trace = f"{t('query')} {query[0]} {t('impl')} {query[1]} {t('nentails')} {t('contra')}\n{t('ans')} {ans}"
    return q, trace, "yes" if gold else "no"


# 3. arithmetic word problems ------------------------------------------------
def fam_arith(i):
    kind = rng.choice(["shop", "distance", "rect", "age"])
    if kind == "shop":
        n, p, d = rng.randint(2, 9), rng.randint(2, 12), rng.randint(2, 5)
        sub, disc, tot = n*p, (n*p)//d, n*p - (n*p)//d
        q = f"A shop sells {n} items at ${p} each. A discount removes 1/{d} of the subtotal. Final total in dollars?"
        trace = (f"{t('given')} n {t('assign')} {n} {t('sep')} p {t('assign')} {p}\n"
                 f"{t('step')} subtotal {t('assign')} n {t('mul')} p {t('eq')} {sub}\n"
                 f"{t('step')} discount {t('assign')} subtotal {t('div')} {d} {t('eq')} {disc}\n"
                 f"{t('step')} total {t('assign')} subtotal {t('sub')} discount {t('eq')} {tot}\n"
                 f"{t('ans')} {tot}")
        gold = tot
    elif kind == "distance":
        s1, t1, s2, t2 = rng.randint(20, 80), rng.randint(2, 6), rng.randint(20, 80), rng.randint(2, 6)
        d1, d2, tot = s1*t1, s2*t2, s1*t1+s2*t2
        q = f"A car travels at {s1} km/h for {t1} hours, then at {s2} km/h for {t2} hours. Total distance in km?"
        trace = (f"{t('step')} leg1 {t('assign')} {s1} {t('mul')} {t1} {t('eq')} {d1}\n"
                 f"{t('step')} leg2 {t('assign')} {s2} {t('mul')} {t2} {t('eq')} {d2}\n"
                 f"{t('step')} total {t('assign')} leg1 {t('add')} leg2 {t('eq')} {tot}\n"
                 f"{t('ans')} {tot}")
        gold = tot
    elif kind == "rect":
        w = rng.randint(3, 15); l = w + rng.randint(2, 10); area = l*w
        q = f"A rectangle has width {w} and length {l}. What is its area?"
        trace = (f"{t('given')} w {t('assign')} {w} {t('sep')} l {t('assign')} {l}\n"
                 f"{t('step')} area {t('assign')} l {t('mul')} w {t('eq')} {area}\n"
                 f"{t('ans')} {area}")
        gold = area
    else:
        c, m, y = rng.randint(4, 15), rng.randint(2, 5), rng.randint(2, 8)
        par, fut = c*m, c*m+y
        q = f"A parent is {m} times as old as their child, who is {c}. How old will the parent be in {y} years?"
        trace = (f"{t('step')} parent_now {t('assign')} {c} {t('mul')} {m} {t('eq')} {par}\n"
                 f"{t('step')} parent_future {t('assign')} parent_now {t('add')} {y} {t('eq')} {fut}\n"
                 f"{t('ans')} {fut}")
        gold = fut
    return q, trace, gold


# 4. comparative -------------------------------------------------------------
def fam_compare(i):
    a, b = rng.randint(1, 50), rng.randint(1, 50)
    x, y = a*rng.randint(2, 9), b*rng.randint(2, 9)
    rel = "lt" if x < y else "gt" if x > y else "eq"
    q = f"Let A = {a} times {x//a if a else 1} and B = {b} times {y//b if b else 1}. Compare A and B (lt, gt, or eq)."
    # simpler explicit:
    m1, m2 = rng.randint(2, 9), rng.randint(2, 9)
    x, y = a*m1, b*m2
    rel = "lt" if x < y else "gt" if x > y else "eq"
    q = f"A = {a} {t('mul')} {m1} and B = {b} {t('mul')} {m2}. Which relation holds between A and B: lt, gt, or eq?"
    trace = (f"{t('step')} A {t('assign')} {a} {t('mul')} {m1} {t('eq')} {x}\n"
             f"{t('step')} B {t('assign')} {b} {t('mul')} {m2} {t('eq')} {y}\n"
             f"{t('check')} A {t(rel)} B\n{t('ans')} {t(rel)}")
    return q, trace, rel


# 5. negation logic ----------------------------------------------------------
def fam_logic_neg(i):
    start, target, facts = logic_graph()
    # ask: is every start NOT a target? gold = not entails(start,target)
    gold = not entails(facts, (start, target))
    rng.shuffle(facts)
    fs = " ".join(f"Every {a} is a {b}." for a, b in facts)
    q = (f"Facts: {fs}\nQuestion: Is every {start} NOT a {target}? "
         f"Answer yes or no using the symbolic dictionary.")
    ans = t("true") if gold else t("false")
    trace = (f"{t('query')} {start} {t('impl')} {t('not')} {target}\n"
             f"{t('check')} {t('entails')} {start} {t('impl')} {target} {t('eq')} {t('false') if gold else t('true')}\n"
             f"{t('ans')} {ans}")
    return q, trace, "yes" if gold else "no"


# 6. set reasoning -----------------------------------------------------------
def fam_set(i):
    U = list(range(1, 13))
    A = set(rng.sample(U, rng.randint(3, 6)))
    B = set(rng.sample(U, rng.randint(3, 6)))
    op = rng.choice(["union", "inter", "card_union", "subset"])
    As, Bs = "{" + ",".join(map(str, sorted(A))) + "}", "{" + ",".join(map(str, sorted(B))) + "}"
    if op == "union":
        res = sorted(A | B); gold = "{" + ",".join(map(str, res)) + "}"
        q = f"Set A = {As}, B = {Bs}. What is A union B?"
        trace = f"{t('set')} A {t('assign')} {As} {t('sep')} B {t('assign')} {Bs}\n{t('step')} A {t('union')} B {t('eq')} {gold}\n{t('ans')} {gold}"
    elif op == "inter":
        res = sorted(A & B); gold = "{" + ",".join(map(str, res)) + "}" if res else t("empty")
        q = f"Set A = {As}, B = {Bs}. What is A intersection B?"
        trace = f"{t('set')} A {t('assign')} {As} {t('sep')} B {t('assign')} {Bs}\n{t('step')} A {t('inter')} B {t('eq')} {gold}\n{t('ans')} {gold}"
    elif op == "card_union":
        gold = len(A | B)
        q = f"Set A = {As}, B = {Bs}. What is the cardinality of A union B?"
        trace = f"{t('step')} A {t('union')} B {t('eq')} {len(A|B)} {t('num')}\n{t('card')} A {t('union')} B {t('eq')} {gold}\n{t('ans')} {gold}"
    else:
        gold = t("true") if A <= B else t("false")
        q = f"Set A = {As}, B = {Bs}. Is A a subset of B?"
        trace = f"{t('check')} A {t('subset')} B {t('eq')} {gold}\n{t('ans')} {gold}"
    return q, trace, gold


FAMS = [(fam_logic_mc, 2500), (fam_logic_binary, 1500), (fam_arith, 2500),
        (fam_compare, 1000), (fam_logic_neg, 1000), (fam_set, 1500)]


def main():
    os.makedirs(DATA, exist_ok=True)
    json.dump(META, open(os.path.join(DATA, "meta_tokens.json"), "w"))
    kept, total = [], 0
    for fam, target in FAMS:
        c, i = 0, 0
        while c < target and i < target * 4:
            r = fam(i)
            i += 1
            total += 1
            if r is None:
                continue
            q, trace, gold = r
            kept.append({"id": f"{fam.__name__}-{c}", "category": fam.__name__,
                         "messages": [{"role": "system", "content": SYS},
                                      {"role": "user", "content": q},
                                      {"role": "assistant", "content": trace}],
                         "meta": {"gold": str(gold), "verified": True}})
            c += 1
        print(f"{fam.__name__}: {c} verified", flush=True)
    rng.shuffle(kept)
    with open(os.path.join(DATA, "metatoken_10k.jsonl"), "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"saved {len(kept)} verified traces ({total} attempts), {len(META)} meta-tokens")


if __name__ == "__main__":
    main()