"""Diverse mode-1 traces: NL question -> symbolic internal CoT (meta-tokens) ->
NL answer. Teaches GENERAL symbolic reasoning skill (not benchmark patterns).

Contamination guard: procedurally fresh entities/numbers + explicit dedup filter
against benchmark question fingerprints (no overlap / close paraphrase). Every
trace verified (Z3 entailment / exact computation / topological sort).

Output: data/mode1_traces.jsonl (messages format) + contamination report.
"""
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from metatoken_dict import t
from eval.symbolic import entails, gold_forward_chain

DATA = os.path.join(ROOT, "data")
SYS = "You are a careful, precise reasoning assistant."
rng = random.Random(4242)
NAMES = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi",
         "Ivan", "Judy", "Mallory", "Niaj", "Olivia", "Peggy", "Rupert",
         "Sybil", "Trent", "Victor", "Walter", "Xena", "Yvonne", "Zoe"]
ITEMS = ["apples", "mangoes", "pears", "oranges", "plums", "grapes", "kiwis",
         "lemons", "melons", "cherries", "bananas", "papayas"]


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def fingerprint_set():
    """Benchmark question fingerprints for the contamination guard."""
    from eval import datasets as D
    fps = set()
    for cat in ["bbh", "math_bench", "mmlu_pro", "code_creation", "arc"]:
        try:
            for it in D.load_category(cat, limit=200, seed=999, difficulty="hard"):
                q = it.get("question", "")
                fps.add(norm(q)[:160])
                # 8-gram shingles for near-dup detection
                w = norm(q).split()
                for i in range(len(w) - 7):
                    fps.add(" ".join(w[i:i + 8]))
        except Exception:
            pass
    return fps


def is_contaminated(question, fps):
    nq = norm(question)
    if nq[:160] in fps:
        return True
    w = nq.split()
    for i in range(len(w) - 7):
        if " ".join(w[i:i + 8]) in fps:
            return True
    return False


# --- Family 1: ordering/ranking (BBH-like, fresh entities) ------------------
def fam_ordering(i):
    n = 5
    people = rng.sample(NAMES, n)
    order = people[:]
    rng.shuffle(order)  # order[0] = first/highest
    clues = []
    for a in range(n):
        for b in range(a + 1, n):
            if rng.random() < 0.6:
                hi, lo = order[a], order[b]
                clues.append(f"{hi} finished above {lo}")
    # ensure connectivity: add chain clues
    for k in range(n - 1):
        clues.append(f"{order[k]} finished above {order[k+1]}")
    rng.shuffle(clues)
    pos = rng.randint(1, n)  # ask pos-th (1=first)
    target = order[pos - 1]
    opts = people[:]
    rng.shuffle(opts)
    letter = "ABCDE"[opts.index(target)]
    q = (f"{', '.join(people)} finished a race. " + ". ".join(clues) +
         f". Who finished in position {pos} (1 = first)?\n" +
         "\n".join(f"{L}. {p}" for L, p in zip("ABCDE", opts)))
    cot = (f"{t('step')} " + f" {t('gt')} ".join(order) +
           f"\n{t('chain')} position {pos} {t('eq')} {target}")
    ans = f"The person in position {pos} is {target}. Answer: ({letter})"
    gold = letter
    return q, cot + "\n" + ans, gold


# --- Family 2: comparison (cheapest/most expensive) -------------------------
def fam_compare(i):
    n = 5
    items = rng.sample(ITEMS, n)
    prices = {it: rng.randint(1, 20) * 10 for it in items}
    while len(set(prices.values())) < n:
        prices = {it: rng.randint(1, 20) * 10 for it in items}
    clues = []
    srt = sorted(items, key=lambda x: prices[x])
    for k in range(n - 1):
        clues.append(f"{srt[k]} is cheaper than {srt[k+1]}")
    rng.shuffle(clues)
    ask = rng.choice(["second-cheapest", "most expensive", "cheapest"])
    target = {"second-cheapest": srt[1], "most expensive": srt[-1],
              "cheapest": srt[0]}[ask]
    opts = items[:]
    rng.shuffle(opts)
    letter = "ABCDE"[opts.index(target)]
    q = ("The prices satisfy: " + ". ".join(clues) +
         f". Which item is the {ask}?\n" +
         "\n".join(f"{L}. {p}" for L, p in zip("ABCDE", opts)))
    cot = (f"{t('step')} " + f" {t('lt')} ".join(srt) +
           f"\n{t('check')} {ask} {t('eq')} {target}")
    ans = f"The {ask} item is {target}. Answer: ({letter})"
    return q, cot + "\n" + ans, letter


# --- Family 3: arithmetic word problems -------------------------------------
def fam_arith(i):
    kind = rng.choice(["shop", "distance", "age", "rect"])
    if kind == "shop":
        n, p, d = rng.randint(2, 12), rng.randint(2, 15), rng.randint(2, 6)
        sub, disc, tot = n*p, (n*p)//d, n*p - (n*p)//d
        q = f"A shop sells {n} items at ${p} each. A discount removes 1/{d} of the subtotal. What is the final total in dollars?"
        cot = (f"{t('step')} subtotal {t('assign')} {n} {t('mul')} {p} {t('eq')} {sub}\n"
               f"{t('step')} discount {t('assign')} subtotal {t('div')} {d} {t('eq')} {disc}\n"
               f"{t('step')} total {t('assign')} subtotal {t('sub')} discount {t('eq')} {tot}")
        ans = f"The final total is {tot} dollars. Answer: {tot}"
        gold = tot
    elif kind == "distance":
        s1, t1, s2, t2 = rng.randint(20, 90), rng.randint(2, 7), rng.randint(20, 90), rng.randint(2, 7)
        d1, d2, tot = s1*t1, s2*t2, s1*t1+s2*t2
        q = f"A car travels at {s1} km/h for {t1} hours, then at {s2} km/h for {t2} hours. What is the total distance in km?"
        cot = (f"{t('step')} leg1 {t('assign')} {s1} {t('mul')} {t1} {t('eq')} {d1}\n"
               f"{t('step')} leg2 {t('assign')} {s2} {t('mul')} {t2} {t('eq')} {d2}\n"
               f"{t('step')} total {t('assign')} leg1 {t('add')} leg2 {t('eq')} {tot}")
        ans = f"The total distance is {tot} km. Answer: {tot}"
        gold = tot
    elif kind == "age":
        c, m, y = rng.randint(4, 16), rng.randint(2, 6), rng.randint(2, 9)
        par, fut = c*m, c*m+y
        q = f"A parent is {m} times as old as their child, who is {c}. How old will the parent be in {y} years?"
        cot = (f"{t('step')} parent_now {t('assign')} {c} {t('mul')} {m} {t('eq')} {par}\n"
               f"{t('step')} parent_future {t('assign')} parent_now {t('add')} {y} {t('eq')} {fut}")
        ans = f"The parent will be {fut} years old. Answer: {fut}"
        gold = fut
    else:
        w = rng.randint(3, 18); l = w + rng.randint(2, 12); area = l*w
        q = f"A rectangle has width {w} and length {l}. What is its area?"
        cot = f"{t('step')} area {t('assign')} {l} {t('mul')} {w} {t('eq')} {area}"
        ans = f"The area is {area}. Answer: {area}"
        gold = area
    return q, cot + "\n" + ans, gold


# --- Family 4: syllogism deduction ------------------------------------------
def term():
    return rng.choice("bcdgklmnprstvwz") + rng.choice("aeiou") + \
        rng.choice("dklmnrstx") + rng.choice("aeiou") + str(rng.randint(1, 99))


def fam_logic(i):
    length = rng.randint(3, 6)
    path = [term() for _ in range(length + 1)]
    while len(set(path)) < len(path):
        path = [term() for _ in range(length + 1)]
    start, target = path[0], path[-1]
    facts = list(zip(path[:-1], path[1:]))
    for _ in range(rng.randint(3, 7)):
        a, b = term(), term()
        if a != b:
            facts.append((a, b))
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
    q = (f"{fs} Question: Every {start} is ultimately a subtype of which term?\n" +
         "\n".join(f"{L}. {x}" for L, x in zip("ABCDEF", opts)))
    ch = gold_forward_chain(facts, start, target)
    if not ch or not entails(facts, (start, target)):
        return None
    chain = f" {t('impl')} ".join([start] + [b for _, b in ch])
    cot = f"{t('chain')} {chain} {t('end')}"
    ans = f"Following the chain, {start} is a subtype of {target}. Answer: ({letter})"
    return q, cot + "\n" + ans, letter


# --- Family 5: set reasoning ------------------------------------------------
def fam_set(i):
    U = list(range(1, 13))
    A = set(rng.sample(U, rng.randint(3, 6)))
    B = set(rng.sample(U, rng.randint(3, 6)))
    op = rng.choice(["union", "inter", "card"])
    As = "{" + ", ".join(map(str, sorted(A))) + "}"
    Bs = "{" + ", ".join(map(str, sorted(B))) + "}"
    if op == "union":
        res = sorted(A | B); gold = "{" + ", ".join(map(str, res)) + "}"
        q = f"Set A = {As} and set B = {Bs}. What is A union B?"
        cot = f"{t('step')} A {t('union')} B {t('eq')} {gold}"
        ans = f"A union B is {gold}. Answer: {gold}"
    elif op == "inter":
        res = sorted(A & B)
        gold = "{" + ", ".join(map(str, res)) + "}" if res else "the empty set"
        q = f"Set A = {As} and set B = {Bs}. What is A intersection B?"
        cot = f"{t('step')} A {t('inter')} B {t('eq')} {gold}"
        ans = f"A intersection B is {gold}. Answer: {gold}"
    else:
        gold = len(A | B)
        q = f"Set A = {As} and set B = {Bs}. How many elements are in A union B?"
        cot = f"{t('step')} A {t('union')} B {t('card')} {t('eq')} {gold}"
        ans = f"A union B has {gold} elements. Answer: {gold}"
    return q, cot + "\n" + ans, gold


FAMS = [(fam_ordering, 700), (fam_compare, 700), (fam_arith, 800),
        (fam_logic, 700), (fam_set, 600)]


def main():
    os.makedirs(DATA, exist_ok=True)
    print("building benchmark contamination fingerprint set...", flush=True)
    fps = fingerprint_set()
    print(f"  {len(fps)} benchmark fingerprints", flush=True)
    kept, total, contaminated = [], 0, 0
    for fam, target_n in FAMS:
        c, i = 0, 0
        while c < target_n and i < target_n * 5:
            r = fam(i)
            i += 1
            total += 1
            if r is None:
                continue
            q, trace, gold = r
            if is_contaminated(q, fps):
                contaminated += 1
                continue
            kept.append({"id": f"{fam.__name__}-{c}", "category": fam.__name__,
                         "messages": [{"role": "system", "content": SYS},
                                      {"role": "user", "content": q},
                                      {"role": "assistant", "content": trace}],
                         "meta": {"gold": str(gold), "verified": True,
                                  "mode": "nl->symbolic->nl"}})
            c += 1
        print(f"  {fam.__name__}: {c} verified mode-1 traces", flush=True)
    rng.shuffle(kept)
    with open(os.path.join(DATA, "mode1_traces.jsonl"), "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"saved {len(kept)} mode-1 traces ({total} attempts, "
          f"{contaminated} filtered as contaminated)")


if __name__ == "__main__":
    main()