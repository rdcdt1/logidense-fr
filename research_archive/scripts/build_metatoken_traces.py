"""Verified symbolic logic traces written in NEW meta-tokens (not existing
symbols), so the symbolic skill lives in freshly-added tokens while existing
embeddings stay frozen -> no bleed into SmolLM3's native logic.

MC-endpoint forward-chaining logic, gold path from eval.symbolic.gold_forward_chain,
Z3-verified entailment. Output: data/metatoken_logic.jsonl + meta_tokens.json.
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from eval.symbolic import entails, gold_forward_chain

DATA = os.path.join(ROOT, "data")
META = ["<|s_impl|>", "<|s_and|>", "<|s_or|>", "<|s_not|>", "<|s_forall|>",
        "<|s_exists|>", "<|s_step|>", "<|s_ans|>", "<|s_query|>", "<|s_true|>",
        "<|s_false|>", "<|s_chain|>", "<|s_end|>", "<|s_var|>", "<|s_pred|>",
        "<|s_turn|>"]
IMPL = "<|s_impl|>"
ANS = "<|s_ans|>"
SYS = "You are a careful, precise reasoning assistant."
rng = random.Random(777)


def term():
    return rng.choice("bcdgklmnprstvwz") + rng.choice("aeiou") + \
        rng.choice("dklmnrstx") + rng.choice("aeiou") + str(rng.randint(1, 99))


def make_item(i):
    # build a gold path start -> ... -> target (length 3-6)
    length = rng.randint(3, 6)
    path = [term() for _ in range(length + 1)]
    while len(set(path)) < len(path):
        path = [term() for _ in range(length + 1)]
    start, target = path[0], path[-1]
    facts = list(zip(path[:-1], path[1:]))
    # distractor edges (extra terms not on the path)
    for _ in range(rng.randint(4, 8)):
        a, b = term(), term()
        if a != b:
            facts.append((a, b))
    # distractor options: terms NOT entailed from start
    distractors = []
    for _ in range(20):
        if len(distractors) == 5:
            break
        t = term()
        if t != target and not entails(facts, (start, t)):
            distractors.append(t)
    if len(distractors) < 5:
        return None
    options = [target] + distractors
    rng.shuffle(options)
    gold_letter = "ABCDEF"[options.index(target)]
    rng.shuffle(facts)
    fact_str = " ".join(f"Every {a} is a {b}." for a, b in facts)
    opt_str = "\n".join(f"{L}. {t}" for L, t in zip("ABCDEF", options))
    q = (f"Facts: {fact_str}\nQuestion: Every {start} is ultimately a subtype "
         f"of which term?\n{opt_str}\nSolve by forward chaining. Output the chain "
         f"using {IMPL} between terms, then {ANS} with the option letter.")
    chain = gold_forward_chain(facts, start, target)
    if not chain or not entails(facts, (start, target)):
        return None
    chain_str = f" {IMPL} ".join([start] + [b for _, b in chain])
    trace = f"{chain_str}\n{ANS} ({gold_letter})"
    return {"id": f"mt-{i}", "category": "metatoken_logic",
            "messages": [{"role": "system", "content": SYS},
                         {"role": "user", "content": q},
                         {"role": "assistant", "content": trace}],
            "meta": {"gold": gold_letter, "start": start, "target": target,
                     "verified": True}}


def main():
    os.makedirs(DATA, exist_ok=True)
    kept, i = [], 0
    while len(kept) < 400 and i < 2000:
        it = make_item(i)
        i += 1
        if it:
            kept.append(it)
    with open(os.path.join(DATA, "metatoken_logic.jsonl"), "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    with open(os.path.join(DATA, "meta_tokens.json"), "w", encoding="utf-8") as f:
        json.dump(META, f)
    print(f"saved {len(kept)} verified meta-token logic traces; {len(META)} meta-tokens")


if __name__ == "__main__":
    main()