"""Designed symbolic meta-token dictionary for the LogiDense internal CoT.

Dedicated NEW tokens (added to the tokenizer, existing embeddings frozen) so the
symbolic reasoning skill lives in its own channel without bleeding into the
base model's native language/logic. Organized by category; every token is
exercised by the 10k multi-family trace generator.
"""

CATEGORIES = {
    "logic": ["impl", "iff", "and", "or", "not", "xor", "nand", "nor",
              "forall", "exists", "nexists", "entails", "nentails", "contra",
              "tauto", "satisf"],
    "compare": ["eq", "neq", "lt", "gt", "leq", "geq", "subset", "superset",
                "psubset", "psuperset", "in", "notin"],
    "arith": ["add", "sub", "mul", "div", "mod", "pow", "sqrt", "neg",
              "abs", "sum", "prod", "fact", "gcd", "lcm", "min", "max"],
    "set": ["union", "inter", "diff", "symdiff", "compl", "empty", "univ",
            "card", "powerset", "cartesian", "disjoint", "covers"],
    "proof": ["step", "therefore", "because", "assume", "goal", "qed", "case",
              "split", "chain", "end", "ans", "query", "var", "pred", "term",
              "fact"],
    "struct": ["open", "close", "sep", "assign", "define", "let", "given",
               "find", "show", "check", "true", "false"],
    "domain": ["num", "int", "real", "bool", "set", "list", "func", "rel",
               "graph", "node", "edge", "prob"],
}

# flat list of special-token strings, e.g. <|s_impl|>
META = [f"<|s_{name}|>" for names in CATEGORIES.values() for name in names]
TOK = {name: f"<|s_{name}|>" for names in CATEGORIES.values() for name in names}


def t(name):
    return TOK[name]


if __name__ == "__main__":
    import json
    import os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out, exist_ok=True)
    json.dump(META, open(os.path.join(out, "meta_tokens.json"), "w"))
    print(f"dictionary: {len(META)} meta-tokens in {len(CATEGORIES)} categories")
    for c, names in CATEGORIES.items():
        print(f"  {c:8} ({len(names)}): " + " ".join(names))