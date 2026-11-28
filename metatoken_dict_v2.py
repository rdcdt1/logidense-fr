"""v2 symbolic meta-token dictionary: v1 (with the fact->factorial collision fix)
plus 46 new operators in 8 groups, per data/dict_v2_proposal.md (Opus design).

v1 had 96 entries but only 95 unique names ('fact' in both arith and proof).
Renaming arith 'fact' -> 'factorial' yields 96 unique v1 names; +46 v2 = 142.

Writes data/meta_tokens_v2.json. Separate from v1 (data/meta_tokens.json) so the
running v1 training is unaffected. Import t(name) for the literal <|s_name|>.
"""
import json
import os

from metatoken_dict import CATEGORIES as _V1

CATEGORIES = {k: list(v) for k, v in _V1.items()}
# fix the v1 'fact' collision: arith factorial gets its own name; proof keeps 'fact'
CATEGORIES["arith"] = ["factorial" if n == "fact" else n for n in CATEGORIES["arith"]]

V2_CATEGORIES = {
    "temporal": ["time", "interval", "unit", "next"],
    "spatial": ["pos", "dist", "angle", "area", "grid", "object"],
    "transform": ["rotate", "reflect", "translate", "scale", "repeat"],
    "causal": ["cause", "counterfact", "intent"],
    "mathx": ["choose", "expect", "cond", "floor", "log", "recur"],
    "seq": ["index", "slice", "concat", "push", "pop", "swap",
            "sort", "map", "filter", "range", "partition", "subst"],
    "code": ["if", "loop", "call", "return", "state", "error"],
    "meta": ["attr", "induce", "recall", "elim"],
}
CATEGORIES.update(V2_CATEGORIES)

META = [f"<|s_{name}|>" for names in CATEGORIES.values() for name in names]
assert len(META) == len(set(META)), "duplicate meta-token name in v2 dictionary"
TOK = {name: f"<|s_{name}|>" for names in CATEGORIES.values() for name in names}


def t(name):
    return TOK[name]


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out, exist_ok=True)
    json.dump(META, open(os.path.join(out, "meta_tokens_v2.json"), "w"))
    print(f"v2 dictionary: {len(META)} unique meta-tokens in {len(CATEGORIES)} groups")
    for c, names in CATEGORIES.items():
        print(f"  {c:10} ({len(names)}): " + " ".join(names))