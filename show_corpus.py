import json

es = [json.loads(l) for l in open(r"data/diverse_5fam.jsonl", encoding="utf-8") if l.strip()]
seen = {}
for e in es:
    seen.setdefault(e["id"].split("-")[0], e)
names = {"logicmc": "MC-endpoint logic", "logic": "binary logic", "arith": "arithmetic",
         "comp": "comparative", "neg": "negation"}
for fam, e in seen.items():
    msgs = {m["role"]: m["content"] for m in e["messages"]}
    print("=" * 20, names.get(fam, fam), "=" * 20)
    print("QUESTION:", msgs["user"][:260])
    print("TARGET TRACE:", msgs["assistant"][:180])
    print()