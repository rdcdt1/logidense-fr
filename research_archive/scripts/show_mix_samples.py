import json, os
DATA = r"C:\Users\Iphone\logidense-fr\data"
for name in ["authentic_math", "authentic_code", "verified_logic", "authentic_science"]:
    p = os.path.join(DATA, name + ".jsonl")
    if not os.path.exists(p):
        print(name, "MISSING"); continue
    recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    if not recs:
        print(name, "n=0 (empty)"); continue
    r = recs[0]
    roles = [m["role"] for m in r["messages"]]
    print(f"{name} n={len(recs)} roles={roles} asst_len={len(r['messages'][-1]['content'])}")
    print("  user_head:", r["messages"][1]["content"][:90].replace("\n", " "))
    print("  asst_tail:", r["messages"][-1]["content"][-90:].replace("\n", " "))
