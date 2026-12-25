import json
recs = [json.loads(l) for l in open(r"data/codeforces_hard.jsonl", encoding="utf-8")]
r = recs[0]
for k, v in r.items():
    s = str(v)
    print("="*60)
    print(f"{k}  (type={type(v).__name__}, len={len(s)}):")
    print(s[:600])
# how many editorials contain code fences
import re
code_in_ed = sum(1 for x in recs if "```" in str(x.get("editorial","")))
print("\neditorials with code fences:", code_in_ed, "/", len(recs))
print("sample generated_tests type:", type(recs[0].get("generated_tests")))
