"""Independent validation of v2 teacher traces against the 142-token v2 dictionary.
Checks schema, system message, meta-token membership (v2), and answer format.
Run: ~/ldf-venv/bin/python validate_teacher_v2.py [--path data/teacher_mode1_v2.jsonl]
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from metatoken_dict_v2 import META

META_SET = set(META)
TOK_RE = re.compile(r"<\|s_([a-z]+)\|>")
ANS_RE = re.compile(r"Answer:\s*(\([A-F]\)|\S.*)$", re.IGNORECASE)
SYS = "You are a careful, precise reasoning assistant."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", default=os.path.join(ROOT, "data", "teacher_mode1_v2.jsonl"))
    args = p.parse_args()
    n = bad_schema = bad_tok = bad_ans = 0
    unknown = {}
    used = set()
    for line in open(args.path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        n += 1
        try:
            o = json.loads(line)
            m = o["messages"]
            assert [x["role"] for x in m] == ["system", "user", "assistant"]
            assert m[0]["content"] == SYS
            assert o["meta"].get("gold") not in (None, "")
        except Exception:
            bad_schema += 1
            continue
        a = m[2]["content"]
        for t in TOK_RE.findall(a):
            tok = f"<|s_{t}|>"
            used.add(tok)
            if tok not in META_SET:
                unknown[t] = unknown.get(t, 0) + 1
        if not ANS_RE.search(a):
            bad_ans += 1
    bad_tok = sum(unknown.values())
    print(f"traces: {n}")
    print(f"bad schema: {bad_schema}")
    print(f"unknown-token occurrences: {bad_tok} {dict(list(unknown.items())[:10])}")
    print(f"missing Answer line: {bad_ans}")
    print(f"distinct v2 tokens used: {len(used)}/{len(META_SET)}")
    print("VALID" if (bad_schema == 0 and bad_tok == 0 and bad_ans == 0) else "ISSUES FOUND")


if __name__ == "__main__":
    main()