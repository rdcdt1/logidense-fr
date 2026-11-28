"""Build AUTHENTIC coding-reasoning SFT from open-r1/codeforces hard problems.
The editorial is the official algorithmic solution/reasoning (real contest data,
rating>=1600). No fabricated code: we train the genuine reasoning trace.
Output: data/authentic_code.jsonl
"""
import json
import os
import re
import random
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
TARGET = 2500
SEED = 0


def clean_cf(s):
    if not s:
        return ""
    s = str(s)
    s = s.replace("$$$", "$")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def main():
    recs = [json.loads(l) for l in
            open(os.path.join(DATA, "codeforces_hard.jsonl"), encoding="utf-8")]
    print("raw:", len(recs))
    items = []
    for r in recs:
        ed = clean_cf(r.get("editorial"))
        if len(ed) < 200:
            continue
        desc = clean_cf(r.get("description"))
        if len(desc) < 80:
            continue
        parts = [f"Problem: {clean_cf(r.get('title'))}", desc]
        inf = clean_cf(r.get("input_format"))
        outf = clean_cf(r.get("output_format"))
        if inf:
            parts.append("Input format:\n" + inf)
        if outf:
            parts.append("Output format:\n" + outf)
        note = clean_cf(r.get("note"))
        if note and note.lower() != "none":
            parts.append("Note:\n" + note)
        problem = "\n\n".join(parts)
        items.append({
            "id": r.get("id"), "problem": problem, "editorial": ed,
            "rating": float(r.get("rating") or 0),
            "tags": r.get("tags") or [],
        })
    print("with substantial editorial:", len(items))

    rng = random.Random(SEED)
    rng.shuffle(items)
    # prefer harder problems but keep a spread
    items.sort(key=lambda x: -x["rating"])
    picked = items[:TARGET]

    sysmsg = "You are a careful, precise reasoning assistant."
    out = []
    for i, it in enumerate(picked):
        user = (it["problem"] +
                "\n\nExplain the algorithm and reasoning to solve this problem "
                "step by step. Be precise about the key insight, the approach, "
                "and its complexity.")
        out.append({
            "id": f"cf-{i}", "category": "codeforces",
            "messages": [
                {"role": "system", "content": sysmsg},
                {"role": "user", "content": user},
                {"role": "assistant", "content": it["editorial"]},
            ],
            "meta": {"source": "open-r1/codeforces", "rating": it["rating"],
                     "tags": it["tags"], "cf_id": it["id"]},
        })
    path = os.path.join(DATA, "authentic_code.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("saved", path, len(out))
    rb = Counter(int(o["meta"]["rating"]) // 100 * 100 for o in out)
    print("rating buckets:", dict(sorted(rb.items())))


if __name__ == "__main__":
    main()
