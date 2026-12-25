"""Build an AUTHENTIC high-level math training corpus from open-r1/OpenR1-Math-220k
(default config = olympiads / cn_contest / amc_aime / aops_forum, NOT GSM8K/MATH).

Every kept item is a real competition problem with a worked reference solution and
a machine-verified answer (correctness_count>=1). We dedup against the ENTIRE MATH
eval set (qwedsacf/competition_math) by normalized text so this measures real
generalization, never train-to-benchmark. Output: data/authentic_math.jsonl (SFT).
"""
import json
import os
import re
import random
from collections import Counter

from huggingface_hub import hf_hub_download
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)
TARGET = 3500
SEED = 0
COLS = ["problem", "solution", "answer", "source", "question_type",
        "problem_type", "correctness_count", "uuid"]
SHARDS = [f"data/train-{i:05d}-of-00010.parquet" for i in range(4)]
BAD_SOURCES = {"gsm8k", "math", "gsm8k-train", "hendrycks_math"}


def norm(s):
    s = str(s).lower()
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def math_dedup_set():
    p = hf_hub_download("qwedsacf/competition_math",
                        "data/train-00000-of-00001-7320a6f3aba8ebd2.parquet",
                        repo_type="dataset")
    df = pd.read_parquet(p, engine="fastparquet", columns=["problem"])
    full, pref = set(), set()
    for q in df["problem"]:
        n = norm(q)
        if len(n) < 40:
            continue
        full.add(n)
        pref.add(n[:160])
    print(f"MATH dedup guard: {len(full)} problems")
    return full, pref


def clean_solution(sol):
    out = []
    for ln in str(sol).split("\n"):
        t = ln.strip()
        if re.fullmatch(r"\d+\s*BOD", t):
            continue
        if re.search(r"TOTAL\s+\d+\s+POINTS?", t, re.I):
            continue
        out.append(ln)
    return "\n".join(out).strip()


def main():
    full, pref = math_dedup_set()
    frames = []
    for s in SHARDS:
        p = hf_hub_download("open-r1/OpenR1-Math-220k", s, repo_type="dataset")
        frames.append(pd.read_parquet(p, engine="fastparquet", columns=COLS))
        print("loaded", s, len(frames[-1]))
    df = pd.concat(frames, ignore_index=True)
    print("raw rows:", len(df))

    stats = Counter()
    seen = set()
    items = []
    for r in df.to_dict("records"):
        src = str(r.get("source", ""))
        if src in BAD_SOURCES:
            stats["bad_source"] += 1
            continue
        ans = str(r.get("answer", "")).strip()
        sol = clean_solution(r.get("solution", ""))
        if not ans:
            stats["no_answer"] += 1
            continue
        if not (200 <= len(sol) <= 6000):
            stats["sol_len"] += 1
            continue
        try:
            cc = int(r.get("correctness_count") or 0)
        except Exception:
            cc = 0
        if cc < 1:
            stats["unverified"] += 1
            continue
        if str(r.get("question_type")) == "other":
            stats["qtype_other"] += 1
            continue
        n = norm(r.get("problem", ""))
        if len(n) < 40:
            stats["short_problem"] += 1
            continue
        if n in full or n[:160] in pref:
            stats["math_overlap"] += 1
            continue
        if n in seen:
            stats["dup"] += 1
            continue
        seen.add(n)
        items.append({
            "problem": str(r["problem"]).strip(),
            "solution": sol,
            "answer": ans,
            "source": src,
            "problem_type": str(r.get("problem_type", "")),
            "uuid": str(r.get("uuid", "")),
            "correctness_count": cc,
        })
    print("filter stats:", dict(stats))
    print("qualifying:", len(items))

    rng = random.Random(SEED)
    rng.shuffle(items)
    picked = items[:TARGET]

    sysmsg = "You are a careful, precise reasoning assistant."
    out = []
    for i, it in enumerate(picked):
        user = (it["problem"] +
                "\n\nThink step by step, then give the final answer in \\boxed{}.")
        assistant = it["solution"].rstrip() + "\n\n\\boxed{" + it["answer"] + "}"
        out.append({
            "id": f"authmath-{i}",
            "category": "authentic_math",
            "messages": [
                {"role": "system", "content": sysmsg},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "meta": {"source": it["source"], "problem_type": it["problem_type"],
                     "verified": it["correctness_count"], "origin": "open-r1/OpenR1-Math-220k"},
        })
    path = os.path.join(DATA, "authentic_math.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("saved", path, len(out))
    print("by source:", dict(Counter(o["meta"]["source"] for o in out)))
    print("by type:", dict(Counter(o["meta"]["problem_type"] for o in out)))


if __name__ == "__main__":
    main()
