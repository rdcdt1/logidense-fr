"""Build AUTHENTIC science (physics) reasoning SFT from multimodal-reasoning-lab/Physics.
Keep only fully TEXT-ONLY problems (no problem/reasoning images) so they suit the
text-only model, with a substantial reasoning trace + final answer.
Output: data/authentic_science.jsonl
"""
import gc
import json
import os
import random
from collections import Counter

from huggingface_hub import hf_hub_download
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
TARGET = 1000
SEED = 0
IMG_COLS = ["problem_image_1", "problem_image_2", "reasoning_image_1",
            "reasoning_image_2", "reasoning_image_3", "reasoning_image_4"]
TEXT_COLS = ["Question", "Text Reasoning Trace", "Final Answer"]
SHARDS = ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]


def main():
    items = []
    stats = Counter()
    for s in SHARDS:
        p = hf_hub_download("multimodal-reasoning-lab/Physics", s, repo_type="dataset")
        path_cols = [c + ".path" for c in IMG_COLS]
        df = pd.read_parquet(p, engine="fastparquet", columns=TEXT_COLS + path_cols)
        stats["raw"] += len(df)
        for r in df.to_dict("records"):
            if any(r.get(c) is not None for c in path_cols):
                stats["has_image"] += 1
                continue
            q = str(r.get("Question") or "").strip()
            tr = str(r.get("Text Reasoning Trace") or "").strip()
            ans = str(r.get("Final Answer") or "").strip()
            if len(q) < 80:
                stats["short_q"] += 1
                continue
            if not (300 <= len(tr) <= 7000):
                stats["trace_len"] += 1
                continue
            if not ans or len(ans) > 2000:
                stats["bad_ans"] += 1
                continue
            items.append({"q": q, "trace": tr, "ans": ans})
        del df
        gc.collect()
        print("after", s, "kept so far:", len(items))
    print("stats:", dict(stats))
    print("text-only qualifying:", len(items))

    rng = random.Random(SEED)
    rng.shuffle(items)
    picked = items[:TARGET]
    sysmsg = "You are a careful, precise reasoning assistant."
    out = []
    for i, it in enumerate(picked):
        user = it["q"] + "\n\nThink step by step, then give the final answer."
        assistant = it["trace"].rstrip() + "\n\nFinal Answer: " + it["ans"]
        out.append({
            "id": f"phys-{i}", "category": "authentic_science",
            "messages": [
                {"role": "system", "content": sysmsg},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "meta": {"source": "multimodal-reasoning-lab/Physics", "domain": "physics"},
        })
    path = os.path.join(DATA, "authentic_science.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("saved", path, len(out))


if __name__ == "__main__":
    main()
