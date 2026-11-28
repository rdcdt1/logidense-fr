"""Download the full open-r1/codeforces dataset and build an authentic
high-level coding corpus: hard problems (rating>=1600) with editorials and
test cases. Kept as a training source (NOT an eval benchmark)."""
import json
from huggingface_hub import hf_hub_download
import pandas as pd

SHARDS = [f"data/train-{i:05d}-of-00011.parquet" for i in range(11)]
frames = []
for s in SHARDS:
    p = hf_hub_download("open-r1/codeforces", s, repo_type="dataset")
    frames.append(pd.read_parquet(p, engine="fastparquet"))
df = pd.concat(frames, ignore_index=True)
print("total problems:", len(df))

hard = df[(df["rating"] >= 1600) & df["editorial"].notna()].copy()
print("hard (>=1600) with editorial:", len(hard))

cols = ["id", "title", "description", "input_format", "output_format",
        "note", "editorial", "rating", "tags", "generated_tests",
        "generated_checker", "executable"]
recs = hard[cols].to_dict("records")
with open(r"data/codeforces_hard.jsonl", "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
print("saved data/codeforces_hard.jsonl:", len(recs))