from huggingface_hub import hf_hub_download
import pandas as pd
from collections import Counter

IMG = ["problem_image_1", "problem_image_2", "reasoning_image_1",
       "reasoning_image_2", "reasoning_image_3", "reasoning_image_4"]
path_cols = [c + ".path" for c in IMG]
nullct = Counter()
total = 0
no_problem_img = 0
sample = None
for s in ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]:
    p = hf_hub_download("multimodal-reasoning-lab/Physics", s, repo_type="dataset")
    df = pd.read_parquet(p, engine="fastparquet",
                         columns=["Question", "Text Reasoning Trace"] + path_cols)
    for r in df.to_dict("records"):
        total += 1
        for c in path_cols:
            if r.get(c) is None:
                nullct[c] += 1
        pimg = r.get("problem_image_1.path") is not None or \
               r.get("problem_image_2.path") is not None
        if not pimg:
            no_problem_img += 1
            if sample is None:
                sample = r
print("total:", total)
print("null counts per image path:", dict(nullct))
print("rows with NO problem image:", no_problem_img)
if sample:
    print("SAMPLE no-problem-image Question:", str(sample["Question"])[:300])
    print("SAMPLE trace:", str(sample["Text Reasoning Trace"])[:400])
