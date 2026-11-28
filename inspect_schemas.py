from huggingface_hub import hf_hub_download
import pandas as pd

SPECS = [
    ("MATH", "qwedsacf/competition_math", "data/train-00000-of-00001-7320a6f3aba8ebd2.parquet"),
    ("ARC", "allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
    ("HumanEval", "openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
]
for name, repo, fn in SPECS:
    path = hf_hub_download(repo, fn, repo_type="dataset")
    df = pd.read_parquet(path, engine="fastparquet")
    print(f"=== {name}: {len(df)} rows, cols={list(df.columns)}")
    r = df.iloc[0].to_dict()
    for k, v in r.items():
        print(f"   {k}: {str(v)[:110]}")
    print()