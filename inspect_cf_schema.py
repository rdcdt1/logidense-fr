from huggingface_hub import hf_hub_download
import pandas as pd
p = hf_hub_download("open-r1/codeforces", "data/train-00000-of-00011.parquet",
                    repo_type="dataset")
df = pd.read_parquet(p, engine="fastparquet")
print("COLUMNS:", list(df.columns))
print("\nDTYPES:")
print(df.dtypes)
r = df.iloc[0].to_dict()
for k in df.columns:
    if k in ("description","input_format","output_format","editorial","note","title"):
        continue
    print("="*50)
    print(k, "=>", str(r[k])[:400])
