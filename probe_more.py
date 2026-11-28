from huggingface_hub import HfApi

api = HfApi()
CANDIDATES = [
    ("MATH(lighteval)", "lighteval/MATH"),
    ("MATH(qwedsacf)", "qwedsacf/competition_math"),
    ("MATH(hendrycks)", "hendrycks/math"),
    ("MBPP(code)", "google-research-datasets/mbpp"),
    ("miniF2F(proof)", "cat-f2f/miniF2F"),
    ("GSM8K", "openai/gsm8k"),
    ("HumanEval(code)", "openai/openai_humaneval"),
    ("ARC(science)", "allenai/ai2_arc"),
]
for name, ds in CANDIDATES:
    try:
        files = api.list_repo_files(ds, repo_type="dataset")
        data = [f for f in files if f.endswith((".parquet", ".json", ".jsonl", ".csv"))]
        print(f"{name}: OK -> {data[:4]}")
    except Exception as e:
        print(f"{name}: ERR {str(e)[:80]}")