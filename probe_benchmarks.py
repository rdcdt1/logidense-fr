import requests

CANDIDATES = [
    ("GPQA(science)", "Idavidrein/gpqa", "gpqa_main", "train"),
    ("MATH", "hendrycks/competition_math", "default", "train"),
    ("LogiQA", "lucasmccabe/logiqa", "default", "train"),
    ("FOLIO", "yale-nlp/FOLIO", "default", "train"),
    ("MBPP(code)", "google-research-datasets/mbpp", "full", "train"),
    ("MMLU-pro", "TIGER-Lab/MMLU-Pro", "default", "test"),
    ("BBH(logic)", "lukaemon/bbh", "logical_deduction_five_objects", "test"),
]
for name, ds, cfg, split in CANDIDATES:
    try:
        r = requests.get("https://datasets-server.huggingface.co/rows",
                         params={"dataset": ds, "config": cfg, "split": split,
                                 "offset": 0, "length": 1}, timeout=30)
        if r.status_code == 200:
            row = r.json().get("rows", [{}])[0].get("row", {})
            print(f"{name}: OK keys={list(row.keys())}")
        else:
            print(f"{name}: HTTP {r.status_code} {r.text[:90]}")
    except Exception as e:
        print(f"{name}: ERR {str(e)[:90]}")