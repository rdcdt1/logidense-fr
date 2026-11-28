"""Probe authentic competition-math datasets on HF (schema + sample)."""
import requests, time

CANDS = [
    ("AI-MO/aimo-validation-aime", "default", "train"),
    ("HuggingFaceH4/aimo-validation-aime", "default", "train"),
    ("camel-ai/aimo", "default", "train"),
    ("AI-MO/NuminaMath-CoT", "default", "train"),
    ("open-r1/OpenR1-Math-220k", "default", "train"),
]

for ds, cfg, split in CANDS:
    try:
        r = requests.get(
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": ds, "config": cfg, "split": split,
                    "offset": 0, "length": 2},
            timeout=40)
        j = r.json()
        rows = j.get("rows", [])
        print("==", ds, "| status", r.status_code,
              "| total", j.get("num_rows_total"))
        if rows:
            row = rows[0]["row"]
            print("   fields:", list(row.keys()))
            for k, v in row.items():
                print(f"   {k}: {str(v)[:220]}")
        elif "error" in j:
            print("   error:", str(j["error"])[:200])
    except Exception as e:
        print("==", ds, "ERR", repr(e)[:160])
    time.sleep(2)
