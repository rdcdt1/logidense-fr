import requests, time
CANDS = ["DataoceanAI/Competition-level_Mathematics_Physics_Reasoning_Corpus",
         "DataoceanAI/University-level_Mathematics_Physics_Chemistry_Computer_Science_Reasoning_Corpus",
         "multimodal-reasoning-lab/Physics"]
for ds in CANDS:
    print("="*66)
    print("DATASET:", ds)
    try:
        r = requests.get("https://datasets-server.huggingface.co/size",
                         params={"dataset": ds}, timeout=40)
        sj = r.json().get("size", {}).get("dataset", {})
        print("  num_rows:", sj.get("num_rows"))
    except Exception as e:
        print("  size ERR", repr(e)[:100])
    try:
        r = requests.get("https://datasets-server.huggingface.co/splits",
                         params={"dataset": ds}, timeout=40)
        splits = r.json().get("splits", [])
        print("  splits:", [(s.get("config"), s.get("split")) for s in splits][:8])
        if splits:
            cfg, sp = splits[0].get("config"), splits[0].get("split")
            rr = requests.get("https://datasets-server.huggingface.co/rows",
                              params={"dataset": ds, "config": cfg, "split": sp,
                                      "offset": 0, "length": 1}, timeout=40)
            rows = rr.json().get("rows", [])
            if rows:
                row = rows[0]["row"]
                print("  fields:", list(row.keys()))
                for k, v in row.items():
                    print(f"    {k}: {str(v)[:400]}")
    except Exception as e:
        print("  ERR", repr(e)[:140])
    time.sleep(2)
