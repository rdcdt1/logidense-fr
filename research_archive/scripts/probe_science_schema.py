import requests, time
CANDS = ["ByteDance-Seed/ScienceOlympiad",
         "hafidhsoekma/physics-olympiad-multilingual-train",
         "panjaitangelita/physics-olympiad-dataset"]
for ds in CANDS:
    print("="*66)
    print("DATASET:", ds)
    try:
        r = requests.get("https://datasets-server.huggingface.co/splits",
                         params={"dataset": ds}, timeout=40)
        j = r.json()
        splits = j.get("splits", [])
        print("  splits:", [(s.get("config"), s.get("split"), s.get("num_rows"))
                            for s in splits][:12])
        if splits:
            cfg, sp = splits[0].get("config"), splits[0].get("split")
            rr = requests.get("https://datasets-server.huggingface.co/rows",
                              params={"dataset": ds, "config": cfg, "split": sp,
                                      "offset": 0, "length": 2}, timeout=40)
            rows = rr.json().get("rows", [])
            if rows:
                row = rows[0]["row"]
                print("  fields:", list(row.keys()))
                for k, v in row.items():
                    print(f"    {k}: {str(v)[:260]}")
    except Exception as e:
        print("  ERR", repr(e)[:160])
    time.sleep(2)
