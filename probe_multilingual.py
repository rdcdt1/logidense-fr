import requests
for ds in ["hafidhsoekma/physics-olympiad-multilingual-train",
           "panjaitangelita/physics-olympiad-dataset"]:
    print("="*60)
    print(ds)
    try:
        r = requests.get("https://datasets-server.huggingface.co/splits",
                         params={"dataset": ds}, timeout=40)
        splits = r.json().get("splits", [])
        cfgs = {}
        for s in splits:
            cfgs.setdefault(s.get("config"), []).append(s.get("split"))
        print("  num configs:", len(cfgs))
        for c, sp in cfgs.items():
            print(f"   config={c}  splits={sp}")
    except Exception as e:
        print("  ERR", repr(e)[:160])
