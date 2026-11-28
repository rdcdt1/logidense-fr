import requests
ds = "hafidhsoekma/physics-olympiad-multilingual-train"
try:
    r = requests.get("https://datasets-server.huggingface.co/size",
                     params={"dataset": ds}, timeout=40)
    for c in r.json().get("size", {}).get("configs", []):
        if c.get("config") == "tofi":
            print("tofi size:", c)
except Exception as e:
    print("size ERR", repr(e)[:120])
rr = requests.get("https://datasets-server.huggingface.co/rows",
                  params={"dataset": ds, "config": "tofi", "split": "english",
                          "offset": 0, "length": 3}, timeout=40)
j = rr.json()
print("num_rows_total:", j.get("num_rows_total"))
for row in j.get("rows", []):
    d = row["row"]
    print("="*50)
    print("fields:", list(d.keys()))
    for k, v in d.items():
        print(f"  {k}: {str(v)[:400]}")
