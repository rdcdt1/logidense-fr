from huggingface_hub import HfApi
api = HfApi()
for term in ["physics olympiad", "chemistry olympiad", "IPhO", "science olympiad",
             "physics problems solutions", "science exam"]:
    print("="*60)
    print("SEARCH:", term)
    try:
        ds = list(api.list_datasets(search=term, limit=12))
        for d in ds:
            print(f"  {d.id}  (downloads={getattr(d,'downloads',None)})")
    except Exception as e:
        print("  ERR", repr(e)[:140])
