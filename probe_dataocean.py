from huggingface_hub import HfApi
api = HfApi()
for ds in ["DataoceanAI/Competition-level_Mathematics_Physics_Reasoning_Corpus",
           "DataoceanAI/University-level_Mathematics_Physics_Chemistry_Computer_Science_Reasoning_Corpus"]:
    print("="*60)
    print(ds)
    try:
        info = api.repo_info(ds, repo_type="dataset", files_metadata=True)
        for s in info.siblings[:30]:
            sz = getattr(s, "size", None) or 0
            print(f"   {s.rfilename}  {sz/1e6:.2f} MB")
    except Exception as e:
        print("   ERR", repr(e)[:160])
