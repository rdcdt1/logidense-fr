from huggingface_hub import HfApi
api = HfApi()
info = api.repo_info("multimodal-reasoning-lab/Physics", repo_type="dataset",
                     files_metadata=True)
tot = 0
for s in info.siblings:
    sz = getattr(s, "size", None) or 0
    tot += sz
    print(f"  {s.rfilename}  {sz/1e6:.2f} MB")
print(f"TOTAL {tot/1e6:.1f} MB")
