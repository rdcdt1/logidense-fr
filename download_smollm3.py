from huggingface_hub import snapshot_download

p = snapshot_download("HuggingFaceTB/SmolLM3-3B",
                      local_dir="/home/rdcdt/models/SmolLM3-3B")
print("downloaded to", p, flush=True)