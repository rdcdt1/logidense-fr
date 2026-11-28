from huggingface_hub import snapshot_download

p = snapshot_download("microsoft/Phi-4-mini-instruct",
                      local_dir="/home/rdcdt/models/Phi-4-mini-instruct")
print("downloaded to", p, flush=True)