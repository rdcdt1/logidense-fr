"""Wait for v3 final checkpoint on Modal volume, download it, run transfer eval.

Chains v3 training completion -> local transfer eval autonomously (overnight).
Polls by attempting to fetch meta.json (robust to `volume ls` filename truncation).
"""
import os
import subprocess
import sys
import time

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"
REPO = r"C:\Users\Iphone\logidense-fr"
DEST = os.path.join(REPO, "adapters", "rlvr_v3_final")
FILES = ["adapter_config.json", "adapter_model.safetensors", "new_embed_rows.pt",
         "meta.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
os.makedirs(DEST, exist_ok=True)


def get(remote, local):
    p = subprocess.run(["modal", "volume", "get", "rlvr-ckpts", remote, local],
                       capture_output=True, text=True, env=os.environ)
    return p.returncode == 0


print("waiting for v3 final checkpoint on volume...", flush=True)
while not get("/rlvr_v3/final/meta.json", os.path.join(DEST, "meta.json")):
    time.sleep(120)
print("v3 final detected; downloading files...", flush=True)
for f in FILES:
    if not get(f"/rlvr_v3/final/{f}", os.path.join(DEST, f)):
        print(f"WARN: failed to fetch {f}", flush=True)
print("starting v3 transfer eval...", flush=True)
r = subprocess.run([sys.executable, os.path.join(REPO, "eval_rlvr_transfer.py"),
                    "--adapter", DEST, "--n", "50", "--label", "rlvr_v3",
                    "--bs", "4", "--max-new", "1024"],
                   cwd=REPO, env=os.environ)
print(f"v3 transfer eval finished (exit {r.returncode})", flush=True)
