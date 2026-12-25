"""Wait for v4 final ckpt AND v3 eval to finish (local GPU free), then eval v4.

Serializes local transfer evals (v3 then v4) to avoid 8GB GPU contention.
"""
import os
import subprocess
import sys
import time

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"
REPO = r"C:\Users\Iphone\logidense-fr"
DEST = os.path.join(REPO, "adapters", "rlvr_v4_final")
FILES = ["adapter_config.json", "adapter_model.safetensors", "new_embed_rows.pt",
         "meta.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
V3_VERDICT = os.path.join(REPO, "results", "rlvr_v2_transfer_verdict.txt")
os.makedirs(DEST, exist_ok=True)


def get(remote, local):
    p = subprocess.run(["modal", "volume", "get", "rlvr-ckpts", remote, local],
                       capture_output=True, text=True, env=os.environ)
    return p.returncode == 0


print("waiting for v4 round2 checkpoint (halted early, no final)...", flush=True)
while not get("/rlvr_v4/round2/meta.json", os.path.join(DEST, "meta.json")):
    time.sleep(120)
print("v4 round2 detected; waiting for v3 eval to free the GPU...", flush=True)
while not os.path.exists(os.path.join(REPO, "results", "rlvr_v3_transfer_verdict.txt")):
    time.sleep(120)
print("downloading v4 files...", flush=True)
for f in FILES:
    if not get(f"/rlvr_v4/round2/{f}", os.path.join(DEST, f)):
        print(f"WARN: failed to fetch {f}", flush=True)
print("starting v4 transfer eval...", flush=True)
r = subprocess.run([sys.executable, os.path.join(REPO, "eval_rlvr_transfer.py"),
                    "--adapter", DEST, "--n", "50", "--label", "rlvr_v4",
                    "--bs", "4", "--max-new", "1024"],
                   cwd=REPO, env=os.environ)
print(f"v4 transfer eval finished (exit {r.returncode})", flush=True)
