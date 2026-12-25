"""Overnight chain (user asleep): after the native_mg transfer eval lands, run the
zero-training loop probe on it; then wait for the native_mg_v2 skill-upgrade run,
download, transfer-eval, and loop-probe it. GPU jobs serialized. The native_mg
transfer eval itself is produced by watch_mg_eval.py; native_mg_v2 is launched
separately (modal_rlvr_mg_v2.py) once its upgraded traces are verified.
"""
import os
import subprocess
import sys
import time

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"
REPO = r"C:\Users\Iphone\logidense-fr"
FILES = ["adapter_config.json", "adapter_model.safetensors",
         "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def get(remote, local):
    p = subprocess.run(["modal", "volume", "get", "rlvr-ckpts", remote, local],
                       capture_output=True, text=True, env=os.environ)
    return p.returncode == 0


def wait_file(path):
    while not os.path.exists(path):
        time.sleep(120)


def run(cmd):
    print("RUN:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=REPO, env=os.environ)
    print(f"  exit {r.returncode}", flush=True)
    return r.returncode


def probe(adapter, label):
    run([sys.executable, os.path.join(REPO, "loop_probe.py"),
         "--adapter", adapter, "--n", "60", "--tmax", "4", "--hard", "--label", label])


# 1) loop probe on native_mg once its transfer eval verdict exists
print("waiting for native_mg transfer verdict...", flush=True)
wait_file(os.path.join(REPO, "results", "native_mg_transfer_verdict.txt"))
probe(os.path.join(REPO, "adapters", "native_mg"), "loop_probe_mg")

# 2) native_mg_v2 skill-upgrade: wait final, download, eval, probe
dest = os.path.join(REPO, "adapters", "native_mg_v2")
os.makedirs(dest, exist_ok=True)
print("waiting for /native_mg_v2/final ...", flush=True)
while not get("/native_mg_v2/final/adapter_config.json",
              os.path.join(dest, "adapter_config.json")):
    time.sleep(120)
print("native_mg_v2 final detected; downloading...", flush=True)
for f in FILES:
    get(f"/native_mg_v2/final/{f}", os.path.join(dest, f))
get("/native_mg_v2/telemetry.jsonl", os.path.join(dest, "telemetry.jsonl"))
run([sys.executable, os.path.join(REPO, "eval_rlvr_transfer.py"),
     "--adapter", dest, "--plain", "--n", "50", "--label", "native_mg_v2",
     "--bs", "4", "--max-new", "1024"])
probe(dest, "loop_probe_mg_v2")
print("OVERNIGHT MG CHAIN COMPLETE", flush=True)
