"""Queue: wait for the n=150 confirmation eval to free the GPU, then evaluate
stock Qwen2.5-3B-Instruct (last-gen same-size of Qwen3-4B) on the identical
n=50 protocol (seed 999, cot prompts, greedy, max_new 1024, 4-bit nf4).

Runs Big-5, then APPS (code_hard), then LiveCodeBench (code_live).
Verdicts: results/qwen25_3b_{stock,hard,live}_stock_verdict.txt
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(ROOT, "models", "Qwen2.5-3B-Instruct")


def gpu_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return 10**9


def model_ready():
    idx = os.path.join(MODEL, "model.safetensors.index.json")
    if not os.path.exists(idx):
        return False
    with open(idx, encoding="utf-8") as f:
        w = json.load(f)["weight_map"]
    return all(os.path.exists(os.path.join(MODEL, fn)) for fn in set(w.values()))


print("waiting for n=150 eval to free the GPU...", flush=True)
ticks = 0
while gpu_used_mib() >= 1500:
    time.sleep(120)
    ticks += 1
    if ticks % 15 == 0:
        print(f"still waiting ({ticks*2} min)...", flush=True)
print("GPU free.", flush=True)

while not model_ready():
    print("model download not complete yet; waiting...", flush=True)
    time.sleep(60)
print("Qwen2.5-3B-Instruct weights ready; starting comparison", flush=True)

env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
runs = [
    ("Big-5", ["--cats", "bbh,mmlu_pro,math_bench,code_creation,arc", "--label", "qwen25_3b_stock"]),
    ("APPS", ["--cats", "code_hard", "--label", "qwen25_3b_hard"]),
    ("LiveCodeBench", ["--cats", "code_live", "--label", "qwen25_3b_live"]),
]
for name, extra in runs:
    cmd = [sys.executable, "-u", os.path.join(ROOT, "eval_stock_model.py"),
           "--model", MODEL, "--n", "50", "--max-new", "1024", "--bs", "4"] + extra
    print(f"=== {name} ===", flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env=env)
    if r.returncode != 0:
        print(f"{name} FAILED rc={r.returncode}", flush=True)
        sys.exit(r.returncode)
print("Qwen2.5-3B comparison complete", flush=True)
