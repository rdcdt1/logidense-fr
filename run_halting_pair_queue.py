"""Queue the paired H0-vs-H1 native halting eval (GO/NO-GO metric) after the
overnight chain (bg_4b4853ff) finishes. Runs only if the H1 final adapter exists.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
STATUS = (r"C:\Users\Iphone\.qwen\tmp\0b555532add1a3003f2d01cce25dcdb43d91ebcae530e905c11bda1226679f44"
          r"\background-shells\6dc94b52-4631-4ed7-bcd3-75bdfb9e3e90\shell-bg_b9880169.status")
FINAL = os.path.join(ROOT, "adapters", "native_mg_halt_local_v1", "final")
H0 = os.path.join(ROOT, "adapters", "native_mg_halt_stage_h0", "stage_h0")
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1")

print("waiting for H1 chain to finish...", flush=True)
while True:
    try:
        st = open(STATUS, encoding="utf-8").read().strip().lower()
    except OSError:
        st = "unknown"
    if st in ("completed", "failed", "cancelled"):
        print(f"chain status: {st}", flush=True)
        break
    time.sleep(120)

if not os.path.isdir(FINAL):
    print("no H1 final adapter — chain did not complete the pilot; skipping pair evals", flush=True)
    sys.exit(0)

for adapter, label in ((H0, "h0_pair"), (FINAL, "h1_pair")):
    cmd = [sys.executable, "-u", os.path.join(ROOT, "eval_halting_pair.py"),
           "--adapter", adapter, "--n", "60", "--label", label]
    print("CMD:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env=ENV)
    if r.returncode != 0:
        print(f"pair eval {label} FAILED rc={r.returncode}", flush=True)
print("HALTING PAIR EVALS DONE -> results/h0_pair_halting_pair.json + h1_pair_halting_pair.json", flush=True)
