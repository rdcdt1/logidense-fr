import os
import subprocess
import sys
import time

os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
ROOT = r"C:\Users\Iphone\logidense-fr"
verdict = os.path.join(ROOT, "results", "code_hard_qwen3_transfer_verdict.txt")
print("waiting for APPS eval to free GPU...", flush=True)
while not os.path.exists(verdict):
    time.sleep(60)
print("APPS done; running LiveCodeBench eval (base vs trained Qwen3-4B)...", flush=True)
subprocess.run(
    [sys.executable, "-u", "eval_rlvr_transfer.py",
     "--adapter", "adapters/native_mg_v2_final", "--plain", "--cats", "code_live",
     "--n", "50", "--label", "code_live_qwen3", "--bs", "4", "--max-new", "1024"],
    cwd=ROOT, env=os.environ)
print("LiveCodeBench eval done", flush=True)
