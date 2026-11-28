import os
import subprocess
import sys
import time

os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
ROOT = r"C:\Users\Iphone\logidense-fr"
verdict = os.path.join(ROOT, "results", "code_live_qwen3_transfer_verdict.txt")
print("waiting for code evals to free GPU...", flush=True)
while not os.path.exists(verdict):
    time.sleep(60)
print("running n=150 Big-5 + disjunctive confirmation (base vs trained Qwen3-4B)...", flush=True)
subprocess.run(
    [sys.executable, "-u", "eval_rlvr_transfer.py",
     "--adapter", "adapters/native_mg_v2_final", "--plain",
     "--cats", "bbh,mmlu_pro,math_bench,code_creation,arc,disjunctive",
     "--n", "150", "--label", "bign_qwen3_v2final", "--bs", "4", "--max-new", "1024"],
    cwd=ROOT, env=os.environ)
print("n=150 confirmation done", flush=True)
