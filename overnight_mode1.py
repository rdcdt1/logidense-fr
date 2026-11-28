"""Overnight orchestrator for the diverse mode-1 meta-token experiment.
Waits for the MLP-only adapter trained on NL->symbolic->NL traces, then runs
the full Big-5 + disjunctive TRANSFER eval (vs base) and logs the verdict.
"""
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
AD = os.path.join(ROOT, "adapters", "smollm3_mode1")
LOG = os.path.join(ROOT, "results", "overnight_mode1_log.txt")
OUT = os.path.join(ROOT, "results", "mode1_eval_output.txt")
VERDICT = os.path.join(ROOT, "results", "mode1_verdict.txt")


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


log("mode1 orchestrator started; waiting for training adapter")
while not os.path.exists(os.path.join(AD, "new_embed_rows.pt")):
    time.sleep(60)
log("adapter saved; waiting 30s for GPU release")
time.sleep(30)
log("running full Big-5 + disjunctive transfer eval (mode-1)")
cmd = ["wsl", "-d", "Debian", "--", "bash", "-lc",
       "~/ldf-venv/bin/python -u /mnt/c/Users/Iphone/logidense-fr/eval_mode1.py "
       "--n 50 --adapter /mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_mode1 "
       "--verdict /mnt/c/Users/Iphone/logidense-fr/results/mode1_verdict.txt"]
r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
with open(OUT, "w", encoding="utf-8") as f:
    f.write((r.stdout or "") + "\n---STDERR---\n" + (r.stderr or ""))
log(f"eval exit={r.returncode}")
if os.path.exists(VERDICT):
    for line in open(VERDICT, encoding="utf-8"):
        log(line.strip())
log("mode1 orchestrator done")