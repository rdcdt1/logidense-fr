"""Overnight orchestrator: wait for meta-token training to save its adapter,
then run the bleed/skill eval automatically and log the verdict. GPU-exclusive
(eval starts only after training releases the GPU). Results -> results/
metatoken_eval_output.txt; the agent interprets and reports on completion.
"""
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
AD = os.path.join(ROOT, "adapters", "smollm3_metatoken")
LOG = os.path.join(ROOT, "results", "overnight_metatoken_log.txt")
OUT = os.path.join(ROOT, "results", "metatoken_eval_output.txt")


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


log("overnight metatoken orchestrator started; waiting for training adapter")
while not os.path.exists(os.path.join(AD, "new_embed_rows.pt")):
    time.sleep(60)
log("training adapter saved; waiting 30s for GPU release")
time.sleep(30)
log("running bleed/skill eval (BBH + held-out meta-token logic, n=50)")
cmd = ["wsl", "-d", "Debian", "--", "bash", "-lc",
       "~/ldf-venv/bin/python -u /mnt/c/Users/Iphone/logidense-fr/eval_metatoken.py --n 50"]
r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
so, se = r.stdout or "", r.stderr or ""
with open(OUT, "w", encoding="utf-8") as f:
    f.write(so + "\n---STDERR---\n" + se)
log(f"eval exit={r.returncode}")
verdict = os.path.join(ROOT, "results", "metatoken_verdict.txt")
if os.path.exists(verdict):
    for line in open(verdict, encoding="utf-8"):
        log(line.strip())
else:
    for line in so.splitlines():
        if "BLEED" in line or "SKILL" in line:
            log(line)
log("overnight metatoken orchestrator done")