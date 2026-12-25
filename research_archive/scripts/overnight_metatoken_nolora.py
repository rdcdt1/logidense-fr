"""Overnight orchestrator for the ZERO-LoRA meta-token variant (only new
embeddings train, base fully frozen). Tests whether bleed comes from the LoRA
or the new tokens themselves. Waits for adapter save -> eval -> verdict.
"""
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
AD = os.path.join(ROOT, "adapters", "smollm3_metatoken_nolora")
LOG = os.path.join(ROOT, "results", "overnight_metatoken_nolora_log.txt")
OUT = os.path.join(ROOT, "results", "metatoken_eval_nolora_output.txt")
VERDICT = os.path.join(ROOT, "results", "metatoken_verdict_nolora.txt")


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


log("nolora orchestrator started; waiting for training adapter")
while not os.path.exists(os.path.join(AD, "new_embed_rows.pt")):
    time.sleep(60)
log("adapter saved; waiting 30s for GPU release")
time.sleep(30)
log("running bleed/skill eval (zero-LoRA variant)")
cmd = ["wsl", "-d", "Debian", "--", "bash", "-lc",
       "~/ldf-venv/bin/python -u /mnt/c/Users/Iphone/logidense-fr/eval_metatoken.py "
       "--n 50 --adapter /mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_metatoken_nolora "
       "--verdict /mnt/c/Users/Iphone/logidense-fr/results/metatoken_verdict_nolora.txt"]
r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
with open(OUT, "w", encoding="utf-8") as f:
    f.write((r.stdout or "") + "\n---STDERR---\n" + (r.stderr or ""))
log(f"eval exit={r.returncode}")
if os.path.exists(VERDICT):
    for line in open(VERDICT, encoding="utf-8"):
        log(line.strip())
log("nolora orchestrator done")