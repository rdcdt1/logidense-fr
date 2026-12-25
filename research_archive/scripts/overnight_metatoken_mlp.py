"""Overnight orchestrator for the MLP-only LoRA meta-token variant (attention
frozen, only gate/up/down adapt + new embeddings). Tests whether bleed is
attention-specific: MLP adaptation may learn the symbolic skill without
disrupting native attention-based logic. Waits for adapter -> eval -> verdict.
"""
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
AD = os.path.join(ROOT, "adapters", "smollm3_metatoken_mlp")
LOG = os.path.join(ROOT, "results", "overnight_metatoken_mlp_log.txt")
OUT = os.path.join(ROOT, "results", "metatoken_eval_mlp_output.txt")
VERDICT = os.path.join(ROOT, "results", "metatoken_verdict_mlp.txt")


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


log("mlp orchestrator started; waiting for training adapter")
while not os.path.exists(os.path.join(AD, "new_embed_rows.pt")):
    time.sleep(60)
log("adapter saved; waiting 30s for GPU release")
time.sleep(30)
log("running bleed/skill eval (MLP-only LoRA variant)")
cmd = ["wsl", "-d", "Debian", "--", "bash", "-lc",
       "~/ldf-venv/bin/python -u /mnt/c/Users/Iphone/logidense-fr/eval_metatoken.py "
       "--n 50 --adapter /mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_metatoken_mlp "
       "--verdict /mnt/c/Users/Iphone/logidense-fr/results/metatoken_verdict_mlp.txt"]
r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
with open(OUT, "w", encoding="utf-8") as f:
    f.write((r.stdout or "") + "\n---STDERR---\n" + (r.stderr or ""))
log(f"eval exit={r.returncode}")
if os.path.exists(VERDICT):
    for line in open(VERDICT, encoding="utf-8"):
        log(line.strip())
log("mlp orchestrator done")