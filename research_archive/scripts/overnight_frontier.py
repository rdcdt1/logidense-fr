"""Orchestrator: train SmolLM3 on the merged frontier mode-1 corpus (MLP-only
meta-token recipe), then run the Big-5 + disjunctive TRANSFER eval (vs base) with
a fast 4096 thinking budget, and log the verdict.

Replaces the slow procedural-mode1 eval as the priority experiment.
"""
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
AD = os.path.join(ROOT, "adapters", "smollm3_frontier")
LOG = os.path.join(ROOT, "results", "overnight_frontier_log.txt")
TRAIN_OUT = os.path.join(ROOT, "results", "frontier_train_output.txt")
EVAL_OUT = os.path.join(ROOT, "results", "frontier_eval_output.txt")
VERDICT = os.path.join(ROOT, "results", "frontier_verdict.txt")
DATA = os.path.join(ROOT, "data", "teacher_mode1_merged.jsonl")


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wsl(pyargs):
    return ["wsl", "-d", "Debian", "--", "bash", "-lc",
            "~/ldf-venv/bin/python -u " + pyargs]


log("frontier orchestrator started")
if not os.path.exists(DATA):
    log(f"missing merged corpus {DATA}; abort")
    raise SystemExit(1)

# 1. Train MLP-only meta-token adapter on the frontier corpus.
train_cmd = wsl(
    f"/mnt/c/Users/Iphone/logidense-fr/train_metatoken.py "
    f"--model /home/rdcdt/models/SmolLM3-3B "
    f"--data /mnt/c/Users/Iphone/logidense-fr/data/teacher_mode1_merged.jsonl "
    f"--out /mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_frontier "
    f"--target mlp --lora-r 8 --epochs 3 --lr 5e-5 --max-len 512")
log("training frontier MLP-only adapter (merged corpus, 3 epochs)")
r = subprocess.run(train_cmd, capture_output=True, encoding="utf-8", errors="replace")
with open(TRAIN_OUT, "w", encoding="utf-8") as f:
    f.write((r.stdout or "") + "\n---STDERR---\n" + (r.stderr or ""))
log(f"train exit={r.returncode}")
if r.returncode != 0 or not os.path.exists(os.path.join(AD, "new_embed_rows.pt")):
    log("training failed or adapter not saved; aborting eval")
    raise SystemExit(1)

log("adapter saved; waiting 30s for GPU release")
time.sleep(30)

# 2a. FAST gate (~10-15 min): quick no-bleed + gain check before the full eval.
gate_cmd = wsl(
    "/mnt/c/Users/Iphone/logidense-fr/eval_fast_gate.py "
    "--adapter /mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_frontier "
    "--n 20 --max-new 1536 --bs 4 --label frontier "
    "--verdict /mnt/c/Users/Iphone/logidense-fr/results/fast_gate_verdict.txt")
log("running FAST gate (no-bleed + gain, n=20)")
rg = subprocess.run(gate_cmd, capture_output=True, encoding="utf-8", errors="replace")
with open(os.path.join(ROOT, "results", "fast_gate_output.txt"), "w", encoding="utf-8") as f:
    f.write((rg.stdout or "") + "\n---STDERR---\n" + (rg.stderr or ""))
log(f"fast gate exit={rg.returncode}")
gate_verdict = os.path.join(ROOT, "results", "fast_gate_verdict.txt")
if os.path.exists(gate_verdict):
    for line in open(gate_verdict, encoding="utf-8"):
        log(line.strip())

# 2b. Full transfer eval (rigorous, n=50).
eval_cmd = wsl(
    f"/mnt/c/Users/Iphone/logidense-fr/eval_mode1.py --n 50 "
    f"--adapter /mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_frontier "
    f"--max-new 4096 --disj-max-new 2048 --bs 2 --label frontier "
    f"--verdict /mnt/c/Users/Iphone/logidense-fr/results/frontier_verdict.txt")
log("running frontier Big-5 + disjunctive transfer eval (max-new 4096)")
r = subprocess.run(eval_cmd, capture_output=True, encoding="utf-8", errors="replace")
with open(EVAL_OUT, "w", encoding="utf-8") as f:
    f.write((r.stdout or "") + "\n---STDERR---\n" + (r.stderr or ""))
log(f"eval exit={r.returncode}")
if os.path.exists(VERDICT):
    for line in open(VERDICT, encoding="utf-8"):
        log(line.strip())
log("frontier orchestrator done")