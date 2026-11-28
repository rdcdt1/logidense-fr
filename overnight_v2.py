"""Overnight v2 orchestrator (runs after the v1 frontier train->eval completes).

1. Wait for the v1 frontier orchestrator to finish (GPU free).
2. Merge the v2 corpus (auto-discovers teacher_mode1_v2*.jsonl incl. mega_b/c/opus).
3. Train SmolLM3 on v2 (142-token dictionary, MLP-only, capped to fit overnight).
4. Eval v2 transfer (Big-5 + disjunctive, fast budget) -> frontier_v2_verdict.txt.

Logs to results/overnight_v2_log.txt. Designed to run unattended overnight.
"""
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, "results", "overnight_v2_log.txt")
V1_LOG = os.path.join(ROOT, "results", "overnight_frontier_log.txt")
V1_VERDICT = os.path.join(ROOT, "results", "frontier_verdict.txt")
AD = os.path.join(ROOT, "adapters", "smollm3_frontier_v2")
V2_DATA = os.path.join(ROOT, "data", "teacher_mode1_v2_merged.jsonl")
TRAIN_OUT = os.path.join(ROOT, "results", "frontier_v2_train_output.txt")
EVAL_OUT = os.path.join(ROOT, "results", "frontier_v2_eval_output.txt")
VERDICT = os.path.join(ROOT, "results", "frontier_v2_verdict.txt")


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wsl(pyargs):
    return ["wsl", "-d", "Debian", "--", "bash", "-lc",
            "~/ldf-venv/bin/python -u " + pyargs]


def run(cmd, outfile):
    r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    with open(outfile, "w", encoding="utf-8") as f:
        f.write((r.stdout or "") + "\n---STDERR---\n" + (r.stderr or ""))
    return r.returncode


def v1_done():
    if os.path.exists(V1_VERDICT):
        return True
    if os.path.exists(V1_LOG):
        try:
            return "frontier orchestrator done" in open(V1_LOG, encoding="utf-8").read()
        except Exception:
            return False
    return False


log("v2 orchestrator started; waiting for v1 frontier to finish")
deadline = time.time() + 8 * 3600
while not v1_done() and time.time() < deadline:
    time.sleep(60)
if v1_done():
    log("v1 frontier finished; GPU free")
else:
    log("WARNING: 8h timeout waiting for v1; proceeding anyway")
time.sleep(30)

# 1. Merge v2 corpus (picks up mega_b / mega_c / opus if present).
log("merging v2 corpus")
rc = run(wsl("/mnt/c/Users/Iphone/logidense-fr/merge_teacher_mode1.py --dict v2"),
         os.path.join(ROOT, "results", "frontier_v2_merge_output.txt"))
log(f"v2 merge exit={rc}")
if not os.path.exists(V2_DATA):
    log("no v2 merged corpus; abort")
    raise SystemExit(1)

# 2. Train v2 (142 tokens, MLP-only, capped 16000 traces x 2 epochs to fit overnight).
log("training v2 MLP-only adapter (142 tokens, <=16000 traces, 2 epochs)")
rc = run(wsl(
    "/mnt/c/Users/Iphone/logidense-fr/train_metatoken.py "
    "--model /home/rdcdt/models/SmolLM3-3B "
    "--data /mnt/c/Users/Iphone/logidense-fr/data/teacher_mode1_v2_merged.jsonl "
    "--out /mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_frontier_v2 "
    "--meta meta_tokens_v2.json --target mlp --lora-r 8 --epochs 2 --lr 5e-5 "
    "--max-len 512 --max-traces 16000"), TRAIN_OUT)
log(f"v2 train exit={rc}")
if rc != 0 or not os.path.exists(os.path.join(AD, "new_embed_rows.pt")):
    log("v2 training failed or adapter not saved; aborting eval")
    raise SystemExit(1)
log("v2 adapter saved; waiting 30s for GPU release")
time.sleep(30)

# 3. Eval v2 transfer.
log("running v2 Big-5 + disjunctive transfer eval (max-new 4096)")
rc = run(wsl(
    "/mnt/c/Users/Iphone/logidense-fr/eval_mode1.py --n 50 "
    "--adapter /mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_frontier_v2 "
    "--max-new 4096 --disj-max-new 2048 --bs 1 --label frontier_v2 "
    "--verdict /mnt/c/Users/Iphone/logidense-fr/results/frontier_v2_verdict.txt"), EVAL_OUT)
log(f"v2 eval exit={rc}")
if os.path.exists(VERDICT):
    for line in open(VERDICT, encoding="utf-8"):
        log(line.strip())
log("v2 orchestrator done")