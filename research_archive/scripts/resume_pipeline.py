"""Resume fix: continue from diverse_5fam's strong symbolic foundation on the
authentic mix (logic replay + authentic math/code/science) at a lower LR, so the
logic skill is preserved while authentic breadth is added. Then re-eval on the
same n=150 real benchmarks + OOD probe + paired report.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
LOG = os.path.join(RESULTS, "resume_log.txt")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
CATS = "mmlu_pro,math_bench,bbh,arc,code_creation"
FOUNDATION = "adapters/diverse_5fam"
ADAPTER = "adapters/authentic_resume"
OUT = "results/authresume_big_cot.jsonl"
OOD_OUT = "results/authresume_ood.jsonl"
EXPECTED = 750


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake():
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def count(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return 0
    n = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    json.loads(line); n += 1
                except json.JSONDecodeError:
                    pass
    return n


def run(cmd, label):
    log(f"launch {label}: {' '.join(cmd)}")
    with open(LOG, "a", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT).returncode
    log(f"{label} exit={rc}")
    return rc


def eval_cmd(adapter, out, limit, resume=True):
    cmd = [sys.executable, "-m", "eval.run_eval", "--backend", "hf",
           "--model", MODEL, "--quant", "4bit", "--max-memory", "7GiB",
           "--categories", CATS, "--limit", str(limit), "--modes", "cot",
           "--seed", "999", "--keep-awake", "--max-new-tokens", "768",
           "--batch-size", "8", "--out", out]
    if resume:
        cmd.append("--resume")
    if adapter:
        cmd += ["--adapter", adapter]
    return cmd


def telegram(text):
    try:
        import requests
        token = None
        with open(os.path.expanduser("~/.env"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("TELEGRAM_BOT_TOKEN="):
                    token = line.split("=", 1)[1].strip().strip('"').strip("'")
        with open(os.path.expanduser("~/.qwen/settings.json"), encoding="utf-8") as f:
            chat = json.load(f)["channels"]["telegram"]["allowedUsers"][0]
        if not token:
            return
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": text[:4000]}, timeout=30)
        log(f"telegram HTTP {r.status_code}")
    except Exception as e:
        log(f"telegram failed (non-fatal): {e}")


def main():
    keep_awake()
    log("=== resume-fix pipeline started ===")
    if count("data/authentic_mix.jsonl") < 1000:
        log("mix missing; abort"); return

    train = [sys.executable, "-m", "eval.train_sft",
             "--data", "data/authentic_mix.jsonl", "--out", ADAPTER,
             "--resume-adapter", FOUNDATION,
             "--epochs", "1", "--lr", "1e-4", "--max-len", "2048"]
    rc = run(train, "resume train (diverse_5fam + mix, lr 1e-4)")
    if rc != 0:
        telegram("Resume-fix STOP: training failed. See resume_log.txt"); return
    if not os.path.exists(os.path.join(ROOT, ADAPTER, "adapter_config.json")):
        telegram("Resume-fix STOP: adapter not saved."); return
    log("resume adapter saved")

    time.sleep(15)
    rc = run(eval_cmd(ADAPTER, OUT, 150, resume=False), "authresume eval n=150")
    if rc != 0:
        run(eval_cmd(ADAPTER, OUT, 150), "authresume eval retry")
    if count(OUT) < EXPECTED:
        telegram(f"Resume-fix: eval incomplete ({count(OUT)}/750).")

    run([sys.executable, "analyze_big_paired.py", "checkpoint",
         "--adapter", OUT, "--out", "results/authresume_report.md"],
        "authresume paired report")
    ood = [sys.executable, "-m", "eval.run_eval", "--backend", "hf",
           "--model", MODEL, "--adapter", ADAPTER, "--quant", "4bit",
           "--max-memory", "7GiB", "--categories", "comparative,negation,disjunctive",
           "--limit", "40", "--modes", "symbolic", "--seed", "999",
           "--keep-awake", "--batch-size", "8", "--out", OOD_OUT]
    run(ood, "authresume OOD probe")

    try:
        rep = open(os.path.join(RESULTS, "authresume_report.md"), encoding="utf-8").read()
    except Exception:
        rep = "(report unavailable)"
    telegram("LogiDense — resume-fix (diverse_5fam foundation + authentic mix):\n" + rep[:3500])
    log("=== resume-fix pipeline done ===")


if __name__ == "__main__":
    main()
