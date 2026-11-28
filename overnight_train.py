"""Unified overnight pipeline (2026-11-16), single GPU-exclusive orchestrator.

Sequence (all after the running diverse_5fam n=150 eval finishes):
  1. top-up / confirm the n=150 adapter eval; paired checkpoint report (base vs
     diverse_5fam) with McNemar 95% CI.
  2. science_rft: answer-verified TOFI physics reasoning traces.
  3. assemble_mix: authentic math + code + verified logic + science, length-filtered.
  4. train_sft: QLoRA on the authentic mix (dynamic padding), keep-awake held.
  5. re-eval the new adapter on the SAME n=150 real benchmarks (seed 999).
  6. paired report base vs authentic adapter; OOD symbolic probe.
  7. Telegram summary.

Safe unattended: keep-awake held for the whole window, per-record eval flush,
one retry on eval/train failure, GPU-exclusive (no parallel GPU job launched).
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
LOG = os.path.join(RESULTS, "overnight_train_log.txt")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EVAL_PID = 25252
CATS = "mmlu_pro,math_bench,bbh,arc,code_creation"
ADAPTER_OLD = "adapters/diverse_5fam"
ADAPTER_NEW = "adapters/authentic_mix"
OLD_OUT = "results/adapter_big_cot.jsonl"
BASE_OUT = "results/base_big_cot.jsonl"
NEW_OUT = "results/authmix_big_cot.jsonl"
OOD_OUT = "results/authmix_ood.jsonl"
EXPECTED = 750


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake():
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                         capture_output=True, text=True).stdout
    return str(pid) in out


def count(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return 0
    n = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    json.loads(line)
                    n += 1
                except json.JSONDecodeError:
                    pass
    return n


def run(cmd, label):
    log(f"launch {label}: {' '.join(cmd)}")
    with open(LOG, "a", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=lf,
                            stderr=subprocess.STDOUT).returncode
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
            log("telegram: no token, skipping")
            return
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": text[:4000]}, timeout=30)
        log(f"telegram notify HTTP {r.status_code}")
    except Exception as e:
        log(f"telegram failed (non-fatal): {e}")


def main():
    keep_awake()
    os.makedirs(RESULTS, exist_ok=True)
    log("=== unified overnight pipeline started ===")

    # 1. wait for the running eval to exit
    ticks = 0
    while pid_alive(EVAL_PID):
        time.sleep(60)
        ticks += 1
        if ticks % 10 == 0:
            log(f"waiting eval PID {EVAL_PID}; {count(OLD_OUT)}/{EXPECTED}")
    log(f"eval PID exited; adapter records {count(OLD_OUT)}/{EXPECTED}")
    if count(OLD_OUT) < EXPECTED:
        run(eval_cmd(ADAPTER_OLD, OLD_OUT, 150), "top-up old adapter n=150")
    if count(OLD_OUT) < EXPECTED:
        telegram("Overnight STOP: old adapter n=150 incomplete. See overnight_train_log.txt")
        return

    # paired checkpoint report (base vs diverse_5fam)
    run([sys.executable, "analyze_big_paired.py", "checkpoint"], "checkpoint report")

    # 2. science answer-verified generation (skip if already built)
    if count("data/authentic_science.jsonl") > 0:
        log(f"science already generated ({count('data/authentic_science.jsonl')}); skipping")
    else:
        time.sleep(15)  # let the eval process fully release VRAM
        rc = run([sys.executable, "-u", "science_rft.py"], "science RFT")
        if rc != 0:
            log("science RFT failed; continuing without science")

    # 3. assemble mix
    rc = run([sys.executable, "-u", "assemble_mix.py", "--max-len", "2048"],
             "assemble mix 2048")
    mix = os.path.join(ROOT, "data", "authentic_mix.jsonl")
    if rc != 0 or count("data/authentic_mix.jsonl") < 1000:
        telegram("Overnight STOP: mix assembly failed/too small. See log.")
        return
    log(f"mix ready: {count('data/authentic_mix.jsonl')} examples")

    # 4. train (retry at shorter max-len if it fails, re-assembling to fit)
    train = [sys.executable, "-m", "eval.train_sft",
             "--data", "data/authentic_mix.jsonl", "--out", ADAPTER_NEW,
             "--epochs", "1", "--lr", "2e-4", "--max-len", "2048"]
    rc = run(train, "train authentic_mix (2048)")
    if rc != 0:
        log("train failed at 2048; re-assemble at 1536 and retry")
        run([sys.executable, "-u", "assemble_mix.py", "--max-len", "1536"],
            "assemble mix 1536")
        train[-1] = "1536"
        rc = run(train, "train authentic_mix (1536)")
        if rc != 0:
            telegram("Overnight STOP: training failed twice. See log.")
            return
    if not os.path.exists(os.path.join(ROOT, ADAPTER_NEW, "adapter_config.json")):
        telegram("Overnight STOP: adapter not saved. See log.")
        return
    log("adapter saved")

    # 5. re-eval new adapter on the same n=150 benchmarks
    time.sleep(15)  # let the training process fully release VRAM
    rc = run(eval_cmd(ADAPTER_NEW, NEW_OUT, 150, resume=False), "authmix eval n=150")
    if rc != 0:
        run(eval_cmd(ADAPTER_NEW, NEW_OUT, 150), "authmix eval retry")
    if count(NEW_OUT) < EXPECTED:
        telegram(f"Overnight: authmix eval incomplete ({count(NEW_OUT)}/750). See log.")

    # 6. paired report + OOD probe
    run([sys.executable, "analyze_big_paired.py", "checkpoint",
         "--adapter", NEW_OUT, "--out", "results/authmix_report.md"],
        "authmix paired report")
    ood = [sys.executable, "-m", "eval.run_eval", "--backend", "hf",
           "--model", MODEL, "--adapter", ADAPTER_NEW, "--quant", "4bit",
           "--max-memory", "7GiB", "--categories", "comparative,negation,disjunctive",
           "--limit", "40", "--modes", "symbolic", "--seed", "999",
           "--keep-awake", "--batch-size", "8", "--out", OOD_OUT]
    run(ood, "authmix OOD probe")

    # 7. summary
    try:
        rep = open(os.path.join(RESULTS, "authmix_report.md"), encoding="utf-8").read()
    except Exception:
        rep = "(report unavailable)"
    telegram("LogiDense overnight — authentic-mix adapter trained & evaluated.\n"
             + rep[:3500])
    log("=== unified overnight pipeline done ===")


if __name__ == "__main__":
    main()
