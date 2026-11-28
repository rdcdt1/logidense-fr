"""Second overnight pipeline: runs AFTER overnight_qwen35.py completes.

Fills the spare GPU window with the two highest-value extras:
  * coding breadth (comprehension + debugging) base vs adapter — top priority
  * GSM8K math word-problem transfer (category 'math') base vs adapter
Then a paired report + Telegram summary. Restartable (--resume evals).
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
LOG = os.path.join(RESULTS, "overnight_qwen35_extra_log.txt")
PY = sys.executable
MODEL = "Qwen/Qwen3.5-4B"
ADAPTER = "adapters/qwen35_coding_ood"
DONE_MARKER = os.path.join(RESULTS, "qwen35_comparison.png")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake():
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def run(cmd, label):
    log(f"launch {label}: {' '.join(cmd)}")
    with open(LOG, "a", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT).returncode
    log(f"{label} exit={rc}")
    return rc


def telegram(text):
    try:
        token = None
        with open(os.path.expanduser("~/.env"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("TELEGRAM_BOT_TOKEN="):
                    token = line.split("=", 1)[1].strip().strip('"').strip("'")
        with open(os.path.expanduser("~/.qwen/settings.json"), encoding="utf-8") as f:
            chat = json.load(f)["channels"]["telegram"]["allowedUsers"][0]
        if not token:
            return
        r = urllib.request.urlopen(urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=json.dumps({"chat_id": chat, "text": text[:4000]}).encode(),
            headers={"Content-Type": "application/json"}), timeout=30)
        log(f"telegram HTTP {r.status}")
    except Exception as e:
        log(f"telegram failed (non-fatal): {e}")


def eval_cmd(adapter, out, cats):
    cmd = [PY, "-u", "-m", "eval.run_eval", "--backend", "hf", "--model", MODEL,
           "--quant", "4bit", "--max-memory", "7GiB", "--categories", cats,
           "--limit", "50", "--modes", "cot", "--seed", "999", "--difficulty", "hard",
           "--max-new-tokens", "16384", "--keep-awake", "--batch-size", "4",
           "--out", out, "--resume"]
    if adapter:
        cmd += ["--adapter", adapter]
    return cmd


def load_by_cat(rel):
    d = defaultdict(dict)
    p = os.path.join(ROOT, rel)
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                d[r["category"]][r["id"]] = int(r["correct"])
    return d


def paired_line(label, base, ad):
    keys = sorted(set(base) & set(ad))
    n = len(keys)
    if not n:
        return f"{label}: no paired data"
    kb = sum(base[k] for k in keys)
    ka = sum(ad[k] for k in keys)
    g = sum(1 for k in keys if ad[k] and not base[k])
    l = sum(1 for k in keys if base[k] and not ad[k])
    delta = 100.0 * (ka - kb) / n
    hw = 100.0 * 1.96 * math.sqrt((g + l) - (g - l) ** 2 / n) / n
    return (f"{label}: {100*kb/n:.1f}% -> {100*ka/n:.1f}% "
            f"({delta:+.1f} +/-{hw:.1f}pp, n={n}, gains/losses {g}/{l})")


def main():
    keep_awake()
    log("=== extra overnight pipeline started; waiting for main pipeline ===")
    t0 = time.time()
    while not os.path.exists(DONE_MARKER):
        if time.time() - t0 > 7 * 3600:
            telegram("Extra pipeline STOP: main pipeline did not finish in 7h. "
                     "See overnight_qwen35_extra_log.txt")
            return
        time.sleep(60)
    log("main pipeline done; waiting 30s for GPU release")
    time.sleep(30)

    run(eval_cmd(None, "results/qwen35_base_code.jsonl", "code_comprehension,code_debug"),
        "base coding breadth")
    run(eval_cmd(ADAPTER, "results/qwen35_adapter_code.jsonl", "code_comprehension,code_debug"),
        "adapter coding breadth")
    run(eval_cmd(None, "results/qwen35_base_gsm8k.jsonl", "math"), "base GSM8K")
    run(eval_cmd(ADAPTER, "results/qwen35_adapter_gsm8k.jsonl", "math"), "adapter GSM8K")

    bc, ac = load_by_cat("results/qwen35_base_code.jsonl"), load_by_cat("results/qwen35_adapter_code.jsonl")
    bg, ag = load_by_cat("results/qwen35_base_gsm8k.jsonl"), load_by_cat("results/qwen35_adapter_gsm8k.jsonl")
    lines = ["# Qwen3.5-4B extra evals (base vs trained, n=150, seed 999, CoT)", ""]
    for c, lab in [("code_comprehension", "Code comprehension"), ("code_debug", "Code debugging")]:
        lines.append(paired_line(lab, bc.get(c, {}), ac.get(c, {})))
    lines.append(paired_line("GSM8K (math word problems)", bg.get("math", {}), ag.get("math", {})))
    report = "\n".join(lines)
    with open(os.path.join(RESULTS, "qwen35_extra_report.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    log(report)
    telegram("Extra overnight evals (Qwen3.5-4B base vs trained):\n\n" + report)
    log("=== extra overnight pipeline done ===")


if __name__ == "__main__":
    main()
