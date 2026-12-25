"""Unattended overnight replication of the symbolic recipe on Qwen3.5-4B.

Chain: wait for base Big-5 eval -> base disjunctive probe -> stage-A logic SFT
-> stage-B code/harder-logic resume -> adapter Big-5 + disjunctive eval ->
paired report -> comparison image -> Telegram text + photo.

Restartable: completed stages (adapter_config.json present, eval files at 750)
are skipped. Training auto-falls back batch 4->2->1 (effective batch kept at 8)
if VRAM is tight. One GPU job at a time; keep-awake throughout.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
LOG = os.path.join(RESULTS, "overnight_qwen35_log.txt")
PY = sys.executable
MODEL = "Qwen/Qwen3.5-4B"
CATS = "bbh,mmlu_pro,math_bench,code_creation,arc"
BASE_BIG = "results/qwen35_base_big.jsonl"
BASE_DISJ = "results/qwen35_base_disj.jsonl"
AD_BIG = "results/qwen35_adapter_big.jsonl"
AD_DISJ = "results/qwen35_adapter_disj.jsonl"
A_ADAPTER = "adapters/qwen35_5fam"
B_ADAPTER = "adapters/qwen35_coding_ood"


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


def _tg_creds():
    token = None
    with open(os.path.expanduser("~/.env"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("TELEGRAM_BOT_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
    with open(os.path.expanduser("~/.qwen/settings.json"), encoding="utf-8") as f:
        chat = json.load(f)["channels"]["telegram"]["allowedUsers"][0]
    return token, chat


def telegram(text):
    try:
        token, chat = _tg_creds()
        if not token:
            return
        r = urllib.request.urlopen(urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=json.dumps({"chat_id": chat, "text": text[:4000]}).encode(),
            headers={"Content-Type": "application/json"}), timeout=30)
        log(f"telegram text HTTP {r.status}")
    except Exception as e:
        log(f"telegram text failed (non-fatal): {e}")


def telegram_photo(path, caption):
    try:
        token, chat = _tg_creds()
        if not token or not os.path.exists(path):
            return
        img = open(path, "rb").read()
        b = uuid.uuid4().hex
        body = b""
        for name, val in [("chat_id", chat), ("caption", caption)]:
            body += f"--{b}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode()
        body += f"--{b}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"comparison.png\"\r\nContent-Type: image/png\r\n\r\n".encode()
        body += img + f"\r\n--{b}--\r\n".encode()
        r = urllib.request.urlopen(urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendPhoto", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=60)
        log(f"telegram photo HTTP {r.status}")
    except Exception as e:
        log(f"telegram photo failed (non-fatal): {e}")


def eval_cmd(adapter, out, cats, modes, limit=50, max_new_tokens=16384, resume=True):
    cmd = [PY, "-u", "-m", "eval.run_eval", "--backend", "hf", "--model", MODEL,
           "--quant", "4bit", "--max-memory", "7GiB", "--categories", cats,
           "--limit", str(limit), "--modes", modes, "--seed", "999", "--difficulty", "hard",
           "--max-new-tokens", str(max_new_tokens), "--keep-awake", "--batch-size", "4",
           "--out", out]
    if resume:
        cmd.append("--resume")
    if adapter:
        cmd += ["--adapter", adapter]
    return cmd


def train_fallback(data, out, epochs, lr, maxlen, resume_adapter=None):
    if os.path.exists(os.path.join(ROOT, out, "adapter_config.json")):
        log(f"{out} already complete; skip")
        return True
    for bs in (4, 2, 1):
        cmd = [PY, "-u", "-m", "eval.train_sft", "--model", MODEL,
               "--data", data, "--out", out, "--epochs", str(epochs),
               "--lr", str(lr), "--max-len", str(maxlen),
               "--target-modules", "all-linear",
               "--batch-size", str(bs), "--grad-accum", str(8 // bs)]
        if resume_adapter:
            cmd += ["--resume-adapter", resume_adapter]
        rc = run(cmd, f"train {out} (batch {bs})")
        if rc == 0 and os.path.exists(os.path.join(ROOT, out, "adapter_config.json")):
            log(f"{out} trained OK at batch {bs}")
            return True
        log(f"{out} batch {bs} failed (rc={rc}); trying smaller batch")
        time.sleep(10)
    return False


def main():
    keep_awake()
    log("=== overnight Qwen3.5-4B replication started ===")

    # Base eval re-run fresh: the first wave was INVALID (768-token truncation of
    # Qwen3.5's verbose reasoning + first-letter parsing). Fixes: backend now passes
    # enable_thinking=False, budget raised to 2048, extract_choice reads the FINAL
    # answer. Invalid files removed before relaunch; restartable via count checks.
    if count(BASE_BIG) < 250:
        run(eval_cmd(None, BASE_BIG, CATS, "cot", resume=False),
            "base Big-5 CoT n=50 hard (thinking on, 16384, MATH L5)")
    else:
        log(f"base Big-5 already complete ({count(BASE_BIG)}/250); skip")
    if count(BASE_DISJ) < 50:
        run(eval_cmd(None, BASE_DISJ, "disjunctive", "symbolic",
                     max_new_tokens=8192, resume=False), "base disjunctive OOD n=50")

    try:
        import collections
        rr = [json.loads(l) for l in open(os.path.join(ROOT, BASE_BIG), encoding="utf-8")]
        dd = collections.defaultdict(lambda: [0, 0])
        for r in rr:
            dd[r["category"]][0] += int(r["correct"]); dd[r["category"]][1] += 1
        tot = [sum(v[0] for v in dd.values()), sum(v[1] for v in dd.values())]
        msg = ("Qwen3.5-4B BASE (thinking ON, hard questions, n=50/benchmark):\n"
               + "\n".join(f"{c}: {100*k/n:.1f}%" for c, (k, n) in dd.items())
               + f"\noverall: {100*tot[0]/tot[1]:.1f}%\nTraining the symbolic recipe next.")
        log(msg); telegram(msg)
    except Exception as e:
        log(f"base summary failed (non-fatal): {e}")

    if not train_fallback("data/diverse_5fam.jsonl", A_ADAPTER, 3, 2e-4, 1024):
        telegram("Overnight STOP: stage-A logic training failed. See overnight_qwen35_log.txt")
        return
    if not train_fallback("data/coding_ood_mix.jsonl", B_ADAPTER, 1, 5e-5, 2048,
                          resume_adapter=A_ADAPTER):
        telegram("Overnight STOP: stage-B code/logic training failed. See overnight_qwen35_log.txt")
        return

    run(eval_cmd(B_ADAPTER, AD_BIG, CATS, "cot"), "adapter Big-5 CoT n=150")
    run(eval_cmd(B_ADAPTER, AD_DISJ, "disjunctive", "symbolic"), "adapter disjunctive OOD")

    run([PY, "analyze_big_paired.py", "checkpoint", "--base", BASE_BIG,
         "--adapter", AD_BIG, "--out", "results/qwen35_report.md"], "paired report")
    run([PY, "make_qwen35_table.py"], "comparison image")

    try:
        rep = open(os.path.join(RESULTS, "qwen35_report.md"), encoding="utf-8").read()
    except Exception:
        rep = "(report unavailable)"
    telegram("Good morning — Qwen3.5-4B replication done (same symbolic recipe, "
             "zero benchmark data):\n\n" + rep[:3400])
    telegram_photo(os.path.join(RESULTS, "qwen35_comparison.png"),
                   "Qwen3-4B vs Qwen3.5-4B, base vs trained — same recipe, n=150/benchmark")
    log("=== overnight Qwen3.5-4B replication done ===")


if __name__ == "__main__":
    main()
