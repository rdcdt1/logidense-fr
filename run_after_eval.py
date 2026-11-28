"""Wait for the adapter_big_cot eval to finish, then run the science
answer-verified generation and assemble the authentic training mix.
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results", "adapter_big_cot.jsonl")


def rows():
    if not os.path.exists(RES):
        return 0
    with open(RES, encoding="utf-8") as f:
        return sum(1 for _ in f)


def main():
    n = rows()
    for _ in range(120):  # up to ~60 min
        if n >= 750:
            break
        time.sleep(30)
        n = rows()
    print(f"eval finished/timeout: {n}/750 rows", flush=True)

    print("=== final adapter eval analysis ===", flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "analyze_big.py"), RES])

    print("=== science answer-verified generation ===", flush=True)
    r = subprocess.run([sys.executable, "-u", os.path.join(ROOT, "science_rft.py")])
    print("science_rft exit:", r.returncode, flush=True)

    print("=== assemble authentic mix (max-len 2048) ===", flush=True)
    r = subprocess.run([sys.executable, "-u", os.path.join(ROOT, "assemble_mix.py"),
                        "--max-len", "2048"])
    print("assemble exit:", r.returncode, flush=True)
    mp = os.path.join(ROOT, "data", "authentic_mix.jsonl.manifest.json")
    if os.path.exists(mp):
        print(open(mp, encoding="utf-8").read(), flush=True)


if __name__ == "__main__":
    main()
