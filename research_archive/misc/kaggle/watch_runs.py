"""Poll the Phi-4 and Qwen3 frontier-training Kaggle kernels; pull logs when done.

Kaggle only exposes kernel output after a session ends, so mid-run progress is
not pullable. This polls status every 5 min and downloads + tails the log as
soon as each kernel leaves RUNNING/PENDING/QUEUED.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KERNELS = {
    "phi4": "jahidulac/phi4-frontier-train",
    "qwen3": "jahidulac/qwen3-frontier-train",
}
if len(sys.argv) > 1:
    KERNELS = {k: v for k, v in KERNELS.items() if k in sys.argv[1:]}
OUT = Path(__file__).resolve().parent
KAGGLE = shutil.which("kaggle") or "kaggle"


def status(kernel):
    p = subprocess.run([KAGGLE, "kernels", "status", kernel],
                       capture_output=True, text=True)
    return p.stdout.strip()


def pull(name, kernel):
    dest = OUT / f"output_{name}_final"
    dest.mkdir(exist_ok=True)
    subprocess.run([KAGGLE, "kernels", "output", kernel, "-p", str(dest)],
                   check=False)
    for lg in dest.glob("*.log"):
        lines = lg.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"--- {name} FINAL tail ({lg.name}, {len(lines)} lines) ---", flush=True)
        for line in lines[-20:]:
            print(line[:300], flush=True)


def main():
    pending = dict(KERNELS)
    while pending:
        for name, kernel in list(pending.items()):
            s = status(kernel)
            print(time.strftime("%H:%M:%S"), name, s or "(no response)", flush=True)
            if "has status" not in s:
                continue
            if not any(w in s for w in ("RUNNING", "PENDING", "QUEUED")):
                pull(name, kernel)
                del pending[name]
        if pending:
            time.sleep(300)
    print("both kernels finished", flush=True)


if __name__ == "__main__":
    main()
