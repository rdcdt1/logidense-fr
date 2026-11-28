"""Two-phase native KL eval chain (GPU serialized after Step-0 diagnostic):
  Phase 1: native_kl round1 (halted run) transfer eval once GPU free.
  Phase 2: native_kl_v2 final (strengthened 3-round run) transfer eval.
Downloads individual files (modal volume dir-download bug)."""
import os
import subprocess
import sys
import time

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"
REPO = r"C:\Users\Iphone\logidense-fr"
FILES = ["adapter_config.json", "adapter_model.safetensors",
         "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def get(remote, local):
    p = subprocess.run(["modal", "volume", "get", "rlvr-ckpts", remote, local],
                       capture_output=True, text=True, env=os.environ)
    return p.returncode == 0


def wait_and_eval(remote, label, gpu_free_check):
    dest = os.path.join(REPO, "adapters", label)
    os.makedirs(dest, exist_ok=True)
    print(f"waiting for {remote} + GPU free ({label})...", flush=True)
    while True:
        if gpu_free_check() and get(f"{remote}/adapter_config.json",
                                    os.path.join(dest, "adapter_config.json")):
            break
        time.sleep(120)
    print(f"{label} detected; downloading files...", flush=True)
    for f in FILES:
        get(f"{remote}/{f}", os.path.join(dest, f))
    print(f"starting {label} transfer eval...", flush=True)
    r = subprocess.run([sys.executable, os.path.join(REPO, "eval_rlvr_transfer.py"),
                        "--adapter", dest, "--plain", "--n", "50", "--label", label,
                        "--bs", "4", "--max-new", "1024"],
                       cwd=REPO, env=os.environ)
    print(f"{label} transfer eval finished (exit {r.returncode})", flush=True)


step0_done = lambda: os.path.exists(
    os.path.join(REPO, "results", "v5_stage1_transfer_verdict.txt"))
r1_done = lambda: os.path.exists(
    os.path.join(REPO, "results", "native_kl_r1_transfer_verdict.txt"))

wait_and_eval("/native_kl/round1", "native_kl_r1", step0_done)
wait_and_eval("/native_kl_v2/final", "native_kl_v2", r1_done)
print("all native evals complete", flush=True)
