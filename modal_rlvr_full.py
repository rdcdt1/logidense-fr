"""Modal app: full v3 RLVR curriculum (Stage 0+1+2) on A10G with the bleed/spam fixes.

Fixes vs v2 (per HALTING_TOKEN_MEMO.md forensics):
  - --s0-stop-loss 0.30 (default) + min 150 steps: no over-sharpening to loss 0.0002
  - new_rows L2 norm clamp after every step (no meta-token logit attractor runaway)
  - spam_penalty included in SimPO hard negatives
  - max_len 1024 (no anchor truncation -> MATH answer-first artifact)
  - broader NL anchors (codeforces + complete-boxed authentic_math + authentic_science)

Run: modal run modal_rlvr_full.py
Results: modal volume ls rlvr-ckpts /rlvr_v3
"""
import modal

app = modal.App("rlvr-v3-curriculum")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver", "requests")
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
    .add_local_file("metatoken_hooks.py", "/root/metatoken_hooks.py")
    .add_local_file("reward_symbolic.py", "/root/reward_symbolic.py")
    .add_local_file("train_rlvr_restem.py", "/root/train_rlvr_restem.py")
    .add_local_file("eval/__init__.py", "/root/eval/__init__.py")
    .add_local_file("eval/symbolic.py", "/root/eval/symbolic.py")
    .add_local_file("eval/extract.py", "/root/eval/extract.py")
    .add_local_file("eval/datasets.py", "/root/eval/datasets.py")
    .add_local_file("data/rlvr_tasks.jsonl", "/root/data/rlvr_tasks.jsonl")
    .add_local_file("data/authentic_mix.jsonl", "/root/data/authentic_mix.jsonl")
    .add_local_file("data/metatoken_10k.jsonl", "/root/data/metatoken_10k.jsonl")
)
ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=21600, volumes={"/ckpts": ckpts})
def run_curriculum(rounds: int = 3):
    import os
    import subprocess
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    cmd = [sys.executable, "-u", "train_rlvr_restem.py", "--stage", "all", "--skip-gates",
           "--out", "/ckpts/rlvr_v3", "--no-4bit", "--K", "4", "--rollout-bs", "24",
           "--max-new", "256", "--max-len", "1024", "--rounds", str(rounds)]
    print("CMD:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
    finally:
        ckpts.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"trainer exited {proc.returncode}")
    print("v3 curriculum complete -> volume rlvr-ckpts:/rlvr_v3", flush=True)


@app.local_entrypoint()
def main(rounds: int = 3):
    run_curriculum.remote(rounds=rounds)
