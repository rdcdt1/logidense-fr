"""Modal app: v4 RLVR curriculum = v3 bug fixes + negative-routing router.

Adds 30% negative-routing NL tasks (SciQ/OpenBookQA, inverted channel reward) to
Stage 1 SFT and Stage 2 RLVR, teaching the model when NOT to symbolize — the fix
for the over-generalization bleed that v3's bug fixes alone did not cure.

Run: modal run modal_rlvr_v4.py
"""
import modal

app = modal.App("rlvr-v4-router")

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
    .add_local_file("data/routing_tasks.jsonl", "/root/data/routing_tasks.jsonl")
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
           "--out", "/ckpts/rlvr_v4", "--no-4bit", "--K", "4", "--rollout-bs", "24",
           "--max-new", "256", "--max-len", "1024", "--rounds", str(rounds),
           "--routing-frac", "0.30"]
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
    print("v4 curriculum complete -> volume rlvr-ckpts:/rlvr_v4", flush=True)


@app.local_entrypoint()
def main(rounds: int = 3):
    run_curriculum.remote(rounds=rounds)
