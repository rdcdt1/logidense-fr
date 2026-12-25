"""Modal app: RLVR Stage 2 (ReST-EM+) on A10G 24GB bf16 — faster AND cheaper than
an overnight local 4-bit run (~75-110 min vs 6-9 h; A10G ~$1.10/h => ~$2).

Resumes from the local Stage-1 checkpoint (uploaded to the rlvr-ckpts volume).
BENCHMARK FIRST (repo convention): default run does a 40-task rollout + 20 update
steps and prints throughput; commit to the full run only if healthy.

Prep (after local stages 0+1 finish):
  modal volume put rlvr-ckpts adapters/rlvr_qwen3/stage1 /stage1
Benchmark:  modal run modal_rlvr.py
Full run:   modal run modal_rlvr.py --full
Results:    modal volume get rlvr-ckpts /rlvr_modal adapters/rlvr_modal
"""
import modal

app = modal.App("rlvr-symbolic")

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
)

ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=21600, volumes={"/ckpts": ckpts})
def run_stage2(full: bool = False, rounds: int = 3):
    import os
    import subprocess
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    cmd = [sys.executable, "-u", "train_rlvr_restem.py", "--stage", "2",
           "--resume", "/ckpts/stage1_v2", "--out", "/ckpts/rlvr_modal_v2",
           "--no-4bit", "--K", "4", "--rollout-bs", "24",
           "--max-new", "256", "--max-len", "768", "--rounds", str(rounds)]
    if not full:
        cmd += ["--max-steps", "20"]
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
    print("stage2 complete; checkpoints committed to volume rlvr-ckpts:/rlvr_modal",
          flush=True)


@app.local_entrypoint()
def main(full: bool = False, rounds: int = 3):
    run_stage2.remote(full=full, rounds=rounds)
