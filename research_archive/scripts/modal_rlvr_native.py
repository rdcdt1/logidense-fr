"""Modal app: decisive native-vocab + base-KL ReST-EM+ experiment (~$2-3.5 A10G).

NEON_STRATEGY_MEMO.md rank #1 pivot on the SAME 2000 rlvr_tasks (transpiled to
native ASCII/Unicode, zero new embedding rows), all-linear LoRA r=8, explicit
token-level KL beta=0.04 to frozen base, SimPO negatives only wrong/halluc/spam,
CoT-preserving routing targets distilled from TRUE base, lightweight Stage 0.

Benchmark first (per repo lesson: measure s/step before unattended runs):
  modal run modal_rlvr_native.py --benchmark
Then the decisive run:
  modal run modal_rlvr_native.py
"""
import modal

app = modal.App("rlvr-native-kl")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver", "requests")
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
    .add_local_file("native_symbolic.py", "/root/native_symbolic.py")
    .add_local_file("reward_symbolic.py", "/root/reward_symbolic.py")
    .add_local_file("train_native_rlvr.py", "/root/train_native_rlvr.py")
    .add_local_file("eval/__init__.py", "/root/eval/__init__.py")
    .add_local_file("eval/symbolic.py", "/root/eval/symbolic.py")
    .add_local_file("eval/extract.py", "/root/eval/extract.py")
    .add_local_file("eval/datasets.py", "/root/eval/datasets.py")
    .add_local_file("data/rlvr_tasks_native.jsonl", "/root/data/rlvr_tasks_native.jsonl")
    .add_local_file("data/authentic_mix.jsonl", "/root/data/authentic_mix.jsonl")
    .add_local_file("data/routing_tasks.jsonl", "/root/data/routing_tasks.jsonl")
)
ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=28800, volumes={"/ckpts": ckpts})
def run_curriculum(rounds: int = 3, benchmark: bool = False, tier_cap: int = 800,
                   val_subset: int = 100, distill_n: int = 800, stage: str = "all",
                   resume: str = "", s0_extra: int = 0, s0_stop_loss: float = 0.35,
                   out_name: str = "native_kl"):
    import os
    import subprocess
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    out = f"/ckpts/{out_name}_bench" if benchmark else f"/ckpts/{out_name}"
    cmd = [sys.executable, "-u", "train_native_rlvr.py", "--stage", stage, "--skip-gates",
           "--out", out, "--no-4bit", "--K", "4", "--rollout-bs", "24",
           "--max-new", "256", "--max-new-nl", "512", "--max-len", "1024",
           "--rounds", str(rounds), "--routing-frac", "0.30",
           "--distill-routing", "--kl-beta", "0.04",
           "--tier-cap", str(tier_cap), "--val-subset", str(val_subset),
           "--s0-extra", str(s0_extra), "--s0-stop-loss", str(s0_stop_loss)]
    if resume:
        cmd += ["--resume", resume]
    if benchmark:
        cmd += ["--max-steps", "20", "--distill-n", "200"]
    else:
        cmd += ["--distill-n", str(distill_n)]
    print("CMD:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
    finally:
        ckpts.commit()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"trainer exited {proc.returncode}")
    print(f"native KL curriculum complete -> volume rlvr-ckpts:{out}", flush=True)


@app.local_entrypoint()
def main(rounds: int = 3, benchmark: bool = False, tier_cap: int = 800,
         val_subset: int = 100, distill_n: int = 800, stage: str = "all",
         resume: str = "", s0_extra: int = 0, s0_stop_loss: float = 0.35,
         out_name: str = "native_kl"):
    run_curriculum.remote(rounds=rounds, benchmark=benchmark, tier_cap=tier_cap,
                          val_subset=val_subset, distill_n=distill_n, stage=stage,
                          resume=resume, s0_extra=s0_extra, s0_stop_loss=s0_stop_loss,
                          out_name=out_name)
