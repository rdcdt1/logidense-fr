"""Modal app: Qwen3.5-4B NATIVE mode-gated symbolic RLVR (close-the-gap experiment).

Replicates the proven mode-gating paradigm (native_mg +5.2pp Big-5, zero bleed) on
the NEWER Qwen3.5-4B hybrid base. Key adaptations vs Qwen3-4B:
  - image OMITS fla + causal_conv1d -> Qwen3.5 Gated DeltaNet uses the numerically
    stable pure-PyTorch reference path (fast kernels emit NaN; verified Nov 21);
  - --lora-target all-linear (peft auto) because hybrid GDN attention proj names
    differ from dense q/k/v/o;
  - native ASCII/Unicode vocab, ZERO new embedding rows (tied embeddings untouched);
  - smaller rollout-bs (hybrid KV) — benchmark first to measure s/step + gen speed.

  modal run modal_rlvr_qwen35_native.py --benchmark   # 20 steps + 40-task rollout
  modal run modal_rlvr_qwen35_native.py               # full 3-round curriculum
"""
import modal

app = modal.App("qwen35-native-mg")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver", "requests", "einops")
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
    .add_local_file("native_symbolic.py", "/root/native_symbolic.py")
    .add_local_file("reward_symbolic.py", "/root/reward_symbolic.py")
    .add_local_file("train_native_rlvr.py", "/root/train_native_rlvr.py")
    .add_local_file("eval/__init__.py", "/root/eval/__init__.py")
    .add_local_file("eval/symbolic.py", "/root/eval/symbolic.py")
    .add_local_file("eval/extract.py", "/root/eval/extract.py")
    .add_local_file("eval/datasets.py", "/root/eval/datasets.py")
    .add_local_file("data/rlvr_tasks_native_v2.jsonl", "/root/data/rlvr_tasks_native_v2.jsonl")
    .add_local_file("data/authentic_mix.jsonl", "/root/data/authentic_mix.jsonl")
    .add_local_file("data/routing_tasks.jsonl", "/root/data/routing_tasks.jsonl")
)
ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=28800, volumes={"/ckpts": ckpts})
def run_curriculum(rounds: int = 3, benchmark: bool = False, tier_cap: int = 800,
                   val_subset: int = 100, stage: str = "all", resume: str = "",
                   s0_extra: int = 1500, s0_stop_loss: float = 0.30, kl_beta: float = 0.04,
                   lora_r: int = 16, rollout_bs: int = 16, out_name: str = "qwen35_mg"):
    import os
    import subprocess
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    out = f"/ckpts/{out_name}_bench" if benchmark else f"/ckpts/{out_name}"
    cmd = [sys.executable, "-u", "train_native_rlvr.py",
           "--model", "Qwen/Qwen3.5-4B", "--lora-target", "all-linear",
           "--stage", stage, "--skip-gates", "--mode-gated",
           "--tasks", "/root/data/rlvr_tasks_native_v2.jsonl",
           "--lora-r", str(lora_r), "--out", out, "--no-4bit", "--K", "4",
           "--rollout-bs", str(rollout_bs), "--max-new", "256", "--max-new-nl", "512",
           "--max-len", "1024", "--rounds", str(rounds), "--kl-beta", str(kl_beta),
           "--tier-cap", str(tier_cap), "--val-subset", str(val_subset),
           "--s0-extra", str(s0_extra), "--s0-stop-loss", str(s0_stop_loss),
           "--s0-min-steps", "150"]
    if resume:
        cmd += ["--resume", resume]
    if benchmark:
        cmd += ["--max-steps", "20"]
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
    print(f"Qwen3.5 native mode-gated curriculum complete -> volume rlvr-ckpts:{out}", flush=True)


@app.local_entrypoint()
def main(rounds: int = 3, benchmark: bool = False, tier_cap: int = 800,
         val_subset: int = 100, stage: str = "all", resume: str = "",
         s0_extra: int = 1500, s0_stop_loss: float = 0.30, kl_beta: float = 0.04,
         lora_r: int = 16, rollout_bs: int = 16, out_name: str = "qwen35_mg"):
    run_curriculum.remote(rounds=rounds, benchmark=benchmark, tier_cap=tier_cap,
                          val_subset=val_subset, stage=stage, resume=resume,
                          s0_extra=s0_extra, s0_stop_loss=s0_stop_loss, kl_beta=kl_beta,
                          lora_r=lora_r, rollout_bs=rollout_bs, out_name=out_name)
