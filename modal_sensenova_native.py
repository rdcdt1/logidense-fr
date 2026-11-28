"""Modal app: SenseNova-Loop-9B NATIVE mode-gated symbolic RLVR on L40S (48 GB).

Implements SENSENOVA_PORT_PLAN.md:
  - GPU: L40S (48 GB) — zero OOM risk for text-only BF16 8.96B (17.91 GB) +
    56 virtual looped layers + 2-stream FP32 mHC + r=16 LoRA + max_len=1280.
  - Image: CUDA 12.8.1 + torch 2.10.0+cu128 + transformers==5.18.0 (required for
    _VisitCache(DynamicCache.layers) & MHCDecoderLayer **kwargs), OMITTING fla
    and causal_conv1d so GDN runs the numerically stable pure-PyTorch reference path.
  - Volume: rlvr-ckpts, HF_HOME=/ckpts/hf, output /ckpts/sensenova_mg.

  modal run modal_sensenova_native.py --benchmark   # 5-step S0 + 20-task rollout + SimPO check
  modal run modal_sensenova_native.py               # full 2-round mode-gated pilot
"""
import modal

app = modal.App("sensenova-loop-native-mg")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    # transformers==5.18.0 (>=5.12 required for SenseNova _VisitCache & GDN **kwargs).
    # OMIT fla + causal_conv1d -> numerically stable pure-PyTorch reference GDN path!
    .pip_install(
        "transformers==5.18.0", "peft", "accelerate", "bitsandbytes",
        "einops", "requests", "z3-solver",
    )
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
    .add_local_file("native_symbolic.py", "/root/native_symbolic.py")
    .add_local_file("reward_symbolic.py", "/root/reward_symbolic.py")
    .add_local_file("train_native_rlvr.py", "/root/train_native_rlvr.py")
    .add_local_file("train_sensenova.py", "/root/train_sensenova.py")
    .add_local_dir("eval", "/root/eval")
    .add_local_file("data/rlvr_tasks_native_v2.jsonl", "/root/data/rlvr_tasks_native_v2.jsonl")
    .add_local_file("data/authentic_mix.jsonl", "/root/data/authentic_mix.jsonl")
    .add_local_file("data/routing_tasks.jsonl", "/root/data/routing_tasks.jsonl")
)
ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="L40S", image=image, timeout=28800, volumes={"/ckpts": ckpts})
def run_curriculum(
    rounds: int = 2,
    benchmark: bool = False,
    tier_cap: int = 500,
    val_subset: int = 100,
    stage: str = "all",
    resume: str = "",
    s0_extra: int = 1000,
    s0_stop_loss: float = 0.25,
    s0_min_steps: int = 120,
    kl_beta: float = 0.04,
    lr_s0: float = 3e-5,
    lr_lora_rl: float = 3e-6,
    grad_clip: float = 0.3,
    lora_r: int = 16,
    rollout_bs: int = 12,
    out_name: str = "sensenova_mg",
):
    import os
    import subprocess
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    out = f"/ckpts/{out_name}_bench" if benchmark else f"/ckpts/{out_name}"
    cmd = [
        sys.executable, "-u", "train_sensenova.py",
        "--model", "sensenova/SenseNova-Loop-9B",
        "--stage", stage,
        "--skip-gates",
        "--mode-gated",
        "--no-4bit",
        "--tasks", "/root/data/rlvr_tasks_native_v2.jsonl",
        "--lora-r", str(lora_r),
        "--lr-s0", str(lr_s0),
        "--lr-lora-rl", str(lr_lora_rl),
        "--grad-clip", str(grad_clip),
        "--kl-beta", str(kl_beta),
        "--out", out,
        "--K", "4",
        "--rollout-bs", str(rollout_bs),
        "--max-new", "512",
        "--max-new-nl", "512",
        "--max-len", "1280",
        "--rounds", str(rounds),
        "--tier-cap", str(tier_cap),
        "--val-subset", str(val_subset),
        "--s0-extra", str(s0_extra),
        "--s0-stop-loss", str(s0_stop_loss),
        "--s0-min-steps", str(s0_min_steps),
    ]
    if resume:
        cmd += ["--resume", resume]
    if benchmark:
        cmd += ["--max-steps", "5", "--bench-tasks", "20"]

    print("CMD:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
    finally:
        ckpts.commit()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"train_sensenova exited {proc.returncode}")
    print(f"SenseNova-Loop-9B run complete -> volume rlvr-ckpts:{out}", flush=True)


@app.local_entrypoint()
def main(
    rounds: int = 2,
    benchmark: bool = False,
    tier_cap: int = 500,
    val_subset: int = 100,
    stage: str = "all",
    resume: str = "",
    s0_extra: int = 1000,
    s0_stop_loss: float = 0.25,
    s0_min_steps: int = 120,
    kl_beta: float = 0.04,
    lr_s0: float = 3e-5,
    lr_lora_rl: float = 3e-6,
    grad_clip: float = 0.3,
    lora_r: int = 16,
    rollout_bs: int = 12,
    out_name: str = "sensenova_mg",
):
    run_curriculum.remote(
        rounds=rounds,
        benchmark=benchmark,
        tier_cap=tier_cap,
        val_subset=val_subset,
        stage=stage,
        resume=resume,
        s0_extra=s0_extra,
        s0_stop_loss=s0_stop_loss,
        s0_min_steps=s0_min_steps,
        kl_beta=kl_beta,
        lr_s0=lr_s0,
        lr_lora_rl=lr_lora_rl,
        grad_clip=grad_clip,
        lora_r=lora_r,
        rollout_bs=rollout_bs,
        out_name=out_name,
    )
