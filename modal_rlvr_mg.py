"""Modal app: EXPLICIT MODE-GATED native-vocab symbolic RLVR (~$3-4 A10G).

The converged fix (rlvr-bleed-literature-diagnosis + NEON_STRATEGY_MEMO rank #3):
train the symbolic adapter ONLY under the Mode-2 scratchpad trigger; never
optimize the policy on general inputs. General NL/code/knowledge/OOD route to
the frozen base via disable_adapter() at inference -> 0pp bleed BY CONSTRUCTION.

Differences from modal_rlvr_native.py (native_kl_v2):
  - --mode-gated: skips Stage-1 bare-NL annealing (the auto-symbolization teacher),
    disables all routing/anchor optimization, rolls out + grades under Mode-2;
  - DfPO degeneration negatives: im_end/repetition-spam rollouts mined as SimPO
    hard negatives (fixes the native_kl_v2 BBH 24/50 entropy-collapse spam);
  - strengthened Stage 0 (299 cold + 1500 stratified mode-2 gold, KL-on,
    stop-loss 0.30, min 150 steps) — sized for reasoning faithfulness, not format;
  - native ASCII/Unicode vocab, ZERO new rows, all-linear LoRA r=8, KL beta=0.04.

Benchmark first (repo lesson: measure s/step before unattended runs):
  modal run modal_rlvr_mg.py --benchmark
Then the decisive run:
  modal run modal_rlvr_mg.py
"""
import modal

app = modal.App("rlvr-mode-gated")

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
                   val_subset: int = 100, stage: str = "all", resume: str = "",
                   s0_extra: int = 1500, s0_stop_loss: float = 0.30,
                   kl_beta: float = 0.04, out_name: str = "native_mg"):
    import os
    import subprocess
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    out = f"/ckpts/{out_name}_bench" if benchmark else f"/ckpts/{out_name}"
    cmd = [sys.executable, "-u", "train_native_rlvr.py", "--stage", stage, "--skip-gates",
           "--mode-gated", "--out", out, "--no-4bit", "--K", "4", "--rollout-bs", "24",
           "--max-new", "256", "--max-new-nl", "512", "--max-len", "1024",
           "--rounds", str(rounds), "--kl-beta", str(kl_beta),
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
    print(f"mode-gated curriculum complete -> volume rlvr-ckpts:{out}", flush=True)


@app.local_entrypoint()
def main(rounds: int = 3, benchmark: bool = False, tier_cap: int = 800,
         val_subset: int = 100, stage: str = "all", resume: str = "",
         s0_extra: int = 1500, s0_stop_loss: float = 0.30,
         kl_beta: float = 0.04, out_name: str = "native_mg"):
    run_curriculum.remote(rounds=rounds, benchmark=benchmark, tier_cap=tier_cap,
                          val_subset=val_subset, stage=stage, resume=resume,
                          s0_extra=s0_extra, s0_stop_loss=s0_stop_loss,
                          kl_beta=kl_beta, out_name=out_name)
