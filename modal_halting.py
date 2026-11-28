"""Modal app: trained-halting-loop pilot on Qwen3-4B (native_mg_halt_v1, ~$3-5 A10G).

Implements HALTING_IMPL_PLAN: Stage H0 SFT on synthetic backtracking (SCoRe masking)
+ Stage H1 multi-round ReST-EM+ with KV-cached verify->refine rollout, 50/50 verifier
dropout, asymmetric stopping reward (score_halting_group), 1-token BCE calibration.
Resumes the mode-gated native_mg_v2/final checkpoint. Benchmark FIRST.

  modal run modal_halting.py --benchmark
  modal run modal_halting.py
"""
import modal

app = modal.App("rlvr-halting")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver", "requests")
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
    .add_local_file("native_symbolic.py", "/root/native_symbolic.py")
    .add_local_file("reward_symbolic.py", "/root/reward_symbolic.py")
    .add_local_file("verify_soundness.py", "/root/verify_soundness.py")
    .add_local_file("train_native_rlvr.py", "/root/train_native_rlvr.py")
    .add_local_file("train_halting.py", "/root/train_halting.py")
    .add_local_file("build_halting_tasks.py", "/root/build_halting_tasks.py")
    .add_local_file("eval/__init__.py", "/root/eval/__init__.py")
    .add_local_file("eval/symbolic.py", "/root/eval/symbolic.py")
    .add_local_file("eval/extract.py", "/root/eval/extract.py")
    .add_local_file("eval/datasets.py", "/root/eval/datasets.py")
    .add_local_file("data/rlvr_tasks_halting.jsonl", "/root/data/rlvr_tasks_halting.jsonl")
    .add_local_file("data/rlvr_tasks_native_v2.jsonl", "/root/data/rlvr_tasks_native_v2.jsonl")
    .add_local_file("data/authentic_mix.jsonl", "/root/data/authentic_mix.jsonl")
    .add_local_file("data/routing_tasks.jsonl", "/root/data/routing_tasks.jsonl")
)
ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=28800, volumes={"/ckpts": ckpts})
def run_curriculum(rounds: int = 3, benchmark: bool = False, resume: str = "/ckpts/native_mg_v2/final",
                   lora_r: int = 16, max_new: int = 512, max_len: int = 1536,
                   tier_cap: int = 650, out_name: str = "native_mg_halt_v1"):
    import os
    import subprocess
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    out = f"/ckpts/{out_name}_bench" if benchmark else f"/ckpts/{out_name}"
    cmd = [sys.executable, "-u", "train_halting.py", "--stage", "all", "--skip-gates",
           "--mode-gated", "--tasks", "/root/data/rlvr_tasks_halting.jsonl",
           "--resume", resume, "--lora-r", str(lora_r), "--out", out, "--no-4bit",
           "--max-new", str(max_new), "--max-len", str(max_len), "--rounds", str(rounds),
           "--tier-cap", str(tier_cap), "--kl-beta", "0.04", "--lam-cal", "0.20"]
    if benchmark:
        cmd += ["--max-steps", "3", "--tier-cap-r1", "20"]
    print("CMD:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
    finally:
        ckpts.commit()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"trainer exited {proc.returncode}")
    print(f"halting curriculum complete -> volume rlvr-ckpts:{out}", flush=True)


@app.local_entrypoint()
def main(rounds: int = 3, benchmark: bool = False, resume: str = "/ckpts/native_mg_v2/final",
         lora_r: int = 16, max_new: int = 512, max_len: int = 1536,
         tier_cap: int = 650, out_name: str = "native_mg_halt_v1"):
    run_curriculum.remote(rounds=rounds, benchmark=benchmark, resume=resume, lora_r=lora_r,
                          max_new=max_new, max_len=max_len, tier_cap=tier_cap, out_name=out_name)
