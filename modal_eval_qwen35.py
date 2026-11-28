"""Modal app: Qwen3.5-4B transfer eval (close-the-gap comparison).

Measures Qwen3.5 STOCK base (disable_adapter) AND the native mode-gated adapter
on the SAME Big-5 + disjunctive items (n=50 seed999 hard, cot, max_new1024, bf16).
Gives the apples-to-apples diff: Qwen3-4B-trained (73.6%) vs Qwen3.5 stock vs
Qwen3.5+symbolic. Local 4-bit hybrid eval is impractical (~222s/item) -> run bf16
on A10G. Kernel-fixed image (no fla -> stable reference GDN path).

  modal run modal_eval_qwen35.py                 # eval /ckpts/qwen35_mg/final
  modal run modal_eval_qwen35.py --adapter /ckpts/qwen35_mg/round3 --label qwen35_r3
"""
import modal

app = modal.App("qwen35-transfer-eval")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=5.9", "peft", "accelerate", "z3-solver", "requests",
                 "einops", "pandas", "fastparquet", "huggingface_hub")
    .add_local_dir("eval", "/root/eval")
    .add_local_dir("data", "/root/data")
    .add_local_file("eval_rlvr_transfer.py", "/root/eval_rlvr_transfer.py")
    .add_local_file("native_symbolic.py", "/root/native_symbolic.py")
    .add_local_file("reward_symbolic.py", "/root/reward_symbolic.py")
    .add_local_file("metatoken_dict.py", "/root/metatoken_dict.py")
    .add_local_file("metatoken_hooks.py", "/root/metatoken_hooks.py")
    .add_local_file("build_mode1_traces.py", "/root/build_mode1_traces.py")
)
ckpts = modal.Volume.from_name("rlvr-ckpts", create_if_missing=True)


@app.function(gpu="A10G", image=image, timeout=28800, volumes={"/ckpts": ckpts})
def run_eval(adapter: str = "/ckpts/qwen35_mg/final", label: str = "qwen35_mg",
             n: int = 50, base_model: str = "Qwen/Qwen3.5-4B", max_new: int = 1024):
    import os
    import shutil
    import subprocess
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/ckpts/hf"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "-u", "eval_rlvr_transfer.py", "--adapter", adapter,
           "--plain", "--bf16", "--base-model", base_model, "--n", str(n),
           "--label", label, "--bs", "8", "--max-new", str(max_new),
           "--out", f"/root/results/{label}_transfer.jsonl"]
    print("CMD:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    os.makedirs("/ckpts/eval_results", exist_ok=True)
    for f in (f"{label}_transfer.jsonl", f"{label}_transfer_verdict.txt"):
        src = f"/root/results/{f}"
        if os.path.exists(src):
            shutil.copy(src, f"/ckpts/eval_results/{f}")
    ckpts.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"eval exited {proc.returncode}")
    print(f"Qwen3.5 transfer eval complete -> volume rlvr-ckpts:/eval_results/{label}_transfer_verdict.txt", flush=True)


@app.local_entrypoint()
def main(adapter: str = "/ckpts/qwen35_mg/final", label: str = "qwen35_mg",
         n: int = 50, base_model: str = "Qwen/Qwen3.5-4B", max_new: int = 1024):
    run_eval.remote(adapter=adapter, label=label, n=n, base_model=base_model, max_new=max_new)
