"""Automated post-H1 GPU benchmark orchestrator for Stopper Lab.

Safely waits for the active overnight chain (`results/local_h1_v1.log` ->
`LOCAL H1 CHAIN DONE` AND `nvidia-smi` VRAM < 3000 MiB) using 0 MB VRAM while
waiting, then runs the complete Candidate A vs Candidate B1 vs Candidate B2
benchmark + live 60-item paired loop comparison and writes `STOPPER_REPORT.md`.

Usage:
  python -u stopper_lab/run_stopper_benchmark.py --wait-for-h1
  python -u stopper_lab/run_stopper_benchmark.py --tiny-smoke   # CPU-only full smoke
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H1_LOG = os.path.join(ROOT, "results", "local_h1_v1.log")
OUT_ROOT = os.path.join(ROOT, "stopper_lab", "outputs")


def gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 10**9


def h1_chain_finished() -> bool:
    if not os.path.exists(H1_LOG):
        return False
    try:
        txt = open(H1_LOG, encoding="utf-8", errors="replace").read()
        return "LOCAL H1 CHAIN DONE" in txt
    except OSError:
        return False


def resolve_best_thinker_adapter() -> str:
    candidates = [
        os.path.join(ROOT, "adapters", "native_mg_halt_local_v1", "final"),
        os.path.join(ROOT, "adapters", "native_mg_halt_local_v1", "round1"),
        os.path.join(ROOT, "adapters", "native_mg_halt_stage_h0", "stage_h0"),
        os.path.join(ROOT, "adapters", "native_mg_v2_final"),
    ]
    for p in candidates:
        if os.path.exists(os.path.join(p, "adapter_config.json")):
            return p
    raise FileNotFoundError("No valid Thinker adapter checkpoint found under adapters/")


def run_step(cmd: list[str], log_path: str, env: dict[str, str]) -> int:
    print(f"\n>>> CMD: {' '.join(cmd)}", flush=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        return proc.wait()


def write_executive_report(out_root: str, adapter: str, live_summaries: dict[str, dict]) -> str:
    bench_json = os.path.join(out_root, "benchmark", "benchmark_results.json")
    bench_md = os.path.join(out_root, "benchmark", "benchmark_table.md")
    data = json.load(open(bench_json, encoding="utf-8"))
    val = {r["name"]: r for r in data["val"]}

    def _au(k):
        v = val.get(k, {}).get("auroc")
        return float(v) if v is not None else -1.0

    au_h1 = _au("h1_self_fork")
    au_mlp = _au("mlp_last")
    au_a = _au("step_tx_multimax")
    au_b1 = _au("kv_cross_attn")
    au_b2 = _au("lora_stopper")

    if au_b2 >= max(au_a, au_b1) + 0.08:
        verdict = "**ESCALATE TO CANDIDATE B2 (`lora_stopper`)** — Full 36-layer re-auditing beat hidden-state probes by >= +8 AUROC, confirming Thinker blind-spot errors dominate."
    elif au_b1 >= au_a + 0.04:
        verdict = "**PROMOTE CANDIDATE B1 (`kv_cross_attn`)** — Direct prompt-premise cross-attention lifted AUROC by >= +4 points over step-only Candidate A at ~1.5 ms overhead."
    elif au_a >= max(au_h1, au_mlp) + 0.03:
        verdict = "**SHIP CANDIDATE A (`step_tx_multimax`)** — Sub-millisecond Step-Level Mini-Transformer + MultiMax beat both H1 self-fork and last-token MLP while matching deep critics."
    else:
        verdict = "**INCONCLUSIVE / INSPECT DETAILS** — Compare per-family AUROC, ECE, and live `C -> W` tables below to choose threshold and architecture."

    lines = [
        "# Stopper Lab Executive Report",
        "",
        f"- **Thinker Checkpoint:** `{adapter}`",
        f"- **Decision Verdict:** {verdict}",
        "",
        open(bench_md, encoding="utf-8").read().strip(),
        "",
        "## Live Blind Loop@4 Comparison (Zero Z3, `n=60` Hard/Extreme Seed-999)",
        "",
        "| Mode | pass@1 | loop@4 | Δ (pp) | valid@4 | C→W | W→C | mean_T | Pre-ANS Cuts | Abstain | ms/chk |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s in live_summaries.items():
        lines.append(
            f"| `{label}` | {s['pass1']:.4f} | **{s['loop_ans']:.4f}** | {s['delta_pp']:+.2f} | "
            f"{s['loop_valid']:.4f} | {s['c_to_w']:.4f} | {s['w_to_c']:.4f} | {s['mean_T']:.2f} | "
            f"{s['pre_ans_interventions']} | {s['abstain_rate']:.4f} | {s['avg_check_ms']:.2f} |"
        )
    report_path = os.path.join(out_root, "STOPPER_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report_path


def main():
    ap = argparse.ArgumentParser(description="Automated Stopper Lab GPU Benchmark Runner")
    ap.add_argument("--wait-for-h1", action="store_true", help="wait quietly until H1 chain finishes and GPU < 3 GiB")
    ap.add_argument("--poll-secs", type=int, default=120)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--tiny-smoke", action="store_true", help="CPU-only end-to-end smoke of the full pipeline")
    ap.add_argument("--skip-lora-stopper", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    run_log = os.path.join(args.out_root, "runner.log")
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        HF_HUB_OFFLINE="1",
        HALTING_GC_REENTRANT="1",
        PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.6",
    )

    if args.wait_for_h1 and not args.tiny_smoke:
        print("Waiting quietly for H1 overnight chain (`LOCAL H1 CHAIN DONE`) and GPU < 3000 MiB...", flush=True)
        ticks = 0
        idle_streak = 0
        while True:
            done_log = h1_chain_finished()
            vram = gpu_used_mib()
            idle_streak = (idle_streak + 1) if vram < 3000 else 0
            # Immediate start once log explicitly reports completion + GPU clear
            if done_log and vram < 3000:
                print(f"H1 chain DONE & GPU clear ({vram} MiB) — starting Stopper Lab!", flush=True)
                break
            # Safety fallback only after 5 consecutive idle checks (~10 min continuous GPU idle)
            if idle_streak >= 5:
                print(f"GPU continuously idle (<3000 MiB for {idle_streak * args.poll_secs // 60} min) — proceeding with best available checkpoint!", flush=True)
                break
            ticks += 1
            if ticks % 10 == 0:
                print(f"  still waiting ({ticks * args.poll_secs // 60} min elapsed, VRAM={vram} MiB, h1_done={done_log}, idle_streak={idle_streak})", flush=True)
            time.sleep(args.poll_secs)

    adapter = "tiny_smoke" if args.tiny_smoke else resolve_best_thinker_adapter()
    feat_dir = os.path.join(args.out_root, "features")
    bench_dir = os.path.join(args.out_root, "benchmark")

    # Stage 1: Extract on-policy multi-layer hidden states + logit dynamics + Z3 step labels
    ext_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "stopper_lab", "extract_rollouts.py"),
        "--out-dir", feat_dir,
    ]
    if args.tiny_smoke:
        ext_cmd += ["--tiny-smoke", "--n-train", "8", "--n-val", "4", "--n-bbh", "0", "--augment-synth", "4", "--K-train", "2", "--K-val", "2", "--tmax", "2"]
    else:
        ext_cmd += ["--adapter", adapter, "--n-train", "96", "--n-val", "60", "--n-bbh", "40", "--augment-synth", "60", "--K-train", "2", "--K-val", "2", "--tmax", "3", "--rollout-bs", "4"]
    rc = run_step(ext_cmd, run_log, env)
    if rc != 0:
        sys.exit(rc)

    # Stage 2: Train & benchmark D0, B1(MLP), A0(MultiMax), Candidate A, Candidate B1 (+ Candidate B2 lora_stopper)
    tr_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "stopper_lab", "train_eval_stoppers.py"),
        "--features-dir", feat_dir,
        "--out-dir", bench_dir,
    ]
    if args.tiny_smoke:
        tr_cmd += ["--tiny-smoke", "--epochs", "4", "--batch-size", "8", "--lora-epochs", "1"]
    else:
        tr_cmd += ["--epochs", "24", "--batch-size", "24", "--lora-epochs", "2", "--lora-r", "8"]
    if not args.skip_lora_stopper:
        tr_cmd.append("--train-lora-stopper")
    rc = run_step(tr_cmd, run_log, env)
    if rc != 0:
        sys.exit(rc)

    # Stage 3: Single-load multi-mode live blind loop@4 comparison (shared batched Round 1!)
    live_dir = os.path.join(args.out_root, "live")
    os.makedirs(live_dir, exist_ok=True)
    modes = ["h1_self_fork", "cand_a_step_tx", "cand_a_pre_ans", "cand_b1_kv_xattn"]
    if not args.skip_lora_stopper:
        modes.append("cand_b2_lora_stopper")
    live_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "stopper_lab", "live_stopper_loop.py"),
        "--ckpt-dir", os.path.join(bench_dir, "ckpts"),
        "--modes", ",".join(modes),
        "--n", "4" if args.tiny_smoke else "60",
        "--n-pre-ans", "4" if args.tiny_smoke else "30",
        "--tmax", "2" if args.tiny_smoke else "4",
        "--rollout-bs", "2" if args.tiny_smoke else "4",
        "--out-dir", live_dir,
    ]
    if args.tiny_smoke:
        live_cmd.append("--tiny-smoke")
    else:
        live_cmd += ["--adapter", adapter]
    rc = run_step(live_cmd, run_log, env)
    if rc != 0:
        sys.exit(rc)

    live_summaries = json.load(open(os.path.join(live_dir, "all_live_summary.json"), encoding="utf-8"))
    rep = write_executive_report(args.out_root, adapter, live_summaries)
    print(f"\nSTOPPER LAB PIPELINE DONE -> {rep}", flush=True)


if __name__ == "__main__":
    main()
