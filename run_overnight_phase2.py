"""9-Hour Overnight Phase-2 Chained Pipeline (RTX 4070 8 GB, Zero VRAM Spillover).

Chains cleanly from the completed Phase-1 findings + 5b678180 Stopper Lab ablation:
  1. Stage 1 (~3.5h): Thinker RLVR v2 (`adapters/native_mg_halt_v2`)
       - Resumes from `adapters/native_mg_halt_local_v1/final`
       - 3 weak-family forward curriculum rounds x 120 tasks x K=4 x T_max=2 (`rev_max=320`)
       - Targets `arithmetic` (35%), `ordering` (25%), `graph` (20%, 2x `graph_weighted_path`)
         + 20% strong-family replay (`disjunctive`, `set`, `logic`) with `kl_beta=0.05`
  2. Stage 2 (~2.7h): Stopper v2 (`stopper_lab/outputs/v2/`)
       - Extracts `260` strictly `rlvr_train` tasks x K=4 fresh-KV (`T=0.6`) + `120` `gold_trace_2r`
         (~1,280 rounds, ZERO `rlvr_val` overlap) from Thinker v2
       - Trains 3-seed `DualHeadCompactStepTx (d=128)` (`P(process_valid)` + `P(ans_correct)`)
         + calibrated 4-param late stacks with `h1_q_t`
       - Runs full `n=200` `rlvr_val` eval (`disjoint_140`, `disjoint_he_80`, `overlap_s999`)
         comparing Thinker v2 + Stopper v2 vs Stopper v1 (`Bo4`, `wMV@4`, `Oracle@4`)
  3. Stage 3 (~40m): Standard Verification Evals
       - `val_eval.py` (`n=200` @ 512) -> `results/h1_v2_val512_val.txt`
       - `eval_rlvr_transfer.py` (`bbh, code_creation, math_bench`, `n=50`) -> `results/h1_v2_sanity_transfer_verdict.txt`

Fail-safe: every round/stage saves checkpoints; if Stage 1 aborts mid-way, Stage 2 automatically
picks the best valid checkpoint (`final` -> `round3` -> `round2` -> `round1` -> `local_v1/final`).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
ENV = dict(
    os.environ,
    PYTHONUTF8="1",
    PYTHONIOENCODING="utf-8",
    HF_HUB_OFFLINE="1",
    HALTING_GC_REENTRANT="1",
    PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.6",
)
RESUME_V1 = os.path.join(ROOT, "adapters", "native_mg_halt_local_v1", "final")
OUT_V2 = os.path.join(ROOT, "adapters", "native_mg_halt_v2")
LOG_PATH = os.path.join(ROOT, "results", "overnight_phase2.log")
CURRICULUM = "arithmetic:0.35,ordering:0.25,graph:0.20,disjunctive:0.07,set:0.07,logic:0.06"


def gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 10**9


class PeakMonitor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop_ev = threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            v = gpu_used_mib()
            if v < 10**8:
                self.peak = max(self.peak, v)
            self.stop_ev.wait(10)

    def stop(self) -> int:
        self.stop_ev.set()
        self.join(timeout=10)
        return self.peak


def run_step(name: str, cmd: list[str], timeout: int | None = None) -> tuple[int, int]:
    t0 = time.time()
    banner = f"\n==================== [{name}] START ====================\nCMD: {' '.join(cmd)}\n"
    print(banner, end="", flush=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as lf:
        lf.write(banner)
        lf.flush()
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        killer = threading.Timer(timeout, proc.kill) if timeout else None
        if killer:
            killer.start()
        mon = PeakMonitor()
        mon.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
        if killer:
            killer.cancel()
        peak = mon.stop()
        footer = f"[{name}] DONE rc={rc} | elapsed={(time.time()-t0)/60:.1f} min | peak_VRAM={peak} MiB\n"
        print(footer, end="", flush=True)
        lf.write(footer)
        lf.flush()
    return rc, peak


def resolve_best_v2_adapter() -> str:
    for cand in [
        os.path.join(OUT_V2, "final"),
        os.path.join(OUT_V2, "round3"),
        os.path.join(OUT_V2, "round2"),
        os.path.join(OUT_V2, "round1"),
        RESUME_V1,
    ]:
        if os.path.exists(os.path.join(cand, "adapter_config.json")):
            return cand
    raise FileNotFoundError("No valid adapter found for Stage 2!")


def main():
    t_all = time.time()
    print(f"[overnight_p2] Starting 9h Phase-2 chain | initial VRAM={gpu_used_mib()} MiB", flush=True)

    # Stage 1: Thinker RLVR v2 (Weak-Family Forward Curriculum, 3 rounds x 120 tasks x K4 x T_max=2)
    rlvr_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "train_halting.py"),
        "--stage", "h1", "--skip-gates", "--skip-mid-eval", "--mode-gated",
        "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
        "--resume", RESUME_V1,
        "--out", OUT_V2,
        "--curriculum", CURRICULUM,
        "--seed-offset", "2026",
        "--rounds", "3",
        "--tier-cap-r1", "120", "--tier-cap", "120",
        "--K", "4", "--rollout-bs", "8", "--blind-frac", "0.5", "--tmax", "2",
        "--round1-max-new", "384", "--round1-max-new-long", "512",
        "--rev-max-new", "320", "--nl-max-new", "48",
        "--max-len", "1280", "--grad-accum", "4",
        "--lr-lora-rl", "3e-6", "--kl-beta", "0.05",
        "--lam-cal", "0.20", "--lam-pref", "0.5",
    ]
    rc1, _ = run_step("Stage1_Thinker_RLVR_v2", rlvr_cmd, timeout=5 * 3600)
    best_adapter = resolve_best_v2_adapter()
    print(f"[overnight_p2] Stage 1 rc={rc1} -> resolved adapter for Stage 2 & 3: {best_adapter}", flush=True)

    # Stage 2: Stopper v2 (260 rlvr_train x K=4 + 120 synth -> 3-seed Dual-Head Compact -> full n=200 eval)
    stopper_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "stopper_lab", "train_stopper_v2.py"),
        "--adapter", best_adapter,
        "--stage", "all",
        "--n-train", "260",
        "--n-synth", "120",
        "--K", "4",
        "--temp", "0.60",
        "--rollout-bs", "8",
        "--epochs", "28",
        "--out-dir", os.path.join(ROOT, "stopper_lab", "outputs", "v2"),
    ]
    rc2, _ = run_step("Stage2_Stopper_v2_All", stopper_cmd, timeout=4 * 3600)
    print(f"[overnight_p2] Stage 2 rc={rc2}", flush=True)

    # Stage 3: Standard morning verification evals (val_eval@512 + transfer sanity)
    val_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "val_eval.py"),
        "--adapter", best_adapter,
        "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
        "--max-new", "512", "--bs", "4", "--label", "h1_v2_val512",
    ]
    run_step("Stage3A_ValEval512", val_cmd, timeout=3600)

    transfer_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "eval_rlvr_transfer.py"),
        "--adapter", best_adapter,
        "--plain", "--n", "50", "--cats", "bbh,code_creation,math_bench",
        "--label", "h1_v2_sanity",
    ]
    run_step("Stage3B_TransferSanity", transfer_cmd, timeout=7200)

    print(
        f"\nOVERNIGHT PHASE 2 CHAIN DONE in {(time.time()-t_all)/3600:.2f} hours -> "
        f"adapter={best_adapter} | report=stopper_lab/outputs/v2/PHASE2_REPORT.md",
        flush=True,
    )


if __name__ == "__main__":
    main()
