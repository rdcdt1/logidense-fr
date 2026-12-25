"""Autonomous Weekend Tracks 2 & 3 Chained GPU Pipeline (RTX 4070 8 GB, Zero VRAM Spillover).

Chains cleanly from our Track-1 Native Symbolic ALU breakthrough (`83.57%` unseen `disjoint_140`,
`100.0%` on all arithmetic & set subfamilies):

  1. Stage 1 (~4.5h, timeout 7h): Track 2 — Thinker RLVR v3 (`adapters/native_mg_halt_v3`)
       - Resumes from `adapters/native_mg_halt_v2/round2` with `--use-alu` enabled
         (ALU-injected tokens masked `train_mask = 0` in loss)
       - Structural-frontier curriculum: `ordering:0.40, graph:0.35, disjunctive:0.10,
         arithmetic:0.05, set:0.05, logic:0.05` (2:1 priority on `graph_weighted_path` &
         `ordering_rank`), `seed-offset 3037`, `3 rounds x 110 tasks x K=4 x T_max=2`
       - `lr=3e-6`, `kl_beta=0.05`, `lam_cal=0.20`, `lam_pref=0.5`, `max_len=1280`

  2. Stage 2 (~1.8h, timeout 4.5h): Track 3 — Stopper v3 on ALU Drafts (`stopper_lab/outputs/v3_alu/`)
       - Fast `InlineBatchedExtractor(..., use_alu=True)` extracts `280` `rlvr_train` x K=4
         (`1,120` ALU drafts, ZERO `rlvr_val` leakage!) + `140` `gold_trace_2r` synth pairs
       - Trains BOTH 3-seed `DualHeadCompactStepTx` AND 3-seed `DualHeadPromptStepStopper`
         + internal-cal `Hybrid6` `no-q` blend
       - Runs full `n=200` `rlvr_val` (`disjoint_140`, `disjoint_he_80`, `overlap_s999`, `full_val`)
         paired ALU eval comparing Stopper v3 vs Stopper v2 on Thinker v3 drafts
       - Runs Zero-Shot OOD BBH (`n=40` hard, K=4) + OOD MATH Level-5 (`n=50` hard, K=4, Mode-2 + ALU)

  3. Stage 3 (~1.5h, timeout 3.5h): Standard Verification Evals on Thinker v3
       - `val_eval.py` (`n=200` @ 512, No-ALU parity) -> `results/h1_v3_val512_val.txt`
       - `eval_rlvr_transfer.py` (`bbh,code_creation,math_bench,mmlu_pro`, `n=50`, plain CoT)
         -> `results/h1_v3_transfer_verdict.txt`

  4. Stage 4 (~3m, timeout 20m): Monday `Qwen3.5-4B` Offline Compatibility Dry-Run
       - `test_qwen35_compat.py` -> `results/qwen35_compat_report.md`

Fail-safe: every round saves checkpoints; Stage 2 & 3 automatically resolve the best valid
Thinker v3 checkpoint (`final` -> `round3` -> `round2` -> `round1` -> `v2/round2`).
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
RESUME_V2 = os.path.join(ROOT, "adapters", "native_mg_halt_v2", "round2")
OUT_V3 = os.path.join(ROOT, "adapters", "native_mg_halt_v3")
OUT_STOPPER_V3 = os.path.join(ROOT, "stopper_lab", "outputs", "v3_alu")
LOG_PATH = os.path.join(ROOT, "results", "weekend_tracks23.log")
CURRICULUM_V3 = "ordering:0.40,graph:0.35,disjunctive:0.10,arithmetic:0.05,set:0.05,logic:0.05"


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


def resolve_best_v3_adapter() -> str:
    for cand in [
        os.path.join(OUT_V3, "final"),
        os.path.join(OUT_V3, "round3"),
        os.path.join(OUT_V3, "round2"),
        os.path.join(OUT_V3, "round1"),
        RESUME_V2,
    ]:
        if os.path.exists(os.path.join(cand, "adapter_config.json")):
            return cand
    raise FileNotFoundError("No valid Thinker adapter found!")


def main():
    t_all = time.time()
    print(f"[weekend_t23] Starting autonomous Tracks 2+3+OOD+Qwen3.5 chain | initial VRAM={gpu_used_mib()} MiB", flush=True)

    # Stage 1: Track 2 — Thinker RLVR v3 with Native Symbolic ALU (3 rounds x 110 tasks x K=4 x T_max=2)
    rlvr_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "train_halting.py"),
        "--stage", "h1", "--skip-gates", "--skip-mid-eval", "--mode-gated", "--use-alu",
        "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
        "--resume", RESUME_V2,
        "--out", OUT_V3,
        "--curriculum", CURRICULUM_V3,
        "--seed-offset", "3037",
        "--rounds", "3",
        "--tier-cap-r1", "110", "--tier-cap", "110",
        "--K", "4", "--rollout-bs", "8", "--blind-frac", "0.5", "--tmax", "2",
        "--round1-max-new", "384", "--round1-max-new-long", "512",
        "--rev-max-new", "320", "--nl-max-new", "48",
        "--max-len", "1280", "--grad-accum", "4",
        "--lr-lora-rl", "3e-6", "--kl-beta", "0.05",
        "--lam-cal", "0.20", "--lam-pref", "0.5",
    ]
    rc1, _ = run_step("Stage1_Track2_Thinker_RLVR_v3_ALU", rlvr_cmd, timeout=7 * 3600)
    best_adapter = resolve_best_v3_adapter()
    print(f"[weekend_t23] Stage 1 rc={rc1} -> resolved adapter: {best_adapter}", flush=True)

    # Stage 2: Track 3 — Stopper v3 on ALU Drafts (Inline-KV extract + StepTx & PromptXAttn train + n=200 + OOD)
    stopper_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "stopper_lab", "train_stopper_v3_alu.py"),
        "--adapter", best_adapter,
        "--stage", "all",
        "--n-train", "280",
        "--n-synth", "140",
        "--K", "4",
        "--temp", "0.60",
        "--rollout-bs", "8",
        "--epochs", "28",
        "--n-bbh", "40",
        "--n-math", "50",
        "--out-dir", OUT_STOPPER_V3,
    ]
    rc2, _ = run_step("Stage2_Track3_Stopper_v3_ALU_All", stopper_cmd, timeout=int(4.5 * 3600))
    print(f"[weekend_t23] Stage 2 rc={rc2}", flush=True)

    # Stage 3: Standard verification evals (val_eval@512 No-ALU parity + 4-category plain-CoT transfer)
    val_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "val_eval.py"),
        "--adapter", best_adapter,
        "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
        "--max-new", "512", "--bs", "4", "--label", "h1_v3_val512",
    ]
    run_step("Stage3A_ValEval512_v3", val_cmd, timeout=3600)

    transfer_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "eval_rlvr_transfer.py"),
        "--adapter", best_adapter,
        "--plain", "--n", "50", "--cats", "bbh,code_creation,math_bench,mmlu_pro",
        "--label", "h1_v3_transfer",
    ]
    run_step("Stage3B_TransferEval_v3", transfer_cmd, timeout=int(2.5 * 3600))

    # Stage 4: Offline Qwen3.5-4B Monday Step-Up Compatibility Dry-Run
    q35_cmd = [
        sys.executable, "-u", os.path.join(ROOT, "test_qwen35_compat.py"),
        "--model", "Qwen/Qwen3.5-4B",
    ]
    run_step("Stage4_Qwen35_Compat_DryRun", q35_cmd, timeout=1200)

    print(
        f"\nWEEKEND TRACKS 2+3+OOD+QWEN35 CHAIN DONE in {(time.time()-t_all)/3600:.2f} hours -> "
        f"adapter={best_adapter} | report=stopper_lab/outputs/v3_alu/TRACK3_V3_ALU_REPORT.md | "
        f"q35=results/qwen35_compat_report.md",
        flush=True,
    )


if __name__ == "__main__":
    main()
