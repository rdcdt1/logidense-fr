"""Overnight queue: wait for the n=150 eval to free the GPU, then run the local
8GB H1 halting-loop pilot per LOCAL_H1_PLAN.md (verified shim applied):

  1. VRAM torture (worst-case 1280x1280 microbatch, must be < 6.8 GiB)
  2. GPU smoke (4 tasks x K4, 2 steps) — abort on OOM / NaN / >60 s/step / >7.9 GiB
  3. Pilot: rounds 2, tier 100/100 (auto-cut to 72/72 if smoke < 20 tok/s),
     grad-accum 4, lr 3e-6, max-len 1280, val-subset 60 -> adapters/native_mg_halt_local_v1
  4. Morning evals: val_eval@512 (final + stage_h0), loop_probe (final),
     transfer sanity (bbh/code/math, cached base)

Fail-safe: round1 checkpoint saved mid-pilot; any stage failure stops the chain.
"""
import os
import re
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1",
           HALTING_GC_REENTRANT="1",
           PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.6")
RESUME = os.path.join(ROOT, "adapters", "native_mg_halt_stage_h0", "stage_h0")
OUT = os.path.join(ROOT, "adapters", "native_mg_halt_local_v1")
LOG = os.path.join(ROOT, "results", "local_h1_v1.log")


def gpu_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True)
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
            self.stop_ev.wait(5)

    def stop(self):
        self.stop_ev.set()
        self.join(timeout=10)
        return self.peak


def run_streamed(cmd, logpath=None, timeout=None):
    """Run cmd, stream output to stdout (+ optional log file), return (rc, text).
    timeout: hard kill after N seconds (hang watchdog)."""
    print("CMD:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace")
    killer = threading.Timer(timeout, proc.kill) if timeout else None
    if killer:
        killer.start()
    lines = []
    lf = open(logpath, "a", encoding="utf-8") if logpath else None
    mon = PeakMonitor()
    mon.start()
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
        if lf:
            lf.write(line)
            lf.flush()
    proc.wait()
    if killer:
        killer.cancel()
    peak = mon.stop()
    if lf:
        lf.close()
    print(f"[exit {proc.returncode}, peak VRAM {peak} MiB]", flush=True)
    return proc.returncode, "".join(lines), peak


# n=150 eval is done; desktop apps hold ~2.2GB baseline on WDDM, so only block
# on another real compute job (>3GB), not on the desktop baseline.
skip_smoke = "--skip-smoke" in sys.argv[1:]
print("waiting for GPU compute to clear (desktop baseline allowed)...", flush=True)
ticks = 0
while gpu_used_mib() >= 3000:
    time.sleep(120)
    ticks += 1
    if ticks % 15 == 0:
        print(f"still waiting ({ticks*2} min)...", flush=True)
print("GPU clear — starting local H1 chain", flush=True)

tok_s = 30.0
if not skip_smoke:
    # 1. Worst-case VRAM torture (15-min hang watchdog)
    rc, txt, peak = run_streamed([sys.executable, "-u", os.path.join(ROOT, "_vram_torture.py")],
                                 timeout=900)
    if rc != 0 or "VRAM TORTURE PASS" not in txt:
        print("ABORT: VRAM torture failed — not launching overnight pilot", flush=True)
        sys.exit(1)

    # 2. GPU smoke (n_smoke = max(4, grad_accum*max_steps) = 4 tasks x K4, batched bs=8)
    smoke_dir = os.path.join(ROOT, "adapters", "_h1_smoke_gpu")
    smoke_tel = os.path.join(smoke_dir, "telemetry.jsonl")
    if os.path.exists(smoke_tel):
        os.remove(smoke_tel)
    smoke_cmd = [sys.executable, "-u", os.path.join(ROOT, "train_halting.py"),
                 "--stage", "h1", "--skip-gates", "--mode-gated",
                 "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
                 "--resume", RESUME, "--out", smoke_dir,
                 "--rounds", "1", "--K", "4", "--rollout-bs", "8", "--grad-accum", "2", "--max-steps", "2",
                 "--max-len", "1280", "--round1-max-new", "384", "--round1-max-new-long", "512",
                 "--rev-max-new", "224", "--nl-max-new", "48",
                 "--lr-lora-rl", "3e-6", "--kl-beta", "0.04", "--lam-cal", "0.20", "--lam-pref", "0.5"]
    rc, txt, peak = run_streamed(smoke_cmd, timeout=1800)
    step_times = [float(x) for x in re.findall(r"\(([\d.]+)s/step\)", txt)]
    m_toks = re.search(r"([\d.]+)\s+tok/s\)", txt)
    roll = re.search(r"rollout\+grade ([\d.]+)s", txt)
    tok_s = float(m_toks.group(1)) if m_toks else (7200.0 / float(roll.group(1)) if roll else 0.0)
    print(f"smoke: tok/s={tok_s:.1f}, max s/step={max(step_times) if step_times else 'n/a'}, "
          f"peak {peak} MiB", flush=True)
    if rc != 0:
        print("ABORT: GPU smoke failed (OOM/NaN?) — see output above", flush=True)
        sys.exit(1)
    if peak > 7600 or (step_times and max(step_times) > 60):
        print("ABORT: VRAM/spill threshold exceeded in smoke", flush=True)
        sys.exit(1)

cap, val = (72, 40) if tok_s < 20 else (100, 60)
print(f"pilot scale: tier-cap {cap}/{cap}, val-subset {val}", flush=True)

# 3. Overnight pilot
pilot_cmd = [sys.executable, "-u", os.path.join(ROOT, "train_halting.py"),
             "--stage", "h1", "--skip-gates", "--mode-gated",
             "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
             "--resume", RESUME, "--out", OUT,
             "--rounds", "2", "--tier-cap-r1", str(cap), "--tier-cap", str(cap),
             "--K", "4", "--rollout-bs", "8", "--blind-frac", "0.5", "--tmax", "4",
             "--round1-max-new", "384", "--round1-max-new-long", "512",
             "--rev-max-new", "224", "--nl-max-new", "48",
             "--max-len", "1280", "--grad-accum", "4",
             "--lr-lora-rl", "3e-6", "--kl-beta", "0.04", "--lam-cal", "0.20",
             "--lam-pref", "0.5", "--val-subset", str(val)]
rc, txt, peak = run_streamed(pilot_cmd, LOG)
if rc != 0:
    print(f"PILOT FAILED rc={rc} — round1 checkpoint (if saved) at {OUT}/round1", flush=True)
    sys.exit(1)
print(f"PILOT COMPLETE -> {OUT}/final (peak VRAM {peak} MiB)", flush=True)

# 4. Morning evals (incl. paired H0-vs-H1 native halting GO/NO-GO eval)
final = os.path.join(OUT, "final")
evals = [
    [sys.executable, "-u", os.path.join(ROOT, "eval_halting_pair.py"), "--adapter", RESUME,
     "--n", "60", "--label", "h0_pair"],
    [sys.executable, "-u", os.path.join(ROOT, "eval_halting_pair.py"), "--adapter", final,
     "--n", "60", "--label", "h1_pair"],
    [sys.executable, "-u", os.path.join(ROOT, "val_eval.py"), "--adapter", final,
     "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
     "--max-new", "512", "--bs", "4", "--label", "h1_local_val512"],
    [sys.executable, "-u", os.path.join(ROOT, "val_eval.py"), "--adapter", RESUME,
     "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
     "--max-new", "512", "--bs", "4", "--label", "h0_val512"],
    [sys.executable, "-u", os.path.join(ROOT, "loop_probe.py"), "--adapter", final,
     "--tasks", os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"),
     "--hard", "--n", "60", "--tmax", "4", "--max-new", "512", "--label", "loop_probe_h1_local"],
    [sys.executable, "-u", os.path.join(ROOT, "eval_rlvr_transfer.py"), "--adapter", final,
     "--plain", "--n", "50", "--cats", "bbh,code_creation,math_bench", "--label", "h1_local_sanity"],
]
for cmd in evals:
    rc, txt, peak = run_streamed(cmd, LOG)
    if rc != 0:
        print(f"eval failed rc={rc} (continuing with remaining evals)", flush=True)
print("LOCAL H1 CHAIN DONE — results in results/ (h0_pair, h1_pair, h1_local_val512, "
      "h0_val512, loop_probe_h1_local, h1_local_sanity) + telemetry in adapters/native_mg_halt_local_v1", flush=True)
