"""Background watcher: notify when the v1 frontier adapter saves / verdict lands.
Polls every 60s; prints milestones and the final verdict, then exits (triggering a
task notification). Timeout 6h.
"""
import os
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
AD = os.path.join(ROOT, "adapters", "smollm3_frontier")
VERDICT = os.path.join(ROOT, "results", "frontier_verdict.txt")
LOG = os.path.join(ROOT, "results", "overnight_frontier_log.txt")

GATE = os.path.join(ROOT, "results", "fast_gate_verdict.txt")
deadline = time.time() + 6 * 3600
saved = False
gate_reported = False
eval_started = False
while time.time() < deadline:
    if os.path.exists(VERDICT):
        print("=== FRONTIER FULL VERDICT READY ===", flush=True)
        print(open(VERDICT, encoding="utf-8").read(), flush=True)
        break
    if not gate_reported and os.path.exists(GATE):
        print("=== FAST GATE RESULT (no-bleed + gain) ===", flush=True)
        print(open(GATE, encoding="utf-8").read(), flush=True)
        gate_reported = True
    if not saved and os.path.exists(os.path.join(AD, "new_embed_rows.pt")):
        print("MILESTONE: v1 adapter saved (training done); fast gate starting", flush=True)
        saved = True
    if not eval_started and os.path.exists(LOG):
        try:
            txt = open(LOG, encoding="utf-8").read()
            if "running frontier Big-5" in txt:
                print("MILESTONE: v1 eval running", flush=True)
                eval_started = True
        except Exception:
            pass
    time.sleep(60)
else:
    print("WATCHER TIMEOUT (6h): verdict not yet ready", flush=True)