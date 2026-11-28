import re
import time

LOG = r"C:\Users\Iphone\logidense-fr\results\overnight_train_log.txt"
max_secs = 600
start = time.time()
status = "timeout (1-epoch training not stepping yet)"
new = []
while time.time() - start < max_secs:
    try:
        txt = open(LOG, encoding="utf-8", errors="replace").read()
    except FileNotFoundError:
        txt = ""
    prog = re.findall(r"(\d+)/(\d+)\s*\[([^\]]*?s/it[^\]]*)\]", txt)
    # 1-epoch total ~1168; ignore the stale 2-epoch (2336) bars earlier in the log
    new = [p for p in prog if 1000 <= int(p[1]) <= 1300]
    if new:
        status = "1-EPOCH TRAINING PROGRESSING"
        break
    if txt.count("train authentic_mix exit=") >= 1 and "adapter saved" not in txt:
        # a training exit appears; check if it is the new run failing
        pass
    time.sleep(20)
print(status, f"after {int(time.time()-start)}s")
if new:
    step, total, info = new[-1]
    print(f"latest: step {step}/{total}  [{info}]")
losses = re.findall(r"\{'loss':[^}]*\}", txt)
for l in losses[-4:]:
    print("  ", l)
print("--- log tail ---")
print("\n".join(txt.splitlines()[-6:]))
