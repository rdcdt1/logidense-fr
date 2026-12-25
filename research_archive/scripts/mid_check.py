import os
import re
import time

time.sleep(3600)
LOG = r"C:\Users\Iphone\logidense-fr\results\overnight_train_log.txt"
txt = open(LOG, encoding="utf-8", errors="replace").read()
prog = re.findall(r"(\d+)/(\d+)\s*\[([^\]]*?s/it[^\]]*)\]", txt)
new = [p for p in prog if 1000 <= int(p[1]) <= 1300]
if new:
    step, total, info = new[-1]
    print(f"mid-training: step {step}/{total}  [{info}]")
else:
    print("mid-training: no 1-epoch progress found (check for failure)")
ck = r"C:\Users\Iphone\logidense-fr\adapters\authentic_mix"
if os.path.isdir(ck):
    print("checkpoint dirs:", [d for d in os.listdir(ck) if d.startswith("ckpt-")])
for marker in ["Overnight STOP", "train authentic_mix exit=", "adapter saved"]:
    if marker in txt:
        print("marker present:", marker)
