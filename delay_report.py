import re
import time

time.sleep(360)
LOG = r"C:\Users\Iphone\logidense-fr\results\overnight_train_log.txt"
txt = open(LOG, encoding="utf-8", errors="replace").read()
prog = re.findall(r"(\d+)/(\d+)\s*\[([^\]]*?s/it[^\]]*)\]", txt)
new = [p for p in prog if 1000 <= int(p[1]) <= 1300]
if new:
    step, total, info = new[-1]
    print(f"latest: step {step}/{total}  [{info}]")
    el = re.match(r"(\d+):(\d+)", info)
    if el:
        secs = int(el.group(1)) * 60 + int(el.group(2))
        print(f"cumulative avg: {secs/max(int(step),1):.1f} s/step")
# raw progress lines (may carry loss in postfix)
plines = [l for l in txt.splitlines() if "s/it]" in l]
print("last raw progress lines:")
for l in plines[-4:]:
    print("  ", l.strip()[:160])
losses = re.findall(r"\{'loss':[^}]*\}", txt)
print("dict loss lines:", losses[-4:] if losses else "(none)")
