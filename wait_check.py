import os
import sys
import time

LOG = r"C:\Users\Iphone\logidense-fr\results\overnight_train_log.txt"
max_secs = int(sys.argv[1]) if len(sys.argv) > 1 else 540
marker = sys.argv[2] if len(sys.argv) > 2 else "train authentic_mix"
start = time.time()
while time.time() - start < max_secs:
    try:
        txt = open(LOG, encoding="utf-8").read()
    except FileNotFoundError:
        txt = ""
    if marker in txt:
        print(f"marker '{marker}' reached after {int(time.time()-start)}s")
        break
    time.sleep(30)
lines = txt.splitlines()
print("--- driver log tail ---")
print("\n".join(lines[-30:]))
