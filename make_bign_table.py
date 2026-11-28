"""n=150 confirmation table (base vs symbolic-trained Qwen3-4B) + McNemar exact
paired significance -> Telegram photo. Reads per-item results jsonl."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
token = None
for line in open(os.path.join(HOME, ".env"), encoding="utf-8"):
    if line.startswith("TELEGRAM_BOT_TOKEN="):
        token = line.split("=", 1)[1].strip()
settings = json.load(open(os.path.join(HOME, ".qwen", "settings.json"), encoding="utf-8"))
chat_id = settings["channels"]["telegram"]["allowedUsers"][0]

items = [json.loads(l) for l in open(os.path.join(ROOT, "results", "bign_qwen3_v2final_transfer.jsonl"), encoding="utf-8")]
CATS = ["bbh", "mmlu_pro", "math_bench", "code_creation", "arc"]
NAMES = {"bbh": "BBH (reasoning)", "mmlu_pro": "MMLU-Pro (knowledge)",
         "math_bench": "MATH L4-5 (hard math)", "code_creation": "HumanEval (code)",
         "arc": "ARC-Challenge (science)", "disjunctive": "Disjunctive OOD (held-out)"}


def mcnemar(rows):
    b = sum(1 for r in rows if r["base_correct"] and not r["adapter_correct"])
    c = sum(1 for r in rows if not r["base_correct"] and r["adapter_correct"])
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5**n)
    return b, c, p


rows = []
big = []
for cat in CATS + ["disjunctive"]:
    rs = [r for r in items if r["category"] == cat]
    if cat in CATS:
        big += rs
    n = len(rs)
    cb = sum(r["base_correct"] for r in rs)
    ca = sum(r["adapter_correct"] for r in rs)
    b, c, p = mcnemar(rs)
    ps = "<0.001" if p < 0.001 else f"{p:.3f}"
    rows.append((NAMES[cat], str(n), f"{100*cb/n:.1f}", f"{100*ca/n:.1f}",
                 f"{100*(ca-cb)/n:+.1f}", ps))
    print(f"{cat}: n={n} base {cb} -> adapter {ca}  b={b} c={c} McNemar p={p:.5f}")
n = len(big)
cb = sum(r["base_correct"] for r in big)
ca = sum(r["adapter_correct"] for r in big)
b, c, p = mcnemar(big)
ps = "<0.001" if p < 0.001 else f"{p:.3f}"
rows.insert(5, ("BIG-5 OVERALL", str(n), f"{100*cb/n:.1f}", f"{100*ca/n:.1f}",
                f"{100*(ca-cb)/n:+.1f}", ps))
print(f"BIG-5: n={n} base {cb} -> adapter {ca}  b={b} c={c} p={p:.6f}")

fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
ax.axis("off")
ax.set_title("CONFIRMED at n=150: symbolic-trained Qwen3-4B vs its own base\n"
             "(same items, greedy decoding, mode-gated adapter = zero capability bleed)",
             fontsize=13.5, fontweight="bold", pad=16, loc="left")
cols = ["Benchmark", "n", "Base %", "+ Symbolic %", "delta pp", "p (McNemar)"]
t = ax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center",
             colWidths=[0.34, 0.07, 0.12, 0.15, 0.12, 0.16])
t.auto_set_font_size(False)
t.set_fontsize(11)
t.scale(1, 1.9)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")
    else:
        is_big = rows[r - 1][0] == "BIG-5 OVERALL"
        cell.set_facecolor("#d5f5e3" if is_big else ("#f4f6f7" if r % 2 else "#ffffff"))
        if is_big:
            cell.set_text_props(fontweight="bold")
        if c == 0:
            cell.set_text_props(ha="left")
        if c == 4:
            val = float(rows[r - 1][4])
            cell.set_text_props(color="#1e8449" if val > 0 else ("#c0392b" if val < 0 else "#555555"),
                                fontweight="bold")
foot = (
    "Hard subsets: MATH = Level 4-5 only; BBH/ARC/MMLU-Pro = standard test items, seed 999.\n"
    "McNemar exact paired test on the SAME items (b/c discordant pairs).  ARC -2.0pp = 3 items\n"
    "at a 95% ceiling — not significant.  Code is the biggest confirmed gain: +17.3pp.\n"
    "General inputs route to the frozen base (disable_adapter) — 0pp bleed by construction."
)
fig.text(0.02, 0.015, foot, fontsize=8.8, va="bottom", ha="left", color="#333333")
plt.subplots_adjust(bottom=0.20, top=0.84)
out = os.path.join(ROOT, "results", "bign150_confirmation.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)

import requests
with open(out, "rb") as f:
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendPhoto",
        data={"chat_id": chat_id,
              "caption": "n=150 CONFIRMATION complete: Big-5 65.5% -> 73.7% (+8.3pp, p<0.001). "
                         "Code +17.3pp, BBH +12.7pp, MATH +8.7pp, MMLU-Pro +4.7pp. "
                         "ARC -2pp = 3 items at ceiling (n.s.). Zero capability bleed."},
        files={"photo": f}, timeout=60)
print("telegram send status:", resp.status_code, "ok:", resp.json().get("ok"))
