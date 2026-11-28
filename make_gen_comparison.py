"""Last-gen 4B comparison from PUBLISHED scores (no new evals) -> Telegram photo.

Panel 1: original Qwen3-4B Non-Thinking (Apr 2025) vs Qwen3-4B-Instruct-2507
         (Jul 2025) — BOTH columns from the SAME official HF model-card table
         (verified vs raw README markdown): identical protocol, same LCB window.
Panel 2: our symbolic RLVR gains on Qwen3-4B — measured hard subsets.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = os.path.expanduser("~")
token = None
for line in open(os.path.join(HOME, ".env"), encoding="utf-8"):
    if line.startswith("TELEGRAM_BOT_TOKEN="):
        token = line.split("=", 1)[1].strip()
settings = json.load(open(os.path.join(HOME, ".qwen", "settings.json"), encoding="utf-8"))
chat_id = settings["channels"]["telegram"]["allowedUsers"][0]

# Official published scores, verified vs raw HF README markdown (same table, both columns).
gen = [
    ("MMLU-Pro (knowledge)", "58.0", "69.6", "+11.6"),
    ("MMLU-Redux (knowledge)", "77.3", "84.2", "+6.9"),
    ("GPQA (science)", "41.7", "62.0", "+20.3"),
    ("AIME25 (math)", "19.1", "47.4", "+28.3"),
    ("ZebraLogic (logic)", "35.2", "80.2", "+45.0"),
    ("LiveCodeBench v6 (code)", "26.4", "35.1", "+8.7"),
    ("MultiPL-E (code)", "66.6", "76.8", "+10.2"),
    ("IFEval (instructions)", "81.2", "83.4", "+2.2"),
]
# Our measured numbers: n=150 verdicts (BBH/MMLU-Pro) + n=50 verdicts (rest).
ours = [
    ("BBH  (n=150)", "71.3", "84.0", "+12.7"),
    ("MMLU-Pro  (n=150)", "54.7", "59.3", "+4.7"),
    ("MATH L4-5 hard  (n=50)", "30", "38", "+8"),
    ("HumanEval  (n=50)", "80", "94", "+14"),
    ("APPS hard  (n=50)", "2", "22", "+20"),
    ("LiveCodeBench med+hard  (n=50)", "0", "14", "+14"),
    ("ARC  (n=50)", "94", "94", "0"),
]


def draw(ax, rows, title, cols, highlight_col):
    ax.axis("off")
    ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left", pad=8)
    t = ax.table(cellText=[list(r) for r in rows], colLabels=cols,
                 cellLoc="center", loc="center", colWidths=[0.44, 0.20, 0.20, 0.12])
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    t.scale(1, 1.7)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#d5f5e3" if c == highlight_col else "#ffffff")
            if c == highlight_col:
                cell.set_text_props(fontweight="bold")
            if c == 0:
                cell.set_text_props(ha="left")
            if c == 3:
                cell.set_text_props(color="#1e8449", fontweight="bold")


fig, axes = plt.subplots(2, 1, figsize=(10.5, 10.2), dpi=150,
                         gridspec_kw={"height_ratios": [8, 7]})
fig.suptitle("Last-gen 4B: Qwen3-4B (Apr 2025) vs Qwen3-4B-Instruct-2507  +  our training",
             fontsize=14.5, fontweight="bold", y=0.995)
draw(axes[0], gen, "Previous version of the SAME 4B model — OFFICIAL scores, identical protocol",
     ["Benchmark", "Qwen3-4B non-think\n(Apr 2025)", "Qwen3-4B-Inst-2507\n(Jul 2025)", "delta"], 2)
draw(axes[1], ours, "Our symbolic RLVR on Qwen3-4B-2507 — MEASURED (hard subsets, zero bleed)",
     ["Benchmark (hard subset)", "Qwen3-4B-2507\nbase", "+ symbolic\n(OURS)", "delta"], 2)
foot = (
    "Panel 1: both columns from the SAME official Qwen3-4B-Instruct-2507 model-card table (non-thinking\n"
    "mode, same LiveCodeBench v6 window 25.02-25.05) — fully like-for-like.  The 2507 update also beats\n"
    "closed GPT-4.1-nano on most rows (e.g. ZebraLogic 80.2 vs 14.8, AIME25 47.4 vs 22.7).\n"
    "Panel 2: our measurements on HARD subsets (not the full benchmarks above); mode-gated symbolic\n"
    "adapter = 0pp capability bleed.  Big-5 overall 67.6 -> 73.6 (+6.0pp).  BBH/MMLU-Pro confirmed n=150;\n"
    "others n=50.  Panels use different eval sets — do not read across panels."
)
fig.text(0.02, 0.012, foot, fontsize=8.5, va="bottom", ha="left", color="#333333")
plt.subplots_adjust(bottom=0.12, top=0.93, hspace=0.5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "lastgen4b_comparison.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)

import requests
with open(out, "rb") as f:
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendPhoto",
        data={"chat_id": chat_id,
              "caption": "Last-gen 4B comparison: original Qwen3-4B (Apr 2025) vs "
                         "Qwen3-4B-Instruct-2507 (Jul 2025) — official scores, same table/protocol. "
                         "Plus our symbolic training gains on the 2507 base (measured, hard subsets)."},
        files={"photo": f}, timeout=60)
print("telegram send status:", resp.status_code, "ok:", resp.json().get("ok"))
