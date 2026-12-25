"""4B-class peer comparison from PUBLISHED scores (no new evals) -> Telegram photo.

Panel 1: Qwen3-4B-Instruct-2507 (our base) vs NVIDIA Nemotron 3 Nano 4B vs
         Google Gemma 4 E4B-it — official HF model-card scores, each verified
         against the raw README markdown.
Panel 2: our symbolic RLVR gains on Qwen3-4B-2507 — measured hard subsets.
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

# Official published scores (verified vs raw HF READMEs):
#   Qwen3-4B-Instruct-2507 card (non-thinking), Nemotron-3-Nano-4B-BF16 card
#   (reasoning-ON table), gemma-4-E4B-it card.
peers = [
    ("MMLU-Pro (knowledge)", "69.6", "—", "69.4"),
    ("GPQA (science)", "62.0", "53.2", "58.6"),
    ("LiveCodeBench v6 (code)", "35.1", "51.8", "52.0"),
    ("AIME 2025 (math)", "47.4", "78.5", "42.5*"),
    ("IFEval (instructions)", "83.4", "87.9", "—"),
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


def draw(ax, rows, title, cols, highlight_col, delta_col=None):
    ax.axis("off")
    ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left", pad=8)
    widths = [0.40, 0.20, 0.20, 0.20] if delta_col is None else [0.44, 0.20, 0.20, 0.12]
    t = ax.table(cellText=[list(r) for r in rows], colLabels=cols,
                 cellLoc="center", loc="center", colWidths=widths)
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
            if delta_col is not None and c == delta_col:
                cell.set_text_props(color="#1e8449", fontweight="bold")


fig, axes = plt.subplots(2, 1, figsize=(10.5, 9.4), dpi=150,
                         gridspec_kw={"height_ratios": [5, 7]})
fig.suptitle("4B-class peers: our Qwen3-4B-2507 base vs Nemotron 3 Nano 4B vs Gemma 4 E4B",
             fontsize=14, fontweight="bold", y=0.995)
draw(axes[0], peers, "OFFICIAL published scores (each model's own HF card)",
     ["Benchmark", "Qwen3-4B-2507\n(our base, no-think)", "Nemotron 3 Nano 4B\n(thinking ON)",
      "Gemma 4 E4B-it\n(4.5B eff / 8B raw)"], 1)
draw(axes[1], ours, "Our symbolic RLVR on Qwen3-4B-2507 — MEASURED (hard subsets, zero bleed)",
     ["Benchmark (hard subset)", "Qwen3-4B-2507\nbase", "+ symbolic\n(OURS)", "delta"], 2, delta_col=3)
foot = (
    "Panel 1 caveats: Nemotron scores are REASONING-ON (thinking) mode — Qwen3-4B-2507 is non-thinking\n"
    "only, so math/code rows are not mode-matched.  Gemma thinking mode not stated on card;\n"
    "*Gemma AIME = 2026 edition (different problems, not AIME25).  LCB windows: Qwen 2502-2505,\n"
    "others unstated.  Gemma E4B = 4.5B effective / 8B raw (per-layer embeddings), multimodal;\n"
    "Nemotron = 4B Mamba2 hybrid (Mar 2026); Qwen = 4B dense.  '—' = not reported on that card.\n"
    "Panel 2: our measurements on HARD subsets (different eval sets — do not read across panels);\n"
    "mode-gated symbolic adapter = 0pp capability bleed.  Big-5 67.6 -> 73.6 (+6.0pp)."
)
fig.text(0.02, 0.012, foot, fontsize=8.3, va="bottom", ha="left", color="#333333")
plt.subplots_adjust(bottom=0.155, top=0.93, hspace=0.5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "peer4b_comparison.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)

import requests
with open(out, "rb") as f:
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendPhoto",
        data={"chat_id": chat_id,
              "caption": "4B-class peers from official published scores: our Qwen3-4B-2507 base "
                         "vs NVIDIA Nemotron 3 Nano 4B (thinking ON) vs Google Gemma 4 E4B-it. "
                         "Plus our symbolic training gains (measured, hard subsets). "
                         "Mode/edition caveats in the image footnotes."},
        files={"photo": f}, timeout=60)
print("telegram send status:", resp.status_code, "ok:", resp.json().get("ok"))
