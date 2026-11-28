"""Code-benchmark comparison (closed frontier vs our symbolic 4B) -> Telegram photo."""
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

he = [  # HumanEval (easy code), published Vellum Sep 2024
    ("GPT-4o", "~200B", "90.2", "closed"),
    ("Claude 3.5 Sonnet", "n/d", "92.0", "closed"),
    ("Gemini 1.5 Pro", "n/d", "71.9", "closed"),
    ("Llama 3.1 405B", "405B", "89.0", "open"),
    ("Qwen3-4B base", "4B", "80", "open"),
    ("Qwen3-4B + symbolic (OURS)", "4B", "94", "ours"),
]
lcb = [  # LiveCodeBench (hard code), Vals mirror Jul 2026 frontier
    ("Claude Fable 5", "n/d", "89.8", "closed"),
    ("Claude Opus 5", "n/d", "89.0", "closed"),
    ("Gemini 3.1 Pro", "n/d", "88.5", "closed"),
    ("Qwen3-4B base", "4B", "0", "open"),
    ("Qwen3-4B + symbolic (OURS)", "4B", "14*", "ours"),
]


def draw(ax, rows, title):
    ax.axis("off")
    ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left", pad=8)
    t = ax.table(cellText=[list(r[:3]) for r in rows],
                 colLabels=["Model", "Params", "pass@1 %"],
                 cellLoc="center", loc="center", colWidths=[0.52, 0.20, 0.20])
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    t.scale(1, 1.7)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            k = rows[r - 1][3]
            cell.set_facecolor("#d5f5e3" if k == "ours" else
                               "#f4f6f7" if k == "closed" else "#ffffff")
            if k == "ours":
                cell.set_text_props(fontweight="bold")
            if c == 0:
                cell.set_text_props(ha="left")


fig, axes = plt.subplots(2, 1, figsize=(10, 8.6), dpi=150,
                         gridspec_kw={"height_ratios": [6, 5]})
fig.suptitle("CODE benchmarks: closed frontier vs our symbolic-trained 4B",
             fontsize=14.5, fontweight="bold", y=0.995)
draw(axes[0], he, "HumanEval  (easy function completion)")
draw(axes[1], lcb, "LiveCodeBench  (hard contest problems)")
foot = (
    "Closed = published pass@1 (HumanEval: Vellum Sep-2024; LiveCodeBench: Vals mirror Jul-2026).\n"
    "Ours = measured n=50.  *LiveCodeBench ours = medium+hard subset; closed = full set.\n"
    "Takeaway: on EASY code our 4B matches/beats frontier (94 vs 90-92); on HARD code we are\n"
    "far below (14 vs ~89) — expected for 4B vs ~200B+.  Symbolic training: HumanEval 80->94,\n"
    "LiveCodeBench 0->14, APPS 2->22.  Indicative; different eval sets/generations."
)
fig.text(0.02, 0.015, foot, fontsize=8.5, va="bottom", ha="left", color="#333333")
plt.subplots_adjust(bottom=0.13, top=0.93, hspace=0.55)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "code_comparison.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)

import requests
with open(out, "rb") as f:
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendPhoto",
        data={"chat_id": chat_id,
              "caption": "CODE benchmarks: closed frontier vs our symbolic 4B. "
                         "Easy code (HumanEval): we match frontier. Hard code (LiveCodeBench): "
                         "far below (4B vs ~200B+). See footnote for caveats."},
        files={"photo": f}, timeout=60)
print("telegram send status:", resp.status_code, "ok:", resp.json().get("ok"))
