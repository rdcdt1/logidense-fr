"""Render base vs coding_ood_resume vs frontier-model benchmark comparison table.

Our numbers are computed from raw results/*.jsonl (single source of truth).
Frontier numbers are published scores (sources in comments); they use full
test sets / different shot settings, so they are indicative, not paired.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).parent
RES = ROOT / "results"


def load(name):
    with open(RES / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def acc(rows):
    n = len(rows)
    k = sum(int(r["correct"]) for r in rows)
    return 100.0 * k / n, k, n


def paired(base_rows, ad_rows):
    base = {r["id"]: r for r in base_rows}
    cats = defaultdict(lambda: [0, 0, 0])  # n, gains, losses
    tot = [0, 0, 0]
    for a in ad_rows:
        b = base.get(a["id"])
        if b is None:
            continue
        g = int(a["correct"]) - int(b["correct"])
        for bucket in (cats[a["category"]], tot):
            bucket[0] += 1
            bucket[1] += max(g, 0)
            bucket[2] += max(-g, 0)
    out = {}
    for name, (n, g, l) in list(cats.items()) + [("overall", tot)]:
        delta = 100.0 * (g - l) / n
        hw = 100.0 * 1.96 * math.sqrt((g + l) - (g - l) ** 2 / n) / n
        out[name] = (delta, hw, g, l)
    return out


base_big = load("base_big_cot.jsonl")
ad_big = load("coding_ood_big.jsonl")
deltas = paired(base_big, ad_big)

base_cat = defaultdict(list)
ad_cat = defaultdict(list)
for r in base_big:
    base_cat[r["category"]].append(r)
for r in ad_big:
    ad_cat[r["category"]].append(r)

base_disj = acc([r for r in load("base_ood.jsonl") if r["category"] == "disjunctive"])
ad_disj = acc(load("coding_ood_disj150.jsonl"))

# Published frontier scores (%).
# Claude 3 Opus / Sonnet: Anthropic Claude 3 Model Card, Table 1 (p.6):
#   MATH 0-shot CoT 60.1 / 43.1; HumanEval 0-shot 84.9 / 73.0;
#   BBH 3-shot CoT 86.8 / 82.9; ARC-C 25-shot 96.4 / 93.2.
# Claude 3.5 Sonnet (2024-06): model-card addendum Table 1 (p.44):
#   MATH 71.1; HumanEval 92.0; BBH 93.1. ARC-C 96.7: CodeSOTA (third party).
# GPT-4o: MATH 76.6 / HumanEval 90.2 (addendum Table 1); BBH 83.1
#   (arXiv 2406.10515 via rdworldonline); ARC-C 96.4 (CodeSOTA, third party).
# MMLU-Pro: TIGER-AI-Lab leaderboard — Sonnet 56.80, Opus 68.45,
#   3.5 Sonnet 76.12, GPT-4o 72.55. Sonnet 4.5: 87.5 Vals AI (thinking),
#   via benchlm.ai mirror; other four benchmarks not reported for it.
FRONTIER = {
    #            Sonnet3  Opus3  3.5Sonnet  GPT-4o  Sonnet4.5
    "bbh":        ["82.9", "86.8", "93.1",  "83.1",  "n/r"],
    "mmlu_pro":   ["56.8", "68.5", "76.1",  "72.6",  "87.5\u2021"],
    "math_bench": ["43.1", "60.1", "71.1",  "76.6",  "n/r"],
    "code_creation": ["73.0", "84.9", "92.0", "90.2", "n/r"],
    "arc":        ["93.2", "96.4", "96.7\u2020", "96.4\u2020", "n/r"],
}

ROWS = [
    ("bbh", "BBH  \u00b7 logic"),
    ("mmlu_pro", "MMLU-Pro  \u00b7 knowledge"),
    ("math_bench", "MATH  \u00b7 hard math*"),
    ("code_creation", "HumanEval  \u00b7 coding"),
    ("arc", "ARC-Challenge  \u00b7 science"),
]

headers = [
    "Benchmark", "Base\nQwen3-4B", "Ours\n4B + LoRA", "\u0394 vs base\n(pp, 95% CI)",
    "Claude 3\nSonnet", "Claude 3\nOpus", "Claude 3.5\nSonnet", "GPT-4o",
    "Claude\nSonnet 4.5",
]

cells = []
for key, label in ROWS:
    b, _, _ = acc(base_cat[key])
    a, _, _ = acc(ad_cat[key])
    d, hw, _, _ = deltas[key]
    cells.append([label, f"{b:.1f}", f"{a:.1f}", f"{d:+.1f}\n\u00b1{hw:.1f}"] + FRONTIER[key])

bo, _, _ = acc(base_big)
ao, _, _ = acc(ad_big)
do, hwo, _, _ = deltas["overall"]
cells.append(["Overall (750 items)", f"{bo:.1f}", f"{ao:.1f}", f"{do:+.1f}\n\u00b1{hwo:.1f}",
              "\u2014", "\u2014", "\u2014", "\u2014", "\u2014"])
cells.append(["Disjunctive OOD (synthetic)\u00b0", f"{base_disj[0]:.1f}", f"{ad_disj[0]:.1f}",
              f"{ad_disj[0]-base_disj[0]:+.1f}", "\u2014", "\u2014", "\u2014", "\u2014", "\u2014"])

for key, label in ROWS:
    d, hw, g, l = deltas[key]
    print(f"{label}: base {acc(base_cat[key])[0]:.1f} -> ours {acc(ad_cat[key])[0]:.1f} "
          f"({d:+.1f} +/-{hw:.1f} pp, gains/losses {g}/{l})")
print(f"overall: {bo:.1f} -> {ao:.1f} ({do:+.1f} +/-{hwo:.1f})")
print(f"disjunctive: {base_disj[0]:.1f} (n={base_disj[2]}) -> {ad_disj[0]:.1f} (n={ad_disj[2]})")

# ---- render ----
plt.rcParams["font.family"] = "DejaVu Sans"
fig = plt.figure(figsize=(17.2, 9.6), dpi=150)
fig.patch.set_facecolor("white")
ax = fig.add_axes([0.02, 0.20, 0.96, 0.66])
ax.axis("off")

col_w = [0.205, 0.082, 0.092, 0.098, 0.102, 0.102, 0.102, 0.102, 0.115]
table = ax.table(cellText=cells, colLabels=headers, colWidths=col_w,
                 cellLoc="center", loc="upper center", bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)

NAVY = "#1f3b57"
GREEN_BG = "#e6f4ea"
GREEN_TX = "#14683b"
GRAY_BG = "#f2f4f7"
ZEBRA = "#f8fafc"
BLUE_BG = "#e3eef9"
EDGE = "#c9d4e0"

n_rows = len(cells) + 1
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor(EDGE)
    cell.set_linewidth(0.7)
    txt = cell.get_text()
    if r == 0:
        cell.set_facecolor(NAVY)
        cell.set_height(0.115)
        txt.set_color("white")
        txt.set_fontsize(11.5)
        txt.set_fontweight("bold")
    else:
        cell.set_height(0.885 / (n_rows - 1))
        txt.set_fontsize(11.5)
        txt.set_color("#22303e")
        if c == 0:
            txt.set_ha("left")
            cell.PAD = 0.03
            txt.set_fontweight("bold")
        if c == 1:
            cell.set_facecolor(GRAY_BG)
        elif c == 2:
            cell.set_facecolor(GREEN_BG)
            txt.set_color(GREEN_TX)
            txt.set_fontweight("bold")
        elif c == 3:
            txt.set_color(GREEN_TX)
            txt.set_fontsize(10.5)
        else:
            cell.set_facecolor("white" if r % 2 else ZEBRA)
            if txt.get_text() in ("n/r", "\u2014"):
                txt.set_color("#9aa7b4")
        if r == n_rows - 2:  # overall row
            cell.set_facecolor(BLUE_BG)
            txt.set_fontweight("bold")
            if c == 3:
                txt.set_color(GREEN_TX)
        if r == n_rows - 1:  # synthetic OOD row
            if c == 0:
                txt.set_fontstyle("italic")
            if c in (2, 3):
                txt.set_color(GREEN_TX)
                txt.set_fontweight("bold")

fig.text(0.02, 0.955, "Qwen3-4B: base vs symbolic-reasoning fine-tune \u2014 and frontier models",
         fontsize=19, fontweight="bold", color="#14212e")
fig.text(0.02, 0.918,
         "Accuracy (%) \u00b7 our runs: CoT, 4-bit, n=150 per benchmark, seed 999, identical items base vs adapter "
         "\u00b7 latest adapter: coding_ood_resume (2026-11-16)",
         fontsize=10.5, color="#51606f")

notes = [
    "Ours = Qwen3-4B-Instruct-2507 + QLoRA, trained only on 2,800 synthetic Z3 / execution-verified traces \u2014 zero benchmark data. "
    "\u0394 = paired gain vs base (\u00b195% CI, McNemar); all significant except ARC (near ceiling).",
    "* Our MATH = Level 4\u20135 only (harder subset); big-model MATH = full test set, 0-shot CoT. Big-model settings: BBH 3-shot CoT, "
    "ARC-C 25-shot, HumanEval 0-shot, MMLU-Pro TIGER-Lab. Full test sets, full precision \u2014 indicative, not apples-to-apples.",
    "\u2020 Third-party tracker (CodeSOTA), not in the official release.  \u2021 Vals AI, thinking mode.  n/r = not reported \u2014 "
    "frontier labs now favor SWE-bench / GPQA / HLE over these saturated benchmarks.",
    "\u00b0 Disjunctive OOD = synthetic logic probe held out of training (base n=40, ours n=150); big models were not run on it. "
    "Conjunctive training transferred to this never-trained structure.",
]
y = 0.155
for note in notes:
    fig.text(0.02, y, note, fontsize=8.8, color="#51606f", va="top")
    y -= 0.037
fig.text(0.02, 0.012,
         "Sources: Anthropic Claude 3 Model Card + 3.5 Sonnet addendum \u00b7 TIGER-AI-Lab MMLU-Pro \u00b7 Vals AI (via BenchLM) \u00b7 "
         "CodeSOTA \u00b7 GPT-4o: MMLU-Pro paper / arXiv 2406.10515 \u00b7 ours: logidense-fr/results/*.jsonl",
         fontsize=7.8, color="#8a97a5")

out = RES / "benchmark_comparison.png"
fig.savefig(out, dpi=150, facecolor="white")
print("saved:", out)
