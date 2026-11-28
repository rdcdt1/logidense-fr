"""Render Qwen3.5-4B base vs trained (hard questions, thinking on) + frontier ref.

Main comparison is paired (same n=50 hard items, seed 999): Qwen3.5-4B base vs
the symbolic-recipe adapter. Frontier columns (Claude 3.5 Sonnet, GPT-4o) are
published full-test-set scores — indicative context for the gap, not paired.
MATH here is Level 5 only (harder than the full MATH set frontier models report).
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
RES = ROOT / "results"
CATS = ["bbh", "mmlu_pro", "math_bench", "code_creation", "arc"]
LABELS = {"bbh": "BBH  \u00b7 logic", "mmlu_pro": "MMLU-Pro  \u00b7 knowledge",
          "math_bench": "MATH Level 5  \u00b7 math", "code_creation": "HumanEval  \u00b7 coding",
          "arc": "ARC-Challenge  \u00b7 science"}
# Published full-set reference scores (Claude 3.5 Sonnet / GPT-4o).
FRONTIER = {"bbh": ("93.1", "83.1"), "mmlu_pro": ("76.1", "72.6"),
            "math_bench": ("71.1", "76.6"), "code_creation": ("92.0", "90.2"),
            "arc": ("96.7\u2020", "96.4\u2020")}


def load(name):
    p = RES / name
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def acc(rows):
    return 100.0 * sum(int(r["correct"]) for r in rows) / len(rows) if rows else None


def by_cat(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["category"]].append(r)
    return d


def paired(base_rows, ad_rows):
    b = {r["id"]: int(r["correct"]) for r in base_rows}
    a = {r["id"]: int(r["correct"]) for r in ad_rows}
    keys = sorted(set(b) & set(a))
    n = len(keys)
    if not n:
        return None
    g = sum(1 for k in keys if a[k] and not b[k])
    l = sum(1 for k in keys if b[k] and not a[k])
    return 100.0 * (g - l) / n, 100.0 * 1.96 * math.sqrt((g + l) - (g - l) ** 2 / n) / n


nb = by_cat(load("qwen35_base_big.jsonl"))
na = by_cat(load("qwen35_adapter_big.jsonl"))
fmt = lambda v: f"{v:.1f}" if v is not None else "\u2014"

headers = ["Benchmark (hard)", "Qwen3.5-4B\nbase", "Qwen3.5-4B\ntrained",
           "\u0394 recipe\n(pp, 95% CI)", "Claude 3.5\nSonnet\u2021", "GPT-4o\u2021"]
cells = []
for c in CATS:
    pr = paired(nb.get(c, []), na.get(c, []))
    d = f"{pr[0]:+.1f}\n\u00b1{pr[1]:.1f}" if pr else "\u2014"
    f35, f4o = FRONTIER[c]
    cells.append([LABELS[c], fmt(acc(nb.get(c, []))), fmt(acc(na.get(c, []))), d, f35, f4o])

allb = [r for c in CATS for r in nb.get(c, [])]
alla = [r for c in CATS for r in na.get(c, [])]
pr_all = paired(allb, alla)
cells.append(["Overall (250)", fmt(acc(allb)), fmt(acc(alla)),
              f"{pr_all[0]:+.1f}\n\u00b1{pr_all[1]:.1f}" if pr_all else "\u2014", "\u2014", "\u2014"])
nb_disj = acc(load("qwen35_base_disj.jsonl"))
na_disj = acc(load("qwen35_adapter_disj.jsonl"))
cells.append(["Disjunctive OOD\u00b0", fmt(nb_disj), fmt(na_disj), "\u2014", "\u2014", "\u2014"])

plt.rcParams["font.family"] = "DejaVu Sans"
fig = plt.figure(figsize=(13.5, 8.4), dpi=150)
fig.patch.set_facecolor("white")
ax = fig.add_axes([0.02, 0.22, 0.96, 0.62])
ax.axis("off")
col_w = [0.26, 0.135, 0.135, 0.18, 0.145, 0.145]
table = ax.table(cellText=cells, colLabels=headers, colWidths=col_w,
                 cellLoc="center", loc="upper center", bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
NAVY, GREEN_BG, GREEN_TX = "#1f3b57", "#e6f4ea", "#14683b"
GRAY_BG, BLUE_BG, EDGE = "#f2f4f7", "#e3eef9", "#c9d4e0"
n_rows = len(cells) + 1
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor(EDGE); cell.set_linewidth(0.7)
    txt = cell.get_text()
    if r == 0:
        cell.set_facecolor(NAVY); cell.set_height(0.12)
        txt.set_color("white"); txt.set_fontsize(11); txt.set_fontweight("bold")
    else:
        cell.set_height(0.88 / (n_rows - 1)); txt.set_fontsize(11.5); txt.set_color("#22303e")
        if c == 0:
            txt.set_ha("left"); cell.PAD = 0.03; txt.set_fontweight("bold")
        elif c == 1:
            cell.set_facecolor(GRAY_BG)
        elif c == 2:
            cell.set_facecolor(GREEN_BG); txt.set_color(GREEN_TX); txt.set_fontweight("bold")
        elif c == 3:
            txt.set_color(GREEN_TX); txt.set_fontsize(10.5)
        else:
            cell.set_facecolor("#f8fafc" if r % 2 else "white"); txt.set_color("#51606f")
        if r == n_rows - 2:
            cell.set_facecolor(BLUE_BG); txt.set_fontweight("bold")
            if c == 3:
                txt.set_color(GREEN_TX)
        if r == n_rows - 1 and c == 0:
            txt.set_fontstyle("italic")
        if txt.get_text() == "\u2014":
            txt.set_color("#9aa7b4")

fig.text(0.02, 0.955, "Closing the gap \u2014 Qwen3.5-4B + symbolic recipe on HARD questions",
         fontsize=17.5, fontweight="bold", color="#14212e")
fig.text(0.02, 0.915,
         "Accuracy (%) \u00b7 thinking ON, 4-bit, n=50 hard/benchmark, seed 999, identical items base vs trained "
         "\u00b7 trained only on synthetic verified traces (zero benchmark data)",
         fontsize=9.5, color="#51606f")
notes = [
    "\u0394 recipe = paired gain of the symbolic fine-tune on Qwen3.5-4B (\u00b195% CI, McNemar). "
    "MATH = Level 5 only (hardest); frontier MATH is the full easier set.",
    "\u2021 Frontier = published full-test-set scores (Claude 3.5 Sonnet / GPT-4o), indicative context — "
    "not paired, different items/settings. \u2020 ARC third-party tracker.",
    "\u00b0 Disjunctive OOD = synthetic logic structure held out of training (n=50); tests generalization "
    "to a never-trained reasoning pattern.",
]
y = 0.165
for n in notes:
    fig.text(0.02, y, n, fontsize=8.6, color="#51606f", va="top"); y -= 0.04
fig.text(0.02, 0.015, "Source: logidense-fr/results/qwen35_*.jsonl (raw, recomputed) \u00b7 frontier: Anthropic / TIGER-Lab / CodeSota",
         fontsize=7.6, color="#8a97a5")
out = RES / "qwen35_comparison.png"
fig.savefig(out, dpi=150, facecolor="white")
print("saved:", out)
