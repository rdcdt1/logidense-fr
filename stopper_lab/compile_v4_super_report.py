"""Automated Zero-GPU Super-V4 Master Synthesis Compiler (`compile_v4_super_report.py`).

Reads all pre-v4 baselines (`Qwen3-4B Base`, `Qwen3-4B Thinker v3`, `Qwen3.5-4B NoThink`,
`v3_baseline_revmod`) plus any completed overnight **Super-V4 RLVR**, **Stopper v4 + Listwise v4**,
and **`K=4` Listwise Frontier-Hard** JSONs, and renders a unified comparison report at
`results/frontier_hard_v4/SUPER_V4_FINAL_SYNTHESIS.md`.

Usage (100% CPU, <0.2s):
  python -u stopper_lab/compile_v4_super_report.py
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL_SUITES = ("frontier_v2", "math_l5", "mmlu_pro_stem", "physics_hard", "code_live", "code_hard")


def _load_json(path: str) -> dict[str, Any] | None:
    if path and os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception:
            return None
    return None


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{100.0 * float(val):.1f}%"


def _delta(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "—"
    d = 100.0 * (float(b) - float(a))
    return f"**{'+' if d >= 0 else ''}{d:.1f} pp**"


def compile_report(out_md: str) -> str:
    fh = os.path.join(ROOT, "results", "frontier_hard")
    fh4 = os.path.join(ROOT, "results", "frontier_hard_v4")

    base_j = _load_json(os.path.join(fh, "qwen3_4b_base_all6_cot_k1_summary.json"))
    v3_j = _load_json(os.path.join(fh, "qwen3_4b_v3_all6_cot_k1_summary.json"))
    q35_j = _load_json(os.path.join(fh, "qwen35_4b_nothink_all6_cot_k1_summary.json"))
    v4_cot_j = _load_json(os.path.join(fh4, "all6_cot_k1", "qwen3_4b_v4_super_all6_cot_k1_summary.json"))
    v4_fv2_m2_j = _load_json(os.path.join(fh4, "frontier_v2_k4", "qwen3_4b_v4_super_fv2_mode2_k4_summary.json"))
    v4_k4_lw_j = _load_json(os.path.join(fh4, "k4_listwise", "v4_super_k4_listwise_summary.json"))

    rev_v3_j = _load_json(os.path.join(fh4, "code_revmod_v3_base", "v3_baseline_revmod_summary.json"))
    rev_v4_j = _load_json(os.path.join(fh4, "code_revmod", "v4_super_revmod_summary.json"))
    st4_j = _load_json(os.path.join(ROOT, "stopper_lab", "outputs", "v4_super", "STOPPER_V4_SUPER_EVAL.json"))

    def _get(j: dict | None, suite: str, key: str = "pass1") -> float | None:
        if not j:
            return None
        s = j.get("suites", {}).get(suite)
        if not s or key not in s or s[key] is None:
            return None
        return float(s[key])

    lines = [
        "# LogiDense-FR Super-V4 Master Frontier-Hard Synthesis",
        "",
        "## 1. Six-Suite Unsaturated Frontier-Hard Progression (`n=30/suite`, `180` Hard Problems)",
        "",
        "| Frontier-Hard Suite | `Qwen3-4B Base` (K=1) | `Qwen3.5-4B` (K=1) | `Thinker v3` (K=1) | `Super-V4` (K=1) | `Hyb wMV2@4` | `Hyb+LW4+Audit@4` | `Oracle@4` | Δ (`Best K=4 − Base`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    means: dict[str, list[float]] = {k: [] for k in ("base", "v3", "v4_k1", "v4_hyb4", "v4_lw4", "v4_routed", "v4_orc")}
    for s in ALL_SUITES:
        b = _get(base_j, s)
        q35 = _get(q35_j, s)
        v3 = _get(v3_j, s)
        v4_1 = _get(v4_cot_j, s)
        v4_h4 = _get(v4_k4_lw_j, s, "hyb_wmv2")
        v4_4 = _get(v4_k4_lw_j, s, "lw_audit_wmv2")
        v4_o = _get(v4_k4_lw_j, s, "oracle")
        # 100% blind domain routing: Hyb+LW4+Audit on code suites, Hyb wMV2@4 on non-code suites
        v4_rt = v4_4 if s in ("code_live", "code_hard") else v4_h4
        for k, v in (("base", b), ("v3", v3), ("v4_k1", v4_1), ("v4_hyb4", v4_h4), ("v4_lw4", v4_4), ("v4_routed", v4_rt), ("v4_orc", v4_o)):
            if v is not None:
                means[k].append(v)
        lines.append(
            f"| `{s}` | {_pct(b)} | {_pct(q35)} | {_pct(v3)} | {_pct(v4_1)} | **{_pct(v4_h4)}** | **{_pct(v4_4)}** | "
            f"{_pct(v4_o)} | {_delta(b, v4_rt if v4_rt is not None else v4_1)} |"
        )

    def _mean(xs: list[float]) -> float | None:
        return (sum(xs) / len(xs)) if len(xs) == len(ALL_SUITES) else None

    mb, mv3, mv4_1 = _mean(means["base"]), _mean(means["v3"]), _mean(means["v4_k1"])
    mv4_h4, mv4_4, mv4_rt, mv4_o = _mean(means["v4_hyb4"]), _mean(means["v4_lw4"]), _mean(means["v4_routed"]), _mean(means["v4_orc"])
    lines.append(
        f"| **6-Suite Macro Mean (`180`)** | **{_pct(mb)}** | — | **{_pct(mv3)}** | **{_pct(mv4_1)}** | "
        f"**{_pct(mv4_h4)}** | **{_pct(mv4_4)}** | **{_pct(mv4_o)}** | {_delta(mb, mv4_rt if mv4_rt is not None else mv4_1)} |"
    )
    if mv4_rt is not None and mb is not None:
        lines.append(
            f"\n> **Blind Domain-Routed `K=4` (`Hyb wMV2@4` on non-code + `Hyb+LW4+BlindCodeAudit` on code):** "
            f"**{_pct(mv4_rt)}** (`+{(mv4_rt - mb)*100:.1f} pp` / **`{mv4_rt/mb:.2f}×`** Base `20.0%`, capturing **`{100*mv4_rt/mv4_o:.1f}%`** of `Oracle@4 = {_pct(mv4_o)}`!)"
        )

    lines.extend([
        "",
        "## 2. Mode-2 + ALU v2 Direct Super-V4 Benchmarks (`frontier_v2` & `code_reveng_mod`)",
        "",
        "| Direct Mode-2 Suite | Pre-V4 (`Thinker v3` K=1) | `Super-V4` K=1 | `Super-V4` K=4 (`wMV2`) | `Super-V4` Oracle@4 | Δ (`v4 K=1 − v3`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    fv2_m2_1 = _get(v4_fv2_m2_j, "frontier_v2", "pass1")
    fv2_m2_4 = _get(v4_fv2_m2_j, "frontier_v2", "hyb_wmv2")
    fv2_m2_o = _get(v4_fv2_m2_j, "frontier_v2", "oracle")
    lines.append(
        f"| `frontier_v2` (Mode-2 +ALU) | `0.0%` (`0/50`) | **{_pct(fv2_m2_1)}** | **{_pct(fv2_m2_4)}** | "
        f"{_pct(fv2_m2_o)} | {_delta(0.0, fv2_m2_1)} |"
    )

    def _rev_overall(j: dict | None) -> float | None:
        if not j:
            return None
        if "summary" in j and "pass1_ans" in j["summary"]:
            return float(j["summary"]["pass1_ans"])
        if "overall" in j and "pass1" in j["overall"]:
            return float(j["overall"]["pass1"])
        if "pass1" in j:
            return float(j["pass1"])
        return None

    rv3, rv4 = _rev_overall(rev_v3_j), _rev_overall(rev_v4_j)
    st4_code_4 = _get(st4_j, "code_reveng_mod", "v4_lw_audit_wmv2")
    st4_code_o = _get(st4_j, "code_reveng_mod", "oracle")
    lines.append(
        f"| `code_reveng_mod` (`n=80` +ALU) | {_pct(rv3)} | **{_pct(rv4)}** | **{_pct(st4_code_4)}** | "
        f"{_pct(st4_code_o)} | {_delta(rv3, rv4)} |"
    )

    if st4_j and st4_j.get("suites"):
        lines.extend([
            "",
            "## 3. Stopper v4 + Listwise v4 + BlindCodeAudit Held-Out Verification",
            "",
            "| Held-Out `rlvr_val` Suite | n | pass@1 | v3 wMV2@4 | v4 Hyb wMV2@4 | **v4+LW4+Audit** | Oracle@4 | v3 AUROC | v4 Hyb AUROC | **LW4 AUROC** | **LW4 Pair** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sn, r in st4_j["suites"].items():
            lines.append(
                f"| `{sn}` | {r['n']} | {_pct(r['pass1'])} | {_pct(r['v3_wmv2'])} | {_pct(r['v4_hyb_wmv2'])} | "
                f"**{_pct(r['v4_lw_audit_wmv2'])}** | {_pct(r['oracle'])} | {r['auroc_v3']} | "
                f"{r['auroc_v4_hyb']} | **{r['auroc_v4_lw']}** | **{r['pair_v4_lw']}** |"
            )

    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[compile-v4] Wrote {out_md}")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile Super-V4 Frontier-Hard Master Synthesis")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "frontier_hard_v4", "SUPER_V4_FINAL_SYNTHESIS.md"))
    args = ap.parse_args()
    print(compile_report(args.out))


if __name__ == "__main__":
    main()
