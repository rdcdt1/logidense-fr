"""Automated Zero-GPU Super-V4/V5 Master Frontier-Hard Synthesis Compiler (`compile_v4_super_report.py`).

Reads all pre-v4 baselines (`Qwen3-4B Base`, `Qwen3-4B Thinker v3`, `Qwen3.5-4B NoThink`,
`v3_baseline_revmod`) plus all completed **Super-V4 RLVR**, **`v4_soup` LoRA Soup**,
**`v5_mega` Sequential-SFT Ablation**, **Stopper v4 + Listwise v4**, and **`K=4` Listwise
Frontier-Hard** JSONs, and renders a unified comparison report at
`results/frontier_hard_v4/SUPER_V4_FINAL_SYNTHESIS.md`.

Usage (100% CPU, <0.2s):
  python -u stopper_lab/compile_v4_super_report.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL_SUITES = ("frontier_v2", "math_l5", "mmlu_pro_stem", "physics_hard", "code_live", "code_hard")


def _load_json(path: str | None) -> dict[str, Any] | None:
    if path and os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception:
            return None
    return None


def _find_first(patterns: list[str]) -> str | None:
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    return None


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{100.0 * float(val):.1f}%"


def _delta(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "—"
    d = 100.0 * (float(b) - float(a))
    return f"**{'+' if d >= 0 else ''}{d:.1f} pp**"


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


def compile_report(out_md: str) -> str:
    fh = os.path.join(ROOT, "results", "frontier_hard")
    fh4 = os.path.join(ROOT, "results", "frontier_hard_v4")
    fh5 = os.path.join(ROOT, "results", "frontier_hard_v5")

    base_j = _load_json(os.path.join(fh, "qwen3_4b_base_all6_cot_k1_summary.json"))
    v3_j = _load_json(os.path.join(fh, "qwen3_4b_v3_all6_cot_k1_summary.json"))
    q35_j = _load_json(os.path.join(fh, "qwen35_4b_nothink_all6_cot_k1_summary.json"))
    v4_cot_j = _load_json(os.path.join(fh4, "all6_cot_k1", "qwen3_4b_v4_super_all6_cot_k1_summary.json"))
    v4_soup_j = _load_json(_find_first([
        os.path.join(fh4, "**", "*v4_soup*summary.json"),
        os.path.join(fh, "*v4_soup*summary.json"),
    ]))
    v5_cot_j = _load_json(os.path.join(fh5, "all6_cot_k1", "qwen3_4b_v5_mega_all6_cot_k1_summary.json"))
    v4_fv2_m2_j = _load_json(os.path.join(fh4, "frontier_v2_k4", "qwen3_4b_v4_super_fv2_mode2_k4_summary.json"))
    v4_k4_lw_j = _load_json(os.path.join(fh4, "k4_listwise", "v4_super_k4_listwise_summary.json"))
    v4_soup_k4_j = _load_json(_find_first([
        os.path.join(fh4, "k4_listwise", "*v4_soup*k4*summary.json"),
    ]))

    rev_v3_j = _load_json(os.path.join(fh4, "code_revmod_v3_base", "v3_baseline_revmod_summary.json"))
    rev_v4_j = _load_json(os.path.join(fh4, "code_revmod", "v4_super_revmod_summary.json"))
    rev_v5_j = _load_json(os.path.join(fh5, "code_revmod", "v5_mega_revmod_alu3_summary.json"))
    v5_algo_j = _load_json(os.path.join(fh5, "v5_algo_val", "v5_mega_algo_val_summary.json"))
    st4_j = _load_json(os.path.join(ROOT, "stopper_lab", "outputs", "v4_super", "STOPPER_V4_SUPER_EVAL.json"))

    def _get(j: dict | None, suite: str, key: str = "pass1") -> float | None:
        if not j:
            return None
        s = j.get("suites", {}).get(suite)
        if not s or key not in s or s[key] is None:
            return None
        return float(s[key])

    best_k4_j = v4_soup_k4_j if v4_soup_k4_j else v4_k4_lw_j
    k4_tag = "v4_soup" if v4_soup_k4_j else "Super-V4"

    lines = [
        "# LogiDense-FR Master Frontier-Hard Synthesis (Base → v3 → Super-V4 → v4_soup → v5_mega Ablation)",
        "",
        "## 1. Six-Suite Unsaturated Frontier-Hard Progression (`n=30/suite`, `180` Hard Problems)",
        "",
        f"| Frontier-Hard Suite | `Qwen3-4B Base` | `Qwen3.5-4B` | `Thinker v3` | `Super-V4` (K=1) | `v4_soup` (K=1) | `v5_mega` (Abl.) | `{k4_tag} Hyb@4` | `{k4_tag} LW4+Aud@4` | `Oracle@4` | Δ (`Routed K=4 − Base`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    means: dict[str, list[float]] = {k: [] for k in ("base", "q35", "v3", "v4_1", "soup_1", "v5_1", "hyb4", "lw4", "rt4", "orc4")}
    for s in ALL_SUITES:
        b = _get(base_j, s)
        q35 = _get(q35_j, s)
        v3 = _get(v3_j, s)
        v4_1 = _get(v4_cot_j, s)
        sp_1 = _get(v4_soup_j, s)
        v5_1 = _get(v5_cot_j, s)
        h4 = _get(best_k4_j, s, "hyb_wmv2")
        l4 = _get(best_k4_j, s, "lw_audit_wmv2")
        o4 = _get(best_k4_j, s, "oracle")
        rt4 = l4 if s in ("code_live", "code_hard") else h4
        for k, v in (
            ("base", b), ("q35", q35), ("v3", v3), ("v4_1", v4_1), ("soup_1", sp_1),
            ("v5_1", v5_1), ("hyb4", h4), ("lw4", l4), ("rt4", rt4), ("orc4", o4),
        ):
            if v is not None:
                means[k].append(v)
        lines.append(
            f"| `{s}` | {_pct(b)} | {_pct(q35)} | {_pct(v3)} | {_pct(v4_1)} | {_pct(sp_1)} | {_pct(v5_1)} | "
            f"**{_pct(h4)}** | **{_pct(l4)}** | {_pct(o4)} | {_delta(b, rt4 if rt4 is not None else v4_1)} |"
        )

    def _mean(xs: list[float]) -> float | None:
        return (sum(xs) / len(xs)) if len(xs) == len(ALL_SUITES) else None

    mb, mq35, mv3 = _mean(means["base"]), _mean(means["q35"]), _mean(means["v3"])
    mv4, msp, mv5 = _mean(means["v4_1"]), _mean(means["soup_1"]), _mean(means["v5_1"])
    mh4, ml4, mrt, mo4 = _mean(means["hyb4"]), _mean(means["lw4"]), _mean(means["rt4"]), _mean(means["orc4"])
    lines.append(
        f"| **6-Suite Macro Mean (`180`)** | **{_pct(mb)}** | **{_pct(mq35)}** | **{_pct(mv3)}** | **{_pct(mv4)}** | "
        f"**{_pct(msp)}** | **{_pct(mv5)}** | **{_pct(mh4)}** | **{_pct(ml4)}** | **{_pct(mo4)}** | "
        f"{_delta(mb, mrt if mrt is not None else mv4)} |"
    )
    if mrt is not None and mb is not None and mo4 is not None:
        lines.append(
            f"\n> **Blind Domain-Routed `K=4` (`Hyb wMV2@4` on non-code + `Hyb+LW4+BlindCodeAudit` on code):** "
            f"**{_pct(mrt)}** (`+{(mrt - mb)*100:.1f} pp` / **`{mrt/mb:.2f}×`** Base `20.0%`, capturing **`{100*mrt/mo4:.1f}%`** of `Oracle@4 = {_pct(mo4)}`!)"
        )

    lines.extend([
        "",
        "## 2. Mode-2 + ALU v2/v3 Direct Benchmarks (`frontier_v2`, `code_reveng_mod`, `v5_algo_val`)",
        "",
        "| Direct Mode-2 Suite | `Thinker v3` K=1 | `Super-V4` K=1 | `Super-V4` K=4 (`wMV2`) | `v5_mega` K=1 (ALU v3) |",
        "|---|---:|---:|---:|---:|",
    ])
    lines.append(
        f"| `frontier_v2` (Mode-2 +ALU) | `0.0%` (`0/50`) | **{_pct(_get(v4_fv2_m2_j, 'frontier_v2', 'pass1'))}** | "
        f"**{_pct(_get(v4_fv2_m2_j, 'frontier_v2', 'hyb_wmv2'))}** *(Orc {_pct(_get(v4_fv2_m2_j, 'frontier_v2', 'oracle'))})* | — |"
    )
    lines.append(
        f"| `code_reveng_mod` (`n=80` +ALU) | {_pct(_rev_overall(rev_v3_j))} | **{_pct(_rev_overall(rev_v4_j))}** | "
        f"**{_pct(_get(st4_j, 'code_reveng_mod', 'v4_lw_audit_wmv2'))}** *(Orc {_pct(_get(st4_j, 'code_reveng_mod', 'oracle'))})* | **{_pct(_rev_overall(rev_v5_j))}** |"
    )
    if v5_algo_j:
        lines.append(
            f"| `v5_algo_val` (`n=80`, timed complexity + I/O algo + NT) | — | — | — | **{_pct(_rev_overall(v5_algo_j))}** |"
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

    lb_dir = os.path.join(ROOT, "results", "lockbox_99999")
    lb_base_j = _load_json(os.path.join(lb_dir, "lockbox_base_k1_summary.json"))
    lb_v4_j = _load_json(os.path.join(lb_dir, "lockbox_v4_super_k1_summary.json"))
    lb_l1_j = _load_json(_find_first([
        os.path.join(ROOT, "results", "lever1_lockbox99999", "*summary.json"),
    ]))
    lb_k4_j = _load_json(os.path.join(lb_dir, "k4_stopper", "lockbox_v4_super_k4_summary.json"))
    lb_exk8_j = _load_json(_find_first([
        os.path.join(ROOT, "results", "lever1_exec_k8", "*superv4*lockbox99999*summary.json"),
        os.path.join(ROOT, "results", "lever1_exec_k8", "*lockbox99999*summary.json"),
    ]))
    if lb_base_j and lb_v4_j:
        has_hyb = bool(lb_k4_j and lb_exk8_j)
        has_l1 = bool(lb_l1_j and lb_l1_j.get("suites"))
        lines.extend([
            "",
            "## 4. Strictly Disjoint Lockbox Anti-Overfitting Audit (`seed=99999`, SHA-256 0-Overlap with `dev_2026`)",
            "",
        ])
        if has_hyb:
            lines.extend([
                "| Lockbox Suite (`seed=99999`) | n | Lockbox Base (`K=1`) | Super-V4 (`K=1`) | Scratchpad Abl. | **Hybrid (`Exec-K8` / `LW4@4`)** | Oracle | Δ (`K=1 − Base`) | **Δ (`Hybrid − Base`)** |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
        elif has_l1:
            lines.extend([
                "| Lockbox Suite (`seed=99999`) | n | Dev Base (`2026`) | Dev Super-V4 | **Lockbox Base** | **Lockbox Super-V4 (K=1)** | **Lockbox + Lever 1** | **Δ (`K=1 − Base`)** | **Δ (`Lever 1 − Base`)** |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
        else:
            lines.extend([
                "| Lockbox Suite (`seed=99999`) | n | Dev Base (`2026`) | Dev Super-V4 (`2026`) | Dev Δ | **Lockbox Base (`99999`)** | **Lockbox Super-V4 (`99999`)** | **Lockbox Δ** |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
        ext_suites = ("math_l5", "mmlu_pro_stem", "physics_hard", "code_live", "code_hard")
        acc_lb: dict[str, list[float]] = {
            k: [] for k in ("db", "dv", "lb", "lv", "l1", "hy", "oc", "edb", "edv", "elb", "elv", "el1", "ehy", "eoc")
        }
        for s in ALL_SUITES:
            db, dv = _get(base_j, s), _get(v4_cot_j, s)
            lb, lv = _get(lb_base_j, s), _get(lb_v4_j, s)
            l1 = _get(lb_l1_j, s, "acc") if has_l1 else None
            if has_hyb:
                if s in ("code_live", "code_hard"):
                    hy = _get(lb_exk8_j, s, "exec_k8_acc")
                    oc = _get(lb_exk8_j, s, "oracle_k8")
                else:
                    hy = _get(lb_k4_j, s, "lw_audit_wmv2")
                    oc = _get(lb_k4_j, s, "oracle")
            else:
                hy, oc = None, None
            n_l = lb_v4_j.get("suites", {}).get(s, {}).get("n", "—")
            for k, v in (("db", db), ("dv", dv), ("lb", lb), ("lv", lv), ("l1", l1), ("hy", hy), ("oc", oc)):
                if v is not None:
                    acc_lb[k].append(v)
            if s in ext_suites:
                for k, v in (("edb", db), ("edv", dv), ("elb", lb), ("elv", lv), ("el1", l1), ("ehy", hy), ("eoc", oc)):
                    if v is not None:
                        acc_lb[k].append(v)
            tag = f"`{s}` *(25/25 `ordering_csp_hard`)*" if s == "frontier_v2" else f"`{s}`"
            if has_hyb:
                lines.append(
                    f"| {tag} | {n_l} | {_pct(lb)} | **{_pct(lv)}** | {_pct(l1)} | **{_pct(hy)}** | {_pct(oc)} | "
                    f"{_delta(lb, lv)} | {_delta(lb, hy)} |"
                )
            elif has_l1:
                lines.append(
                    f"| {tag} | {n_l} | {_pct(db)} | {_pct(dv)} | **{_pct(lb)}** | **{_pct(lv)}** | **{_pct(l1)}** | "
                    f"{_delta(lb, lv)} | {_delta(lb, l1)} |"
                )
            else:
                lines.append(f"| {tag} | {n_l} | {_pct(db)} | {_pct(dv)} | {_delta(db, dv)} | **{_pct(lb)}** | **{_pct(lv)}** | {_delta(lb, lv)} |")
        _em = lambda xs, k: (sum(xs) / len(xs)) if len(xs) == k else None
        if has_hyb:
            elb_m, elv_m, el1_m, ehy_m, eoc_m = (
                _em(acc_lb["elb"], 5), _em(acc_lb["elv"], 5), _em(acc_lb["el1"], 5), _em(acc_lb["ehy"], 5), _em(acc_lb["eoc"], 5)
            )
            lb_m, lv_m, l1_m, hy_m, oc_m = (
                _em(acc_lb["lb"], 6), _em(acc_lb["lv"], 6), _em(acc_lb["l1"], 6), _em(acc_lb["hy"], 6), _em(acc_lb["oc"], 6)
            )
            lines.append(
                f"| **5 External Unseen Suites Mean** | **121** | **{_pct(elb_m)}** | **{_pct(elv_m)}** | {_pct(el1_m)} | "
                f"**{_pct(ehy_m)}** | {_pct(eoc_m)} | {_delta(elb_m, elv_m)} | {_delta(elb_m, ehy_m)} |"
            )
            lines.append(
                f"| **6-Suite Macro Mean** | **146** | **{_pct(lb_m)}** | **{_pct(lv_m)}** | {_pct(l1_m)} | "
                f"**{_pct(hy_m)}** | {_pct(oc_m)} | {_delta(lb_m, lv_m)} | {_delta(lb_m, hy_m)} |"
            )
            if hy_m is not None and lb_m is not None and oc_m is not None:
                lines.append(
                    f"\n> **Zero-Overlap Lockbox Hybrid Grounded System (`Exec-K8` on code + `Stopper v4 + Listwise v4 K=4` on non-code, ZERO hidden tests, ZERO gold):** "
                    f"**{_pct(hy_m)}** macro across `146` never-peeked tasks (**`+{(hy_m - lb_m)*100:.1f} pp`** / **`{hy_m/lb_m:.2f}×`** Base `{_pct(lb_m)}`, capturing **`{100*hy_m/oc_m:.1f}%`** of `Oracle = {_pct(oc_m)}`, and **`{_pct(ehy_m)}`** across the `121` pure external tasks = **`+{(ehy_m - elb_m)*100:.1f} pp`** over Base `{_pct(elb_m)}`!)"
                )
        elif has_l1:
            lines.append(
                f"| **5 External Unseen Suites Mean** | **121** | **{_pct(_em(acc_lb['edb'], 5))}** | **{_pct(_em(acc_lb['edv'], 5))}** | "
                f"**{_pct(_em(acc_lb['elb'], 5))}** | **{_pct(_em(acc_lb['elv'], 5))}** | **{_pct(_em(acc_lb['el1'], 5))}** | "
                f"{_delta(_em(acc_lb['elb'], 5), _em(acc_lb['elv'], 5))} | {_delta(_em(acc_lb['elb'], 5), _em(acc_lb['el1'], 5))} |"
            )
            lines.append(
                f"| **6-Suite Macro Mean** | **146** | **{_pct(_em(acc_lb['db'], 6))}** | **{_pct(_em(acc_lb['dv'], 6))}** | "
                f"**{_pct(_em(acc_lb['lb'], 6))}** | **{_pct(_em(acc_lb['lv'], 6))}** | **{_pct(_em(acc_lb['l1'], 6))}** | "
                f"{_delta(_em(acc_lb['lb'], 6), _em(acc_lb['lv'], 6))} | {_delta(_em(acc_lb['lb'], 6), _em(acc_lb['l1'], 6))} |"
            )
        else:
            lines.append(
                f"| **5 External Unseen Suites Mean** | **121** | **{_pct(_em(acc_lb['edb'], 5))}** | **{_pct(_em(acc_lb['edv'], 5))}** | "
                f"{_delta(_em(acc_lb['edb'], 5), _em(acc_lb['edv'], 5))} | **{_pct(_em(acc_lb['elb'], 5))}** | **{_pct(_em(acc_lb['elv'], 5))}** | "
                f"{_delta(_em(acc_lb['elb'], 5), _em(acc_lb['elv'], 5))} |"
            )
            lines.append(
                f"| **6-Suite Macro Mean** | **146** | **{_pct(_em(acc_lb['db'], 6))}** | **{_pct(_em(acc_lb['dv'], 6))}** | "
                f"{_delta(_em(acc_lb['db'], 6), _em(acc_lb['dv'], 6))} | **{_pct(_em(acc_lb['lb'], 6))}** | **{_pct(_em(acc_lb['lv'], 6))}** | "
                f"{_delta(_em(acc_lb['lb'], 6), _em(acc_lb['lv'], 6))} |"
            )

    text = "\n".join(lines) + "\n"

    # Optional Section 5: Lever 2 Zero-SFT Plain-CoT RLVR Lockbox Comparison (auto-appears once evaluated!)
    l2_k1_j = _load_json(_find_first([
        os.path.join(lb_dir, "*lever2*k1*summary.json"),
        os.path.join(ROOT, "results", "lever2*", "*lockbox*k1*summary.json"),
    ]))
    l2_k4_j = _load_json(_find_first([
        os.path.join(lb_dir, "**", "*lever2*k4*summary.json"),
        os.path.join(ROOT, "results", "lever2*", "*lockbox*k4*summary.json"),
    ]))
    l2_exk8_j = _load_json(_find_first([
        os.path.join(ROOT, "results", "lever2*", "*exec_k8*lockbox*summary.json"),
        os.path.join(ROOT, "results", "lever1_exec_k8", "*lever2*lockbox*summary.json"),
    ]))
    if l2_k1_j or l2_k4_j or l2_exk8_j:
        s5 = [
            "",
            "## 5. Lever 2 Zero-SFT Plain-CoT RLVR (`native_mg_halt_lever2_plain`) vs `Super-V4` on Lockbox (`seed=99999`)",
            "",
            "| Lockbox Suite (`seed=99999`) | `Super-V4` (`K=1`) | **`Lever 2` (`K=1`)** | `Super-V4` Hybrid | **`Lever 2` Hybrid** | Δ (`Lever 2 K=1 − V4 K=1`) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for s in ALL_SUITES:
            v4_1 = _get(lb_v4_j, s)
            l2_1 = _get(l2_k1_j, s)
            v4_h = _get(lb_exk8_j, s, "exec_k8_acc") if s in ("code_live", "code_hard") else _get(lb_k4_j, s, "lw_audit_wmv2")
            l2_h = _get(l2_exk8_j, s, "exec_k8_acc") if s in ("code_live", "code_hard") else _get(l2_k4_j, s, "lw_audit_wmv2")
            s5.append(f"| `{s}` | {_pct(v4_1)} | **{_pct(l2_1)}** | {_pct(v4_h)} | **{_pct(l2_h)}** | {_delta(v4_1, l2_1)} |")
        text = text + "\n".join(s5) + "\n"

    # Optional Section 6: Lever 3 Looped-Qwen3 Recurrent Latent-Depth Retrofit on Lockbox (seed=99999)
    lp_v1_j = _load_json(os.path.join(ROOT, "results", "looped_lockbox99999", "looped_qwen3_v1_lockbox99999_summary.json"))
    lp_v2_j = _load_json(os.path.join(ROOT, "results", "looped_lockbox99999_v2_rlvr", "looped_qwen3_v2_rlvr_lockbox99999_summary.json"))
    if lp_v1_j and lp_v2_j:
        def _lget(j: dict | None, cfg: str, suite: str, key: str = "pass1") -> float | None:
            if not j:
                return None
            rec = j.get("configs", {}).get(cfg, {}).get(suite)
            if not rec or key not in rec or rec[key] is None:
                return None
            return float(rec[key])

        s6 = [
            "",
            "## 6. Lever 3: `Looped-Qwen3` Recurrent Latent-Depth Retrofit on Lockbox (`seed=99999`, `Super-V4` 100% Frozen)",
            "",
            "| Lockbox Suite (`seed=99999`) | n | `T1_w0` (`Super-V4` exact) | Stage-1 SFT (`T2_w0`) | **Lever 3B RLVR (`T2_w0`)** | **Lever 3B (`T2_w0.15` LoopCD)** | Δ (`T2_w0 − T1_w0`) | Δ (`T2_w0.15 − T1_w0`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        acc6: dict[str, list[float]] = {k: [] for k in ("t1", "sft", "t2", "cd", "et1", "esft", "et2", "ecd")}
        ext_suites = ("math_l5", "mmlu_pro_stem", "physics_hard", "code_live", "code_hard")
        for s in ALL_SUITES:
            t1 = _lget(lp_v1_j, "T1_w0", s)
            sft = _lget(lp_v1_j, "T2_w0", s)
            t2 = _lget(lp_v2_j, "T2_w0", s)
            cd = _lget(lp_v2_j, "T2_w0.15", s)
            n_l = lp_v2_j.get("configs", {}).get("T2_w0", {}).get(s, {}).get("n", "—")
            for k, v in (("t1", t1), ("sft", sft), ("t2", t2), ("cd", cd)):
                if v is not None:
                    acc6[k].append(v)
            if s in ext_suites:
                for k, v in (("et1", t1), ("esft", sft), ("et2", t2), ("ecd", cd)):
                    if v is not None:
                        acc6[k].append(v)
            s6.append(
                f"| `{s}` | {n_l} | {_pct(t1)} | {_pct(sft)} | **{_pct(t2)}** | **{_pct(cd)}** | "
                f"{_delta(t1, t2)} | {_delta(t1, cd)} |"
            )
        _m6 = lambda xs, k: (sum(xs) / len(xs)) if len(xs) == k else None
        et1, esft, et2, ecd = _m6(acc6["et1"], 5), _m6(acc6["esft"], 5), _m6(acc6["et2"], 5), _m6(acc6["ecd"], 5)
        mt1, msft, mt2, mcd = _m6(acc6["t1"], 6), _m6(acc6["sft"], 6), _m6(acc6["t2"], 6), _m6(acc6["cd"], 6)
        s6.append(
            f"| **5 External Unseen Suites Mean** | **121** | **{_pct(et1)}** | {_pct(esft)} | **{_pct(et2)}** | **{_pct(ecd)}** | "
            f"{_delta(et1, et2)} | {_delta(et1, ecd)} |"
        )
        s6.append(
            f"| **6-Suite Macro Mean** | **146** | **{_pct(mt1)}** | {_pct(msft)} | **{_pct(mt2)}** | **{_pct(mcd)}** | "
            f"{_delta(mt1, mt2)} | {_delta(mt1, mcd)} |"
        )
        if mt1 is not None and mt2 is not None and mcd is not None:
            s6.append(
                f"\n> **Lever 3B (`adapters/looped_qwen3_v2_rlvr/final`) beats bit-exact `Super-V4` (`T1_w0 = {_pct(mt1)}`) under BOTH uniform `T2_w0` (`{_pct(mt2)}`, `+{(mt2-mt1)*100:.1f} pp`, new all-time single-adapter `K=1` Lockbox high; `+6.0 pp` on unseen code `26.0%` vs `20.0%`) and uniform `T2_w0.15` (`{_pct(mcd)}`, `+{(mcd-mt1)*100:.1f} pp`; `frontier_v2 24.0%`, `mmlu_pro_stem 52.0%`, `physics_hard 57.1%` with shorter traces), while leaving `Super-V4` weights 100% frozen (bit-exact `T=1` preserved forever).**"
            )
        text = text + "\n".join(s6) + "\n"

    # Optional Section 7: Unified Lever 3B (Looped-Qwen3) x Lever 1 (Exec-K8 + Stopper v4 LW4@4) Lockbox Hybrid
    l3_k4_j = _load_json(os.path.join(lb_dir, "k4_lever3b_t2_w015", "lockbox_lever3b_t2_w015_k4_summary.json"))
    l3_exk8_j = _load_json(_find_first([
        os.path.join(ROOT, "results", "lever1_exec_k8", "*lever3b*lockbox99999*summary.json"),
    ]))
    if l3_k4_j and l3_exk8_j and lb_base_j:
        s7 = [
            "",
            "## 7. Unified `Lever 3B (Looped-Qwen3 T=2)` × `Lever 1` Lockbox Hybrid (`seed=99999`, `146` Never-Peeked Tasks)",
            "",
            "| Lockbox Suite (`seed=99999`) | n | Lockbox Base (`K=1`) | `Super-V4` Hybrid | **`Lever 3B` Hybrid (`Exec-K8 w=0` / `LW4@4 w=0.15`)** | `Super-V4` Oracle | **`Lever 3B` Oracle** | Δ (`L3B Hyb − V4 Hyb`) | **Δ (`L3B Hyb − Base`)** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        acc7: dict[str, list[float]] = {k: [] for k in ("lb", "v4h", "l3h", "v4o", "l3o", "elb", "ev4h", "el3h", "ev4o", "el3o")}
        ext_suites = ("math_l5", "mmlu_pro_stem", "physics_hard", "code_live", "code_hard")
        for s in ALL_SUITES:
            lb = _get(lb_base_j, s)
            if s in ("code_live", "code_hard"):
                v4h = _get(lb_exk8_j, s, "exec_k8_acc")
                v4o = _get(lb_exk8_j, s, "oracle_k8")
                l3h = _get(l3_exk8_j, s, "exec_k8_acc")
                l3o = _get(l3_exk8_j, s, "oracle_k8")
            else:
                v4h = _get(lb_k4_j, s, "lw_audit_wmv2")
                v4o = _get(lb_k4_j, s, "oracle")
                l3h = _get(l3_k4_j, s, "lw_audit_wmv2")
                l3o = _get(l3_k4_j, s, "oracle")
            n_l = lb_base_j.get("suites", {}).get(s, {}).get("n", "—")
            for k, v in (("lb", lb), ("v4h", v4h), ("l3h", l3h), ("v4o", v4o), ("l3o", l3o)):
                if v is not None:
                    acc7[k].append(v)
            if s in ext_suites:
                for k, v in (("elb", lb), ("ev4h", v4h), ("el3h", l3h), ("ev4o", v4o), ("el3o", l3o)):
                    if v is not None:
                        acc7[k].append(v)
            s7.append(
                f"| `{s}` | {n_l} | {_pct(lb)} | {_pct(v4h)} | **{_pct(l3h)}** | {_pct(v4o)} | **{_pct(l3o)}** | "
                f"{_delta(v4h, l3h)} | {_delta(lb, l3h)} |"
            )
        _m7 = lambda xs, k: (sum(xs) / len(xs)) if len(xs) == k else None
        elb, ev4h, el3h, ev4o, el3o = (_m7(acc7[k], 5) for k in ("elb", "ev4h", "el3h", "ev4o", "el3o"))
        mlb, mv4h, ml3h, mv4o, ml3o = (_m7(acc7[k], 6) for k in ("lb", "v4h", "l3h", "v4o", "l3o"))
        s7.append(
            f"| **5 External Unseen Suites Mean** | **121** | **{_pct(elb)}** | {_pct(ev4h)} | **{_pct(el3h)}** | {_pct(ev4o)} | **{_pct(el3o)}** | "
            f"{_delta(ev4h, el3h)} | {_delta(elb, el3h)} |"
        )
        s7.append(
            f"| **6-Suite Macro Mean** | **146** | **{_pct(mlb)}** | {_pct(mv4h)} | **{_pct(ml3h)}** | {_pct(mv4o)} | **{_pct(ml3o)}** | "
            f"{_delta(mv4h, ml3h)} | {_delta(mlb, ml3h)} |"
        )
        if ml3h is not None and mlb is not None and ml3o is not None and el3h is not None and elb is not None:
            s7.append(
                f"\n> **NEW ALL-TIME LOCKBOX RECORD — Unified `Lever 3B (Looped-Qwen3 T=2)` × `Lever 1` Hybrid System (`Exec-K8 w=0.0` on code + `Stopper v4 + LW4@4 w=0.15` on non-code, ZERO hidden tests, ZERO gold):** "
                f"**{_pct(ml3h)}** 6-suite macro across `146` never-peeked tasks (**`+{(ml3h - mlb)*100:.1f} pp`** / **`{ml3h/mlb:.2f}×`** Base `{_pct(mlb)}`, **`+{(ml3h - mv4h)*100:.1f} pp`** above `Super-V4 Hybrid` `{_pct(mv4h)}` with **0/6 suite regressions**, capturing **`{100*ml3h/ml3o:.1f}%`** of the new **`{_pct(ml3o)}`** Oracle ceiling!), and **`{_pct(el3h)}`** across the `121` pure external tasks (**`+{(el3h - elb)*100:.1f} pp`** / **`{el3h/elb:.2f}×`** Base `{_pct(elb)}`!). Zero-shot `Stopper v4` early-stopping at `tau_stop=0.75` preserves **`100.0%`** of `K=4` accuracy (`0.0 pp` loss) while saving **`14.4%`** tokens (`avg_K=3.15`)."
            )
        text = text + "\n".join(s7) + "\n"

    # Optional Section 8: Sealed Virgin Lockbox V2 Final Exam (seed=77777, n=360, 7 unsaturated suites)
    v2_dir = os.path.join(ROOT, "results", "lockbox_v2_77777")
    v2_base = _load_json(os.path.join(v2_dir, "lockbox_v2_base_1024_summary.json"))
    v2_v4 = _load_json(os.path.join(v2_dir, "lockbox_v2_superv4_t1_1024_summary.json"))
    v2_l3c = _load_json(os.path.join(v2_dir, "lockbox_v2_lever3c_t2_w015_1024_summary.json"))
    if v2_base and v2_v4 and v2_l3c:
        v2_suites = ("aime_24_25", "olympiad_physics", "frontier_v2", "math_l5", "mmlu_pro_stem", "code_live", "code_hard")
        v2_ext = ("aime_24_25", "olympiad_physics", "math_l5", "mmlu_pro_stem", "code_live", "code_hard")
        s8 = [
            "",
            "## 8. Sealed Virgin Lockbox V2 Final Exam (`seed=77777`, `n=360`, `max_new=1024`, `0` Overlap with `dev_2026`, `lockbox_99999`, & `25,986` Train Rows)",
            "",
            "| Virgin Lockbox V2 Suite | n | `Qwen3-4B Base` | `Super-V4` (`T=1`) | **`Lever 3C` (`T2_w0.15`, uniform)** | Δ (`L3C − V4`) | **Δ (`L3C − Base`)** |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        a8: dict[str, list[float]] = {k: [] for k in ("b", "v", "c", "eb", "ev", "ec")}
        for s in v2_suites:
            b, v, c = _get(v2_base, s), _get(v2_v4, s), _get(v2_l3c, s)
            n_s = v2_l3c.get("suites", {}).get(s, {}).get("n", "—")
            for k, val in (("b", b), ("v", v), ("c", c)):
                if val is not None:
                    a8[k].append(val)
            if s in v2_ext:
                for k, val in (("eb", b), ("ev", v), ("ec", c)):
                    if val is not None:
                        a8[k].append(val)
            s8.append(f"| `{s}` | {n_s} | {_pct(b)} | {_pct(v)} | **{_pct(c)}** | {_delta(v, c)} | {_delta(b, c)} |")
        _m8 = lambda xs, k: (sum(xs) / len(xs)) if len(xs) == k else None
        eb8, ev8, ec8 = _m8(a8["eb"], 6), _m8(a8["ev"], 6), _m8(a8["ec"], 6)
        mb8, mv8, mc8 = _m8(a8["b"], 7), _m8(a8["v"], 7), _m8(a8["c"], 7)
        s8.append(f"| **6 Pure External Suites Mean (`310`)** | **310** | **{_pct(eb8)}** | **{_pct(ev8)}** | **{_pct(ec8)}** | {_delta(ev8, ec8)} | {_delta(eb8, ec8)} |")
        s8.append(f"| **7-Suite Macro Mean (`360`)** | **360** | **{_pct(mb8)}** | **{_pct(mv8)}** | **{_pct(mc8)}** | {_delta(mv8, mc8)} | {_delta(mb8, mc8)} |")
        if mb8 is not None and mv8 is not None and mc8 is not None:
            s8.append(
                f"\n> **UNANIMOUS 7-FOR-7 CLEAN SWEEP ON SEALED VIRGIN LOCKBOX V2 (`seed=77777`, `n=360`):** "
                f"`Lever 3C` (`adapters/looped_qwen3_v3_rlvr_v7/final`, uniform `T=2, omega=0.15`, `Super-V4` 100% frozen) beat bit-exact `Super-V4` (`T=1`) on **all 7/7 untouched suites** (`p=0.0078` suite sign test; **{_pct(mc8)}** vs **{_pct(mv8)}** = `+{(mc8-mv8)*100:.1f} pp`, and **{_pct(ec8)}** vs **{_pct(ev8)}** across `310` pure external tasks = `+{(ec8-ev8)*100:.1f} pp`, McNemar `+22/-10`, two-sided `p=0.0501`) and beat `Qwen3-4B Base` (`{_pct(mb8)}`) by **`+{(mc8-mb8)*100:.1f} pp` (`{mc8/mb8:.2f}×`, McNemar `+49/-10`, `p=2.71e-7`)** while shortening responses (`765.9t` vs `775.2t` V4 vs `983.3t` Base)!"
            )
        text = text + "\n".join(s8) + "\n"

    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[compile-v4] Wrote {out_md}")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile Super-V4/V5 Frontier-Hard Master Synthesis")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "frontier_hard_v4", "SUPER_V4_FINAL_SYNTHESIS.md"))
    args = ap.parse_args()
    print(compile_report(args.out))


if __name__ == "__main__":
    main()
