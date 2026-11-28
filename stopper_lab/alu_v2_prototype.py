"""Standalone Blind Symbolic ALU v2 Prototype (Zero Gold, Zero Prompt, Zero Z3).

DO NOT modify live `symbolic_alu.py` while `run_weekend_tracks23.py` is running!
This standalone prototype wraps `symbolic_alu.check_alu_trigger` and adds 3 pure,
deterministic, zero-prompt/zero-gold structural extensions discovered in Track-1
ALU forensics (`stopper_lab/outputs/forensics/ALU_FORENSICS_REPORT.md`):

  Ext 1 — Spaced `: =` assignment sum on CHAIN / STEP lines:
          e.g. `CHAIN: Bay-13 -> Bay-29 -> Bay-4 END : = 12 + 7 + 12 =` -> `" 31"`
          (base `symbolic_alu.py` only matched literal `:=` without space!)
  Ext 2 — Exact hop counter on `CHAIN: A -> B -> C -> D END ; hops =`:
          deterministically counts `len(nodes) - 1` -> `" 3"`
  Ext 3 — Exact 1-based position lookup on `CHECK: pos k =` / `CHECK: position k =`:
          deterministically indexes `k - 1` into the model's OWN most recent `CHAIN:`
          (ordering `>` / `<` or topological `->`) -> `" Obsidian"`

Every extension reads ONLY the model's own current-round text, runs in <0.1 ms,
and falls back cleanly to `None` on prose, Python code, or ambiguous traces.
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from symbolic_alu import (
    _eval_native_expr,
    _extract_env_from_completed_lines,
    check_alu_trigger as check_alu_trigger_v1,
    format_alu_value,
)

_SPACED_ASSIGN_RE = re.compile(r":\s+=\s*([^=\r\n]+)$")
_CHAIN_ARROW_HOPS_RE = re.compile(r"CHAIN:\s*(.+?)\s*END\s*;\s*hops\s*$")
_CHECK_POS_RE = re.compile(r"^CHECK:\s*(?:pos|position)\s+(\d+)\s*$", re.IGNORECASE)
_CHAIN_EXTRACT_RE = re.compile(r"CHAIN:\s*(.+?)\s*END")


def _find_last_chain_nodes(completed_text: str) -> list[str]:
    """Return ordered node list from the most recent completed `CHAIN: ... END`."""
    last_nodes: list[str] = []
    for raw_line in completed_text.splitlines():
        mc = _CHAIN_EXTRACT_RE.search(raw_line)
        if not mc:
            continue
        body = mc.group(1).strip()
        if ">" in body and "->" not in body:
            nodes = [x.strip() for x in body.split(">") if x.strip()]
        elif "<" in body and "->" not in body:
            nodes = [x.strip() for x in body.split("<") if x.strip()]
        elif "->" in body:
            nodes = [x.strip() for x in body.split("->") if x.strip()]
        else:
            nodes = []
        if len(nodes) >= 2:
            last_nodes = nodes
    return last_nodes


def check_alu_trigger_v2(text_so_far: str) -> tuple[str | None, str]:
    """Extended blind ALU trigger returning `(injection_str_or_None, source_tag)`.

    First tries verified v1 `symbolic_alu.check_alu_trigger`. If `None`, checks
    the 3 zero-prompt structural extensions (`spaced_assign`, `chain_hops`, `chain_pos`).
    """
    v1 = check_alu_trigger_v1(text_so_far)
    if v1 is not None:
        return v1, "v1_calc_set"

    if not text_so_far or "=" not in text_so_far[-4:]:
        return None, "none"

    trailing_space = text_so_far.endswith(" ")
    stripped = text_so_far.rstrip(" ")
    if not stripped.endswith("=") or len(stripped) < 3:
        return None, "none"
    before_eq = stripped[-2]
    if before_eq not in (" ", "\t"):
        return None, "none"

    nl_pos = stripped.rfind("\n")
    completed = stripped[:nl_pos] if nl_pos != -1 else ""
    active_line = stripped[nl_pos + 1 : -1].strip()
    if not active_line or "ANS:" in active_line or "CONTRA:" in active_line or "BECAUSE:" in active_line:
        return None, "none"

    arith_env, set_env, saw_sym = _extract_env_from_completed_lines(completed)
    active_is_sym = active_line.startswith(("STEP:", "CHECK:", "GIVEN:", "CHAIN:"))
    if not (saw_sym or active_is_sym):
        return None, "none"

    # Ext 1: Spaced `: = <arith_expr> =` (e.g., `CHAIN: ... END : = 12 + 7 + 6 =`)
    m_sp = _SPACED_ASSIGN_RE.search(active_line)
    if m_sp:
        expr_native = m_sp.group(1).strip()
        if expr_native and "=" not in expr_native:
            try:
                val = _eval_native_expr(expr_native, arith_env, set_env)
                val_str = format_alu_value(val)
                if val_str is not None:
                    return (val_str if trailing_space else (" " + val_str)), "v2_spaced_assign"
            except Exception:
                pass

    # Ext 2: `CHAIN: A -> B -> C END ; hops =`
    m_hops = _CHAIN_ARROW_HOPS_RE.search(active_line)
    if m_hops:
        body = m_hops.group(1).strip()
        if "->" in body:
            nodes = [x.strip() for x in body.split("->") if x.strip()]
            if len(nodes) >= 2:
                val_str = str(len(nodes) - 1)
                return (val_str if trailing_space else (" " + val_str)), "v2_chain_hops"

    # Ext 3: `CHECK: pos k =` / `CHECK: position k =` indexing model's own prior `CHAIN:`
    m_pos = _CHECK_POS_RE.match(active_line)
    if m_pos:
        k_pos = int(m_pos.group(1))
        nodes = _find_last_chain_nodes(completed)
        if nodes and 1 <= k_pos <= len(nodes):
            val_str = nodes[k_pos - 1]
            return (val_str if trailing_space else (" " + val_str)), "v2_chain_pos"

    return None, "none"


def replay_benchmark_on_alu_items(items_path: str | None = None) -> dict[str, Any]:
    """Offline replay over saved ALU eval items JSON (CPU, zero GPU)."""
    path = items_path or os.path.join(ROOT, "results", "alu_ablation", "alu_eval_items.json")
    items = json.load(open(path, encoding="utf-8"))

    stats: dict[str, dict[str, int]] = {}
    corrections: list[dict[str, Any]] = []
    # Also verify 0 false triggers on prose & Python code!
    non_sym_tests = [
        "Therefore x = ",
        "def f(a, b):\n    x = a + b\n    return x\n# pos 3 = ",
        "The answer is 12 + 7 = ",
        "We have hops = ",
        "CHECK: pos 3 = ",  # no prior CHAIN!
    ]
    false_triggers = [s for s in non_sym_tests if check_alu_trigger_v2(s)[0] is not None]

    for it in items:
        c0 = it["candidates"][0]
        draft = c0.get("clean_draft", "")
        sf = it["subfamily"]
        lines = draft.splitlines()
        for li, ln in enumerate(lines):
            # Scan every ` =` occurrence on this line
            for m in re.finditer(r" =", ln):
                prefix = "\n".join(lines[:li] + [ln[: m.end()]])
                inj, tag = check_alu_trigger_v2(prefix)
                if tag.startswith("v2_"):
                    st = stats.setdefault(tag, {"fires": 0, "matched_model": 0, "corrected_model": 0})
                    st["fires"] += 1
                    actual_after = ln[m.end() :].strip().split()[0].rstrip(";.,") if ln[m.end() :].strip() else ""
                    if actual_after.lower() == (inj or "").strip().lower():
                        st["matched_model"] += 1
                    else:
                        st["corrected_model"] += 1
                        corrections.append({
                            "task_id": it["task_id"],
                            "subfamily": sf,
                            "r1_ok": bool(c0["grade"]["ans_correct"]),
                            "tag": tag,
                            "line": ln.strip()[:140],
                            "model_wrote": actual_after,
                            "alu_v2_injects": (inj or "").strip(),
                        })

    out = {
        "false_triggers_on_prose_code": false_triggers,
        "v2_extension_stats": stats,
        "n_corrections": len(corrections),
        "corrections": corrections,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Offline replay for Blind ALU v2 prototype")
    ap.add_argument("--items", default=None)
    args = ap.parse_args()
    replay_benchmark_on_alu_items(args.items)
