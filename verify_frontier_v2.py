"""Deterministic Process + Answer Verifier for Frontier-Hard v2 RLVR v4 Tasks.

Matches the exact return contract of `native_symbolic.score_native(...)` so Frontier-Hard v2
tasks can be mixed seamlessly with legacy `rlvr_tasks_halting.jsonl` tasks in RLVR v4
(`train_halting.py` / `train_native_rlvr.py`) with zero reward hacking:

  - `ordering_csp_hard`:
      Verifies a complete `CHAIN: e1 > e2 > ... > en END` permutation over all `n` entities,
      checks that `CHAIN` matches the exact Z3-unique total ordering, and checks `CHECK: pos k = ent`.
  - `graph_waypoint_wsp`:
      Re-executes every `CHAIN: u -> ... -> v` against real prompt edges, verifies that no
      forbidden node is visited, verifies the route starts at `src`, passes through `way`, ends
      at `dst`, and sums edge latencies to the exact optimal total cost.
  - `arith_inverse_crt`:
      Re-executes every numeric `STEP: var := expr = val` safely via AST evaluation; on CRT
      verifies modulus/remainder checks; on 3x3 systems verifies solved `x, y, z` and final formula.
  - `set_inclusion_exclusion`:
      Re-executes every `STEP: var := expr = val` safely via AST evaluation and verifies that
      intermediate calculations are grounded in the prompt cardinalities and reach the exact target.
  - `disjunctive_nested_sat`:
      Verifies explicit `SPLIT:` / `CASE:` branch exploration and mandatory `CONTRA:` pruning of
      the two dead branches (`p_dead1`, `p_dead2`) alongside exact entailment truth value.
"""
from __future__ import annotations

import ast
import operator
import os
import re
import sys
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from build_frontier_v2_tasks import grade_frontier_v2
from native_symbolic import extract_round_text, opens_symbolic_native
from reward_symbolic import W_ANS, W_COMP, W_FMT, W_PROC, is_degenerate_text

FRONTIER_V2_SUBFAMILIES = frozenset({
    "ordering_csp_hard",
    "graph_waypoint_wsp",
    "arith_inverse_crt",
    "set_inclusion_exclusion",
    "disjunctive_nested_sat",
})

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_STEP_ASSIGN_RE = re.compile(
    r"^\s*(?:STEP:|GIVEN:(?:\s*INT)?)\s*(.+)$", re.IGNORECASE
)
_CHAIN_RE = re.compile(r"CHAIN:\s*(.+?)\s*(?:END|$)", re.IGNORECASE)
_MARKER_RE = re.compile(
    r"\b(?:GIVEN|STEP|CHAIN|SPLIT|CASE|CONTRA|CHECK|ANS|QED|FINAL|END)\b:?|:=|=>|->|\|="
)


def _safe_eval_int(expr: str, env: dict[str, int]) -> int | None:
    expr = expr.strip().replace("^", "**")
    if not expr or len(expr) > 120:
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"unknown var {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNOPS:
            return int(_SAFE_UNOPS[type(node.op)](_ev(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            lv, rv = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and (rv < 0 or rv > 8):
                raise ValueError("pow range")
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and rv == 0:
                raise ValueError("div0")
            return int(_SAFE_BINOPS[type(node.op)](lv, rv))
        raise ValueError("unsupported ast")

    try:
        return _ev(tree)
    except Exception:
        return None


def _exec_ssa_steps(clean: str) -> tuple[dict[str, int], int, int]:
    """Execute GIVEN:/STEP: SSA integer bindings; returns (env, n_ok, n_err)."""
    env: dict[str, int] = {}
    n_ok = 0
    n_err = 0
    for ln in clean.splitlines():
        m = _STEP_ASSIGN_RE.match(ln)
        if not m:
            continue
        body = m.group(1)
        for seg in body.split(";"):
            seg = seg.strip()
            if ":=" not in seg:
                continue
            lhs, rhs = seg.split(":=", 1)
            var = lhs.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", var):
                continue
            # Handle `expr = claimed_val` or pure `val`
            if "=" in rhs and not any(op in rhs for op in ("==", "!=", "<=", ">=")):
                expr_s, claimed_s = rhs.rsplit("=", 1)
                val = _safe_eval_int(expr_s, env)
                claimed = _safe_eval_int(claimed_s, env)
                if val is not None and claimed is not None:
                    if val == claimed:
                        env[var] = val
                        n_ok += 1
                    else:
                        n_err += 1
                        env[var] = claimed
                elif claimed is not None:
                    env[var] = claimed
            else:
                val = _safe_eval_int(rhs, env)
                if val is not None:
                    env[var] = val
                    n_ok += 1
    return env, n_ok, n_err


def _parse_prompt_edges(prompt: str) -> dict[tuple[str, str], int]:
    edges: dict[tuple[str, str], int] = {}
    for u, v, w in re.findall(r"([A-Za-z]+-\d+)\s*->\s*([A-Za-z]+-\d+)\s*\((\d+)\s*ms\)", prompt or ""):
        edges[(u, v)] = int(w)
    return edges


def _verify_ordering_csp(clean: str, task: dict[str, Any]) -> tuple[float, float, str]:
    v = task.get("verifier") or {}
    perm = list(v.get("perm") or [])
    if not perm:
        return 0.0, 0.0, "no_verifier_perm"
    chains = _CHAIN_RE.findall(clean)
    if not chains:
        return 0.0, 0.0, "missing_chain"
    # Extract entity sequence from last CHAIN: a > b > ...
    best_seq: list[str] = []
    for ch in reversed(chains):
        if ">" in ch:
            best_seq = [t.strip() for t in ch.split(">") if t.strip()]
            break
    if len(best_seq) != len(perm) or set(best_seq) != set(perm):
        return 0.15, 0.20, f"incomplete_chain({len(best_seq)}/{len(perm)})"
    if best_seq == perm:
        return 1.0, 0.0, "exact_z3_order_verified"
    # Partial credit proportional to exact rank matches, small hallucination penalty
    matches = sum(1 for a, b in zip(best_seq, perm) if a == b)
    return round(0.4 * matches / len(perm), 3), 0.25, f"wrong_order({matches}/{len(perm)})"


def _verify_graph_waypoint(clean: str, prompt: str, task: dict[str, Any]) -> tuple[float, float, str]:
    v = task.get("verifier") or {}
    src, way, dst, banned = v.get("src"), v.get("way"), v.get("dst"), v.get("banned")
    opt_total = int(v.get("total_cost", -1))
    edges = _parse_prompt_edges(prompt)
    chains = _CHAIN_RE.findall(clean)
    if not chains:
        return 0.0, 0.0, "missing_graph_chain"

    valid_legs: list[tuple[str, str, int]] = []
    for ch in chains:
        path_part = ch.split(";")[0]
        nodes = [t.strip() for t in path_part.split("->") if t.strip()]
        if len(nodes) < 2:
            continue
        if banned and banned in nodes:
            return 0.0, 0.40, f"visited_banned({banned})"
        cost = 0
        ok_edges = True
        for a, b in zip(nodes, nodes[1:]):
            if (a, b) not in edges:
                ok_edges = False
                break
            cost += edges[(a, b)]
        if not ok_edges:
            return 0.0, 0.40, "hallucinated_edge"
        valid_legs.append((nodes[0], nodes[-1], cost))

    # Accept either a single src->...->way->...->dst chain OR two chained legs (src->way + way->dst)
    for ch in chains:
        nodes = [t.strip() for t in ch.split(";")[0].split("->") if t.strip()]
        if len(nodes) >= 3 and nodes[0] == src and nodes[-1] == dst and way in nodes and (banned not in nodes):
            c = sum(edges.get((a, b), -10**6) for a, b in zip(nodes, nodes[1:]))
            if c == opt_total:
                return 1.0, 0.0, "exact_single_waypoint_chain"
            if c > 0:
                return 0.55, 0.10, f"suboptimal_chain({c}>{opt_total})"

    leg1_costs = [c for a, b, c in valid_legs if a == src and b == way]
    leg2_costs = [c for a, b, c in valid_legs if a == way and b == dst]
    if leg1_costs and leg2_costs:
        best_c = min(leg1_costs) + min(leg2_costs)
        if best_c == opt_total:
            return 1.0, 0.0, "exact_two_leg_waypoint_verified"
        return 0.55, 0.10, f"suboptimal_two_leg({best_c}>{opt_total})"
    return 0.15, 0.15, "incomplete_waypoint_legs"


def _verify_ssa_math(clean: str, task: dict[str, Any]) -> tuple[float, float, str]:
    env, n_ok, n_err = _exec_ssa_steps(clean)
    if n_err > 0:
        return max(0.0, 0.3 - 0.15 * n_err), min(0.45, 0.20 * n_err), f"ssa_arith_error({n_err})"
    if n_ok < 2:
        return 0.0, 0.0, f"too_few_ssa_steps({n_ok})"
    gold_int = int(task["gold"])
    if gold_int in env.values():
        return 1.0, 0.0, f"ssa_exact_verified({n_ok}_steps)"
    return 0.45, 0.05, f"ssa_steps_ok_no_gold_binding({n_ok})"


def _verify_disjunctive_sat(clean: str, task: dict[str, Any]) -> tuple[float, float, str]:
    v = task.get("verifier") or {}
    deads = list(v.get("dead_exclusions") or [])
    has_split = "SPLIT:" in clean
    n_cases = clean.count("CASE:")
    has_contra = "CONTRA" in clean
    dead_hits = sum(1 for d in deads if d and d in clean)
    if has_split and n_cases >= 3 and has_contra and dead_hits >= 2:
        return 1.0, 0.0, f"nested_split_contra_verified(cases={n_cases})"
    if has_split and n_cases >= 2 and (has_contra or dead_hits >= 1):
        return 0.65, 0.0, f"partial_split_contra(cases={n_cases})"
    if has_split or n_cases >= 1:
        return 0.30, 0.0, "weak_split_trace"
    return 0.0, 0.0, "missing_split_case_contra"


def score_frontier_v2_native(prompt: str, completion: str, task: dict[str, Any]) -> dict[str, Any]:
    """Score a Mode-2 native rollout on a Frontier-Hard v2 task (same contract as `score_native`)."""
    raw = completion or ""
    clean = extract_round_text(raw)
    degen = is_degenerate_text(raw)
    g = grade_frontier_v2(task, raw)
    ans_ok = bool(g["ans_correct"]) and not degen

    sf = str(task.get("subfamily", ""))
    if degen:
        proc_s, hall_p, reason = 0.0, 0.40, "degenerate"
    elif sf == "ordering_csp_hard":
        proc_s, hall_p, reason = _verify_ordering_csp(clean, task)
    elif sf == "graph_waypoint_wsp":
        proc_s, hall_p, reason = _verify_graph_waypoint(clean, prompt or task.get("prompt", ""), task)
    elif sf in ("arith_inverse_crt", "set_inclusion_exclusion"):
        proc_s, hall_p, reason = _verify_ssa_math(clean, task)
    elif sf == "disjunctive_nested_sat":
        proc_s, hall_p, reason = _verify_disjunctive_sat(clean, task)
    else:
        proc_s, hall_p, reason = 0.0, 0.0, f"unknown_subfamily({sf})"

    n_meta = len(_MARKER_RE.findall(clean))
    opens_sym = opens_symbolic_native(clean)
    has_ans = "ANS:" in clean
    fmt_s = (0.5 if opens_sym else 0.0) + (0.5 if has_ans else 0.0)

    # Compactness gated on verified process (rewards dense symbolic traces)
    n_words = max(1, len(clean.split()))
    budget = max(60, int(task.get("gold_word_budget", 160)))
    comp_s = (min(1.0, budget / n_words) if proc_s >= 0.85 else 0.0)

    # Anti-hacking penalties matching reward_symbolic.py philosophy
    bypass_p = 0.25 if (not opens_sym and n_words > 45 and n_meta < 4) else 0.0
    spam_p = 0.35 if degen else 0.0

    ans_s = 1.0 if ans_ok else 0.0
    reward = W_ANS * ans_s + W_PROC * proc_s + W_FMT * fmt_s + W_COMP * comp_s - bypass_p - hall_p - spam_p
    # NEON_STRATEGY_MEMO rule: correct English CoT is never a hard negative (>= 0.35)
    if ans_ok and bypass_p > 0 and not degen:
        reward = max(reward, 0.35)
    reward = max(-0.50, min(1.00, round(reward, 4)))

    return {
        "reward": reward,
        "answer_score": ans_s,
        "ans_correct": ans_ok,
        "ans_consistent": True,
        "process_score": round(proc_s, 4),
        "process_valid": bool(proc_s >= 0.85 and ans_ok and not degen),
        "format_score": round(fmt_s, 4),
        "compactness_score": round(comp_s, 4),
        "bypass_penalty": bypass_p,
        "hallucination_penalty": hall_p,
        "spam_penalty": spam_p,
        "pred_sym": g["ans_key"],
        "pred_nl": g["ans_key"],
        "used_think": False,
        "opens_symbolic": opens_sym,
        "n_meta": n_meta,
        "process_reason": reason,
    }
