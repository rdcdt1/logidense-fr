"""Synthetic halting & backtracking dataset builder (HALTING_IMPL_PLAN §2).

Reads ``data/rlvr_tasks_native_v2.jsonl`` (2,400 native stepwise tasks across 6
families; splits 300 coldstart / 1,900 rlvr_train / 200 rlvr_val) and emits
``data/rlvr_tasks_halting.jsonl`` with:
  - ``gold_trace_1r``: clean 1-round halting trace (``QED`` -> ``\\nCHECK: TRUE FINAL``)
  - ``gold_trace_2r``: programmatically perturbed Round 1 + ``CHECK: CONTRA: <diag>``
    + self-contained verified Round 2 ending in ``CHECK: TRUE FINAL`` for a
    stratified 35% of ``coldstart`` and ``rlvr_train`` tasks
  - ``target_sft``: ``gold_trace_2r`` if ``2round_backtrack`` else ``gold_trace_1r``
  - ``sft_unmask_char_start``: SCoRe Turn-1 protection offset (char immediately
    after Round 1's ``CHECK:`` on 2-round items; 0 on 1-round items)
  - ``corrupted_r1_prefix`` on a stratified 100-item ``rlvr_val`` calibration set
    for Stage H0 Kill-1 fork calibration checks (``P(CONTR | flawed R1)`` vs
    ``P(TRUE | clean R1)``)

Usage:
    python build_halting_tasks.py           # build data/rlvr_tasks_halting.jsonl
    python build_halting_tasks.py --check   # assert 100% invariants + print report
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time
from fractions import Fraction
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from build_mode1_traces import is_contaminated
from build_rlvr_tasks import DATA_DIR, _augmented_fingerprints
from build_stepwise_tasks import _apportion
from eval.symbolic import gold_forward_chain
from metatoken_dict import TOK
from native_symbolic import SYS_MODE2_HALTING, score_native, to_meta
from reward_symbolic import (
    _answers_equal,
    _eval_set_expr,
    _first_violated_ordering_clue,
    _safe_eval_arith,
    _z3_disjunctive_branch_contra,
    check_ordering_constraints_z3,
)
from verify_soundness import verify_soundness

DEFAULT_IN = os.path.join(DATA_DIR, "rlvr_tasks_native_v2.jsonl")
DEFAULT_OUT = os.path.join(DATA_DIR, "rlvr_tasks_halting.jsonl")
DEFAULT_QWEN3_TOK = os.path.join(ROOT, "adapters", "native_mg_v2_final")
DEFAULT_QWEN35_TOK = os.path.join(ROOT, "adapters", "qwen35_5fam")
MAX_TOTAL_TOKENS = 1536


# --------------------------------------------------------------------------- #
# Wire formatting helpers
# --------------------------------------------------------------------------- #
def make_gold_1r(gold_trace: str) -> str:
    """Convert a native v2 trace ending in ``QED`` into ``\\nCHECK: TRUE FINAL``."""
    idx = gold_trace.rfind(" QED")
    if idx != -1:
        return gold_trace[:idx] + "\nCHECK: TRUE FINAL" + gold_trace[idx + 4:]
    idx2 = gold_trace.rfind("QED")
    if idx2 != -1:
        return gold_trace[:idx2].rstrip() + "\nCHECK: TRUE FINAL" + gold_trace[idx2 + 3:]
    raise ValueError(f"Expected QED in gold_trace: {gold_trace[-120:]!r}")


def make_prompt_mode2_halting(prompt_mode2: str) -> str:
    """Update the native Mode-2 QED instruction footer to the halting protocol."""
    s = prompt_mode2
    s = re.sub(
        r"(\bANS:\s*[^\n.]+?)\s+QED\b",
        r"\1 followed by CHECK: TRUE FINAL (or CHECK: CONTRA: <error> to revise)",
        s,
        count=1,
    )
    if "CHECK: TRUE FINAL" not in s:
        s = s.rstrip() + " End each draft with => ANS: <answer> and CHECK: TRUE FINAL (or CHECK: CONTRA: <error> to revise)."
    return s


def _fmt_set_native(val: frozenset) -> str:
    if not val:
        return "∅"
    if all(isinstance(x, int) for x in val):
        return "{" + ", ".join(str(x) for x in sorted(val)) + "}"
    return "{" + ", ".join(str(x) for x in sorted(val, key=str)) + "}"


def _fmt_num_native(val: Fraction) -> str:
    return str(int(val)) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _ans_token_for_task(ans_val: str, ans_type: str) -> str:
    if ans_type == "choice":
        return f"({ans_val.upper()})"
    if ans_type == "yesno":
        return "TRUE" if ans_val.lower() in ("yes", "true") else "FALSE"
    return str(ans_val)


def _split_2r_trace(trace_2r: str) -> tuple[str, str, str]:
    """Split ``gold_trace_2r`` into (r1_draft, diag, r2_draft_with_nl)."""
    m = re.search(r"\nCHECK: CONTRA:\s*([^\n]+)\n", trace_2r)
    if not m:
        raise ValueError("Missing '\\nCHECK: CONTRA: <diag>\\n' separator in 2-round trace")
    r1 = trace_2r[:m.start()]
    diag = m.group(1).strip()
    r2 = trace_2r[m.end():]
    return r1, diag, r2


# --------------------------------------------------------------------------- #
# Per-family programmatic Round-1 perturbation generators (§2.2)
# --------------------------------------------------------------------------- #
def _perturb_logic(task: dict, rng: random.Random) -> tuple[str, str, str]:
    sub = task["subfamily"]
    v = task["verifier"]
    gold = str(task["gold"])

    if sub == "logic_negation":
        pos_facts = [tuple(p) for p in v["pos_facts"]]
        start = v["start"]
        mid = v["mid"]
        ch = gold_forward_chain(pos_facts, start, mid)
        nodes = [start] + [b for _, b in ch] if ch else [start, mid]
        # Drop `STEP: mid -> ~ target` and falsely claim Yes (TRUE)
        chain_s = " -> ".join(nodes)
        r1 = f"CHAIN: {chain_s} END\n=> ANS: TRUE"
        return r1, "Yes", "missing_negation"

    facts = [tuple(p) for p in v["facts"]]
    fact_set = set(facts)
    start = v["start"]
    target = v["target"]
    adj: dict[str, list[str]] = {}
    for a, b in facts:
        adj.setdefault(a, []).append(b)

    if sub == "logic_mc_deep":
        opts = list(v["options"])
        valid = task.get("valid_choices", "ABCDEF")
        wrong_letters = [valid[i] for i in range(len(opts)) if valid[i] != gold.upper()]
        bad_L = rng.choice(wrong_letters)
        bad_term = opts[valid.index(bad_L)]

        ch = gold_forward_chain(facts, start, target) or []
        nodes = [start] + [b for _, b in ch]

        # 50% dead-end decoy branch (chain_endpoint_mismatch) / 50% hallucinated edge
        if rng.random() < 0.5 and len(nodes) >= 3:
            # Look for an outgoing real decoy branch from an interior node
            decoy_paths = []
            on_gold = set(nodes)
            for idx_n, anchor in enumerate(nodes[:-1]):
                for nxt in adj.get(anchor, []):
                    if nxt not in on_gold:
                        subp = nodes[:idx_n + 1] + [nxt]
                        # Extend 1 hop if available
                        ext = [z for z in adj.get(nxt, []) if z not in subp]
                        if ext:
                            subp.append(ext[0])
                        if subp[-1] != bad_term:
                            decoy_paths.append(subp)
            if decoy_paths:
                dp = rng.choice(decoy_paths)
                r1 = f"CHAIN: {' -> '.join(dp)} END\n=> ANS: ({bad_L})"
                return r1, bad_L, "chain_endpoint_mismatch"

        # Hallucinated shortcut/jump edge to wrong option term
        cut = max(1, min(len(nodes) - 2, len(nodes) // 2))
        prefix = nodes[:cut + 1]
        u = prefix[-1]
        w = bad_term
        if (u, w) in fact_set:
            # Fallback: skip 1 interior node
            u, w = nodes[0], nodes[min(2, len(nodes) - 1)]
            prefix = [u]
        r1 = f"CHAIN: {' -> '.join(prefix + [w])} END\n=> ANS: ({bad_L})"
        return r1, bad_L, f"hallucinated_edge({u}->{w})"

    # logic_binary
    entailed = bool(v.get("entailed", True))
    if entailed:
        ch = gold_forward_chain(facts, start, target) or []
        nodes = [start] + [b for _, b in ch]
        if rng.random() < 0.5 and len(nodes) >= 4:
            # Stop early on a partial prefix / decoy and falsely conclude No
            cut = max(1, len(nodes) // 2)
            pref = nodes[:cut + 1]
            r1 = f"CHAIN: {' -> '.join(pref)} END\nCHECK: {start} |/= {target}\n=> ANS: FALSE"
            return r1, "No", "false_non_entailment"
        # Skip 1 interior node -> hallucinated edge (u -> w)
        k = rng.randint(0, max(0, len(nodes) - 3))
        u, w = nodes[k], nodes[k + 2]
        bad_nodes = nodes[:k + 1] + nodes[k + 2:]
        if (u, w) not in fact_set:
            r1 = f"CHAIN: {' -> '.join(bad_nodes)} END\n=> {start} |= {target} = TRUE ANS: TRUE"
            return r1, "Yes", f"hallucinated_edge({u}->{w})"
        # Fallback false non-entailment
        r1 = f"CHAIN: {' -> '.join(nodes[:2])} END\nCHECK: {start} |/= {target}\n=> ANS: FALSE"
        return r1, "No", "false_non_entailment"
    else:
        # Negative logic_binary (gold == "No"): hallucinate edge to target & falsely claim Yes
        # Extract the real reachable chain from gold_trace
        m_ch = re.search(r"CHAIN:\s*(.*?)\s*END", task["gold_trace"])
        if m_ch:
            nodes = [x.strip() for x in m_ch.group(1).split("->") if x.strip()]
        else:
            nodes = [start]
        cut = max(1, min(len(nodes) - 1, len(nodes) // 2))
        pref = nodes[:cut + 1]
        u = pref[-1]
        if (u, target) in fact_set:
            u = start
            pref = [start]
        r1 = f"CHAIN: {' -> '.join(pref + [target])} END\n=> {start} |= {target} = TRUE ANS: TRUE"
        return r1, "Yes", f"hallucinated_edge({u}->{target})"


def _perturb_arith(task: dict, rng: random.Random) -> tuple[str, str, str]:
    v = task["verifier"]
    floor_div = v.get("div_mode", "floor") == "floor"
    gold_str = str(task["gold"]).strip()

    lines = [ln.strip() for ln in task["gold_trace"].splitlines() if ln.strip()]
    given_lines: list[str] = []
    step_parsed: list[tuple[str, str, Fraction]] = []
    base_env: dict[str, Fraction] = {}

    for ln in lines:
        if ln.startswith("GIVEN:"):
            given_lines.append(ln)
            body = re.sub(r"^GIVEN:\s*(?:INT|NUM|REAL)?\s*", "", ln).strip()
            for seg in body.split(";"):
                seg = seg.strip()
                if ":=" in seg:
                    lhs, rhs = seg.split(":=", 1)
                    vn = lhs.strip()
                    base_env[vn] = _safe_eval_arith(to_meta(rhs.strip()), base_env, floor_div=floor_div)
        elif ln.startswith("STEP:"):
            body = ln[len("STEP:"):].strip()
            if ":=" in body and "=" in body:
                var_s, rest = body.split(":=", 1)
                expr_s, val_s = rest.rsplit("=", 1)
                vn = var_s.strip()
                ex = expr_s.strip()
                true_v = _safe_eval_arith(to_meta(ex), base_env, floor_div=floor_div)
                base_env[vn] = true_v
                step_parsed.append((vn, ex, true_v))

    if not step_parsed:
        raise ValueError(f"Could not parse arithmetic steps for {task['id']}")

    m = len(step_parsed)
    # Candidate (step_idx, delta): prefer interior steps first so propagation stays realistic
    cand_indices = list(range(max(0, m - 1)))
    rng.shuffle(cand_indices)
    cand_indices.append(m - 1)  # fallback: final step
    deltas = [1, -1, 2, -2, 10, -10]
    rng.shuffle(deltas)

    best_fallback: tuple[str, str, str] | None = None

    for k in cand_indices:
        for delta in deltas:
            env = dict(base_env)
            # Re-seed env strictly from GIVEN + steps 0..k-1
            env_cur: dict[str, Fraction] = {}
            for ln in given_lines:
                body = re.sub(r"^GIVEN:\s*(?:INT|NUM|REAL)?\s*", "", ln).strip()
                for seg in body.split(";"):
                    seg = seg.strip()
                    if ":=" in seg:
                        lhs, rhs = seg.split(":=", 1)
                        env_cur[lhs.strip()] = _safe_eval_arith(to_meta(rhs.strip()), env_cur, floor_div=floor_div)

            out_lines = list(given_lines)
            ok_prop = True
            bad_var = step_parsed[k][0]
            last_v: Fraction | None = None

            for idx_s, (vn, ex, true_v) in enumerate(step_parsed):
                if idx_s < k:
                    val = _safe_eval_arith(to_meta(ex), env_cur, floor_div=floor_div)
                    env_cur[vn] = val
                    last_v = val
                    out_lines.append(f"STEP: {vn} := {ex} = {_fmt_num_native(val)}")
                elif idx_s == k:
                    bad_v = true_v + Fraction(delta)
                    env_cur[vn] = bad_v
                    last_v = bad_v
                    out_lines.append(f"STEP: {vn} := {ex} = {_fmt_num_native(bad_v)}")
                else:
                    try:
                        prop_v = _safe_eval_arith(to_meta(ex), env_cur, floor_div=floor_div)
                    except Exception:
                        ok_prop = False
                        break
                    env_cur[vn] = prop_v
                    last_v = prop_v
                    out_lines.append(f"STEP: {vn} := {ex} = {_fmt_num_native(prop_v)}")

            if not ok_prop or last_v is None:
                continue
            bad_ans = _fmt_num_native(last_v)
            r1 = "\n".join(out_lines) + f"\n=> ANS: {bad_ans}"
            cand = (r1, bad_ans, f"arith_err({bad_var})")
            if bad_ans != gold_str:
                return cand
            if best_fallback is None:
                best_fallback = cand

    if best_fallback is not None:
        return best_fallback
    raise ValueError(f"Failed to perturb arithmetic task {task['id']}")


def _perturb_set(task: dict, rng: random.Random) -> tuple[str, str, str]:
    v = task["verifier"]
    gt_sets = {k: frozenset(vals) for k, vals in v["sets"].items()}
    ans_type = task.get("answer_type", "int")
    gold_str = str(task["gold"]).strip()

    lines = [ln.strip() for ln in task["gold_trace"].splitlines() if ln.strip()]
    given_lines: list[str] = []
    # list of (tag, var_name_or_None, expr_native, true_val)
    steps: list[tuple[str, str | None, str, Any]] = []
    base_env: dict[str, Any] = dict(gt_sets)

    for ln in lines:
        if ln.startswith("GIVEN:"):
            given_lines.append(ln)
        elif ln.startswith(("STEP:", "CHECK:")):
            tag = "STEP:" if ln.startswith("STEP:") else "CHECK:"
            body = ln[len(tag):].strip()
            var_name = None
            if ":=" in body:
                lhs, rhs = body.split(":=", 1)
                var_name = lhs.strip()
            else:
                rhs = body
            if "=" not in rhs:
                continue
            expr_s, _ = rhs.rsplit("=", 1)
            expr_s = expr_s.strip()
            val = _eval_set_expr(to_meta(expr_s), base_env)
            if var_name:
                base_env[var_name] = val
            steps.append((tag, var_name, expr_s, val))

    if not steps:
        raise ValueError(f"Could not parse set steps for {task['id']}")

    set_step_idxs = [i for i, (_, vn, _, val) in enumerate(steps) if vn and isinstance(val, frozenset)]
    rng.shuffle(set_step_idxs)

    universe = set(range(1, 25))
    best_fallback: tuple[str, str, str] | None = None

    def _try_perturb(k: int, bad_set: frozenset) -> tuple[str, str, str] | None:
        env_cur: dict[str, Any] = dict(gt_sets)
        out_lines = list(given_lines)
        bad_var = steps[k][1] or "S"
        last_val: Any = None
        for idx_s, (tag, vn, ex, true_val) in enumerate(steps):
            if idx_s < k:
                val = _eval_set_expr(to_meta(ex), env_cur)
                if vn:
                    env_cur[vn] = val
                last_val = val
            elif idx_s == k:
                val = bad_set
                if vn:
                    env_cur[vn] = val
                last_val = val
            else:
                try:
                    val = _eval_set_expr(to_meta(ex), env_cur)
                except Exception:
                    return None
                if vn:
                    env_cur[vn] = val
                last_val = val

            if isinstance(val, frozenset):
                val_s = _fmt_set_native(val)
            elif isinstance(val, bool):
                val_s = "TRUE" if val else "FALSE"
            else:
                val_s = str(val)
            if vn:
                out_lines.append(f"{tag} {vn} := {ex} = {val_s}")
            else:
                out_lines.append(f"{tag} {ex} = {val_s}")

        if ans_type == "yesno" and isinstance(last_val, bool):
            bad_ans = "Yes" if last_val else "No"
            ans_tok = "TRUE" if last_val else "FALSE"
        elif ans_type == "int" and isinstance(last_val, int) and not isinstance(last_val, bool):
            bad_ans = str(last_val)
            ans_tok = bad_ans
        else:
            return None
        r1 = "\n".join(out_lines) + f"\n=> ANS: {ans_tok}"
        return r1, bad_ans, f"set_err({bad_var})"

    # First pass: drop 1 true element or add 1 false element from 1..24
    for k in set_step_idxs:
        true_set: frozenset = steps[k][3]
        candidates: list[frozenset] = []
        if true_set:
            elems = sorted(true_set)
            rng.shuffle(elems)
            for e in elems[:4]:
                candidates.append(true_set - {e})
        missing = sorted(universe - true_set)
        rng.shuffle(missing)
        for e in missing[:4]:
            candidates.append(true_set | {e})
        rng.shuffle(candidates)

        for bs in candidates:
            if bs == true_set:
                continue
            cand = _try_perturb(k, bs)
            if cand is None:
                continue
            if not _answers_equal(cand[1], gold_str, ans_type):
                return cand
            if best_fallback is None:
                best_fallback = cand

    # Second pass for set_relation (e.g. X ⊆ Y / DISJOINT) where 1-elem change didn't flip bool:
    # try injecting a targeted element (e.g. from another set or outside) or dropping all but 1
    if set_step_idxs and ans_type == "yesno":
        for k in set_step_idxs:
            true_set = steps[k][3]
            extras = [frozenset({23, 24}) | true_set, frozenset()]
            for other_k in set_step_idxs:
                if other_k != k and steps[other_k][3]:
                    el = next(iter(sorted(steps[other_k][3])))
                    extras.append(true_set | {el})
                    extras.append(true_set - {el})
            for bs in extras:
                if bs == true_set:
                    continue
                cand = _try_perturb(k, bs)
                if cand is not None and not _answers_equal(cand[1], gold_str, ans_type):
                    return cand

    # Final fallback: perturb the final step value directly
    if best_fallback is not None:
        return best_fallback
    k = len(steps) - 1
    tag, vn, ex, true_val = steps[k]
    out_lines = list(given_lines)
    for tag_i, vn_i, ex_i, val_i in steps[:-1]:
        vs = _fmt_set_native(val_i) if isinstance(val_i, frozenset) else ("TRUE" if val_i is True else ("FALSE" if val_i is False else str(val_i)))
        out_lines.append(f"{tag_i} {vn_i} := {ex_i} = {vs}" if vn_i else f"{tag_i} {ex_i} = {vs}")
    if ans_type == "yesno":
        bad_bool = not bool(true_val)
        bad_ans = "Yes" if bad_bool else "No"
        ans_tok = "TRUE" if bad_bool else "FALSE"
        out_lines.append(f"{tag} {vn} := {ex} = {ans_tok}" if vn else f"{tag} {ex} = {ans_tok}")
    else:
        bad_int = int(true_val) + 1
        bad_ans = str(bad_int)
        ans_tok = bad_ans
        out_lines.append(f"{tag} {vn} := {ex} = {ans_tok}" if vn else f"{tag} {ex} = {ans_tok}")
    return "\n".join(out_lines) + f"\n=> ANS: {ans_tok}", bad_ans, f"set_err({vn or 'check'})"


def _perturb_graph(task: dict, rng: random.Random) -> tuple[str, str, str]:
    sub = task["subfamily"]
    v = task["verifier"]
    lines = [ln.strip() for ln in task["gold_trace"].splitlines() if ln.strip()]
    given_line = next((ln for ln in lines if ln.startswith("GIVEN:")), "")

    if sub == "graph_shortest_path":
        edges = [tuple(e) for e in v["edges"]]
        edge_set = set(edges)
        src, dst = v["src"], v["dst"]
        opt_hops = int(v["opt_hops"])

        m_ch = re.search(r"CHAIN:\s*(.*?)\s*END", task["gold_trace"])
        opt_nodes = [x.strip() for x in m_ch.group(1).split("->") if x.strip()] if m_ch else [src, dst]

        # Find a fake shortcut (opt_nodes[i], opt_nodes[j]) not in edge_set with j >= i+2
        fake_edge = None
        shortcut_path = None
        for i in range(len(opt_nodes) - 2):
            for j in range(i + 2, len(opt_nodes)):
                cand_e = (opt_nodes[i], opt_nodes[j])
                if cand_e not in edge_set:
                    fake_edge = cand_e
                    shortcut_path = opt_nodes[:i + 1] + opt_nodes[j:]
                    break
            if fake_edge is not None:
                break
        if fake_edge is None:
            fake_edge = (src, dst)
            shortcut_path = [src, dst]

        bad_hops = len(shortcut_path) - 1
        if bad_hops == opt_hops:
            bad_hops = max(1, opt_hops - 1)
        step_lines = [ln for ln in lines if ln.startswith("STEP:")][:2]
        out_lines = [given_line] + step_lines
        out_lines.append(f"STEP: d{bad_hops} := {fake_edge[0]} -> {fake_edge[1]}")
        out_lines.append(f"CHECK: best := CHAIN: {' -> '.join(shortcut_path)} END ; hops = {bad_hops}")
        out_lines.append(f"=> ANS: {bad_hops}")
        return "\n".join(out_lines), str(bad_hops), f"hallucinated_edge({fake_edge[0]}->{fake_edge[1]})"

    if sub == "graph_weighted_path":
        w_edges = {(u, v2): int(w) for u, v2, w in v["edges"]}
        src, dst = v["src"], v["dst"]
        opt_cost = int(v["opt_cost"])

        # Find 2-hop trap route src -> m -> dst
        two_hops = [m for (u, m) in w_edges if u == src and (m, dst) in w_edges]
        if two_hops and rng.random() < 0.6:
            trap_mid = rng.choice(two_hops)
            w1 = w_edges[(src, trap_mid)]
            w2 = w_edges[(trap_mid, dst)]
            true_sum = w1 + w2
            delta = rng.choice([-5, 5, -4, 4])
            bad_sum = true_sum + delta
            if bad_sum == opt_cost or bad_sum <= 0:
                bad_sum = true_sum + 5
            r1 = "\n".join([
                f"GIVEN: GRAPH ; src := {src} ; dst := {dst} ; dist {src} = 0",
                f"STEP: {src} -> {trap_mid} ; dist {trap_mid} := 0 + {w1} = {w1}",
                f"STEP: {trap_mid} -> {dst} ; dist {dst} := {w1} + {w2} = {bad_sum}",
                f"CHECK: best := CHAIN: {src} -> {trap_mid} -> {dst} END := {w1} + {w2} = {bad_sum}",
                f"=> ANS: {bad_sum}",
            ])
            return r1, str(bad_sum), "weight_sum_err"

        # Hallucinated direct edge src -> dst (compact ~65 tokens!)
        if (src, dst) not in w_edges:
            bad_cost = max(5, opt_cost - rng.randint(4, 10))
            if bad_cost == opt_cost:
                bad_cost = opt_cost + 6
            r1 = "\n".join([
                f"GIVEN: GRAPH ; src := {src} ; dst := {dst} ; dist {src} = 0",
                f"STEP: {src} -> {dst} ; dist {dst} := 0 + {bad_cost} = {bad_cost}",
                f"CHECK: best := CHAIN: {src} -> {dst} END := {bad_cost} = {bad_cost}",
                f"=> ANS: {bad_cost}",
            ])
            return r1, str(bad_cost), f"hallucinated_edge({src}->{dst})"

        # Fallback: fake 2-hop shortcut through a node lacking an edge to dst
        nodes = list(v["nodes"])
        mid_bad = next((n for n in nodes if n not in (src, dst) and ((src, n) not in w_edges or (n, dst) not in w_edges)), nodes[1])
        bad_e = (src, mid_bad) if (src, mid_bad) not in w_edges else (mid_bad, dst)
        bad_cost = max(6, opt_cost - 5)
        r1 = "\n".join([
            f"GIVEN: GRAPH ; src := {src} ; dst := {dst} ; dist {src} = 0",
            f"STEP: {src} -> {mid_bad} ; dist {mid_bad} := 0 + 3 = 3",
            f"STEP: {mid_bad} -> {dst} ; dist {dst} := 3 + {bad_cost - 3} = {bad_cost}",
            f"CHECK: best := CHAIN: {src} -> {mid_bad} -> {dst} END := 3 + {bad_cost - 3} = {bad_cost}",
            f"=> ANS: {bad_cost}",
        ])
        return r1, str(bad_cost), f"hallucinated_edge({bad_e[0]}->{bad_e[1]})"

    # graph_topo_pos
    nodes = list(v["nodes"])
    edges = [tuple(e) for e in v["edges"]]
    edge_set = set(edges)
    pos = int(v["pos"])
    opts = list(v["options"])
    valid = task.get("valid_choices", "ABCDEF")
    gold = str(task["gold"]).upper()

    m_ch = re.search(r"CHAIN:\s*(.*?)\s*END", task["gold_trace"])
    order = [x.strip() for x in m_ch.group(1).split("->") if x.strip()] if m_ch else list(nodes)

    # Prefer swapping adjacent pair involving pos-1 where the swapped-in node is in options
    cand_swaps = []
    for i in range(len(order) - 1):
        if (order[i], order[i + 1]) in edge_set:
            bad_ord = list(order)
            bad_ord[i], bad_ord[i + 1] = bad_ord[i + 1], bad_ord[i]
            new_ent = bad_ord[pos - 1]
            changes_pos = (new_ent != order[pos - 1]) and (new_ent in opts)
            cand_swaps.append((0 if changes_pos else 1, i, bad_ord, (order[i], order[i + 1])))
    cand_swaps.sort(key=lambda x: x[0])
    _, swap_i, bad_ord, viol_edge = cand_swaps[0]

    new_ent = bad_ord[pos - 1]
    if new_ent in opts:
        bad_L = valid[opts.index(new_ent)]
    else:
        bad_L = next(L for L in valid[:len(opts)] if L != gold)

    # Keep Round 1 compact: GIVEN + first 1-2 valid steps (before swap_i) + corrupted topo CHAIN
    valid_steps = [ln for ln in lines if ln.startswith("STEP: p")][:min(2, swap_i)]
    out_lines = [given_line] + valid_steps
    out_lines.append(f"STEP: topo := CHAIN: {' -> '.join(bad_ord)} END")
    out_lines.append(f"CHECK: pos {pos} = {new_ent}")
    out_lines.append(f"=> ANS: ({bad_L})")
    return "\n".join(out_lines), bad_L, f"topo_violates({viol_edge[0]}->{viol_edge[1]})"


def _perturb_ordering(task: dict, rng: random.Random) -> tuple[str, str, str]:
    v = task["verifier"]
    entities = list(v["entities"])
    constraints = list(v["constraints"])
    pos = int(v["pos"])
    opts = list(v["options"])
    valid = task.get("valid_choices", "ABCDE")
    gold = str(task["gold"]).upper()

    order = list(v.get("gold_order") or entities)
    lines = [ln.strip() for ln in task["gold_trace"].splitlines() if ln.strip()]
    given_line = next((ln for ln in lines if ln.startswith("GIVEN:")), f"GIVEN: ranks 1..{len(order)}")

    # Find swap (i, j) violating >= 1 constraint, strongly preferring pos-1 in {i, j} and new entity in opts
    n = len(order)
    p_idx = pos - 1
    cands = []
    for i in range(n):
        for j in range(i + 1, n):
            bad_ord = list(order)
            bad_ord[i], bad_ord[j] = bad_ord[j], bad_ord[i]
            sat_n, tot_n = check_ordering_constraints_z3(entities, constraints, bad_ord)
            if sat_n >= tot_n:
                continue
            new_ent = bad_ord[p_idx]
            flips_opt = (new_ent != order[p_idx]) and (new_ent in opts)
            cands.append((0 if flips_opt else 1, abs(i - j), sat_n, tot_n, bad_ord))
    if not cands:
        raise ValueError(f"No constraint-violating swap found for {task['id']}")

    # Prefer flips_opt=0 and small swaps (realistic near-miss errors)
    best_tier = min(c[0] for c in cands)
    pool = [c for c in cands if c[0] == best_tier]
    # Prefer adjacent/distance-2 swaps when available
    near = [c for c in pool if c[1] <= 2]
    chosen = rng.choice(near or pool)
    _, _, sat_n, tot_n, bad_ord = chosen

    new_ent = bad_ord[p_idx]
    if new_ent in opts:
        bad_L = valid[opts.index(new_ent)]
    else:
        bad_L = next(L for L in valid[:len(opts)] if L != gold)

    clue_tag = _first_violated_ordering_clue(entities, constraints, bad_ord)
    diag = f"order_violates({tot_n - sat_n}/{tot_n}:{clue_tag})"

    # Keep Round 1 compact (~95-115 tokens) so R1 + full R2 fits well within 1536 tokens
    early_steps = [
        ln for ln in lines
        if ln.startswith("STEP:") and "CHAIN:" not in ln
    ][:2]
    out_lines = [given_line] + early_steps
    out_lines.append(f"STEP: CHAIN: {' > '.join(bad_ord)} END")
    out_lines.append(f"CHECK: pos {pos} = {new_ent}")
    out_lines.append(f"=> ANS: ({bad_L})")
    return "\n".join(out_lines), bad_L, diag


def _perturb_disjunctive(task: dict, rng: random.Random) -> tuple[str, str, str]:
    v = task["verifier"]
    mode = v.get("mode", "predicate")
    facts = [tuple(p) for p in v.get("facts", [])]
    fact_set = set(facts)
    disjunctions = list(v.get("disjunctions", []))
    negations = [(p[0], p[1]) for p in v.get("negations", [])]
    start = v.get("start", "")
    target = v.get("target", "")
    entailed = bool(v.get("entailed", True))
    ans_type = task.get("answer_type", "yesno")
    gold = str(task["gold"]).strip()

    lines = [ln.strip() for ln in task["gold_trace"].splitlines() if ln.strip()]
    # Separate body lines before `=> ANS:`
    body_lines = []
    for ln in lines:
        if ln.startswith("=>"):
            break
        body_lines.append(ln)

    case_idxs = [i for i, ln in enumerate(body_lines) if ln.startswith("CASE:")]
    branches = list(disjunctions[0]["branches"]) if disjunctions else []

    def _wrong_ans_pair() -> tuple[str, str]:
        if ans_type == "choice":
            opts = v.get("options", [])
            valid = task.get("valid_choices", "ABCDE")
            wrong_ls = [valid[i] for i in range(len(opts)) if valid[i] != gold.upper()]
            bl = rng.choice(wrong_ls)
            return bl, f"({bl})"
        bad_yn = "No" if gold.lower() == "yes" else "Yes"
        return bad_yn, ("TRUE" if bad_yn == "Yes" else "FALSE")

    # Build available perturbation modes:
    #   (b) hallucinated edge on diverging branch -> Yes (on negative yesno tasks: cures Always-Yes bias!)
    #   (c) false CONTRA on a satisfiable branch
    #   (a) missing CASE: branch
    modes = ["missing_case", "false_contra"]
    if (not entailed) and ans_type == "yesno":
        modes.append("hallucinated_edge")
        modes.append("hallucinated_edge")  # extra weight on negative yesno tasks

    chosen_mode = rng.choice(modes)

    if chosen_mode == "hallucinated_edge":
        # Find a surviving diverging CASE line (contains `|/=`) and hallucinate `-> target`
        for ci in case_idxs:
            ln = body_lines[ci]
            if "|/=" in ln and "CHAIN:" in ln and "END" in ln:
                m_ch = re.search(r"CHAIN:\s*(.*?)\s*END", ln)
                if m_ch:
                    chnodes = [x.strip() for x in m_ch.group(1).split("->") if x.strip()]
                    end_u = chnodes[-1]
                    if (end_u, target) not in fact_set:
                        new_body = list(body_lines)
                        # Replace CASE line with hallucinated edge to target
                        br = chnodes[0]
                        new_body[ci] = f"CASE: {br} ; CHAIN: {' -> '.join(chnodes + [target])} END"
                        # Update CHECK line to claim |= target = TRUE
                        new_body = [
                            (f"CHECK: {start} |= {target} = TRUE" if x.startswith("CHECK:") else x)
                            for x in new_body
                        ]
                        r1 = "\n".join(new_body) + "\n=> ANS: TRUE"
                        return r1, "Yes", f"hallucinated_edge({end_u}->{target})"
        chosen_mode = "missing_case"

    if chosen_mode == "false_contra":
        sat_cases = []
        for ci in case_idxs:
            ln = body_lines[ci]
            m_br = re.match(r"CASE:\s*([A-Za-z0-9_-]+)", ln)
            if m_br:
                br = m_br.group(1)
                if not _z3_disjunctive_branch_contra(facts, disjunctions, negations, start, br, mode):
                    sat_cases.append((ci, br))
        if sat_cases:
            ci, br = rng.choice(sat_cases)
            new_body = list(body_lines)
            new_body[ci] = f"CASE: {br} ; CONTRA"
            bad_ans, ans_tok = _wrong_ans_pair()
            r1 = "\n".join(new_body) + f"\n=> ANS: {ans_tok}"
            return r1, bad_ans, f"false_contra({br})"

    # Mode (a): drop 1 CASE: branch (incomplete case split -> missing_case(<br>))
    drop_ci = rng.choice(case_idxs)
    m_br = re.match(r"CASE:\s*([A-Za-z0-9_-]+)", body_lines[drop_ci])
    dropped_br = m_br.group(1) if m_br else (branches[-1] if branches else "branch")
    new_body = [ln for i, ln in enumerate(body_lines) if i != drop_ci]
    bad_ans, ans_tok = _wrong_ans_pair()
    r1 = "\n".join(new_body) + f"\n=> ANS: {ans_tok}"
    return r1, bad_ans, f"missing_case({dropped_br})"


def perturb_round1(task: dict, rng: random.Random) -> tuple[str, str, str]:
    """Dispatch to family-specific 1-perturbation generator.

    Returns ``(r1_draft, r1_ans, diag)`` where ``r1_draft`` triggers gold-free
    ``verify_soundness()["severity"] == "hard"``.
    """
    fam = task["family"]
    if fam == "logic":
        return _perturb_logic(task, rng)
    if fam == "arithmetic":
        return _perturb_arith(task, rng)
    if fam == "set":
        return _perturb_set(task, rng)
    if fam == "graph":
        return _perturb_graph(task, rng)
    if fam == "ordering":
        return _perturb_ordering(task, rng)
    if fam == "disjunctive":
        return _perturb_disjunctive(task, rng)
    raise ValueError(f"Unknown family {fam!r}")


# --------------------------------------------------------------------------- #
# Stratified selection helper
# --------------------------------------------------------------------------- #
def _select_stratified_ids(
    items: list[dict],
    target_n: int,
    rng: random.Random,
) -> set[str]:
    """Select ``target_n`` item IDs stratified by (subfamily, difficulty)."""
    if target_n <= 0 or not items:
        return set()
    if target_n >= len(items):
        return {it["id"] for it in items}

    by_key: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for it in items:
        by_key[(it["subfamily"], it["difficulty"])].append(it)
    keys = sorted(by_key.keys())
    sizes = [len(by_key[k]) for k in keys]
    quotas = _apportion(sizes, target_n)

    chosen: set[str] = set()
    for k, q in zip(keys, quotas):
        grp = list(by_key[k])
        rng.shuffle(grp)
        for it in grp[:q]:
            chosen.add(it["id"])
    return chosen


def _load_tokenizer_if_available(path: str):
    if not path or not os.path.exists(path):
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def _prompt_len_tokens(tok, messages_mode2: list[dict], target_sft: str) -> int:
    p_str = tok.apply_chat_template(messages_mode2, tokenize=False, add_generation_prompt=True)
    return len(tok(p_str + target_sft + (tok.eos_token or ""), add_special_tokens=False)["input_ids"])


# --------------------------------------------------------------------------- #
# Build & Check pipelines
# --------------------------------------------------------------------------- #
def build_halting_dataset(
    in_path: str = DEFAULT_IN,
    out_path: str = DEFAULT_OUT,
    backtrack_frac: float = 0.35,
    val_corrupt_n: int = 100,
    seed: int = 202611,
) -> list[dict]:
    t0 = time.time()
    tasks = [json.loads(ln) for ln in open(in_path, encoding="utf-8") if ln.strip()]
    rng = random.Random(seed)

    cold = [t for t in tasks if t["split"] == "coldstart"]
    train = [t for t in tasks if t["split"] == "rlvr_train"]
    val = [t for t in tasks if t["split"] == "rlvr_val"]

    cs_2r_ids = _select_stratified_ids(cold, int(round(len(cold) * backtrack_frac)), random.Random(seed + 10))
    tr_2r_ids = _select_stratified_ids(train, int(round(len(train) * backtrack_frac)), random.Random(seed + 20))
    val_corrupt_ids = _select_stratified_ids(val, min(val_corrupt_n, len(val)), random.Random(seed + 30))
    two_round_ids = cs_2r_ids | tr_2r_ids

    tok_q3 = _load_tokenizer_if_available(DEFAULT_QWEN3_TOK)
    tok_q35 = _load_tokenizer_if_available(DEFAULT_QWEN35_TOK)

    out_rows: list[dict] = []
    for task in tasks:
        rec = dict(task)
        gold_1r = make_gold_1r(task["gold_trace"])
        pm2_halt = make_prompt_mode2_halting(task["prompt_mode2"])
        msgs_m2 = [
            {"role": "system", "content": SYS_MODE2_HALTING},
            {"role": "user", "content": pm2_halt},
        ]

        rec["prompt_mode2"] = pm2_halt
        rec["messages_mode2"] = msgs_m2
        rec["gold_trace_1r"] = gold_1r

        if task["id"] in two_round_ids:
            # Generate verified Round-1 perturbation triggering gold-free severity == "hard"
            r1_draft = r1_ans = diag = None
            for _attempt in range(8):
                cand_r1, cand_ans, cand_diag = perturb_round1(task, rng)
                v_r1 = verify_soundness(task["prompt"], cand_r1, task, native=True)
                if v_r1["severity"] == "hard":
                    r1_draft, r1_ans, diag = cand_r1, cand_ans, cand_diag
                    break
            if r1_draft is None:
                raise RuntimeError(f"Could not produce hard-severity Round-1 perturbation for {task['id']} ({task['subfamily']})")

            r1_prefix = f"{r1_draft}\nCHECK:"
            gold_2r = f"{r1_prefix} CONTRA: {diag}\n{gold_1r}"

            # Enforce <= MAX_TOTAL_TOKENS on Qwen3/Qwen3.5 tokenizers (trim R1 early steps if ever needed)
            for tok in (tok_q3, tok_q35):
                if tok is not None and _prompt_len_tokens(tok, msgs_m2, gold_2r) > MAX_TOTAL_TOKENS:
                    r1_lines = r1_draft.splitlines()
                    compact_r1 = "\n".join([r1_lines[0]] + r1_lines[-3:]) if len(r1_lines) > 4 else r1_draft
                    if verify_soundness(task["prompt"], compact_r1, task, native=True)["severity"] == "hard":
                        r1_draft = compact_r1
                        r1_prefix = f"{r1_draft}\nCHECK:"
                        gold_2r = f"{r1_prefix} CONTRA: {diag}\n{gold_1r}"

            rec["halting_mode"] = "2round_backtrack"
            rec["gold_trace_2r"] = gold_2r
            rec["target_sft"] = gold_2r
            rec["sft_unmask_char_start"] = len(r1_prefix)
            rec["r1_ans"] = r1_ans
            rec["r1_diag"] = diag
            rec["r1_changed_ans"] = not _answers_equal(r1_ans, str(task["gold"]), task.get("answer_type", "int"))
        else:
            rec["halting_mode"] = "1round"
            rec["gold_trace_2r"] = None
            rec["target_sft"] = gold_1r
            rec["sft_unmask_char_start"] = 0

        # Add held-out corrupted R1 prefixes on stratified 100 rlvr_val items for Kill-1 calibration
        if task["id"] in val_corrupt_ids:
            for _attempt in range(8):
                cand_r1, cand_ans, cand_diag = perturb_round1(task, rng)
                if verify_soundness(task["prompt"], cand_r1, task, native=True)["severity"] == "hard":
                    rec["corrupted_r1_prefix"] = f"{cand_r1}\nCHECK:"
                    rec["corrupted_r1_diag"] = cand_diag
                    break

        out_rows.append(rec)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_2r = sum(1 for r in out_rows if r["halting_mode"] == "2round_backtrack")
    n_val_c = sum(1 for r in out_rows if r.get("corrupted_r1_prefix"))
    print(
        f"Built {len(out_rows)} halting tasks -> {out_path} in {time.time() - t0:.1f}s "
        f"(2round={n_2r}, 1round={len(out_rows) - n_2r}, val_corrupted_prefixes={n_val_c})",
        flush=True,
    )
    return out_rows


def check_halting_dataset(
    path: str = DEFAULT_OUT,
    qwen3_tok_path: str = DEFAULT_QWEN3_TOK,
    qwen35_tok_path: str = DEFAULT_QWEN35_TOK,
) -> None:
    """Assert 100% of HALTING_IMPL_PLAN §2.3 invariants and print per-family report."""
    if not os.path.exists(path):
        raise SystemExit(f"Dataset not found: {path}. Run `python build_halting_tasks.py` first.")

    t0 = time.time()
    tasks = [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()]
    fps = _augmented_fingerprints()

    tok_q3 = _load_tokenizer_if_available(qwen3_tok_path)
    if tok_q3 is None:
        raise RuntimeError(f"Qwen3 tokenizer required for --check not found at {qwen3_tok_path}")
    tok_q35 = _load_tokenizer_if_available(qwen35_tok_path)

    split_counts = collections.Counter(t["split"] for t in tasks)
    fam_stats: dict[str, dict] = collections.defaultdict(lambda: {
        "n": 0, "n_2r": 0, "contam": 0,
        "g1_pass": 0, "g1_gf": 0,
        "r1_hard": 0, "r1_changed": 0,
        "r2_pass": 0, "r2_gf": 0,
        "unmask_ok": 0, "len_q3_ok": 0, "len_q35_ok": 0,
        "max_tok_q3": 0, "max_tok_q35": 0,
    })
    failures: list[dict] = []

    for task in tasks:
        fam = task["family"]
        st = fam_stats[fam]
        st["n"] += 1

        cont = is_contaminated(task["prompt"], fps)
        if cont:
            st["contam"] += 1
            failures.append({"id": task["id"], "err": "contaminated"})

        # 1. Verify gold_trace_1r
        g1 = task["gold_trace_1r"]
        s1 = score_native(task["prompt"], g1, task)
        v1 = verify_soundness(task["prompt"], g1, task, native=True)
        g1_score_ok = s1["reward"] >= 0.95 and s1["process_score"] == 1.0 and s1["hallucination_penalty"] == 0.0 and s1["ans_correct"]
        g1_gf_ok = v1["severity"] == "pass"
        st["g1_pass"] += int(g1_score_ok)
        st["g1_gf"] += int(g1_gf_ok)
        if not (g1_score_ok and g1_gf_ok):
            failures.append({"id": task["id"], "err": f"1r_fail reward={s1['reward']} proc={s1['process_score']} sev={v1['severity']} diag={v1['diag']}"})

        # 2. Verify SCoRe unmask offset + 2-round R1/R2 invariants
        target_sft = task["target_sft"]
        u_start = int(task["sft_unmask_char_start"])
        if task["halting_mode"] == "2round_backtrack":
            st["n_2r"] += 1
            g2 = task["gold_trace_2r"]
            if target_sft != g2:
                failures.append({"id": task["id"], "err": "target_sft != gold_trace_2r"})
            r1, diag, r2 = _split_2r_trace(g2)
            v_r1 = verify_soundness(task["prompt"], r1, task, native=True)
            r1_hard_ok = v_r1["severity"] == "hard"
            st["r1_hard"] += int(r1_hard_ok)
            if not r1_hard_ok:
                failures.append({"id": task["id"], "err": f"r1_not_hard sev={v_r1['severity']} diag={v_r1['diag']}"})

            r1_changed = not _answers_equal(v_r1["pred_sym"], str(task["gold"]), task.get("answer_type", "int"))
            st["r1_changed"] += int(r1_changed)

            s2 = score_native(task["prompt"], r2, task)
            v2 = verify_soundness(task["prompt"], r2, task, native=True)
            r2_score_ok = s2["reward"] >= 0.95 and s2["process_score"] == 1.0 and s2["hallucination_penalty"] == 0.0 and s2["ans_correct"]
            r2_gf_ok = v2["severity"] == "pass"
            st["r2_pass"] += int(r2_score_ok)
            st["r2_gf"] += int(r2_gf_ok)
            if not (r2_score_ok and r2_gf_ok):
                failures.append({"id": task["id"], "err": f"r2_fail reward={s2['reward']} proc={s2['process_score']} sev={v2['severity']}"})

            unmask_ok = target_sft[:u_start].endswith("\nCHECK:") and target_sft[u_start:].startswith(" CONTRA:")
            st["unmask_ok"] += int(unmask_ok)
            if not unmask_ok:
                failures.append({"id": task["id"], "err": f"bad_unmask_offset u={u_start}"})
        else:
            unmask_ok = (u_start == 0 and target_sft == g1)
            st["unmask_ok"] += int(unmask_ok)
            if not unmask_ok:
                failures.append({"id": task["id"], "err": "bad_1r_unmask"})

        # Check val corrupted prefix if present
        if task.get("corrupted_r1_prefix"):
            c_r1 = task["corrupted_r1_prefix"]
            if c_r1.endswith("\nCHECK:"):
                c_r1 = c_r1[:-len("\nCHECK:")]
            vc = verify_soundness(task["prompt"], c_r1, task, native=True)
            if vc["severity"] != "hard":
                failures.append({"id": task["id"], "err": f"val_corrupt_not_hard sev={vc['severity']}"})

        # 3. Verify token lengths <= 1536 on Qwen3 (+ Qwen3.5 if present)
        n_q3 = _prompt_len_tokens(tok_q3, task["messages_mode2"], target_sft)
        st["max_tok_q3"] = max(st["max_tok_q3"], n_q3)
        if n_q3 <= MAX_TOTAL_TOKENS:
            st["len_q3_ok"] += 1
        else:
            failures.append({"id": task["id"], "err": f"qwen3_len={n_q3} > {MAX_TOTAL_TOKENS}"})

        if tok_q35 is not None:
            n_q35 = _prompt_len_tokens(tok_q35, task["messages_mode2"], target_sft)
            st["max_tok_q35"] = max(st["max_tok_q35"], n_q35)
            if n_q35 <= MAX_TOTAL_TOKENS:
                st["len_q35_ok"] += 1
            else:
                failures.append({"id": task["id"], "err": f"qwen35_len={n_q35} > {MAX_TOTAL_TOKENS}"})

    # Print comprehensive per-family report
    print(f"\n=== HALTING DATASET CHECK: {path} ({len(tasks)} tasks, {time.time() - t0:.1f}s) ===", flush=True)
    print(f"Splits: coldstart={split_counts['coldstart']} / rlvr_train={split_counts['rlvr_train']} / rlvr_val={split_counts['rlvr_val']}", flush=True)
    hdr = (
        f"{'Family':12s} {'N':>4s} {'2R':>4s} {'cont':>4s} {'1R_ok':>7s} {'1R_gf':>7s} "
        f"{'R1_hrd':>7s} {'R1_chg':>7s} {'R2_ok':>7s} {'R2_gf':>7s} {'Q3<=1536':>9s} {'Q3max':>6s}"
    )
    if tok_q35 is not None:
        hdr += f" {'Q35<=1536':>10s} {'Q35max':>6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    tot_n = tot_2r = tot_cont = tot_g1 = tot_g1gf = 0
    tot_r1h = tot_r1c = tot_r2 = tot_r2gf = tot_u = tot_q3 = tot_q35 = 0
    max_q3 = max_q35 = 0

    for fam in sorted(fam_stats):
        st = fam_stats[fam]
        n, n2 = st["n"], max(1, st["n_2r"])
        tot_n += n; tot_2r += st["n_2r"]; tot_cont += st["contam"]
        tot_g1 += st["g1_pass"]; tot_g1gf += st["g1_gf"]
        tot_r1h += st["r1_hard"]; tot_r1c += st["r1_changed"]
        tot_r2 += st["r2_pass"]; tot_r2gf += st["r2_gf"]
        tot_u += st["unmask_ok"]; tot_q3 += st["len_q3_ok"]; tot_q35 += st["len_q35_ok"]
        max_q3 = max(max_q3, st["max_tok_q3"]); max_q35 = max(max_q35, st["max_tok_q35"])

        row_s = (
            f"{fam:12s} {n:4d} {st['n_2r']:4d} {st['contam']:4d} "
            f"{100*st['g1_pass']/n:6.1f}% {100*st['g1_gf']/n:6.1f}% "
            f"{100*st['r1_hard']/n2:6.1f}% {100*st['r1_changed']/n2:6.1f}% "
            f"{100*st['r2_pass']/n2:6.1f}% {100*st['r2_gf']/n2:6.1f}% "
            f"{100*st['len_q3_ok']/n:8.1f}% {st['max_tok_q3']:6d}"
        )
        if tok_q35 is not None:
            row_s += f" {100*st['len_q35_ok']/n:9.1f}% {st['max_tok_q35']:6d}"
        print(row_s, flush=True)

    print("-" * len(hdr), flush=True)
    n2_all = max(1, tot_2r)
    tot_row = (
        f"{'TOTAL':12s} {tot_n:4d} {tot_2r:4d} {tot_cont:4d} "
        f"{100*tot_g1/tot_n:6.1f}% {100*tot_g1gf/tot_n:6.1f}% "
        f"{100*tot_r1h/n2_all:6.1f}% {100*tot_r1c/n2_all:6.1f}% "
        f"{100*tot_r2/n2_all:6.1f}% {100*tot_r2gf/n2_all:6.1f}% "
        f"{100*tot_q3/tot_n:8.1f}% {max_q3:6d}"
    )
    if tok_q35 is not None:
        tot_row += f" {100*tot_q35/tot_n:9.1f}% {max_q35:6d}"
    print(tot_row, flush=True)

    # Strict assertions
    assert split_counts["coldstart"] == 300 and split_counts["rlvr_train"] == 1900 and split_counts["rlvr_val"] == 200, split_counts
    assert tot_cont == 0, f"Contaminated prompts: {tot_cont}"
    assert tot_g1 == tot_n and tot_g1gf == tot_n, f"1R failures: score={tot_g1}/{tot_n}, gf={tot_g1gf}/{tot_n}"
    assert tot_r1h == tot_2r, f"R1 not hard: {tot_r1h}/{tot_2r}"
    r1_chg_rate = tot_r1c / n2_all
    assert r1_chg_rate >= 0.70, f"R1->R2 answer change rate {r1_chg_rate:.3f} < 0.70"
    assert tot_r2 == tot_2r and tot_r2gf == tot_2r, f"R2 failures: score={tot_r2}/{tot_2r}, gf={tot_r2gf}/{tot_2r}"
    assert tot_u == tot_n, f"Unmask offset failures: {tot_u}/{tot_n}"
    assert tot_q3 == tot_n, f"Qwen3 > {MAX_TOTAL_TOKENS} tokens: {tot_n - tot_q3}"
    if tok_q35 is not None:
        assert tot_q35 == tot_n, f"Qwen3.5 > {MAX_TOTAL_TOKENS} tokens: {tot_n - tot_q35}"
    if failures:
        print(f"\nFAILURES ({len(failures)}):", flush=True)
        for fl in failures[:15]:
            print(" ", fl, flush=True)
        raise SystemExit(1)

    n_val_corrupt = sum(1 for t in tasks if t.get("corrupted_r1_prefix"))
    print(
        f"\nALL HALTING CHECKS PASSED! (0 contaminated, 100% 1R pass, 100% R1 hard, "
        f"{100*r1_chg_rate:.1f}% R1->R2 ans flip, 100% R2 pass, 100% <=1536 tok [Q3 max={max_q3}"
        + (f", Q3.5 max={max_q35}" if tok_q35 is not None else "")
        + f"], val_corrupted={n_val_corrupt})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_path", default=DEFAULT_IN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--backtrack-frac", type=float, default=0.35)
    ap.add_argument("--val-corrupt-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=202611)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check_halting_dataset(args.out)
    else:
        build_halting_dataset(
            in_path=args.in_path,
            out_path=args.out,
            backtrack_frac=args.backtrack_frac,
            val_corrupt_n=args.val_corrupt_n,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
