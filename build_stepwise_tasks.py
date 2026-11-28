"""Step-by-step verifiable symbolic RLVR dataset generator (v2).

Builds ``data/rlvr_tasks_v2.jsonl`` (2,400 tasks across 6 families, 400/family):
  - logic       (400): UNCHANGED — imported directly from ``build_rlvr_tasks.py``
  - arithmetic  (400): UNCHANGED — imported directly from ``build_rlvr_tasks.py``
  - set         (400): UNCHANGED — imported directly from ``build_rlvr_tasks.py``
  - graph       (400): UPGRADED with faithful step-by-step frontier search traces:
                       * graph_shortest_path: BFS layer-by-layer discovery
                       * graph_weighted_path: Dijkstra accumulated-cost relaxation
                         showing why cheapest != fewest hops
                       * graph_topo_pos: Kahn indegree-0 peeling citing prerequisites
  - ordering    (400): UPGRADED with Z3-verified constraint-propagation steps
                       (anchor -> adj/between/above propagation -> elimination ->
                       unique total order) instead of 4-line teleportation
  - disjunctive (400): NEW family (subfamily ``disjunctive_case``) exercising
                       SPLIT:/CASE:/OR/CONTRA over constructive dilemma (pos/neg
                       yesno & MC), case elimination via negation, and
                       propositional disjunctive syllogism (medium/hard/extreme)

Every generated gold trace is self-verified with ``reward_symbolic.score_completion``
(requiring reward >= 0.95, process_score == 1.0, hallucination_penalty == 0,
ans_correct == True), checked for native ASCII round-trip equivalence, and
guarded against benchmark contamination (BBH/MATH/MMLU-Pro/HumanEval/ARC/GSM8K/
LogiQA).

Usage:
    python build_stepwise_tasks.py             # generate data/rlvr_tasks_v2.jsonl
    python build_stepwise_tasks.py --check     # grade all golds + print report
"""
from __future__ import annotations

import argparse
import collections
import heapq
import json
import os
import random
import sys
import time
from collections import deque

import z3

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from build_mode1_traces import is_contaminated, norm
from build_rlvr_tasks import (
    DATA_DIR,
    SYS_MODE1,
    SYS_MODE2,
    _GRAPH_PREFIXES,
    _ORDERING_DOMAINS,
    _TOPO_POOLS,
    _augmented_fingerprints,
    _bfs_shortest,
    _clue_to_nl,
    _dijkstra,
    _nonce_term,
    _pick_difficulty,
    _trace_budgets,
    _z3_unique_order,
    gen_arith_composite,
    gen_arith_modular,
    gen_arith_pipeline,
    gen_arith_state_trace,
    gen_logic_binary,
    gen_logic_mc_deep,
    gen_logic_negation,
    gen_set_multi_op_card,
    gen_set_relation,
)
from eval.symbolic import entails
from metatoken_dict import TOK, t
from native_symbolic import to_ascii, to_meta
from reward_symbolic import (
    _z3_disjunctive_branch_contra,
    _z3_disjunctive_entails,
    _z3_disjunctive_solver,
    score_completion,
)


# --------------------------------------------------------------------------- #
# Helper: formatting small integer sets & Z3-entailed ordering deduction
# --------------------------------------------------------------------------- #
def _fmt_int_set(vals: set[int] | list[int]) -> str:
    return "{" + ", ".join(str(x) for x in sorted(vals)) + "}"


def _propagate_local_ac(
    dom: dict[str, set[int]],
    constraints: list[dict],
    n: int,
) -> bool:
    """Fast local arc-consistency check; returns False if a contradiction is reached."""
    changed = True
    while changed:
        changed = False
        # Assign singletons and enforce AllDifferent
        used_singletons: dict[int, str] = {}
        for e, d in dom.items():
            if not d:
                return False
            if len(d) == 1:
                v = next(iter(d))
                if v in used_singletons:
                    return False
                used_singletons[v] = e
        for v, owner in used_singletons.items():
            for e, d in dom.items():
                if e != owner and v in d:
                    d.discard(v)
                    if not d:
                        return False
                    changed = True

        for c in constraints:
            k = c["type"]
            if k == "pos":
                a, p = c["a"], int(c["pos"])
                if p not in dom[a]:
                    return False
                if len(dom[a]) > 1:
                    dom[a] = {p}
                    changed = True
            elif k == "not_pos":
                a, p = c["a"], int(c["pos"])
                if p in dom[a]:
                    dom[a].discard(p)
                    if not dom[a]:
                        return False
                    changed = True
            elif k == "not_extreme":
                a = c["a"]
                before = len(dom[a])
                dom[a] -= {1, n}
                if not dom[a]:
                    return False
                if len(dom[a]) < before:
                    changed = True
            elif k in ("adj_above", "between"):
                a, b = c["a"], c["b"]
                d_off = 1 if k == "adj_above" else int(c["gap"]) + 1
                na = {p for p in dom[a] if (p + d_off) in dom[b]}
                nb = {p for p in dom[b] if (p - d_off) in dom[a]}
                if not na or not nb:
                    return False
                if len(na) < len(dom[a]):
                    dom[a] = na
                    changed = True
                if len(nb) < len(dom[b]):
                    dom[b] = nb
                    changed = True
            elif k == "above":
                a, b = c["a"], c["b"]
                max_b = max(dom[b])
                min_a = min(dom[a])
                na = {p for p in dom[a] if p < max_b}
                nb = {p for p in dom[b] if p > min_a}
                if not na or not nb:
                    return False
                if len(na) < len(dom[a]):
                    dom[a] = na
                    changed = True
                if len(nb) < len(dom[b]):
                    dom[b] = nb
                    changed = True
    return True


def _deduce_ordering_steps(
    order: list[str],
    constraints: list[dict],
) -> list[str] | None:
    """Produce a faithful, Z3-entailed constraint-propagation trace solving ``order``.

    Every emitted STEP: is checked against a Z3 solver holding the prompt
    constraints so zero hallucinated relations can ever be produced.
    """
    n = len(order)
    zpos = {e: z3.Int(f"op_{i}") for i, e in enumerate(order)}
    base_s = z3.Solver()
    for e in order:
        base_s.add(zpos[e] >= 1, zpos[e] <= n)
    base_s.add(z3.Distinct([zpos[e] for e in order]))
    for c in constraints:
        k = c["type"]
        if k == "above":
            base_s.add(zpos[c["a"]] < zpos[c["b"]])
        elif k == "adj_above":
            base_s.add(zpos[c["a"]] + 1 == zpos[c["b"]])
        elif k == "pos":
            base_s.add(zpos[c["a"]] == int(c["pos"]))
        elif k == "not_pos":
            base_s.add(zpos[c["a"]] != int(c["pos"]))
        elif k == "not_extreme":
            base_s.add(zpos[c["a"]] != 1, zpos[c["a"]] != n)
        elif k == "between":
            base_s.add(zpos[c["b"]] - zpos[c["a"]] == int(c["gap"]) + 1)

    def z3_entails_expr(expr) -> bool:
        base_s.push()
        base_s.add(z3.Not(expr))
        ok = base_s.check() == z3.unsat
        base_s.pop()
        return ok

    dom: dict[str, set[int]] = {e: set(range(1, n + 1)) for e in order}
    fixed: dict[str, int] = {}
    lines: list[str] = []

    def fix_entity(ent: str, val: int) -> bool:
        if not z3_entails_expr(zpos[ent] == val):
            return False
        fixed[ent] = val
        dom[ent] = {val}
        for other in order:
            if other != ent:
                dom[other].discard(val)
        return True

    # 1. Seed GIVEN: anchors from `pos` clues
    pos_anchors = [c for c in constraints if c["type"] == "pos"]
    anchor_parts = []
    for c in pos_anchors:
        a, p = c["a"], int(c["pos"])
        if not fix_entity(a, p):
            return None
        anchor_parts.append(f"{a} {t('eq')} {p}")
    if anchor_parts:
        lines.append(f"{t('given')} ranks 1..{n} {t('sep')} " + f" {t('sep')} ".join(anchor_parts))
    else:
        lines.append(f"{t('given')} ranks 1..{n}")

    # Deterministic propagation loop until all n entities are placed
    max_iters = n * n + 20
    for _ in range(max_iters):
        if len(fixed) == n:
            break

        progressed = False

        # Rule A: Exact-offset propagation from an already-fixed anchor (adj_above / between)
        for c in constraints:
            if c["type"] not in ("adj_above", "between"):
                continue
            a, b = c["a"], c["b"]
            d_off = 1 if c["type"] == "adj_above" else int(c["gap"]) + 1
            if a in fixed and b not in fixed:
                pb = fixed[a] + d_off
                if fix_entity(b, pb):
                    lines.append(
                        f"{t('step')} {b} {t('eq')} {pb} {t('because')} "
                        f"{a} {t('eq')} {fixed[a]} {t('and')} {b} {t('eq')} {a} {t('add')} {d_off}"
                    )
                    progressed = True
                    break
            elif b in fixed and a not in fixed:
                pa = fixed[b] - d_off
                if fix_entity(a, pa):
                    lines.append(
                        f"{t('step')} {a} {t('eq')} {pa} {t('because')} "
                        f"{b} {t('eq')} {fixed[b]} {t('and')} {a} {t('eq')} {b} {t('sub')} {d_off}"
                    )
                    progressed = True
                    break
        if progressed:
            continue

        # Rule B1: Direct fix via `not_extreme` collapsing an unfixed domain to singleton
        for c in constraints:
            if c["type"] != "not_extreme":
                continue
            a = c["a"]
            if a in fixed:
                continue
            cand = dom[a] - {1, n}
            if len(cand) == 1:
                pa = next(iter(cand))
                old_s = _fmt_int_set(dom[a])
                if fix_entity(a, pa):
                    lines.append(
                        f"{t('step')} {a} {t('eq')} {pa} {t('because')} "
                        f"{a} {t('notin')} {{1, {n}}} {t('and')} {a} {t('in')} {old_s}"
                    )
                    progressed = True
                    break
        if progressed:
            continue

        # Rule B2: Direct fix via `above` (`a > b`, i.e., pos(a) < pos(b))
        for c in constraints:
            if c["type"] != "above":
                continue
            a, b = c["a"], c["b"]
            if a not in fixed and dom[b]:
                cand = {p for p in dom[a] if p < max(dom[b])}
                if len(cand) == 1:
                    pa = next(iter(cand))
                    old_s = _fmt_int_set(dom[a])
                    if fix_entity(a, pa):
                        if b in fixed:
                            cite = f"{a} {t('gt')} {b} {t('and')} {b} {t('eq')} {fixed[b]}"
                        else:
                            cite = f"{a} {t('gt')} {b} {t('and')} {a} {t('in')} {old_s}"
                        lines.append(f"{t('step')} {a} {t('eq')} {pa} {t('because')} {cite}")
                        progressed = True
                        break
            if b not in fixed and dom[a]:
                cand = {p for p in dom[b] if p > min(dom[a])}
                if len(cand) == 1:
                    pb = next(iter(cand))
                    old_s = _fmt_int_set(dom[b])
                    if fix_entity(b, pb):
                        if a in fixed:
                            cite = f"{a} {t('gt')} {b} {t('and')} {a} {t('eq')} {fixed[a]}"
                        else:
                            cite = f"{a} {t('gt')} {b} {t('and')} {b} {t('in')} {old_s}"
                        lines.append(f"{t('step')} {b} {t('eq')} {pb} {t('because')} {cite}")
                        progressed = True
                        break
        if progressed:
            continue

        # Rule B3: Direct fix via unfixed offset pair (`adj_above` / `between`)
        for c in constraints:
            if c["type"] not in ("adj_above", "between"):
                continue
            a, b = c["a"], c["b"]
            d_off = 1 if c["type"] == "adj_above" else int(c["gap"]) + 1
            if a not in fixed:
                cand_a = {p for p in dom[a] if (p + d_off) in dom[b]}
                if len(cand_a) == 1:
                    pa = next(iter(cand_a))
                    old_s = _fmt_int_set(dom[a])
                    if fix_entity(a, pa):
                        lines.append(
                            f"{t('step')} {a} {t('eq')} {pa} {t('because')} "
                            f"{b} {t('eq')} {a} {t('add')} {d_off} {t('and')} {a} {t('in')} {old_s}"
                        )
                        progressed = True
                        break
            if b not in fixed:
                cand_b = {p for p in dom[b] if (p - d_off) in dom[a]}
                if len(cand_b) == 1:
                    pb = next(iter(cand_b))
                    old_s = _fmt_int_set(dom[b])
                    if fix_entity(b, pb):
                        lines.append(
                            f"{t('step')} {b} {t('eq')} {pb} {t('because')} "
                            f"{b} {t('eq')} {a} {t('add')} {d_off} {t('and')} {b} {t('in')} {old_s}"
                        )
                        progressed = True
                        break
        if progressed:
            continue

        # Rule B4: Naked single (after fixed slots eliminated)
        for e in order:
            if e not in fixed and len(dom[e]) == 1:
                pe = next(iter(dom[e]))
                if fix_entity(e, pe):
                    tag = "last_slot" if len(fixed) == n else "open_slot"
                    lines.append(f"{t('step')} {e} {t('eq')} {pe} {t('because')} {tag} {t('eq')} {pe}")
                    progressed = True
                    break
        if progressed:
            continue

        # Rule B5: Hidden single (only one unfixed entity can occupy rank p)
        unfixed = [e for e in order if e not in fixed]
        open_ranks = sorted(set(range(1, n + 1)) - set(fixed.values()))
        for p in open_ranks:
            holders = [e for e in unfixed if p in dom[e]]
            if len(holders) == 1:
                e = holders[0]
                if fix_entity(e, p):
                    lines.append(f"{t('step')} {e} {t('eq')} {p} {t('because')} uniq_slot {t('eq')} {p}")
                    progressed = True
                    break
        if progressed:
            continue

        # Rule C: Most-informative single domain narrowing (strictly reduces |dom[e]|)
        # Tuple: (new_size, -reduction, ent, new_dom, step_line, z3_formula)
        best_narrow = None

        for c in constraints:
            k = c["type"]
            if k == "not_extreme":
                a = c["a"]
                if a not in fixed and (1 in dom[a] or n in dom[a]):
                    nd = dom[a] - {1, n}
                    if nd and len(nd) < len(dom[a]):
                        cand = (
                            len(nd), -(len(dom[a]) - len(nd)), a, nd,
                            f"{t('step')} {a} {t('notin')} {{1, {n}}}",
                            z3.And(zpos[a] != 1, zpos[a] != n),
                        )
                        if best_narrow is None or cand[:2] < best_narrow[:2]:
                            best_narrow = cand
            elif k in ("adj_above", "between"):
                a, b = c["a"], c["b"]
                d_off = 1 if k == "adj_above" else int(c["gap"]) + 1
                if a not in fixed:
                    na = {p for p in dom[a] if (p + d_off) in dom[b]}
                    if na and len(na) < len(dom[a]):
                        cand = (
                            len(na), -(len(dom[a]) - len(na)), a, na,
                            f"{t('step')} {a} {t('in')} {_fmt_int_set(na)} {t('because')} "
                            f"{b} {t('eq')} {a} {t('add')} {d_off}",
                            z3.Or([zpos[a] == p for p in sorted(na)]),
                        )
                        if best_narrow is None or cand[:2] < best_narrow[:2]:
                            best_narrow = cand
                if b not in fixed:
                    nb = {p for p in dom[b] if (p - d_off) in dom[a]}
                    if nb and len(nb) < len(dom[b]):
                        cand = (
                            len(nb), -(len(dom[b]) - len(nb)), b, nb,
                            f"{t('step')} {b} {t('in')} {_fmt_int_set(nb)} {t('because')} "
                            f"{b} {t('eq')} {a} {t('add')} {d_off}",
                            z3.Or([zpos[b] == p for p in sorted(nb)]),
                        )
                        if best_narrow is None or cand[:2] < best_narrow[:2]:
                            best_narrow = cand
            elif k == "above":
                a, b = c["a"], c["b"]
                if a not in fixed and dom[b]:
                    na = {p for p in dom[a] if p < max(dom[b])}
                    if na and len(na) < len(dom[a]):
                        cand = (
                            len(na), -(len(dom[a]) - len(na)), a, na,
                            f"{t('step')} {a} {t('in')} {_fmt_int_set(na)} {t('because')} {a} {t('gt')} {b}",
                            z3.Or([zpos[a] == p for p in sorted(na)]),
                        )
                        if best_narrow is None or cand[:2] < best_narrow[:2]:
                            best_narrow = cand
                if b not in fixed and dom[a]:
                    nb = {p for p in dom[b] if p > min(dom[a])}
                    if nb and len(nb) < len(dom[b]):
                        cand = (
                            len(nb), -(len(dom[b]) - len(nb)), b, nb,
                            f"{t('step')} {b} {t('in')} {_fmt_int_set(nb)} {t('because')} {a} {t('gt')} {b}",
                            z3.Or([zpos[b] == p for p in sorted(nb)]),
                        )
                        if best_narrow is None or cand[:2] < best_narrow[:2]:
                            best_narrow = cand

        # Hall pair elimination (two unfixed entities sharing a 2-slot domain)
        if best_narrow is None:
            pair_map: dict[frozenset[int], list[str]] = {}
            for e in unfixed:
                if len(dom[e]) == 2:
                    pair_map.setdefault(frozenset(dom[e]), []).append(e)
            for pset, ents in pair_map.items():
                if len(ents) == 2:
                    e1, e2 = ents[0], ents[1]
                    ps_s = _fmt_int_set(set(pset))
                    for e3 in unfixed:
                        if e3 not in (e1, e2) and (dom[e3] & pset):
                            nd = dom[e3] - pset
                            if nd:
                                best_narrow = (
                                    len(nd), -(len(dom[e3]) - len(nd)), e3, nd,
                                    f"{t('step')} {e3} {t('notin')} {ps_s} {t('because')} "
                                    f"{e1} {t('in')} {ps_s} {t('and')} {e2} {t('in')} {ps_s}",
                                    z3.And([zpos[e3] != p for p in sorted(pset)]),
                                )
                                break
                    if best_narrow is not None:
                        break

        if best_narrow is not None:
            _, _, ent, nd, step_line, z3_f = best_narrow
            if not z3_entails_expr(z3_f):
                return None
            dom[ent] = nd
            lines.append(step_line)
            continue

        # Rule D: Proof by contradiction on smallest-domain unfixed entity
        unfixed_sorted = sorted(unfixed, key=lambda e: (len(dom[e]), e))
        eliminated = False
        for e in unfixed_sorted:
            # First look for a candidate refuted by direct 1-level AC propagation
            for p_try in sorted(dom[e]):
                dom_copy = {k: set(v) for k, v in dom.items()}
                dom_copy[e] = {p_try}
                if not _propagate_local_ac(dom_copy, constraints, n):
                    if not z3_entails_expr(zpos[e] != p_try):
                        return None
                    dom[e].discard(p_try)
                    lines.append(
                        f"{t('step')} {e} {t('neq')} {p_try} {t('because')} "
                        f"{t('assume')} {e} {t('eq')} {p_try} {t('therefore')} {t('contra')}"
                    )
                    eliminated = True
                    break
            if eliminated:
                break
        if eliminated:
            continue

        # Fallback (multi-level Z3 refutation when 1-level AC isn't enough)
        for e in unfixed_sorted:
            for p_try in sorted(dom[e]):
                if z3_entails_expr(zpos[e] != p_try):
                    dom[e].discard(p_try)
                    lines.append(
                        f"{t('step')} {e} {t('neq')} {p_try} {t('because')} "
                        f"{t('assume')} {e} {t('eq')} {p_try} {t('therefore')} {t('contra')}"
                    )
                    eliminated = True
                    break
            if eliminated:
                break
        if not eliminated:
            return None

    if len(fixed) != n:
        return None
    derived_order = sorted(order, key=lambda e: fixed[e])
    if derived_order != order:
        return None
    return lines


# --------------------------------------------------------------------------- #
# Upgraded Family 5: Step-by-step Ordering / Constraint Deduction
# --------------------------------------------------------------------------- #
def gen_ordering_rank_stepwise(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    n = {"medium": 6, "hard": 7, "extreme": 8}[difficulty]
    dom = _ORDERING_DOMAINS[idx % len(_ORDERING_DOMAINS)]
    order = rng.sample(dom["pool"], n)  # order[0] = rank 1 (highest)

    constraints: list[dict] = []
    anchor_idx = rng.choice([0, n - 1, rng.randint(1, n - 2)])
    constraints.append({"type": "pos", "a": order[anchor_idx], "pos": anchor_idx + 1})

    used_pairs: set[tuple[int, int]] = set()
    for _ in range(2):
        gap = rng.choice([1, 2])
        i = rng.randint(0, n - gap - 2)
        j = i + gap + 1
        if (i, j) not in used_pairs:
            constraints.append({"type": "between", "a": order[i], "b": order[j], "gap": gap})
            used_pairs.add((i, j))

    adj_spots = rng.sample(range(n - 1), rng.randint(1, 2))
    for i in adj_spots:
        if (i, i + 1) not in used_pairs:
            constraints.append({"type": "adj_above", "a": order[i], "b": order[i + 1]})
            used_pairs.add((i, i + 1))

    mid_i = rng.randint(1, n - 2)
    constraints.append({"type": "not_extreme", "a": order[mid_i]})

    cand_edges = [(i, i + 1) for i in range(n - 1)]
    rng.shuffle(cand_edges)
    for _ in range(2):
        i, j = sorted(rng.sample(range(n), 2))
        if j - i >= 2 and (i, j) not in used_pairs:
            constraints.append({"type": "above", "a": order[i], "b": order[j]})
            used_pairs.add((i, j))

    for i, j in cand_edges:
        if _z3_unique_order(order, constraints, order):
            break
        if (i, j) not in used_pairs:
            constraints.append({"type": "above", "a": order[i], "b": order[j]})
            used_pairs.add((i, j))

    if not _z3_unique_order(order, constraints, order):
        return None

    ask_pool = [p for p in range(1, n + 1) if p != anchor_idx + 1]
    pos = rng.choice(ask_pool)
    target = order[pos - 1]
    others = rng.sample([e for e in order if e != target], 4)
    options = [target] + others
    rng.shuffle(options)
    gold_letter = "ABCDE"[options.index(target)]

    disp_entities = order[:]
    rng.shuffle(disp_entities)
    rng.shuffle(constraints)

    step_lines = _deduce_ordering_steps(order, constraints)
    if not step_lines or len(step_lines) < 3:
        return None

    clue_str = " ".join(_clue_to_nl(c, dom, n) for c in constraints)
    opt_str = "\n".join(f"{L}. {o}" for L, o in zip("ABCDE", options))
    prompt = (
        f"Researchers ranked {n} {dom['noun_pl']} ({', '.join(disp_entities)}) with no ties "
        f"from position 1 ({dom['scale_hi']}) to position {n} ({dom['scale_lo']}). "
        f"{clue_str}\n"
        f"Which {dom['noun_sg']} ranks in position {pos}?\n"
        f"{opt_str}"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Propagate constraints step by step with {t('step')} ... {t('because')} ... to deduce each rank, "
        f"emit the full descending order with {t('chain')} E1 {t('gt')} E2 ... {t('end')}, "
        f"verify position {pos} with {t('check')}, and end with {t('therefore')} {t('ans')} (<letter>) {t('qed')} "
        f"and 'Answer: (<letter>)'."
    )
    chain_s = f" {t('gt')} ".join(order)
    gold_trace = (
        "\n".join(step_lines)
        + f"\n{t('step')} {t('chain')} {chain_s} {t('end')}\n"
        + f"{t('check')} pos {pos} {t('eq')} {target}\n"
        + f"{t('therefore')} {t('ans')} ({gold_letter}) {t('qed')}\n"
        + f"The {dom['noun_sg']} in position {pos} is {target}. Answer: ({gold_letter})"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-order-{idx}",
        "family": "ordering",
        "subfamily": "ordering_rank",
        "difficulty": difficulty,
        "answer_type": "choice",
        "valid_choices": "ABCDE",
        "gold": gold_letter,
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "entities": order,
            "constraints": constraints,
            "pos": pos,
            "target_entity": target,
            "options": options,
            "gold_order": order,
        },
    }


# --------------------------------------------------------------------------- #
# Upgraded Family 4: Step-by-step Graph Search (BFS / Dijkstra / Kahn Topo)
# --------------------------------------------------------------------------- #
def gen_graph_shortest_path_stepwise(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    n_nodes = {"medium": 8, "hard": 10, "extreme": 12}[difficulty]
    prefix = rng.choice(_GRAPH_PREFIXES)
    ids = rng.sample(range(1, 30), n_nodes)
    nodes = [f"{prefix}-{k}" for k in ids]
    src, dst = nodes[0], nodes[-1]
    mid = nodes[1:-1]
    rng.shuffle(mid)

    short_len = {"medium": 3, "hard": 4, "extreme": 5}[difficulty]
    long_len = min(len(mid) - (short_len - 1) + 1, short_len + rng.randint(1, 2))
    if short_len - 1 + long_len - 1 > len(mid):
        return None

    r1_mid = mid[: short_len - 1]
    r2_mid = mid[short_len - 1: short_len - 1 + long_len - 1]

    r1 = [src] + r1_mid + [dst]
    r2 = [src] + r2_mid + [dst]

    edge_set: set[tuple[str, str]] = set()
    for p in (r1, r2):
        for i in range(len(p) - 1):
            edge_set.add((p[i], p[i + 1]))

    all_nodes = list(nodes)
    for _ in range(n_nodes + 6):
        u, v = rng.sample(all_nodes, 2)
        if (u, v) in edge_set or u == dst:
            continue
        cand_edges = list(edge_set) + [(u, v)]
        sp = _bfs_shortest(cand_edges, src, dst)
        if sp is not None and len(sp) - 1 == short_len:
            edge_set.add((u, v))
            if len(edge_set) >= n_nodes + 6:
                break

    edges = list(edge_set)
    opt_path = _bfs_shortest(edges, src, dst)
    if opt_path is None or len(opt_path) - 1 != short_len:
        return None
    if not entails(edges, (src, dst)):
        return None

    rng.shuffle(edges)

    # Run faithful BFS layer-by-layer using prompt edge order to record real frontier edges
    adj: dict[str, list[str]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)

    dist = {src: 0}
    parent: dict[str, str | None] = {src: None}
    layer_edges: dict[int, list[tuple[str, str]]] = {}
    frontier = [src]
    found_dst = False
    for depth in range(1, short_len + 1):
        next_frontier = []
        disc: list[tuple[str, str]] = []
        for u in frontier:
            for v in adj.get(u, []):
                if v not in dist:
                    dist[v] = depth
                    parent[v] = u
                    disc.append((u, v))
                    next_frontier.append(v)
                    if v == dst:
                        found_dst = True
                        break
            if found_dst:
                break
        if disc:
            layer_edges[depth] = disc
        frontier = next_frontier
        if found_dst:
            break

    if dst not in dist or dist[dst] != short_len:
        return None

    # Reconstruct exact BFS tree path matching the emitted frontier steps
    bfs_path = []
    cur: str | None = dst
    while cur is not None:
        bfs_path.append(cur)
        cur = parent[cur]
    bfs_path.reverse()
    if len(bfs_path) - 1 != short_len:
        return None

    edge_str = ", ".join(f"{u} -> {v}" for u, v in edges)
    prompt = (
        f"Directed network links: {edge_str}. "
        f"What is the minimum number of directed hops required to route a packet from {src} to {dst}?"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Expand BFS hop layers step by step with {t('step')} d1 {t('assign')} ... citing real edges, "
        f"then {t('check')} the optimal route as {t('chain')} u0 {t('impl')} ... {t('end')}, "
        f"ending with {t('therefore')} {t('ans')} <hops> {t('qed')} and 'Answer: <hops>'."
    )

    trace_lines = [
        f"{t('given')} {t('graph')} {t('sep')} src {t('assign')} {src} {t('sep')} dst {t('assign')} {dst} {t('sep')} d0 {t('assign')} {src}"
    ]
    for depth in range(1, short_len + 1):
        disc = layer_edges.get(depth, [])
        if not disc:
            return None
        e_parts = f" {t('sep')} ".join(f"{u} {t('impl')} {v}" for u, v in disc)
        trace_lines.append(f"{t('step')} d{depth} {t('assign')} {e_parts}")

    opt_s = f" {t('impl')} ".join(bfs_path)
    trace_lines.append(
        f"{t('check')} best {t('assign')} {t('chain')} {opt_s} {t('end')} {t('sep')} hops {t('eq')} {short_len}"
    )
    trace_lines.append(f"{t('therefore')} {t('ans')} {short_len} {t('qed')}")
    trace_lines.append(f"The shortest path takes {short_len} directed hops. Answer: {short_len}")
    gold_trace = "\n".join(trace_lines)
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-graph-sp-{idx}",
        "family": "graph",
        "subfamily": "graph_shortest_path",
        "difficulty": difficulty,
        "answer_type": "int",
        "gold": str(short_len),
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "nodes": nodes,
            "edges": [list(e) for e in edges],
            "src": src,
            "dst": dst,
            "opt_hops": short_len,
        },
    }


def gen_graph_weighted_path_stepwise(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    n_nodes = {"medium": 6, "hard": 7, "extreme": 9}[difficulty]
    prefix = rng.choice(_GRAPH_PREFIXES)
    ids = rng.sample(range(1, 30), n_nodes)
    nodes = [f"{prefix}-{k}" for k in ids]
    src, dst = nodes[0], nodes[-1]

    w_map: dict[tuple[str, str], int] = {}
    # 2-hop expensive trap route: src -> trap_mid -> dst
    trap_mid = nodes[1]
    w_map[(src, trap_mid)] = rng.randint(24, 38)
    w_map[(trap_mid, dst)] = rng.randint(24, 38)
    trap_cost = w_map[(src, trap_mid)] + w_map[(trap_mid, dst)]

    # Cheaper multi-hop route (>= 3 hops) through nodes[2..k]
    cheap_nodes = [src] + nodes[2: min(n_nodes - 1, 5 if difficulty != "extreme" else 6)] + [dst]
    for i in range(len(cheap_nodes) - 1):
        w_map[(cheap_nodes[i], cheap_nodes[i + 1])] = rng.randint(6, 13)

    # Additional competing forward DAG edges
    for _ in range(n_nodes + 3):
        i, j = sorted(rng.sample(range(n_nodes), 2))
        if (nodes[i], nodes[j]) not in w_map:
            w_map[(nodes[i], nodes[j])] = rng.randint(10, 32)

    w_edges = [(u, v, w) for (u, v), w in w_map.items()]
    res = _dijkstra(w_edges, src, dst)
    if res is None:
        return None
    opt_cost, opt_path = res
    # Enforce cheapest != fewest hops: optimal path has >= 3 hops (strictly more than 2-hop trap)
    if len(opt_path) < 4 or opt_cost >= trap_cost:
        return None

    rng.shuffle(w_edges)

    # Faithful Dijkstra frontier relaxation trace
    adj: dict[str, list[tuple[str, int]]] = {}
    for u, v, w in w_edges:
        adj.setdefault(u, []).append((v, w))
    for u in adj:
        adj[u].sort(key=lambda x: (x[1], x[0]))

    dist: dict[str, int] = {src: 0}
    parent: dict[str, str | None] = {src: None}
    pq: list[tuple[int, str]] = [(0, src)]
    settled: set[str] = set()
    trap_edge_shown = False

    trace_lines = [
        f"{t('given')} {t('graph')} {t('sep')} src {t('assign')} {src} {t('sep')} dst {t('assign')} {dst} {t('sep')} dist {src} {t('eq')} 0"
    ]
    while pq:
        d, u = heapq.heappop(pq)
        if u in settled:
            continue
        settled.add(u)
        if u == dst:
            break
        for v, w in adj.get(u, []):
            nd = d + w
            if (u, v) == (trap_mid, dst):
                trap_edge_shown = True
            if v not in dist:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
                trace_lines.append(
                    f"{t('step')} {u} {t('impl')} {v} {t('sep')} dist {v} {t('assign')} {d} {t('add')} {w} {t('eq')} {nd}"
                )
            elif nd < dist[v]:
                old = dist[v]
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
                trace_lines.append(
                    f"{t('step')} {u} {t('impl')} {v} {t('sep')} dist {v} {t('assign')} {d} {t('add')} {w} {t('eq')} {nd} "
                    f"{t('sep')} {nd} {t('lt')} {old}"
                )
            elif v == dst and nd > dist[dst]:
                trace_lines.append(
                    f"{t('step')} {u} {t('impl')} {v} {t('sep')} alt {t('assign')} {d} {t('add')} {w} {t('eq')} {nd} "
                    f"{t('sep')} {nd} {t('gt')} {dist[dst]}"
                )

    # Explicitly show the 2-hop trap is dominated if dst settled before trap_mid was popped
    if not trap_edge_shown and trap_mid in dist:
        w_td = w_map[(trap_mid, dst)]
        nd_trap = dist[trap_mid] + w_td
        if nd_trap > opt_cost:
            trace_lines.append(
                f"{t('step')} {trap_mid} {t('impl')} {dst} {t('sep')} alt {t('assign')} "
                f"{dist[trap_mid]} {t('add')} {w_td} {t('eq')} {nd_trap} {t('sep')} {nd_trap} {t('gt')} {opt_cost}"
            )

    # Reconstruct exact Dijkstra path matching emitted relaxations
    dijk_path = []
    cur: str | None = dst
    while cur is not None:
        dijk_path.append(cur)
        cur = parent[cur]
    dijk_path.reverse()
    if len(dijk_path) < 4 or dist.get(dst) != opt_cost:
        return None

    edge_str = "; ".join(f"{u} -> {v} ({w} ms)" for u, v, w in w_edges)
    prompt = (
        f"In a directed microservice mesh, link latencies are: {edge_str}. "
        f"What is the minimum total latency (in ms) along a directed path from {src} to {dst}?"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Relax edges step by step with {t('step')} u {t('impl')} v {t('sep')} dist v {t('assign')} ... "
        f"to update tentative costs and discard dominated paths, then {t('check')} the minimum-cost route "
        f"with {t('chain')} ... {t('impl')} ... {t('end')} and sum its weights, ending with "
        f"{t('therefore')} {t('ans')} <ms> {t('qed')} and 'Answer: <ms>'."
    )
    opt_s = f" {t('impl')} ".join(dijk_path)
    weights = [w_map[(dijk_path[i], dijk_path[i + 1])] for i in range(len(dijk_path) - 1)]
    sum_expr = f" {t('add')} ".join(str(w) for w in weights)
    trace_lines.append(
        f"{t('check')} best {t('assign')} {t('chain')} {opt_s} {t('end')} {t('assign')} {sum_expr} {t('eq')} {opt_cost}"
    )
    trace_lines.append(f"{t('therefore')} {t('ans')} {opt_cost} {t('qed')}")
    trace_lines.append(f"The minimum latency path from {src} to {dst} totals {opt_cost} ms. Answer: {opt_cost}")
    gold_trace = "\n".join(trace_lines)
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-graph-wsp-{idx}",
        "family": "graph",
        "subfamily": "graph_weighted_path",
        "difficulty": difficulty,
        "answer_type": "int",
        "gold": str(opt_cost),
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "nodes": nodes,
            "edges": [[u, v, w] for u, v, w in w_edges],
            "src": src,
            "dst": dst,
            "opt_cost": opt_cost,
        },
    }


def gen_graph_topo_pos_stepwise(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    n_nodes = {"medium": 6, "hard": 7, "extreme": 8}[difficulty]
    pool = rng.choice(_TOPO_POOLS)
    order = rng.sample(pool, n_nodes)
    edge_set = {(order[i], order[i + 1]) for i in range(n_nodes - 1)}
    for _ in range(rng.randint(3, 6)):
        i, j = sorted(rng.sample(range(n_nodes), 2))
        edge_set.add((order[i], order[j]))
    edges = list(edge_set)

    # Confirm uniqueness via Kahn's algorithm (queue size == 1 at every step)
    indeg = {u: 0 for u in order}
    adj: dict[str, list[str]] = {u: [] for u in order}
    preds: dict[str, list[str]] = {u: [] for u in order}
    for u, v in edges:
        adj[u].append(v)
        preds[v].append(u)
        indeg[v] += 1
    q = [u for u in order if indeg[u] == 0]
    kahn = []
    while q:
        if len(q) != 1:
            return None
        u = q.pop()
        kahn.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if kahn != order:
        return None

    pos = rng.randint(2, n_nodes - 1)
    target_node = order[pos - 1]
    other_opts = rng.sample([x for x in order if x != target_node], 5)
    options = [target_node] + other_opts
    rng.shuffle(options)
    gold_letter = "ABCDEF"[options.index(target_node)]

    disp_nodes = order[:]
    rng.shuffle(disp_nodes)
    rng.shuffle(edges)
    edge_str = ", ".join(f"{u} -> {v}" for u, v in edges)
    opt_str = "\n".join(f"{L}. {o}" for L, o in zip("ABCDEF", options))
    prompt = (
        f"A pipeline has {n_nodes} stages ({', '.join(disp_nodes)}) with directed prerequisites "
        f"(U -> V means U must finish before V): {edge_str}.\n"
        f"In the unique valid topological execution sequence, which stage runs in position {pos} (where 1 = first)?\n"
        f"{opt_str}"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Peel indegree-0 stages step by step with {t('step')} p1 {t('assign')} ... {t('because')} ..., "
        f"output the full topological chain with {t('chain')} ... {t('impl')} ... {t('end')}, "
        f"check position {pos}, and end with {t('therefore')} {t('ans')} (<letter>) {t('qed')} and 'Answer: (<letter>)'."
    )

    rank_idx = {u: i for i, u in enumerate(order)}
    trace_lines = [f"{t('given')} {t('graph')} {t('sep')} stages {t('assign')} {n_nodes}"]
    for k_i, u in enumerate(order, start=1):
        inc = sorted(preds[u], key=lambda p: rank_idx[p])
        if not inc:
            trace_lines.append(f"{t('step')} p{k_i} {t('assign')} {u} {t('because')} indeg {t('eq')} 0")
        else:
            cite = f" {t('and')} ".join(f"{p} {t('impl')} {u}" for p in inc)
            trace_lines.append(f"{t('step')} p{k_i} {t('assign')} {u} {t('because')} {cite}")

    topo_s = f" {t('impl')} ".join(order)
    trace_lines.append(f"{t('step')} topo {t('assign')} {t('chain')} {topo_s} {t('end')}")
    trace_lines.append(f"{t('check')} pos {pos} {t('eq')} {target_node}")
    trace_lines.append(f"{t('therefore')} {t('ans')} ({gold_letter}) {t('qed')}")
    trace_lines.append(f"The stage in position {pos} is {target_node}. Answer: ({gold_letter})")
    gold_trace = "\n".join(trace_lines)
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-graph-topo-{idx}",
        "family": "graph",
        "subfamily": "graph_topo_pos",
        "difficulty": difficulty,
        "answer_type": "choice",
        "valid_choices": "ABCDEF",
        "gold": gold_letter,
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "nodes": order,
            "edges": [list(e) for e in edges],
            "pos": pos,
            "target_node": target_node,
            "options": options,
        },
    }


# --------------------------------------------------------------------------- #
# NEW Family 6: Disjunctive / Case-Split Reasoning (SPLIT:/CASE:/OR/CONTRA)
# --------------------------------------------------------------------------- #
def _z3_disjunctive_satisfiable(
    facts: list[tuple[str, str]],
    disjunctions: list[dict],
    negations: list[tuple[str | None, str]],
    start: str,
    mode: str,
) -> bool:
    """Confirm the premises are consistent (and `start` is non-vacuous in predicate mode)."""
    s, U, sym = _z3_disjunctive_solver(facts, disjunctions, negations, mode)
    if mode == "predicate":
        xw = z3.Const("xw", U)
        s.add(z3.Exists([xw], sym(start)(xw)))
    return s.check() == z3.sat


def _make_chain(rng: random.Random, head: str, tail: str | None, hops: int, ctr: list[int]) -> tuple[list[tuple[str, str]], str]:
    """Build a directed chain of length `hops` starting at `head` (ending at `tail` if given)."""
    nodes = [head]
    for h in range(hops):
        if h == hops - 1 and tail is not None:
            nodes.append(tail)
        else:
            ctr[0] += 1
            nodes.append(_nonce_term(rng, ctr[0]))
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)], nodes[-1]


def _add_predicate_distractors(
    rng: random.Random,
    facts: list[tuple[str, str]],
    used_terms: set[str],
    n_dist: int,
    ctr: list[int],
) -> None:
    """Add disconnected implication distractors without creating unintended shortcuts."""
    for _ in range(n_dist):
        ctr[0] += 1
        x = _nonce_term(rng, ctr[0])
        ctr[0] += 1
        y = _nonce_term(rng, ctr[0])
        facts.append((x, y))
        used_terms.update((x, y))


def _gen_disj_dilemma(rng: random.Random, idx: int, difficulty: str, is_mc: bool) -> dict | None:
    """Constructive dilemma: a ->* s -> (b | c [| k]), branch chains converge on d (or diverge)."""
    ctr = [idx * 100 + 500000]

    def fresh() -> str:
        ctr[0] += 1
        return _nonce_term(rng, ctr[0])

    prefix_hops = {"medium": 0, "hard": rng.randint(1, 2), "extreme": rng.randint(1, 2)}[difficulty]
    branch_hops = {"medium": (1, 2), "hard": (2, 3), "extreme": (2, 3)}[difficulty]
    n_branches = 3 if difficulty == "extreme" else 2
    n_dist = {"medium": 2, "hard": 4, "extreme": 5}[difficulty]

    start = fresh()
    facts: list[tuple[str, str]] = []
    prefix_chain: list[tuple[str, str]] = []
    if prefix_hops > 0:
        prefix_chain, split_src = _make_chain(rng, start, None, prefix_hops, ctr)
        facts.extend(prefix_chain)
    else:
        split_src = start

    branches = [fresh() for _ in range(n_branches)]
    target = fresh()
    positive = True if is_mc else (idx % 2 == 0)

    branch_chains: dict[str, list[tuple[str, str]]] = {}
    branch_ends: dict[str, str] = {}
    branch_interiors: list[str] = []

    div_idx = rng.randrange(n_branches) if not positive else -1
    for bi, br in enumerate(branches):
        h = rng.randint(*branch_hops)
        if is_mc and h < 2:
            h = 2  # ensure interior branch nodes exist as realistic MC decoys
        end_goal = fresh() if bi == div_idx else target
        ch, end_node = _make_chain(rng, br, end_goal, h, ctr)
        facts.extend(ch)
        branch_chains[br] = ch
        branch_ends[br] = end_node
        for _, v in ch[:-1]:
            branch_interiors.append(v)

    used_terms = {start, split_src, target} | set(branches) | set(branch_ends.values()) | set(branch_interiors)
    _add_predicate_distractors(rng, facts, used_terms, n_dist, ctr)

    disjunctions = [{"src": split_src, "branches": branches}]
    negations: list[tuple[str | None, str]] = []

    if not _z3_disjunctive_satisfiable(facts, disjunctions, negations, start, "predicate"):
        return None
    ent = _z3_disjunctive_entails(facts, disjunctions, negations, start, target, "predicate")
    if ent != positive:
        return None

    # Build prompt statements (shuffled!)
    stmts = [f"Every {a} is a {b}." for a, b in facts]
    if len(branches) == 2:
        disj_nl = f"Every {split_src} is a {branches[0]} or a {branches[1]}."
    else:
        disj_nl = f"Every {split_src} is a {branches[0]}, a {branches[1]}, or a {branches[2]}."
    stmts.append(disj_nl)
    rng.shuffle(stmts)

    header = rng.choice([
        "In a formal branching taxonomy, the following rules hold:",
        "Consider these disjunctive classification rules:",
        "Given the following taxonomic implications:",
    ])

    trace_lines: list[str] = []
    if prefix_chain:
        p_s = f" {t('impl')} ".join([start] + [b for _, b in prefix_chain])
        trace_lines.append(f"{t('step')} {t('chain')} {p_s} {t('end')}")
    or_s = f" {t('or')} ".join(branches)
    trace_lines.append(f"{t('split')} {split_src} {t('impl')} {or_s}")
    for br in branches:
        ch = branch_chains[br]
        ch_s = f" {t('impl')} ".join([br] + [b for _, b in ch])
        if branch_ends[br] == target:
            trace_lines.append(f"{t('case')} {br} {t('sep')} {t('chain')} {ch_s} {t('end')}")
        else:
            trace_lines.append(
                f"{t('case')} {br} {t('sep')} {t('chain')} {ch_s} {t('end')} "
                f"{t('sep')} {br} {t('nentails')} {target}"
            )

    if is_mc:
        # Pick 4 decoys preferring branch-interior nodes (must NOT be entailed from start!)
        cand_decoys = [x for x in sorted(used_terms - {start, split_src, target})
                       if not _z3_disjunctive_entails(facts, disjunctions, negations, start, x, "predicate")]
        priority = [x for x in branch_interiors if x in cand_decoys]
        rest = [x for x in cand_decoys if x not in priority]
        rng.shuffle(priority)
        rng.shuffle(rest)
        decoys = (priority + rest)[:4]
        if len(decoys) < 4:
            return None
        options = [target] + decoys
        rng.shuffle(options)
        gold_letter = "ABCDE"[options.index(target)]
        opt_str = "\n".join(f"{L}. {o}" for L, o in zip("ABCDE", options))
        prompt = (
            f"{header} {' '.join(stmts)}\n"
            f"Question: Across all possible cases, every {start} must be a subtype of which term?\n"
            f"{opt_str}"
        )
        prompt_mode2 = (
            f"{prompt}\n\n"
            f"Use {t('split')} and {t('case')} to trace each branch with {t('chain')} ... {t('impl')} ... {t('end')}, "
            f"confirm entailment with {t('check')}, and end with {t('therefore')} {t('ans')} (<letter>) {t('qed')} "
            f"and 'Answer: (<letter>)'."
        )
        trace_lines.append(f"{t('check')} {start} {t('entails')} {target} {t('eq')} {t('true')}")
        trace_lines.append(f"{t('therefore')} {t('ans')} ({gold_letter}) {t('qed')}")
        trace_lines.append(f"Every case entails {target}, so every {start} is a {target}. Answer: ({gold_letter})")
        gold_trace = "\n".join(trace_lines)
        gm, gb = _trace_budgets(gold_trace)
        return {
            "id": f"rlvr-disj-{idx}",
            "family": "disjunctive",
            "subfamily": "disjunctive_case",
            "difficulty": difficulty,
            "answer_type": "choice",
            "valid_choices": "ABCDE",
            "gold": gold_letter,
            "prompt": prompt,
            "prompt_mode2": prompt_mode2,
            "gold_trace": gold_trace,
            "gold_meta_count": gm,
            "gold_word_budget": gb,
            "verifier": {
                "variant": "dilemma_mc",
                "mode": "predicate",
                "facts": [list(p) for p in facts],
                "disjunctions": disjunctions,
                "negations": [list(p) for p in negations],
                "start": start,
                "target": target,
                "entailed": True,
                "options": options,
            },
        }

    # Yes/No constructive dilemma
    gold = "Yes" if positive else "No"
    bool_tok = t("true") if positive else t("false")
    ent_tok = t("entails") if positive else t("nentails")
    prompt = (
        f"{header} {' '.join(stmts)}\n"
        f"Question: Does it follow that every {start} is a {target}? Answer Yes or No."
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Enumerate the disjunction using {t('split')} and {t('case')} with {t('chain')} ... {t('impl')} ... {t('end')}, "
        f"verify with {t('check')}, and end with {t('therefore')} {t('ans')} {t('true')}/{t('false')} {t('qed')} "
        f"and 'Answer: Yes' or 'Answer: No'."
    )
    trace_lines.append(f"{t('check')} {start} {ent_tok} {target} {t('eq')} {bool_tok}")
    trace_lines.append(f"{t('therefore')} {t('ans')} {bool_tok} {t('qed')}")
    if positive:
        trace_lines.append(f"Yes, every case entails {target}, so every {start} is a {target}. Answer: Yes")
    else:
        bad_br = branches[div_idx]
        trace_lines.append(f"No, case {bad_br} does not entail {target}. Answer: No")
    gold_trace = "\n".join(trace_lines)
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-disj-{idx}",
        "family": "disjunctive",
        "subfamily": "disjunctive_case",
        "difficulty": difficulty,
        "answer_type": "yesno",
        "gold": gold,
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "variant": "dilemma_yn",
            "mode": "predicate",
            "facts": [list(p) for p in facts],
            "disjunctions": disjunctions,
            "negations": [list(p) for p in negations],
            "start": start,
            "target": target,
            "entailed": positive,
        },
    }


def _gen_disj_elim_predicate(rng: random.Random, idx: int, difficulty: str, is_mc: bool) -> dict | None:
    """Predicate case split with different conclusions requiring negation-based elimination."""
    ctr = [idx * 100 + 600000]

    def fresh() -> str:
        ctr[0] += 1
        return _nonce_term(rng, ctr[0])

    prefix_hops = {"medium": 0, "hard": 1, "extreme": rng.randint(1, 2)}[difficulty]
    branch_hops = {"medium": (1, 2), "hard": (2, 3), "extreme": (2, 3)}[difficulty]
    n_branches = 3 if difficulty == "extreme" else 2
    n_dist = {"medium": 2, "hard": 4, "extreme": 5}[difficulty]

    start = fresh()
    facts: list[tuple[str, str]] = []
    prefix_chain: list[tuple[str, str]] = []
    if prefix_hops > 0:
        prefix_chain, split_src = _make_chain(rng, start, None, prefix_hops, ctr)
        facts.extend(prefix_chain)
    else:
        split_src = start

    branches = [fresh() for _ in range(n_branches)]
    # Pick 1 surviving conclusion `surv_target`; other branch(es) lead to eliminated conclusions
    surv_idx = rng.randrange(n_branches)
    surv_target = fresh()
    negations: list[tuple[str | None, str]] = []
    branch_chains: dict[str, list[tuple[str, str]]] = {}
    branch_ends: dict[str, str] = {}
    elim_ends: list[str] = []
    used_terms = {start, split_src, surv_target} | set(branches)

    for bi, br in enumerate(branches):
        h = rng.randint(*branch_hops)
        if bi == surv_idx:
            ch, end_node = _make_chain(rng, br, surv_target, h, ctr)
        else:
            elim_goal = fresh()
            ch, end_node = _make_chain(rng, br, elim_goal, h, ctr)
            elim_ends.append(elim_goal)
            negations.append((start, elim_goal))
        facts.extend(ch)
        branch_chains[br] = ch
        branch_ends[br] = end_node
        for u, v in ch:
            used_terms.update((u, v))

    _add_predicate_distractors(rng, facts, used_terms, n_dist, ctr)
    disjunctions = [{"src": split_src, "branches": branches}]

    if not _z3_disjunctive_satisfiable(facts, disjunctions, negations, start, "predicate"):
        return None

    # Confirm eliminated branches are genuinely Z3-UNSAT and surviving target is Z3-entailed
    for bi, br in enumerate(branches):
        is_c = _z3_disjunctive_branch_contra(facts, disjunctions, negations, start, br, "predicate")
        if bi == surv_idx and is_c:
            return None
        if bi != surv_idx and not is_c:
            return None

    positive = True if is_mc else ((idx // 10) % 2 == 0)
    if positive:
        target = surv_target
    else:
        # Ask about an eliminated branch's conclusion (forces rejecting the refuted branch!)
        target = elim_ends[0]

    ent = _z3_disjunctive_entails(facts, disjunctions, negations, start, target, "predicate")
    if ent != positive:
        return None

    stmts = [f"Every {a} is a {b}." for a, b in facts]
    if len(branches) == 2:
        stmts.append(f"Every {split_src} is a {branches[0]} or a {branches[1]}.")
    else:
        stmts.append(f"Every {split_src} is a {branches[0]}, a {branches[1]}, or a {branches[2]}.")
    for u, v in negations:
        stmts.append(f"No {u} is a {v}.")
    rng.shuffle(stmts)

    neg_given = f" {t('sep')} ".join(f"{u} {t('impl')} {t('not')} {v}" for u, v in negations)
    trace_lines = [f"{t('given')} {neg_given}"]
    if prefix_chain:
        p_s = f" {t('impl')} ".join([start] + [b for _, b in prefix_chain])
        trace_lines.append(f"{t('step')} {t('chain')} {p_s} {t('end')}")
    or_s = f" {t('or')} ".join(branches)
    trace_lines.append(f"{t('split')} {split_src} {t('impl')} {or_s}")
    for bi, br in enumerate(branches):
        ch = branch_chains[br]
        ch_s = f" {t('impl')} ".join([br] + [b for _, b in ch])
        if bi != surv_idx:
            trace_lines.append(
                f"{t('case')} {br} {t('sep')} {t('chain')} {ch_s} {t('end')} {t('sep')} {t('contra')}"
            )
        else:
            if positive:
                trace_lines.append(f"{t('case')} {br} {t('sep')} {t('chain')} {ch_s} {t('end')}")
            else:
                trace_lines.append(
                    f"{t('case')} {br} {t('sep')} {t('chain')} {ch_s} {t('end')} "
                    f"{t('sep')} {br} {t('nentails')} {target}"
                )

    header = rng.choice([
        "Given these classification rules and exclusions:",
        "Suppose the following taxonomic rules and negations hold:",
    ])

    if is_mc:
        cand_decoys = [x for x in sorted(used_terms - {start, split_src, surv_target})
                       if not _z3_disjunctive_entails(facts, disjunctions, negations, start, x, "predicate")]
        priority = [x for x in elim_ends if x in cand_decoys]
        rest = [x for x in cand_decoys if x not in priority]
        rng.shuffle(rest)
        decoys = (priority + rest)[:4]
        if len(decoys) < 4:
            return None
        options = [surv_target] + decoys
        rng.shuffle(options)
        gold_letter = "ABCDE"[options.index(surv_target)]
        opt_str = "\n".join(f"{L}. {o}" for L, o in zip("ABCDE", options))
        prompt = (
            f"{header} {' '.join(stmts)}\n"
            f"Question: After eliminating impossible cases, every {start} must be a subtype of which term?\n"
            f"{opt_str}"
        )
        prompt_mode2 = (
            f"{prompt}\n\n"
            f"Split cases with {t('split')} and {t('case')}, mark refuted branches with {t('contra')}, "
            f"trace the surviving branch with {t('chain')} ... {t('impl')} ... {t('end')}, "
            f"and end with {t('therefore')} {t('ans')} (<letter>) {t('qed')} and 'Answer: (<letter>)'."
        )
        trace_lines.append(f"{t('check')} {start} {t('entails')} {surv_target} {t('eq')} {t('true')}")
        trace_lines.append(f"{t('therefore')} {t('ans')} ({gold_letter}) {t('qed')}")
        trace_lines.append(
            f"Eliminating refuted cases leaves {surv_target}, so every {start} is a {surv_target}. Answer: ({gold_letter})"
        )
        gold_trace = "\n".join(trace_lines)
        gm, gb = _trace_budgets(gold_trace)
        return {
            "id": f"rlvr-disj-{idx}",
            "family": "disjunctive",
            "subfamily": "disjunctive_case",
            "difficulty": difficulty,
            "answer_type": "choice",
            "valid_choices": "ABCDE",
            "gold": gold_letter,
            "prompt": prompt,
            "prompt_mode2": prompt_mode2,
            "gold_trace": gold_trace,
            "gold_meta_count": gm,
            "gold_word_budget": gb,
            "verifier": {
                "variant": "elim_mc",
                "mode": "predicate",
                "facts": [list(p) for p in facts],
                "disjunctions": disjunctions,
                "negations": [list(p) for p in negations],
                "start": start,
                "target": surv_target,
                "entailed": True,
                "options": options,
            },
        }

    gold = "Yes" if positive else "No"
    bool_tok = t("true") if positive else t("false")
    ent_tok = t("entails") if positive else t("nentails")
    prompt = (
        f"{header} {' '.join(stmts)}\n"
        f"Question: Does it follow that every {start} is a {target}? Answer Yes or No."
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Split cases with {t('split')} and {t('case')}, mark refuted branches with {t('contra')}, "
        f"check entailment, and end with {t('therefore')} {t('ans')} {t('true')}/{t('false')} {t('qed')} "
        f"and 'Answer: Yes' or 'Answer: No'."
    )
    trace_lines.append(f"{t('check')} {start} {ent_tok} {target} {t('eq')} {bool_tok}")
    trace_lines.append(f"{t('therefore')} {t('ans')} {bool_tok} {t('qed')}")
    if positive:
        trace_lines.append(f"Yes, eliminating refuted cases forces every {start} to be a {target}. Answer: Yes")
    else:
        trace_lines.append(f"No, no {start} can be a {target}. Answer: No")
    gold_trace = "\n".join(trace_lines)
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-disj-{idx}",
        "family": "disjunctive",
        "subfamily": "disjunctive_case",
        "difficulty": difficulty,
        "answer_type": "yesno",
        "gold": gold,
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "variant": "elim_yn",
            "mode": "predicate",
            "facts": [list(p) for p in facts],
            "disjunctions": disjunctions,
            "negations": [list(p) for p in negations],
            "start": start,
            "target": target,
            "entailed": positive,
        },
    }


def _gen_disj_syllogism_prop(rng: random.Random, idx: int, difficulty: str, is_mc: bool) -> dict | None:
    """Propositional disjunctive syllogism (A | B, ~A => B) with modus tollens & chaining."""
    ctr = [idx * 100 + 700000]

    def fresh() -> str:
        ctr[0] += 1
        return _nonce_term(rng, ctr[0])

    subj = f"item_{idx}"
    n_branches = 3 if difficulty == "extreme" else 2
    n_dist = {"medium": 2, "hard": 4, "extreme": 5}[difficulty]

    branches = [fresh() for _ in range(n_branches)]
    surv_idx = rng.randrange(n_branches)
    surv_hops = {"medium": 2, "hard": rng.randint(2, 3), "extreme": rng.randint(3, 4)}[difficulty]
    elim_hops = {"medium": 0, "hard": 1, "extreme": rng.randint(1, 2)}[difficulty]

    facts: list[tuple[str, str]] = []
    negations: list[tuple[str | None, str]] = []
    branch_chains: dict[str, list[tuple[str, str]]] = {}
    elim_terms: list[str] = []
    used_terms: set[str] = set(branches)

    surv_target = fresh()
    for bi, br in enumerate(branches):
        if bi == surv_idx:
            ch, end_node = _make_chain(rng, br, surv_target, surv_hops, ctr)
            facts.extend(ch)
            branch_chains[br] = ch
            for u, v in ch:
                used_terms.update((u, v))
        else:
            if elim_hops == 0:
                branch_chains[br] = []
                negations.append((None, br))
                elim_terms.append(br)
            else:
                neg_end = fresh()
                ch, end_node = _make_chain(rng, br, neg_end, elim_hops, ctr)
                facts.extend(ch)
                branch_chains[br] = ch
                negations.append((None, neg_end))
                elim_terms.append(neg_end)
                for u, v in ch:
                    used_terms.update((u, v))

    _add_predicate_distractors(rng, facts, used_terms, n_dist, ctr)
    disjunctions = [{"src": None, "branches": branches}]

    if not _z3_disjunctive_satisfiable(facts, disjunctions, negations, subj, "propositional"):
        return None
    for bi, br in enumerate(branches):
        is_c = _z3_disjunctive_branch_contra(facts, disjunctions, negations, subj, br, "propositional")
        if bi == surv_idx and is_c:
            return None
        if bi != surv_idx and not is_c:
            return None

    positive = True if is_mc else ((idx // 10) % 2 == 0)
    if positive:
        target = surv_target
    else:
        # Pick a non-entailed term (either an eliminated branch or distractor)
        non_ent = [x for x in sorted(used_terms - {surv_target})
                   if not _z3_disjunctive_entails(facts, disjunctions, negations, subj, x, "propositional")]
        if not non_ent:
            return None
        target = rng.choice(non_ent)

    ent = _z3_disjunctive_entails(facts, disjunctions, negations, subj, target, "propositional")
    if ent != positive:
        return None

    stmts = [f"Whenever {subj} has property {a}, it also has property {b}." for a, b in facts]
    if len(branches) == 2:
        stmts.append(f"{subj} has property {branches[0]} or property {branches[1]}.")
    else:
        stmts.append(f"{subj} has property {branches[0]}, property {branches[1]}, or property {branches[2]}.")
    for _, v in negations:
        stmts.append(f"{subj} does not have property {v}.")
    rng.shuffle(stmts)

    neg_given = f" {t('sep')} ".join(f"{t('not')} {v}" for _, v in negations)
    or_s = f" {t('or')} ".join(branches)
    trace_lines = [
        f"{t('given')} {neg_given}",
        f"{t('split')} {or_s}",
    ]
    for bi, br in enumerate(branches):
        ch = branch_chains[br]
        if bi != surv_idx:
            if ch:
                ch_s = f" {t('impl')} ".join([br] + [b for _, b in ch])
                trace_lines.append(
                    f"{t('case')} {br} {t('sep')} {t('chain')} {ch_s} {t('end')} {t('sep')} {t('contra')}"
                )
            else:
                trace_lines.append(f"{t('case')} {br} {t('sep')} {t('contra')}")
        else:
            ch_s = f" {t('impl')} ".join([br] + [b for _, b in ch])
            if positive:
                trace_lines.append(f"{t('case')} {br} {t('sep')} {t('chain')} {ch_s} {t('end')}")
            else:
                trace_lines.append(
                    f"{t('case')} {br} {t('sep')} {t('chain')} {ch_s} {t('end')} "
                    f"{t('sep')} {br} {t('nentails')} {target}"
                )

    if is_mc:
        cand_decoys = [x for x in sorted(used_terms - {surv_target})
                       if not _z3_disjunctive_entails(facts, disjunctions, negations, subj, x, "propositional")]
        priority = [x for x in elim_terms if x in cand_decoys]
        rest = [x for x in cand_decoys if x not in priority]
        rng.shuffle(rest)
        decoys = (priority + rest)[:4]
        if len(decoys) < 4:
            return None
        options = [surv_target] + decoys
        rng.shuffle(options)
        gold_letter = "ABCDE"[options.index(surv_target)]
        opt_str = "\n".join(f"{L}. {o}" for L, o in zip("ABCDE", options))
        prompt = (
            f"Consider the following facts about {subj}: {' '.join(stmts)}\n"
            f"Question: Which property must {subj} necessarily have?\n"
            f"{opt_str}"
        )
        prompt_mode2 = (
            f"{prompt}\n\n"
            f"Apply disjunctive syllogism with {t('split')}, {t('case')}, and {t('contra')}, "
            f"chain the surviving branch with {t('chain')} ... {t('impl')} ... {t('end')}, "
            f"and end with {t('therefore')} {t('ans')} (<letter>) {t('qed')} and 'Answer: (<letter>)'."
        )
        trace_lines.append(f"{t('check')} {subj} {t('entails')} {surv_target} {t('eq')} {t('true')}")
        trace_lines.append(f"{t('therefore')} {t('ans')} ({gold_letter}) {t('qed')}")
        trace_lines.append(
            f"By disjunctive syllogism and forward chaining, {subj} must have property {surv_target}. Answer: ({gold_letter})"
        )
        gold_trace = "\n".join(trace_lines)
        gm, gb = _trace_budgets(gold_trace)
        return {
            "id": f"rlvr-disj-{idx}",
            "family": "disjunctive",
            "subfamily": "disjunctive_case",
            "difficulty": difficulty,
            "answer_type": "choice",
            "valid_choices": "ABCDE",
            "gold": gold_letter,
            "prompt": prompt,
            "prompt_mode2": prompt_mode2,
            "gold_trace": gold_trace,
            "gold_meta_count": gm,
            "gold_word_budget": gb,
            "verifier": {
                "variant": "ds_mc",
                "mode": "propositional",
                "facts": [list(p) for p in facts],
                "disjunctions": disjunctions,
                "negations": [list(p) for p in negations],
                "start": subj,
                "target": surv_target,
                "entailed": True,
                "options": options,
            },
        }

    gold = "Yes" if positive else "No"
    bool_tok = t("true") if positive else t("false")
    ent_tok = t("entails") if positive else t("nentails")
    prompt = (
        f"Consider the following facts about {subj}: {' '.join(stmts)}\n"
        f"Question: Must {subj} have property {target}? Answer Yes or No."
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Apply disjunctive syllogism with {t('split')}, {t('case')}, and {t('contra')}, "
        f"chain the surviving branch with {t('chain')} ... {t('impl')} ... {t('end')}, "
        f"check entailment, and end with {t('therefore')} {t('ans')} {t('true')}/{t('false')} {t('qed')} "
        f"and 'Answer: Yes' or 'Answer: No'."
    )
    trace_lines.append(f"{t('check')} {subj} {ent_tok} {target} {t('eq')} {bool_tok}")
    trace_lines.append(f"{t('therefore')} {t('ans')} {bool_tok} {t('qed')}")
    if positive:
        trace_lines.append(f"Yes, eliminating refuted cases leaves {branches[surv_idx]}, entailing {target}. Answer: Yes")
    else:
        trace_lines.append(f"No, the surviving case does not entail property {target}. Answer: No")
    gold_trace = "\n".join(trace_lines)
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-disj-{idx}",
        "family": "disjunctive",
        "subfamily": "disjunctive_case",
        "difficulty": difficulty,
        "answer_type": "yesno",
        "gold": gold,
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "variant": "ds_yn",
            "mode": "propositional",
            "facts": [list(p) for p in facts],
            "disjunctions": disjunctions,
            "negations": [list(p) for p in negations],
            "start": subj,
            "target": target,
            "entailed": positive,
        },
    }


def gen_disjunctive_case(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    """Balanced router across the 4 disjunctive case-split reasoning archetypes."""
    bucket = idx % 10
    if bucket in (0, 1, 2, 3):
        return _gen_disj_dilemma(rng, idx, difficulty, is_mc=False)
    if bucket in (4, 5):
        return _gen_disj_dilemma(rng, idx, difficulty, is_mc=True)
    if bucket == 6:
        return _gen_disj_elim_predicate(rng, idx, difficulty, is_mc=False)
    if bucket == 7:
        return _gen_disj_elim_predicate(rng, idx, difficulty, is_mc=True)
    if bucket == 8:
        return _gen_disj_syllogism_prop(rng, idx, difficulty, is_mc=False)
    return _gen_disj_syllogism_prop(rng, idx, difficulty, is_mc=True)


# --------------------------------------------------------------------------- #
# Stratified splitting helper (exact family + subfamily + difficulty balance)
# --------------------------------------------------------------------------- #
def _apportion(weights: list[int], total: int) -> list[int]:
    """Largest-remainder integer apportionment summing to exactly ``total``."""
    wsum = sum(weights)
    if wsum == 0 or total == 0:
        return [0] * len(weights)
    exact = [w * total / wsum for w in weights]
    floors = [int(x) for x in exact]
    rem = total - sum(floors)
    order = sorted(range(len(weights)), key=lambda i: (exact[i] - floors[i], weights[i]), reverse=True)
    for i in order[:rem]:
        floors[i] += 1
    return floors


def _assign_stratified_splits(
    sub_buckets: list[list[dict]],
    rng: random.Random,
    target_cs: int = 300,
    target_val: int = 200,
) -> list[dict]:
    """Assign coldstart / rlvr_val / rlvr_train stratified by subfamily AND difficulty."""
    sizes = [len(b) for b in sub_buckets]
    cs_per_sub = _apportion(sizes, target_cs)
    val_per_sub = _apportion(sizes, target_val)

    all_tasks: list[dict] = []
    for bucket, n_cs_sub, n_val_sub in zip(sub_buckets, cs_per_sub, val_per_sub):
        by_diff: dict[str, list[dict]] = {"medium": [], "hard": [], "extreme": []}
        for item in bucket:
            by_diff.setdefault(item["difficulty"], []).append(item)
        diffs = [d for d in ("medium", "hard", "extreme") if by_diff.get(d)]
        d_sizes = [len(by_diff[d]) for d in diffs]
        cs_per_d = _apportion(d_sizes, n_cs_sub)
        val_per_d = _apportion(d_sizes, n_val_sub)

        for d, n_cs_d, n_val_d in zip(diffs, cs_per_d, val_per_d):
            group = by_diff[d]
            rng.shuffle(group)
            for k, item in enumerate(group):
                if k < n_cs_d:
                    item["split"] = "coldstart"
                elif k < n_cs_d + n_val_d:
                    item["split"] = "rlvr_val"
                else:
                    item["split"] = "rlvr_train"
            all_tasks.extend(group)
    return all_tasks


# --------------------------------------------------------------------------- #
# Build & Check pipelines
# --------------------------------------------------------------------------- #
def build_dataset(per_family: int = 400, seed: int = 202611, out_path: str | None = None) -> list[dict]:
    t0 = time.time()
    rng = random.Random(seed)
    print("Loading benchmark contamination fingerprints...", flush=True)
    fps = _augmented_fingerprints()
    print(f"  loaded {len(fps)} benchmark fingerprints", flush=True)

    # Keep logic, arithmetic, set FIRST in identical order so RNG sequence matches build_rlvr_tasks.py
    plan = [
        # Unchanged families (imported from build_rlvr_tasks.py)
        ("logic_mc_deep", gen_logic_mc_deep, int(per_family * 0.50)),
        ("logic_binary", gen_logic_binary, int(per_family * 0.25)),
        ("logic_negation", gen_logic_negation, per_family - int(per_family * 0.50) - int(per_family * 0.25)),
        ("arith_pipeline", gen_arith_pipeline, int(per_family * 0.375)),
        ("arith_modular", gen_arith_modular, int(per_family * 0.25)),
        ("arith_state_trace", gen_arith_state_trace, int(per_family * 0.20)),
        ("arith_composite", gen_arith_composite, per_family - int(per_family * 0.375) - int(per_family * 0.25) - int(per_family * 0.20)),
        ("set_multi_op_card", gen_set_multi_op_card, int(per_family * 0.65)),
        ("set_relation", gen_set_relation, per_family - int(per_family * 0.65)),
        # Step-by-step upgraded families
        ("graph_shortest_path", gen_graph_shortest_path_stepwise, int(per_family * 0.375)),
        ("graph_weighted_path", gen_graph_weighted_path_stepwise, int(per_family * 0.325)),
        ("graph_topo_pos", gen_graph_topo_pos_stepwise, per_family - int(per_family * 0.375) - int(per_family * 0.325)),
        ("ordering_rank", gen_ordering_rank_stepwise, per_family),
        # NEW disjunctive case-split family
        ("disjunctive_case", gen_disjunctive_case, per_family),
    ]

    sub_buckets: list[list[dict]] = []
    seen_prompts: set[str] = set()
    n_contaminated = 0
    n_verify_fail = 0
    n_rt_fail = 0

    for sub_name, gen_fn, target_n in plan:
        kept_sub: list[dict] = []
        attempt = 0
        max_attempts = target_n * 16
        while len(kept_sub) < target_n and attempt < max_attempts:
            diff = _pick_difficulty(len(kept_sub), target_n)
            task = gen_fn(rng, attempt, diff)
            attempt += 1
            if task is None:
                continue
            p_norm = norm(task["prompt"])
            if p_norm in seen_prompts:
                continue
            if is_contaminated(task["prompt"], fps):
                n_contaminated += 1
                continue

            # Strict self-verification: reward >= 0.95, process == 1.0, hall == 0, ans_correct == True
            res = score_completion(task["prompt"], task["gold_trace"], task)
            if (
                res["reward"] < 0.95
                or res["process_score"] < 1.0
                or res["hallucination_penalty"] > 0.0
                or not res["ans_correct"]
            ):
                n_verify_fail += 1
                continue

            # Native ASCII round-trip verification (ensures native_symbolic parity!)
            rt = score_completion(task["prompt"], to_meta(to_ascii(task["gold_trace"])), task)
            if (
                rt["reward"] < 0.95
                or rt["process_score"] < 1.0
                or rt["hallucination_penalty"] > 0.0
                or not rt["ans_correct"]
                or abs(res["reward"] - rt["reward"]) > 0.002
            ):
                n_rt_fail += 1
                continue

            seen_prompts.add(p_norm)
            task["messages"] = [
                {"role": "system", "content": SYS_MODE1},
                {"role": "user", "content": task["prompt"]},
            ]
            task["messages_mode2"] = [
                {"role": "system", "content": SYS_MODE2},
                {"role": "user", "content": task["prompt_mode2"]},
            ]
            task["meta"] = {
                "verified": True,
                "gold_reward": res["reward"],
                "contaminated": False,
                "mode": "rlvr_nl_verifiable",
            }
            kept_sub.append(task)

        if len(kept_sub) < target_n:
            raise RuntimeError(f"Failed to generate {target_n} tasks for {sub_name}: got {len(kept_sub)} in {attempt} attempts")
        # Mirror build_rlvr_tasks.py's per-subfamily rng.shuffle so logic/arithmetic/set
        # consume the exact same RNG stream and remain 100% identical to v1.
        rng.shuffle(kept_sub)
        sub_buckets.append(kept_sub)
        mean_lines = sum(len(x["gold_trace"].splitlines()) for x in kept_sub) / max(1, len(kept_sub))
        print(
            f"  {sub_name:22s}: {len(kept_sub):4d}/{target_n} verified "
            f"(attempts={attempt:4d}, mean_lines={mean_lines:.1f})",
            flush=True,
        )

    total_n = sum(len(b) for b in sub_buckets)
    # Match ~299 coldstart & ~200 val when per_family=400 (scale proportionally otherwise)
    target_cs = max(len(sub_buckets), int(round(300 * (total_n / 2400))))
    target_val = max(len(sub_buckets), int(round(200 * (total_n / 2400))))
    all_tasks = _assign_stratified_splits(sub_buckets, random.Random(seed + 1), target_cs=target_cs, target_val=target_val)

    rng.shuffle(all_tasks)
    out = out_path or os.path.join(DATA_DIR, "rlvr_tasks_v2.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for item in all_tasks:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    fam_counts = dict(collections.Counter(x["family"] for x in all_tasks))
    split_counts = dict(collections.Counter(x["split"] for x in all_tasks))
    diff_counts = dict(collections.Counter(x["difficulty"] for x in all_tasks))
    elapsed = time.time() - t0
    print(f"\nSaved {len(all_tasks)} verified v2 RLVR tasks -> {out} ({elapsed:.1f}s)", flush=True)
    print(f"  families:     {fam_counts}", flush=True)
    print(f"  splits:       {split_counts}", flush=True)
    print(f"  difficulties: {diff_counts}", flush=True)
    print(
        f"  filtered:     contaminated={n_contaminated}, self_verify_fail={n_verify_fail}, native_rt_fail={n_rt_fail}",
        flush=True,
    )
    return all_tasks


def check_dataset(path: str) -> None:
    """Grade EVERY gold in ``path`` with reward_symbolic + native round-trip + contamination guard."""
    if not os.path.exists(path):
        raise SystemExit(f"Dataset not found: {path}. Run `python build_stepwise_tasks.py` first.")

    t0 = time.time()
    tasks = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    fps = _augmented_fingerprints()

    # Track per-family and per-subfamily metrics
    fam_stats: dict[str, dict] = collections.defaultdict(
        lambda: {
            "n": 0, "r95": 0, "proc1": 0, "hall0": 0, "ans_ok": 0,
            "rt_ok": 0, "contam": 0, "lines": 0, "r_sum": 0.0,
            "splits": collections.Counter(), "diffs": collections.Counter(),
        }
    )
    sub_stats: dict[str, dict] = collections.defaultdict(
        lambda: {"n": 0, "r95": 0, "proc1": 0, "lines": 0, "r_sum": 0.0}
    )
    failures: list[dict] = []

    required_keys = {
        "id", "family", "subfamily", "difficulty", "answer_type", "gold",
        "prompt", "prompt_mode2", "gold_trace", "gold_meta_count",
        "gold_word_budget", "verifier", "messages", "messages_mode2", "meta", "split",
    }

    for task in tasks:
        fam = task["family"]
        sub = task["subfamily"]
        st = fam_stats[fam]
        sst = sub_stats[sub]

        missing_k = required_keys - set(task.keys())
        if missing_k:
            failures.append({"id": task.get("id"), "reason": f"missing keys {missing_k}"})

        res = score_completion(task["prompt"], task["gold_trace"], task)
        rt = score_completion(task["prompt"], to_meta(to_ascii(task["gold_trace"])), task)
        cont = is_contaminated(task["prompt"], fps)

        r_ok = res["reward"] >= 0.95
        p_ok = res["process_score"] == 1.0
        h_ok = res["hallucination_penalty"] == 0.0
        a_ok = bool(res["ans_correct"])
        rt_ok = (
            rt["reward"] >= 0.95
            and rt["process_score"] == 1.0
            and rt["hallucination_penalty"] == 0.0
            and bool(rt["ans_correct"])
            and abs(res["reward"] - rt["reward"]) <= 0.002
        )
        n_lines = len(task["gold_trace"].splitlines())

        st["n"] += 1
        st["r95"] += int(r_ok)
        st["proc1"] += int(p_ok)
        st["hall0"] += int(h_ok)
        st["ans_ok"] += int(a_ok)
        st["rt_ok"] += int(rt_ok)
        st["contam"] += int(cont)
        st["lines"] += n_lines
        st["r_sum"] += res["reward"]
        st["splits"][task["split"]] += 1
        st["diffs"][task["difficulty"]] += 1

        sst["n"] += 1
        sst["r95"] += int(r_ok)
        sst["proc1"] += int(p_ok)
        sst["lines"] += n_lines
        sst["r_sum"] += res["reward"]

        if not (r_ok and p_ok and h_ok and a_ok and rt_ok and not cont):
            failures.append({
                "id": task["id"], "family": fam, "subfamily": sub,
                "reward": res["reward"], "process_score": res["process_score"],
                "hall": res["hallucination_penalty"], "ans": a_ok,
                "rt_reward": rt["reward"], "contam": cont,
                "reason": res.get("process_reason", ""),
            })

    print(f"\n=== VERIFICATION REPORT: {path} ({len(tasks)} tasks, {time.time() - t0:.1f}s) ===", flush=True)
    hdr = f"{'Family':13s} {'N':>5s} {'r>=.95':>8s} {'proc=1':>8s} {'hall=0':>8s} {'ans_ok':>8s} {'nat_rt':>8s} {'contam':>7s} {'lines':>6s}  splits"
    print(hdr, flush=True)
    print("-" * len(hdr) + "----------------", flush=True)
    tot_n = tot_r95 = tot_p1 = tot_h0 = tot_a = tot_rt = tot_c = 0
    for fam in sorted(fam_stats):
        st = fam_stats[fam]
        n = st["n"]
        tot_n += n
        tot_r95 += st["r95"]
        tot_p1 += st["proc1"]
        tot_h0 += st["hall0"]
        tot_a += st["ans_ok"]
        tot_rt += st["rt_ok"]
        tot_c += st["contam"]
        sp_s = f"cs={st['splits']['coldstart']}/tr={st['splits']['rlvr_train']}/va={st['splits']['rlvr_val']}"
        print(
            f"{fam:13s} {n:5d} {100*st['r95']/n:7.2f}% {100*st['proc1']/n:7.2f}% "
            f"{100*st['hall0']/n:7.2f}% {100*st['ans_ok']/n:7.2f}% {100*st['rt_ok']/n:7.2f}% "
            f"{st['contam']:7d} {st['lines']/n:6.1f}  {sp_s}",
            flush=True,
        )
    print("-" * len(hdr) + "----------------", flush=True)
    tot_splits = collections.Counter(x["split"] for x in tasks)
    tot_sp_s = f"cs={tot_splits['coldstart']}/tr={tot_splits['rlvr_train']}/va={tot_splits['rlvr_val']}"
    print(
        f"{'TOTAL':13s} {tot_n:5d} {100*tot_r95/max(1,tot_n):7.2f}% {100*tot_p1/max(1,tot_n):7.2f}% "
        f"{100*tot_h0/max(1,tot_n):7.2f}% {100*tot_a/max(1,tot_n):7.2f}% {100*tot_rt/max(1,tot_n):7.2f}% "
        f"{tot_c:7d} {'':6s}  {tot_sp_s}",
        flush=True,
    )
    print("\nSubfamily breakdown:", flush=True)
    for sub in sorted(sub_stats):
        sst = sub_stats[sub]
        n = sst["n"]
        print(
            f"  {sub:22s}: {n:4d} | r>=0.95={100*sst['r95']/n:6.2f}% | "
            f"mean_r={sst['r_sum']/n:.4f} | mean_lines={sst['lines']/n:.1f}",
            flush=True,
        )

    if failures:
        print(f"\nFAILURES ({len(failures)}):", flush=True)
        for f_item in failures[:15]:
            print(" ", f_item, flush=True)
        raise SystemExit(1)
    print("\nALL CHECKS PASSED: 100% reward>=0.95, process=1.0, hall=0, ans_correct=True, native_rt=OK, contaminated=0!", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-family", type=int, default=400, help="tasks per family (6 families -> 6x)")
    p.add_argument("--seed", type=int, default=202611)
    p.add_argument("--out", default=os.path.join(DATA_DIR, "rlvr_tasks_v2.jsonl"))
    p.add_argument("--check", action="store_true", help="grade all golds in --out and print verification report")
    args = p.parse_args()
    if args.check:
        check_dataset(args.out)
    else:
        build_dataset(per_family=args.per_family, seed=args.seed, out_path=args.out)


if __name__ == "__main__":
    main()
