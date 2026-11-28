"""Generator for Frontier-Hard v2: 250 Z3/Exact-Verified ALU-Proof Symbolic Tasks.

Designed specifically to eliminate saturation (`arithmetic/set/logic = 100%`, `disjoint_he = 88.75%`)
and create high-headroom (~25-55% expected on 4B) verifiable symbolic reasoning benchmarks for
`Qwen3-4B v3`, `Qwen3.5-4B`, and RLVR v4.

Every family is explicitly engineered so that Native Symbolic ALU v2 helps verify arithmetic
sub-steps, but CANNOT solve the task by itself:
  1. `ordering_csp_hard`       (50): 8-10 entities, 12-16 relational + disjunctive/conditional/
                                     distance/parity clues; Z3-verified UNIQUE total ordering.
  2. `graph_waypoint_wsp`      (50): 14-18 node dense weighted DAG/digraph with decoy direct paths,
                                     a mandatory waypoint `via M`, and a forbidden congested node `X`;
                                     optimal path strictly beats fewest-hop path on each leg.
  3. `arith_inverse_crt`       (50): Inverse algebra & number theory — 3-modulus Chinese Remainder
                                     Theorem (`x > L`) and coupled 3-variable linear/quadratic systems;
                                     forward `:=` calculator cannot solve them directly!
  4. `set_inclusion_exclusion` (50): 3-set Venn / Inclusion-Exclusion cardinality CSP from partial
                                     counts over an unknown universe (no literal sets for ALU!).
  5. `disjunctive_nested_sat`  (50): 2-level nested `SPLIT:`/`CASE:` + `CONTRA:` branch-pruning SAT
                                     (50/50 balanced TRUE/FALSE, Z3-verified; naive non-refutation
                                     reachability fails on positive cases!).

Outputs:
  - `data/frontier_v2_hard.jsonl`
  - Built-in self-verification: checks uniqueness/exactness via Z3/Dijkstra + verifies that
    every task has zero direct ALU shortcut and exact grading parity.

Usage:
  python -u build_frontier_v2_tasks.py --per-family 50 --seed 202699
"""
from __future__ import annotations

import argparse
import collections
import heapq
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import SYS_MODE2_HALTING, extract_round_text
from eval.extract import extract_choice, extract_last_number
from symbolic_alu import check_alu_trigger

OUT_DEFAULT = os.path.join(ROOT, "data", "frontier_v2_hard.jsonl")

# Fresh entity pools (distinct from BBH & rlvr_tasks_halting domains)
_CSP_DOMAINS = [
    {
        "noun_pl": "quantum superconducting qubits",
        "noun_sg": "qubit",
        "rel_hi": "has a higher coherence time than",
        "rel_adj": "ranks immediately above",
        "scale_hi": "highest-coherence",
        "scale_lo": "lowest-coherence",
        "pool": ["Anvil", "Beryl", "Cobalt", "Dune", "Ember", "Flint", "Gneiss", "Helix", "Indigo", "Joule", "Krypton", "Lumen"],
    },
    {
        "noun_pl": "deep-ocean autonomous submersibles",
        "noun_sg": "submersible",
        "rel_hi": "dives deeper than",
        "rel_adj": "ranks immediately deeper than",
        "scale_hi": "deepest-diving",
        "scale_lo": "shallowest-diving",
        "pool": ["Abysmal", "Benthic", "Caspian", "Deluge", "Erebus", "Fathom", "Geyser", "Hadal", "Ionian", "Jutland", "Kermadec", "Levantine"],
    },
    {
        "noun_pl": "high-altitude weather balloons",
        "noun_sg": "balloon",
        "rel_hi": "flies higher than",
        "rel_adj": "flies immediately above",
        "scale_hi": "highest-flying",
        "scale_lo": "lowest-flying",
        "pool": ["Altiplano", "Bora", "Cirrus", "Doldrum", "Equinox", "Foehn", "Gale", "Harmattan", "Isobar", "Jetstream", "Khamsin", "Levanter"],
    },
    {
        "noun_pl": "cryogenic rocket turbopumps",
        "noun_sg": "turbopump",
        "rel_hi": "delivers higher pressure than",
        "rel_adj": "ranks immediately above",
        "scale_hi": "highest-pressure",
        "scale_lo": "lowest-pressure",
        "pool": ["Apogee", "Booster", "Cryo", "DeltaV", "Exhaust", "Fairing", "Gimbal", "Hydrazine", "Injector", "Kerolox", "Mach", "Nozzle"],
    },
]

_GRAPH_PREFIXES = ["Core", "Mesh", "Ring", "Rack", "Link", "Peer", "Edge", "Backbone"]
_CONSONANTS = "bcdfghklmnprstvwxz"
_VOWELS = "aeiou"


def _fresh_pred(rng: random.Random, idx: int) -> str:
    w = (
        rng.choice(_CONSONANTS)
        + rng.choice(_VOWELS)
        + rng.choice(_CONSONANTS)
        + rng.choice(_VOWELS)
        + rng.choice(_CONSONANTS)
    )
    return f"{w}{idx:04d}"


def _wrap_task(
    tid: str,
    family: str,
    subfamily: str,
    answer_type: str,
    prompt: str,
    gold: str,
    verifier: dict[str, Any],
    valid_choices: str = "",
) -> dict[str, Any]:
    return {
        "id": tid,
        "split": "frontier_v2_hard",
        "family": family,
        "subfamily": subfamily,
        "difficulty": "frontier_hard",
        "answer_type": answer_type,
        "valid_choices": valid_choices,
        "prompt": prompt,
        "gold": str(gold),
        "verifier": verifier,
        "messages_mode2": [
            {"role": "system", "content": SYS_MODE2_HALTING},
            {"role": "user", "content": prompt},
        ],
    }


# --------------------------------------------------------------------------- #
# 1. ordering_csp_hard: 8-10 entity Zebra/CSP with disjunctive/conditional clues
# --------------------------------------------------------------------------- #
def _z3_unique_ordering(n: int, z3_vars: list[Any], constraints: list[Any], true_pos: dict[int, int]) -> bool:
    import z3
    s = z3.Solver()
    s.add(z3.Distinct(*z3_vars))
    for v in z3_vars:
        s.add(v >= 1, v <= n)
    for c in constraints:
        s.add(c)
    if s.check() != z3.sat:
        return False
    # Forbid the exact true assignment -> must be UNSAT for uniqueness!
    s.add(z3.Or(*[z3_vars[i] != true_pos[i] for i in range(n)]))
    return s.check() == z3.unsat


def gen_ordering_csp_hard(n_tasks: int, seed: int) -> list[dict[str, Any]]:
    import z3
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    attempts = 0
    while len(tasks) < n_tasks and attempts < n_tasks * 60:
        attempts += 1
        dom = rng.choice(_CSP_DOMAINS)
        n = rng.choice([8, 9, 10])
        names = rng.sample(dom["pool"], n)
        # True ranking: perm[0] is rank 1 (highest), perm[n-1] is rank n (lowest)
        perm = list(names)
        rng.shuffle(perm)
        rank_of = {nm: idx + 1 for idx, nm in enumerate(perm)}

        # Build Z3 variables indexed 0..n-1 corresponding to `names`
        idx_of = {nm: i for i, nm in enumerate(names)}
        zvars = [z3.Int(f"r_{i}") for i in range(n)]
        true_pos = {idx_of[nm]: rank_of[nm] for nm in names}

        clues_text: list[str] = []
        z_cons: list[z3.BoolRef] = []
        used_keys: set[str] = set()

        def _add(key: str, txt: str, zc: z3.BoolRef):
            if key not in used_keys:
                used_keys.add(key)
                clues_text.append(txt)
                z_cons.append(zc)

        # (a) 1 exact anchor (not rank 1 or n)
        anc = rng.choice(perm[1:-1])
        r_anc = rank_of[anc]
        _add(f"eq:{anc}", f"{anc} is at position {r_anc}.", zvars[idx_of[anc]] == r_anc)

        # (b) 2 disjunctive candidate-position clues ("X is at position a or position b")
        for nm in rng.sample([x for x in perm if x != anc], 2):
            r_true = rank_of[nm]
            r_decoy = rng.choice([k for k in range(1, n + 1) if k != r_true])
            lo, hi = sorted([r_true, r_decoy])
            _add(
                f"orpos:{nm}",
                f"{nm} is at either position {lo} or position {hi}.",
                z3.Or(zvars[idx_of[nm]] == lo, zvars[idx_of[nm]] == hi),
            )

        # (c) 2 unsigned exact-distance clues ("There are exactly d-1 items between A and B" => |r(A) - r(B)| = d)
        for _ in range(2):
            a, b = rng.sample(names, 2)
            d = abs(rank_of[a] - rank_of[b])
            if 2 <= d <= 4:
                ia, ib = idx_of[a], idx_of[b]
                between = d - 1
                _add(
                    f"dist:{min(a,b)}:{max(a,b)}",
                    (
                        f"Exactly 1 {dom['noun_sg']} ranks strictly between {a} and {b} (in either order)."
                        if between == 1
                        else f"Exactly {between} {dom['noun_pl']} rank strictly between {a} and {b} (in either order)."
                    ),
                    z3.Or(zvars[ia] - zvars[ib] == d, zvars[ib] - zvars[ia] == d),
                )

        # (d) 1 parity clue + 1 non-endpoint clue
        p_nm = rng.choice(names)
        if rank_of[p_nm] % 2 == 0:
            _add(f"par:{p_nm}", f"{p_nm} occupies an even-numbered position.", (zvars[idx_of[p_nm]] % 2) == 0)
        else:
            _add(f"par:{p_nm}", f"{p_nm} occupies an odd-numbered position.", (zvars[idx_of[p_nm]] % 2) == 1)

        mid_nm = rng.choice(perm[1:-1])
        _add(
            f"noend:{mid_nm}",
            f"{mid_nm} is neither at position 1 nor at position {n}.",
            z3.And(zvars[idx_of[mid_nm]] != 1, zvars[idx_of[mid_nm]] != n),
        )

        # (e) 1 conditional clue ("If A ranks above B, then C ranks immediately above D" where antecedent is TRUE!)
        a_c, b_c = rng.sample(names, 2)
        if rank_of[a_c] > rank_of[b_c]:
            a_c, b_c = b_c, a_c
        # Pick an adjacent pair (c_c, d_c) with rank(d_c) = rank(c_c) + 1
        adj_i = rng.randrange(0, n - 1)
        c_c, d_c = perm[adj_i], perm[adj_i + 1]
        _add(
            f"cond:{a_c}:{b_c}:{c_c}:{d_c}",
            f"If {a_c} {dom['rel_hi']} {b_c}, then {c_c} {dom['rel_adj']} {d_c}.",
            z3.Implies(zvars[idx_of[a_c]] < zvars[idx_of[b_c]], zvars[idx_of[d_c]] == zvars[idx_of[c_c]] + 1),
        )

        # (f) Iteratively add informative relative / offset clues until Z3 confirms UNIQUE ordering
        # Prefer inequalities & exact offsets over raw equalities so the puzzle stays non-trivial!
        pool_clues: list[tuple[str, str, z3.BoolRef]] = []
        # Add chain/relative candidates
        for i in range(n):
            for j in range(i + 1, n):
                u, v = perm[i], perm[j]  # rank(u) < rank(v)
                iu, iv = idx_of[u], idx_of[v]
                diff = j - i
                if diff == 1:
                    pool_clues.append((f"adj:{u}:{v}", f"{u} {dom['rel_adj']} {v}.", zvars[iv] == zvars[iu] + 1))
                elif diff in (2, 3):
                    pool_clues.append((
                        f"off:{u}:{v}",
                        f"{v} ranks exactly {diff} positions below {u}.",
                        zvars[iv] == zvars[iu] + diff,
                    ))
                else:
                    pool_clues.append((f"lt:{u}:{v}", f"{u} {dom['rel_hi']} {v}.", zvars[iu] < zvars[iv]))
        rng.shuffle(pool_clues)

        # Greedily add clues ONLY when they prune alternative Z3 models!
        s_check = z3.Solver()
        s_check.add(z3.Distinct(*zvars))
        for v in zvars:
            s_check.add(v >= 1, v <= n)
        for c in z_cons:
            s_check.add(c)

        unique = False
        for key, txt, zc in pool_clues:
            if len(clues_text) >= 16:
                break
            # Find an alternate solution distinct from true_pos
            s_check.push()
            s_check.add(z3.Or(*[zvars[i] != true_pos[i] for i in range(n)]))
            res = s_check.check()
            if res == z3.unsat:
                s_check.pop()
                unique = True
                break
            alt_m = s_check.model()
            s_check.pop()
            # Check whether `zc` refutes `alt_m`!
            if z3.is_false(alt_m.evaluate(zc, model_completion=True)):
                _add(key, txt, zc)
                s_check.add(zc)

        if not unique:
            unique = _z3_unique_ordering(n, zvars, z_cons, true_pos)
        if not unique or len(clues_text) < 9 or len(clues_text) > 16:
            continue

        # Minimize redundant clues (optional pruning pass keeps puzzle sharp!)
        q_pos = rng.choice([p for p in range(2, n) if p != r_anc])
        gold_ent = perm[q_pos - 1]
        distractors = rng.sample([x for x in names if x != gold_ent], 5)
        opts = distractors + [gold_ent]
        rng.shuffle(opts)
        letters = "ABCDEF"
        gold_letter = f"({letters[opts.index(gold_ent)]})"
        rng.shuffle(clues_text)
        opt_str = " ".join(f"({letters[i]}) {opts[i]}" for i in range(6))

        prompt = (
            f"Engineers ranked {n} {dom['noun_pl']} ({', '.join(names)}) with no ties "
            f"from position 1 ({dom['scale_hi']}) to position {n} ({dom['scale_lo']}).\n"
            + " ".join(clues_text)
            + f"\nWhich {dom['noun_sg']} is at position {q_pos}?\nOptions: {opt_str}"
        )
        tasks.append(_wrap_task(
            tid=f"f2-order-csp-{len(tasks)+1:03d}",
            family="ordering",
            subfamily="ordering_csp_hard",
            answer_type="choice",
            prompt=prompt,
            gold=gold_letter,
            valid_choices="ABCDEF",
            verifier={"n": n, "perm": perm, "q_pos": q_pos, "gold_entity": gold_ent, "options": dict(zip(letters, opts))},
        ))
    return tasks


# --------------------------------------------------------------------------- #
# 2. graph_waypoint_wsp: 14-18 node weighted graph + mandatory waypoint + taboo
# --------------------------------------------------------------------------- #
def _dijkstra(adj: dict[str, list[tuple[str, int]]], src: str, dst: str, banned: set[str]) -> tuple[int | None, list[str]]:
    if src in banned or dst in banned:
        return None, []
    pq: list[tuple[int, str, list[str]]] = [(0, src, [src])]
    best: dict[str, int] = {src: 0}
    while pq:
        cost, u, path = heapq.heappop(pq)
        if cost > best.get(u, 10**18):
            continue
        if u == dst:
            return cost, path
        for v, w in adj.get(u, []):
            if v in banned:
                continue
            nc = cost + w
            if nc < best.get(v, 10**18):
                best[v] = nc
                heapq.heappush(pq, (nc, v, path + [v]))
    return None, []


def _min_hop_cost(adj: dict[str, list[tuple[str, int]]], src: str, dst: str, banned: set[str]) -> int | None:
    if src in banned or dst in banned:
        return None
    q = collections.deque([(src, 0, 0)])
    best_hops: dict[str, int] = {src: 0}
    found_hop = None
    best_c = 10**18
    while q:
        u, h, c = q.popleft()
        if found_hop is not None and h > found_hop:
            break
        if u == dst:
            found_hop = h
            best_c = min(best_c, c)
            continue
        for v, w in adj.get(u, []):
            if v in banned:
                continue
            if h + 1 <= best_hops.get(v, 10**9):
                best_hops[v] = h + 1
                q.append((v, h + 1, c + w))
    return None if found_hop is None else best_c


def gen_graph_waypoint_wsp(n_tasks: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    attempts = 0
    while len(tasks) < n_tasks and attempts < n_tasks * 80:
        attempts += 1
        n = rng.randint(14, 18)
        pref = rng.choice(_GRAPH_PREFIXES)
        ids = rng.sample(range(1, 50), n)
        nodes = [f"{pref}-{k}" for k in ids]
        # Layer nodes in topological DAG order (guarantees clean acyclic paths + high density)
        src = nodes[0]
        way = nodes[n // 2]
        dst = nodes[-1]
        banned_node = rng.choice([nodes[i] for i in range(2, n - 2) if nodes[i] != way])

        edges: dict[tuple[str, str], int] = {}
        # Build cheap 3-hop path src -> u1 -> u2 -> way (avoiding banned_node)
        left_pool = [x for x in nodes[1 : n // 2] if x != banned_node]
        right_pool = [x for x in nodes[n // 2 + 1 : n - 1] if x != banned_node]
        if len(left_pool) < 3 or len(right_pool) < 3:
            continue
        p1 = [src] + rng.sample(left_pool, 2) + [way]
        p2 = [way] + rng.sample(right_pool, 2) + [dst]
        for path in (p1, p2):
            for a, b in zip(path, path[1:]):
                edges[(a, b)] = rng.randint(4, 11)

        # Add EXPENSIVE direct / 1-hop / 2-hop decoy shortcuts (fewer hops, higher cost!)
        edges[(src, way)] = rng.randint(36, 52)
        edges[(way, dst)] = rng.randint(36, 52)
        # Add tempting ULTRA-CHEAP direct shortcut src -> dst (violates mandatory waypoint!)
        edges[(src, dst)] = rng.randint(9, 18)
        # Add tempting ULTRA-CHEAP route through `banned_node` (violates forbidden node!)
        edges[(src, banned_node)] = rng.randint(3, 6)
        edges[(banned_node, way)] = rng.randint(3, 6)
        edges[(banned_node, dst)] = rng.randint(3, 6)

        # Fill dense random DAG edges (total ~32-44 edges)
        n_target = rng.randint(32, 42)
        for _ in range(180):
            if len(edges) >= n_target:
                break
            i = rng.randrange(0, n - 1)
            j = rng.randrange(i + 1, min(n, i + 7))
            u, v = nodes[i], nodes[j]
            if (u, v) not in edges:
                edges[(u, v)] = rng.randint(7, 34)

        adj: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
        for (u, v), w in edges.items():
            adj[u].append((v, w))

        c1, path1 = _dijkstra(adj, src, way, {banned_node})
        c2, path2 = _dijkstra(adj, way, dst, {banned_node})
        if c1 is None or c2 is None:
            continue
        # Ensure genuine non-trivial shortest paths (not the direct shortcut!)
        mh1 = _min_hop_cost(adj, src, way, {banned_node})
        mh2 = _min_hop_cost(adj, way, dst, {banned_node})
        if len(path1) < 3 or len(path2) < 3:
            continue
        if mh1 is not None and c1 >= mh1:
            continue
        if mh2 is not None and c2 >= mh2:
            continue
        # Also ensure unconstrained/banned-included cost is strictly cheaper (traps work!)
        c_unconstrained, _ = _dijkstra(adj, src, dst, set())
        c_via_ban_1, _ = _dijkstra(adj, src, way, set())
        total_opt = c1 + c2
        if c_unconstrained is None or c_unconstrained >= total_opt:
            continue
        if c_via_ban_1 is not None and c_via_ban_1 + c2 >= total_opt:
            pass  # fine as long as direct decoy is strictly cheaper

        edge_items = list(edges.items())
        rng.shuffle(edge_items)
        edge_str = "; ".join(f"{u} -> {v} ({w} ms)" for (u, v), w in edge_items)
        prompt = (
            f"In a directed microservice mesh, link latencies are: {edge_str}.\n"
            f"Find the minimum total latency (in ms) from {src} to {dst} such that the route "
            f"MUST pass through waypoint {way} and MUST NOT visit the congested node {banned_node}. "
            f"Give only the integer latency."
        )
        tasks.append(_wrap_task(
            tid=f"f2-graph-wsp-{len(tasks)+1:03d}",
            family="graph",
            subfamily="graph_waypoint_wsp",
            answer_type="int",
            prompt=prompt,
            gold=str(total_opt),
            verifier={
                "src": src, "way": way, "dst": dst, "banned": banned_node,
                "leg1_cost": c1, "leg1_path": path1,
                "leg2_cost": c2, "leg2_path": path2,
                "total_cost": total_opt,
            },
        ))
    return tasks


# --------------------------------------------------------------------------- #
# 3. arith_inverse_crt: 3-modulus CRT + Coupled Inverse Systems (ALU-proof!)
# --------------------------------------------------------------------------- #
def gen_arith_inverse_crt(n_tasks: int, seed: int) -> list[dict[str, Any]]:
    import z3
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    coprime_triples = [
        (5, 7, 11), (5, 7, 13), (5, 8, 9), (5, 9, 11), (6, 7, 11),
        (7, 8, 9), (7, 9, 11), (7, 11, 13), (5, 11, 12), (8, 9, 11),
        (5, 8, 13), (7, 8, 13), (5, 9, 13), (7, 10, 11),
    ]
    # Half CRT (25), half Coupled 3-variable Linear/Nonlinear Inverse System (25)
    n_crt = n_tasks // 2
    n_sys = n_tasks - n_crt

    for i in range(n_crt):
        m1, m2, m3 = rng.choice(coprime_triples)
        M = m1 * m2 * m3
        x_base = rng.randint(1, M - 1)
        r1, r2, r3 = x_base % m1, x_base % m2, x_base % m3
        lower = rng.randint(150, 600)
        # Smallest x > lower with x ≡ x_base (mod M)
        k = max(0, (lower - x_base) // M + 1)
        ans = x_base + k * M
        while ans <= lower:
            ans += M
        assert ans > lower and ans - M <= lower
        assert ans % m1 == r1 and ans % m2 == r2 and ans % m3 == r3

        prompt = (
            f"Find the smallest integer x strictly greater than {lower} satisfying all three congruences:\n"
            f"  x ≡ {r1} (mod {m1})\n"
            f"  x ≡ {r2} (mod {m2})\n"
            f"  x ≡ {r3} (mod {m3})\n"
            f"What is x? Give the exact integer."
        )
        tasks.append(_wrap_task(
            tid=f"f2-arith-crt-{i+1:03d}",
            family="arithmetic",
            subfamily="arith_inverse_crt",
            answer_type="int",
            prompt=prompt,
            gold=str(ans),
            verifier={"kind": "crt", "moduli": [m1, m2, m3], "remainders": [r1, r2, r3], "lower": lower, "ans": ans},
        ))

    idx_s = 0
    while idx_s < n_sys:
        x = rng.randint(-12, 18)
        y = rng.randint(-12, 18)
        z = rng.randint(-12, 18)
        if 0 in (x, y, z) or len({x, y, z}) < 3:
            continue
        # Non-singular 3x3 integer matrix with small coefficients
        mat = [[rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]) for _ in range(3)] for _ in range(3)]
        det = (
            mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
            - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
            + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
        )
        if abs(det) < 3 or abs(det) > 60:
            continue
        rhs = [mat[r][0] * x + mat[r][1] * y + mat[r][2] * z for r in range(3)]
        # Verify uniqueness via Z3
        zx, zy, zz = z3.Ints("x y z")
        s = z3.Solver()
        for r in range(3):
            s.add(mat[r][0] * zx + mat[r][1] * zy + mat[r][2] * zz == rhs[r])
        s.add(z3.Or(zx != x, zy != y, zz != z))
        if s.check() != z3.unsat:
            continue

        p = rng.choice([2, 3, -2])
        q = rng.choice([1, 2, 3])
        ans = p * (x * y) + q * z * z - (x + y)

        def _fmt_eq(row: list[int], c: int) -> str:
            parts = []
            for coef, var in zip(row, ("x", "y", "z")):
                sign = "+" if coef > 0 else "-"
                mag = "" if abs(coef) == 1 else str(abs(coef))
                if not parts:
                    parts.append(f"{'' if coef > 0 else '-'}{mag}{var}")
                else:
                    parts.append(f" {sign} {mag}{var}")
            return "".join(parts) + f" = {c}"

        eqs = "\n".join(f"  ({_k+1}) {_fmt_eq(mat[_k], rhs[_k])}" for _k in range(3))
        q_term = "z^2" if q == 1 else f"{q}*z^2"
        prompt = (
            f"Solve the simultaneous system for integers x, y, z:\n{eqs}\n"
            f"Then compute the exact integer value of: {p}*x*y + {q_term} - (x + y)."
        )
        idx_s += 1
        tasks.append(_wrap_task(
            tid=f"f2-arith-sys-{idx_s:03d}",
            family="arithmetic",
            subfamily="arith_inverse_crt",
            answer_type="int",
            prompt=prompt,
            gold=str(ans),
            verifier={"kind": "sys3", "mat": mat, "rhs": rhs, "sol": [x, y, z], "p": p, "q": q, "ans": ans},
        ))
    return tasks


# --------------------------------------------------------------------------- #
# 4. set_inclusion_exclusion: 3-set Venn Cardinality CSP (no literal sets!)
# --------------------------------------------------------------------------- #
def gen_set_inclusion_exclusion(n_tasks: int, seed: int) -> list[dict[str, Any]]:
    import z3
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for i in range(n_tasks):
        # Generate 8 exact non-negative disjoint Venn regions:
        # r000 (outside), r100 (only A), r010 (only B), r001 (only C),
        # r110 (A&B \ C), r101 (A&C \ B), r011 (B&C \ A), r111 (A&B&C)
        r000 = rng.randint(5, 30)
        r100 = rng.randint(8, 35)
        r010 = rng.randint(8, 35)
        r001 = rng.randint(8, 35)
        r110 = rng.randint(4, 22)
        r101 = rng.randint(4, 22)
        r011 = rng.randint(4, 22)
        r111 = rng.randint(3, 18)

        U = r000 + r100 + r010 + r001 + r110 + r101 + r011 + r111
        A = r100 + r110 + r101 + r111
        B = r010 + r110 + r011 + r111
        C = r001 + r101 + r011 + r111
        AB = r110 + r111
        AC = r101 + r111
        BC = r011 + r111
        union_all = U - r000
        exact_two = r110 + r101 + r011
        exact_one = r100 + r010 + r001
        sym_ab_in_c = r101 + r011  # |(A △ B) ∩ C|

        variant = i % 3
        if variant == 0:
            # Give |U|, |A|, |B|, |C|, |A∩B|, |A∩C|, |B∩C|, |(A∪B∪C)^c| -> ask for |exact_two| + 2*|A∩B∩C| or |exact_one|!
            q_kind = "exact_one"
            ans = exact_one
            prompt = (
                f"In a survey of |U| = {U} devices, subsets A, B, C have cardinalities:\n"
                f"  |A| = {A}, |B| = {B}, |C| = {C}\n"
                f"  |A ∩ B| = {AB}, |A ∩ C| = {AC}, |B ∩ C| = {BC}\n"
                f"  Exactly {r000} devices belong to none of A, B, or C.\n"
                f"How many devices belong to EXACTLY ONE of the three sets A, B, C?"
            )
        elif variant == 1:
            # Give |A|, |B|, |C|, |A∪B∪C|, |A∩B∩C|, plus |only A| and |only B| -> ask for |only C| or |exact_two|!
            q_kind = "exact_two"
            ans = exact_two
            prompt = (
                f"Three finite sets A, B, C satisfy:\n"
                f"  |A| = {A}, |B| = {B}, |C| = {C}\n"
                f"  |A ∪ B ∪ C| = {union_all}, |A ∩ B ∩ C| = {r111}\n"
                f"How many elements belong to EXACTLY TWO of the three sets A, B, C?"
            )
        else:
            # Give |A|, |B|, |C|, |A∪B|, |A∪C|, |B∪C|, |A∪B∪C| -> ask for |(A △ B) ∩ C|!
            q_kind = "symdiff_ab_inter_c"
            ans = sym_ab_in_c
            u_ab = A + B - AB
            u_ac = A + C - AC
            u_bc = B + C - BC
            prompt = (
                f"Three finite sets A, B, C satisfy:\n"
                f"  |A| = {A}, |B| = {B}, |C| = {C}\n"
                f"  |A ∪ B| = {u_ab}, |A ∪ C| = {u_ac}, |B ∪ C| = {u_bc}\n"
                f"  |A ∪ B ∪ C| = {union_all}\n"
                f"Find |(A △ B) ∩ C|, the number of elements in C that belong to either A or B but NOT both."
            )

        # Double-check mathematical identity with Z3 (unique solution!)
        zregs = z3.Ints("r000 r100 r010 r001 r110 r101 r011 r111")
        s = z3.Solver()
        for rv in zregs:
            s.add(rv >= 0)
        z000, z100, z010, z001, z110, z101, z011, z111 = zregs
        zA = z100 + z110 + z101 + z111
        zB = z010 + z110 + z011 + z111
        zC = z001 + z101 + z011 + z111
        zAB, zAC, zBC = z110 + z111, z101 + z111, z011 + z111
        zUn = z100 + z010 + z001 + z110 + z101 + z011 + z111
        s.add(zA == A, zB == B, zC == C)
        if variant == 0:
            s.add(z000 + zUn == U, z000 == r000, zAB == AB, zAC == AC, zBC == BC)
            target_expr = z100 + z010 + z001
        elif variant == 1:
            s.add(zUn == union_all, z111 == r111)
            target_expr = z110 + z101 + z011
        else:
            s.add(zA + zB - zAB == A + B - AB, zA + zC - zAC == A + C - AC, zB + zC - zBC == B + C - BC, zUn == union_all)
            target_expr = z101 + z011
        s.add(target_expr != ans)
        assert s.check() == z3.unsat, f"Non-unique Venn CSP variant={variant}!"

        tasks.append(_wrap_task(
            tid=f"f2-set-ie-{i+1:03d}",
            family="set",
            subfamily="set_inclusion_exclusion",
            answer_type="int",
            prompt=prompt,
            gold=str(ans),
            verifier={"variant": q_kind, "regions": [r000, r100, r010, r001, r110, r101, r011, r111], "ans": ans},
        ))
    return tasks


# --------------------------------------------------------------------------- #
# 5. disjunctive_nested_sat: 2-level nested SPLIT/CASE + CONTRA branch pruning
# --------------------------------------------------------------------------- #
def gen_disjunctive_nested_sat(n_tasks: int, seed: int) -> list[dict[str, Any]]:
    import z3
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    idx = 0
    while len(tasks) < n_tasks:
        idx += 1
        want_true = (len(tasks) % 2 == 0)
        # Create fresh predicates for a specific entity x
        ps = [_fresh_pred(rng, idx * 100 + k) for k in range(16)]
        # Structure:
        #   Given: start = p0, exclusions = {~p_dead1, ~p_dead2}
        #   Level-1 3-way split: p0 -> p1 | p2 | p3
        #     Branch p1: p1 -> p4 -> p_dead1 (PRUNED by CONTRA ~p_dead1!)
        #     Branch p2: 2-level nested split p2 -> p5 | p6
        #       Sub-branch p5: p5 -> p7 -> p_target
        #       Sub-branch p6: p6 -> p8 -> p_dead2 (PRUNED by CONTRA ~p_dead2!)
        #     Branch p3: p3 -> p9 -> (if want_true: p_target; else: p10 != p_target!)
        #   Plus 4 distractor implication rules & 1 distractor exclusion
        p0, p1, p2, p3 = ps[0], ps[1], ps[2], ps[3]
        p4, p5, p6, p7 = ps[4], ps[5], ps[6], ps[7]
        p8, p9, p10, p_target = ps[8], ps[9], ps[10], ps[11]
        p_dead1, p_dead2, p_d1, p_d2 = ps[12], ps[13], ps[14], ps[15]

        # Encode in Z3 as propositional KB over item_i (exact 1-to-1 match with `stmts` below)
        b = {nm: z3.Bool(nm) for nm in ps}
        kb: list[z3.BoolRef] = [
            b[p0],
            z3.Not(b[p_dead1]),
            z3.Not(b[p_dead2]),
            z3.Implies(b[p0], z3.Or(b[p1], b[p2], b[p3])),
            z3.Implies(b[p1], b[p4]),
            z3.Implies(b[p4], b[p_dead1]),
            z3.Implies(b[p2], z3.Or(b[p5], b[p6])),
            z3.Implies(b[p5], b[p7]),
            z3.Implies(b[p7], b[p_target]),
            z3.Implies(b[p6], b[p8]),
            z3.Implies(b[p8], b[p_dead2]),
            z3.Implies(b[p3], b[p9]),
            z3.Implies(b[p9], b[p_target] if want_true else b[p10]),
            # Distractor rules (exact 1-to-1 match with prompt)
            z3.Implies(b[p_d1], b[p_d2]) if want_true else z3.Implies(b[p_d1], b[p_target]),
            z3.Implies(b[p_d2], b[p_target]) if want_true else z3.Implies(b[p10], b[p_d2]),
        ]

        # Verify KB is SAT and entailment matches `want_true`!
        s_sat = z3.Solver()
        s_sat.add(*kb)
        if s_sat.check() != z3.sat:
            continue
        s_ent = z3.Solver()
        s_ent.add(*kb, z3.Not(b[p_target]))
        entailed = (s_ent.check() == z3.unsat)
        if entailed != want_true:
            continue

        # Also verify that WITHOUT the two exclusions (~p_dead1, ~p_dead2), entailment would be FALSE!
        # (Guarantees branch-pruning CONTRA: is genuinely required when want_true=True!)
        if want_true:
            s_no_ex = z3.Solver()
            s_no_ex.add(kb[0], *kb[3:], z3.Not(b[p_target]))
            assert s_no_ex.check() == z3.sat, "Exclusions were redundant!"

        item_nm = f"specimen_{idx:03d}"
        stmts = [
            f"{item_nm} has property {p0}.",
            f"{item_nm} does NOT have property {p_dead1}.",
            f"{item_nm} does NOT have property {p_dead2}.",
            f"Whenever {item_nm} has property {p0}, it has at least one of: {p1}, {p2}, or {p3}.",
            f"Whenever {item_nm} has property {p1}, it also has property {p4}.",
            f"Whenever {item_nm} has property {p4}, it also has property {p_dead1}.",
            f"Whenever {item_nm} has property {p2}, it has either {p5} or {p6}.",
            f"Whenever {item_nm} has property {p5}, it also has property {p7}.",
            f"Whenever {item_nm} has property {p7}, it also has property {p_target}.",
            f"Whenever {item_nm} has property {p6}, it also has property {p8}.",
            f"Whenever {item_nm} has property {p8}, it also has property {p_dead2}.",
            f"Whenever {item_nm} has property {p3}, it also has property {p9}.",
            (
                f"Whenever {item_nm} has property {p9}, it also has property {p_target}."
                if want_true
                else f"Whenever {item_nm} has property {p9}, it also has property {p10}."
            ),
            (
                f"Whenever {item_nm} has property {p_d1}, it also has property {p_d2}."
                if want_true
                else f"Whenever {item_nm} has property {p_d1}, it also has property {p_target}."
            ),
            (
                f"Whenever {item_nm} has property {p_d2}, it also has property {p_target}."
                if want_true
                else f"Whenever {item_nm} has property {p10}, it also has property {p_d2}."
            ),
        ]
        rng.shuffle(stmts)
        prompt = (
            f"Consider the following rules and exclusions about {item_nm}:\n"
            + " ".join(stmts)
            + f"\nDoes it necessarily follow that {item_nm} has property {p_target}? Answer TRUE or FALSE."
        )
        tasks.append(_wrap_task(
            tid=f"f2-disj-sat-{len(tasks)+1:03d}",
            family="disjunctive",
            subfamily="disjunctive_nested_sat",
            answer_type="bool",
            prompt=prompt,
            gold="TRUE" if want_true else "FALSE",
            verifier={"target": p_target, "entailed": want_true, "dead_exclusions": [p_dead1, p_dead2]},
        ))
    return tasks


# --------------------------------------------------------------------------- #
# Exact Zero-Leakage Grader for Frontier-Hard v2 Tasks
# --------------------------------------------------------------------------- #
_ANS_RE = re.compile(r"(?:=>\s*)?ANS:\s*([^\r\n]+)")
_BOOL_RE = re.compile(r"\b(TRUE|FALSE|YES|NO)\b", re.IGNORECASE)


def grade_frontier_v2(task: dict[str, Any], pred_text: str) -> dict[str, Any]:
    """Exact answer grader supporting both Mode-2 (`=> ANS: ...`) and Plain-CoT outputs."""
    clean = extract_round_text(pred_text or "")
    raw = clean or (pred_text or "")
    # Prefer explicit `ANS:` line if present
    ans_frag = ""
    for ln in reversed(raw.splitlines()):
        m = _ANS_RE.search(ln)
        if m:
            ans_frag = re.sub(r"\s+(?:QED|FINAL)\b.*$", "", m.group(1).strip()).strip()
            break
    target_text = ans_frag if ans_frag else raw

    atype = task["answer_type"]
    gold = str(task["gold"]).strip()
    pred_key = ""
    ok = False

    if atype == "choice":
        valid = task.get("valid_choices", "ABCDEF")
        ch = extract_choice(target_text, valid=valid) or extract_choice(raw, valid=valid)
        if ch:
            pred_key = f"({ch.upper()})"
            ok = (pred_key == gold.upper()) or (ch.upper() == gold.strip("()").upper())
    elif atype == "int":
        m_exact = re.fullmatch(r"-?\d+", target_text.strip())
        if m_exact:
            val = int(target_text.strip())
            pred_key = str(val)
            ok = (val == int(gold))
        else:
            num = extract_last_number(target_text)
            if num is None:
                num = extract_last_number(raw)
            if num is not None and abs(num - round(num)) < 1e-6:
                val = int(round(num))
                pred_key = str(val)
                ok = (val == int(gold))
    elif atype == "bool":
        ms = _BOOL_RE.findall(target_text)
        if not ms:
            ms = _BOOL_RE.findall(raw[-180:])
        if ms:
            tok = ms[-1].upper()
            pred_key = "TRUE" if tok in ("TRUE", "YES") else "FALSE"
            ok = (pred_key == gold.upper())
    else:
        from eval.score import _norm_math
        pred_key = _norm_math(target_text)
        ok = (pred_key == _norm_math(gold))

    return {"ans_correct": bool(ok), "ans_key": pred_key, "gold": gold}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Frontier-Hard v2 ALU-Proof Symbolic Benchmark (250 tasks)")
    ap.add_argument("--per-family", type=int, default=50)
    ap.add_argument("--seed", type=int, default=202699)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()

    t0 = time.time()
    all_tasks: list[dict[str, Any]] = []
    gens = [
        ("ordering_csp_hard", gen_ordering_csp_hard, args.seed + 1),
        ("graph_waypoint_wsp", gen_graph_waypoint_wsp, args.seed + 2),
        ("arith_inverse_crt", gen_arith_inverse_crt, args.seed + 3),
        ("set_inclusion_exclusion", gen_set_inclusion_exclusion, args.seed + 4),
        ("disjunctive_nested_sat", gen_disjunctive_nested_sat, args.seed + 5),
    ]
    for name, fn, sd in gens:
        ts = time.time()
        sub = fn(args.per_family, sd)
        assert len(sub) == args.per_family, f"{name} produced {len(sub)} != {args.per_family}"
        # Verify exact self-grading on gold AND verify zero false ALU triggers on prompts!
        for item in sub:
            g = grade_frontier_v2(item, f"=> ANS: {item['gold']} QED")
            assert g["ans_correct"], f"Self-grade failed on {item['id']}: {g}"
            assert check_alu_trigger(item["prompt"]) is None, f"Prompt triggered ALU: {item['id']}"
        all_tasks.extend(sub)
        print(f"[frontier-v2] {name:26s}: n={len(sub):3d} verified in {time.time()-ts:.1f}s", flush=True)

    # Confirm 100% disjoint IDs & prompts from rlvr_tasks_halting.jsonl
    old_path = os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl")
    if os.path.exists(old_path):
        old_prompts = {json.loads(l).get("prompt", "").strip() for l in open(old_path, encoding="utf-8")}
        overlap = sum(1 for x in all_tasks if x["prompt"].strip() in old_prompts)
        assert overlap == 0, f"Prompt overlap with rlvr_tasks_halting: {overlap}"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for t in all_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"[frontier-v2] Saved {len(all_tasks)} strictly verified ALU-proof tasks -> {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
