"""100% Procedural Competitive `stdin/stdout` Algorithmic Dataset Builder (`build_v6_stdin_algo_tasks.py`).

ZERO external benchmark contamination (no APPS / Codeforces / LiveCodeBench / HumanEval text).
Generates 8 families x 2 distinct algorithmic templates (= 16 competitive programming archetypes)
in authentic `stdin/stdout` format with embedded `Sample Input 1/2` & `Sample Output 1/2` blocks
(100% parseable by `grounded_exec_loop.extract_public_samples_from_prompt`), independent small-N
brute-force oracle cross-verification, hidden edge cases, and large-N timed stress tests that
reject suboptimal `O(N^2)` / `O(N!)` solutions!

Usage:
  python -u build_v6_stdin_algo_tasks.py --per-family 150 --holdout-per-family 20 --verify-gold-sample 16
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import itertools
import json
import math
import os
import random
import sys
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from grounded_exec_loop import extract_public_samples_from_prompt
from verify_v6_stdin_algo import grade_v6_stdin_plain, normalize_stdout

MOD_1E97 = 1_000_000_007
MOD_998 = 998_244_353


def _fmt_prompt(title: str, story: str, input_spec: str, output_spec: str, pub_cases: list[dict[str, str]]) -> str:
    parts = [
        f"Problem: {title}",
        "",
        story.strip(),
        "",
        "Input:",
        input_spec.strip(),
        "",
        "Output:",
        output_spec.strip(),
        "",
    ]
    for idx, c in enumerate(pub_cases, 1):
        parts.extend([
            f"Sample Input {idx}:",
            c["stdin"].rstrip("\n"),
            "",
            f"Sample Output {idx}:",
            c["expected"].rstrip("\n"),
            "",
        ])
    parts.append("Write a complete Python 3 program that reads from standard input and writes to standard output.")
    return "\n".join(parts)


# =========================================================================== #
# Family 1: stdin_dp_state_machine (2 templates)
# =========================================================================== #
def _solve_switch_cost(cases: list[tuple[int, int, list[tuple[int, int, int]]]]) -> str:
    out = []
    for n, pen, rows in cases:
        dp0, dp1, dp2 = rows[0]
        for i in range(1, n):
            a, b, c = rows[i]
            n0 = a + max(dp0, dp1 - pen, dp2 - pen)
            n1 = b + max(dp1, dp0 - pen, dp2 - pen)
            n2 = c + max(dp2, dp0 - pen, dp1 - pen)
            dp0, dp1, dp2 = n0, n1, n2
        out.append(str(max(dp0, dp1, dp2)))
    return "\n".join(out)


def _brute_switch_cost(n: int, pen: int, rows: list[tuple[int, int, int]]) -> int:
    best = -(10**18)
    for seq in itertools.product((0, 1, 2), repeat=n):
        tot = rows[0][seq[0]]
        for i in range(1, n):
            tot += rows[i][seq[i]] - (pen if seq[i] != seq[i - 1] else 0)
        if tot > best:
            best = tot
    return best


GOLD_SWITCH_COST = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        pen = next(it)
        dp0, dp1, dp2 = next(it), next(it), next(it)
        for _ in range(n - 1):
            a, b, c = next(it), next(it), next(it)
            n0 = a + max(dp0, dp1 - pen, dp2 - pen)
            n1 = b + max(dp1, dp0 - pen, dp2 - pen)
            n2 = c + max(dp2, dp0 - pen, dp1 - pen)
            dp0, dp1, dp2 = n0, n1, n2
        out.append(str(max(dp0, dp1, dp2)))
    sys.stdout.write("\\n".join(out) + "\\n")

if __name__ == "__main__":
    main()
"""

SLOW_SWITCH_COST = """import sys, itertools
data = list(map(int, sys.stdin.read().split()))
it = iter(data)
t = next(it)
for _ in range(t):
    n = next(it); pen = next(it)
    rows = [(next(it), next(it), next(it)) for _ in range(n)]
    best = -10**18
    for seq in itertools.product((0, 1, 2), repeat=n):
        s = rows[0][seq[0]] + sum(rows[i][seq[i]] - (pen if seq[i] != seq[i-1] else 0) for i in range(1, n))
        if s > best: best = s
    print(best)
"""


def _solve_capped_streak(cases: list[tuple[int, int, list[int]]]) -> str:
    out = []
    NEG = -(10**18)
    for n, k, arr in cases:
        dp = [NEG] * (k + 1)
        dp[0] = 0
        for v in arr:
            ndp = [NEG] * (k + 1)
            ndp[0] = max(dp)
            for c in range(k):
                if dp[c] != NEG:
                    ndp[c + 1] = dp[c] + v
            dp = ndp
        out.append(str(max(dp)))
    return "\n".join(out)


def _brute_capped_streak(n: int, k: int, arr: list[int]) -> int:
    best = 0
    for mask in range(1 << n):
        streak = 0
        ok = True
        tot = 0
        for i in range(n):
            if (mask >> i) & 1:
                streak += 1
                if streak > k:
                    ok = False
                    break
                tot += arr[i]
            else:
                streak = 0
        if ok and tot > best:
            best = tot
    return best


GOLD_CAPPED_STREAK = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    NEG = -(10**18)
    out = []
    for _ in range(t):
        n = next(it)
        k = next(it)
        dp = [NEG] * (k + 1)
        dp[0] = 0
        for _ in range(n):
            v = next(it)
            ndp = [NEG] * (k + 1)
            ndp[0] = max(dp)
            for c in range(k):
                if dp[c] != NEG:
                    ndp[c + 1] = dp[c] + v
            dp = ndp
        out.append(str(max(dp)))
    sys.stdout.write("\\n".join(out) + "\\n")

if __name__ == "__main__":
    main()
"""

SLOW_CAPPED_STREAK = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); t = next(it)
for _ in range(t):
    n = next(it); k = next(it)
    arr = [next(it) for _ in range(n)]
    best = 0
    for mask in range(1 << n):
        st = 0; ok = True; s = 0
        for i in range(n):
            if (mask >> i) & 1:
                st += 1
                if st > k: ok = False; break
                s += arr[i]
            else: st = 0
        if ok and s > best: best = s
    print(best)
"""


def gen_dp_state_machine(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        def _mk_case(n_lo: int, n_hi: int, t_cnt: int, val_lo: int = -20, val_hi: int = 50):
            cs = []
            lines = [str(t_cnt)]
            for _ in range(t_cnt):
                n = rng.randint(n_lo, n_hi)
                pen = rng.randint(0, 30)
                rows = [(rng.randint(val_lo, val_hi), rng.randint(val_lo, val_hi), rng.randint(val_lo, val_hi)) for _ in range(n)]
                cs.append((n, pen, rows))
                lines.append(f"{n} {pen}")
                for a, b, c in rows:
                    lines.append(f"{a} {b} {c}")
            return "\n".join(lines) + "\n", _solve_switch_cost(cs), cs

        pub = []
        for _ in range(2):
            sin, exp, cs = _mk_case(3, 6, 2, -10, 30)
            for n, pen, rows in cs:
                assert _brute_switch_cost(n, pen, rows) == int(_solve_switch_cost([(n, pen, rows)]))
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # edge: n=1, zero penalty, huge penalty, all negative
        e_cs = [
            (1, 15, [(-5, -2, -9)]),
            (5, 0, [(rng.randint(-10, 10), rng.randint(-10, 10), rng.randint(-10, 10)) for _ in range(5)]),
            (6, 500, [(rng.randint(-10, 20), rng.randint(-10, 20), rng.randint(-10, 20)) for _ in range(6)]),
        ]
        el = [str(len(e_cs))]
        for n, pen, rows in e_cs:
            el.append(f"{n} {pen}")
            el.extend(f"{a} {b} {c}" for a, b, c in rows)
            assert _brute_switch_cost(n, pen, rows) == int(_solve_switch_cost([(n, pen, rows)]))
        hid.append({"stdin": "\n".join(el) + "\n", "expected": _solve_switch_cost(e_cs)})
        for _ in range(3):
            sin, exp, _ = _mk_case(10, 35, 3, -100, 100)
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk_case(18000, 20000, 1, -1000, 1000)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        skins = [
            ("Multi-Mode Factory Schedule", "A factory runs for N consecutive days. On day i, you must choose one of 3 operating modes (0, 1, or 2), earning profit a_i, b_i, or c_i (which may be negative). Whenever you switch to a different mode from the previous day, you pay a changeover penalty P (subtracted from total profit). Choose a mode for each day to maximize total profit."),
            ("Telemetry Mode Planner", "A satellite operates over N slots in one of 3 power states. Slot i yields utility a_i, b_i, or c_i depending on the chosen state. Changing state between consecutive slots incurs a fixed calibration cost P. Maximize the total net utility across all N slots."),
        ]
        title, story = skins[idx % len(skins)]
        prompt = _fmt_prompt(
            title, story,
            "First line: integer T (number of test cases).\nFor each test case:\n- First line: two integers N and P (1 <= N <= 25000, 0 <= P <= 10^6).\n- Next N lines: three space-separated integers a_i b_i c_i (-10^6 <= a_i, b_i, c_i <= 10^6).",
            "For each test case, print a single integer: the maximum achievable total profit.",
            pub,
        )
        return {
            "id": f"v6_dp_sw_{idx:04d}", "subfamily": "stdin_dp_state_machine", "template": "switch_cost_dp",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_SWITCH_COST, "slow_code": SLOW_SWITCH_COST,
        }
    else:
        def _mk_case(n_lo: int, n_hi: int, t_cnt: int, k_hi: int = 4):
            cs = []
            lines = [str(t_cnt)]
            for _ in range(t_cnt):
                n = rng.randint(n_lo, n_hi)
                k = rng.randint(1, min(k_hi, max(1, n)))
                arr = [rng.randint(-15, 40) for _ in range(n)]
                cs.append((n, k, arr))
                lines.append(f"{n} {k}")
                lines.append(" ".join(map(str, arr)))
            return "\n".join(lines) + "\n", _solve_capped_streak(cs), cs

        pub = []
        for _ in range(2):
            sin, exp, cs = _mk_case(4, 9, 2, 3)
            for n, k, arr in cs:
                assert _brute_capped_streak(n, k, arr) == int(_solve_capped_streak([(n, k, arr)]))
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        e_cs = [
            (5, 1, [-5, -1, -9, -2, -3]),  # all negative -> pick nothing = 0
            (6, 1, [10, 20, 15, 30, 5, 25]),
            (8, 3, [rng.randint(-5, 30) for _ in range(8)]),
        ]
        el = [str(len(e_cs))]
        for n, k, arr in e_cs:
            el.append(f"{n} {k}")
            el.append(" ".join(map(str, arr)))
            assert _brute_capped_streak(n, k, arr) == int(_solve_capped_streak([(n, k, arr)]))
        hid.append({"stdin": "\n".join(el) + "\n", "expected": _solve_capped_streak(e_cs)})
        for _ in range(3):
            sin, exp, _ = _mk_case(15, 60, 3, 4)
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk_case(15000, 18000, 1, 4)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        skins = [
            ("Capped Consecutive Workload", "You are given a sequence of N optional jobs with integer rewards v_1, ..., v_N (which may be negative). You may choose any subset of jobs (possibly empty, for reward 0), subject to the rule that you NEVER select more than K consecutive jobs. Find the maximum total reward."),
            ("Cooldown Bonus Collector", "An agent walks past N checkpoints with scores v_1, ..., v_N. At each checkpoint, it can either collect the score or skip it, but it may never collect from more than K consecutive checkpoints in a row. Return the maximum total score achievable (collecting nothing yields 0)."),
        ]
        title, story = skins[(idx // 2) % len(skins)]
        prompt = _fmt_prompt(
            title, story,
            "First line: integer T (number of test cases).\nFor each test case:\n- First line: two integers N and K (1 <= N <= 25000, 1 <= K <= 5).\n- Second line: N space-separated integers v_1 ... v_N (-10^6 <= v_i <= 10^6).",
            "For each test case, print one integer: the maximum total reward.",
            pub,
        )
        return {
            "id": f"v6_dp_st_{idx:04d}", "subfamily": "stdin_dp_state_machine", "template": "capped_streak_dp",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_CAPPED_STREAK, "slow_code": SLOW_CAPPED_STREAK,
        }


# =========================================================================== #
# Family 2: stdin_graph_constrained_sp (2 templates)
# =========================================================================== #
def _solve_discount_sp(n: int, k: int, edges: list[tuple[int, int, int]]) -> str:
    adj = [[] for _ in range(n + 1)]
    for u, v, w in edges:
        adj[u].append((v, w))
    INF = 10**18
    dist = [[INF] * (k + 1) for _ in range(n + 1)]
    dist[1][0] = 0
    pq = [(0, 1, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d != dist[u][used]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v][used]:
                dist[v][used] = nd
                heapq.heappush(pq, (nd, v, used))
            if used < k:
                nd2 = d + (w // 2)
                if nd2 < dist[v][used + 1]:
                    dist[v][used + 1] = nd2
                    heapq.heappush(pq, (nd2, v, used + 1))
    ans = min(dist[n])
    return str(-1 if ans >= INF else ans)


def _bf_discount_sp(n: int, k: int, edges: list[tuple[int, int, int]]) -> int:
    INF = 10**18
    dist = [[INF] * (k + 1) for _ in range(n + 1)]
    dist[1][0] = 0
    for _ in range((n * (k + 1)) + 1):
        changed = False
        for u, v, w in edges:
            for c in range(k + 1):
                if dist[u][c] == INF:
                    continue
                if dist[u][c] + w < dist[v][c]:
                    dist[v][c] = dist[u][c] + w
                    changed = True
                if c < k and dist[u][c] + (w // 2) < dist[v][c + 1]:
                    dist[v][c + 1] = dist[u][c] + (w // 2)
                    changed = True
        if not changed:
            break
    ans = min(dist[n])
    return -1 if ans >= INF else ans


GOLD_DISCOUNT_SP = """import sys, heapq

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n, m, k = next(it), next(it), next(it)
    adj = [[] for _ in range(n + 1)]
    for _ in range(m):
        u, v, w = next(it), next(it), next(it)
        adj[u].append((v, w))
    INF = 10**18
    dist = [[INF] * (k + 1) for _ in range(n + 1)]
    dist[1][0] = 0
    pq = [(0, 1, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d != dist[u][used]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v][used]:
                dist[v][used] = nd
                heapq.heappush(pq, (nd, v, used))
            if used < k:
                nd2 = d + (w // 2)
                if nd2 < dist[v][used + 1]:
                    dist[v][used + 1] = nd2
                    heapq.heappush(pq, (nd2, v, used + 1))
    ans = min(dist[n])
    print(-1 if ans >= INF else ans)

if __name__ == "__main__":
    main()
"""

SLOW_DISCOUNT_SP = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n, m, k = next(it), next(it), next(it)
edges = [(next(it), next(it), next(it)) for _ in range(m)]
INF = 10**18
dist = [[INF] * (k + 1) for _ in range(n + 1)]
dist[1][0] = 0
for _ in range(n * (k + 1)):
    for u, v, w in edges:
        for c in range(k + 1):
            if dist[u][c] + w < dist[v][c]: dist[v][c] = dist[u][c] + w
            if c < k and dist[u][c] + (w // 2) < dist[v][c + 1]: dist[v][c + 1] = dist[u][c] + (w // 2)
ans = min(dist[n])
print(-1 if ans >= INF else ans)
"""


def _solve_toll_sp(n: int, k: int, edges: list[tuple[int, int, int, int]]) -> str:
    adj = [[] for _ in range(n + 1)]
    for u, v, w, c in edges:
        adj[u].append((v, w, c))
        adj[v].append((u, w, c))
    INF = 10**18
    dist = [[INF] * (k + 1) for _ in range(n + 1)]
    dist[1][0] = 0
    pq = [(0, 1, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d != dist[u][used]:
            continue
        for v, w, c in adj[u]:
            nu = used + c
            if nu <= k:
                nd = d + w
                if nd < dist[v][nu]:
                    dist[v][nu] = nd
                    heapq.heappush(pq, (nd, v, nu))
    ans = min(dist[n])
    return str(-1 if ans >= INF else ans)


def _bf_toll_sp(n: int, k: int, edges: list[tuple[int, int, int, int]]) -> int:
    INF = 10**18
    dist = [[INF] * (k + 1) for _ in range(n + 1)]
    dist[1][0] = 0
    dir_e = []
    for u, v, w, c in edges:
        dir_e.append((u, v, w, c))
        dir_e.append((v, u, w, c))
    for _ in range(n * (k + 1) + 1):
        changed = False
        for u, v, w, c in dir_e:
            for used in range(k + 1 - c):
                if dist[u][used] + w < dist[v][used + c]:
                    dist[v][used + c] = dist[u][used] + w
                    changed = True
        if not changed:
            break
    ans = min(dist[n])
    return -1 if ans >= INF else ans


GOLD_TOLL_SP = """import sys, heapq

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n, m, k = next(it), next(it), next(it)
    adj = [[] for _ in range(n + 1)]
    for _ in range(m):
        u, v, w, c = next(it), next(it), next(it), next(it)
        adj[u].append((v, w, c))
        adj[v].append((u, w, c))
    INF = 10**18
    dist = [[INF] * (k + 1) for _ in range(n + 1)]
    dist[1][0] = 0
    pq = [(0, 1, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d != dist[u][used]:
            continue
        for v, w, c in adj[u]:
            nu = used + c
            if nu <= k:
                nd = d + w
                if nd < dist[v][nu]:
                    dist[v][nu] = nd
                    heapq.heappush(pq, (nd, v, nu))
    ans = min(dist[n])
    print(-1 if ans >= INF else ans)

if __name__ == "__main__":
    main()
"""

SLOW_TOLL_SP = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n, m, k = next(it), next(it), next(it)
dir_e = []
for _ in range(m):
    u, v, w, c = next(it), next(it), next(it), next(it)
    dir_e.append((u, v, w, c)); dir_e.append((v, u, w, c))
INF = 10**18
dist = [[INF] * (k + 1) for _ in range(n + 1)]
dist[1][0] = 0
for _ in range(n * (k + 1)):
    for u, v, w, c in dir_e:
        for used in range(k + 1 - c):
            if dist[u][used] + w < dist[v][used + c]:
                dist[v][used + c] = dist[u][used] + w
ans = min(dist[n])
print(-1 if ans >= INF else ans)
"""


def gen_graph_constrained_sp(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        def _mk(n: int, m: int, k: int, force_disconn: bool = False):
            edges = []
            if not force_disconn:
                # ensure a backbone path 1 -> ... -> n
                perm = list(range(2, n))
                rng.shuffle(perm)
                chain = [1] + perm[: min(len(perm), max(1, n // 3))] + [n]
                for a, b in zip(chain, chain[1:]):
                    edges.append((a, b, rng.randint(2, 40)))
            while len(edges) < m:
                u = rng.randint(1, n - 1 if force_disconn else n)
                v = rng.randint(1, n - 1 if force_disconn else n)
                if u == v:
                    continue
                edges.append((u, v, rng.randint(1, 100)))
            lines = [f"{n} {len(edges)} {k}"] + [f"{u} {v} {w}" for u, v, w in edges]
            return "\n".join(lines) + "\n", _solve_discount_sp(n, k, edges), edges

        pub = []
        for _ in range(2):
            n = rng.randint(4, 7)
            k = rng.randint(1, 2)
            sin, exp, edges = _mk(n, rng.randint(n + 1, n * 2), k)
            assert _bf_discount_sp(n, k, edges) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # disconnected case -> -1
        sin_d, exp_d, ed_d = _mk(6, 7, 2, force_disconn=True)
        assert _bf_discount_sp(6, 2, ed_d) == int(exp_d) == -1
        hid.append({"stdin": sin_d, "expected": exp_d})
        # odd weights + k=0 edge
        sin_0, exp_0, ed_0 = _mk(7, 14, 0)
        assert _bf_discount_sp(7, 0, ed_0) == int(exp_0)
        hid.append({"stdin": sin_0, "expected": exp_0})
        for _ in range(3):
            sin, exp, _ = _mk(rng.randint(15, 40), rng.randint(40, 120), rng.randint(1, 3))
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(1500, 4500, 3)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Flight Route with Discount Vouchers",
            "A directed transport network has N stations (numbered 1 to N) and M one-way routes. Route i goes from u_i to v_i with base cost w_i. You hold K discount vouchers (0 <= K <= 3). When traversing any route, you may spend at most one voucher to reduce that route's cost to floor(w_i / 2). Find the minimum total cost to travel from station 1 to station N, or print -1 if station N is unreachable.",
            "First line: three integers N, M, K (2 <= N <= 2500, 0 <= M <= 8000, 0 <= K <= 3).\nNext M lines: three integers u_i v_i w_i (1 <= u_i, v_i <= N, 1 <= w_i <= 10^6).",
            "Print one integer: the minimum cost from 1 to N, or -1 if impossible.",
            pub,
        )
        return {
            "id": f"v6_gr_disc_{idx:04d}", "subfamily": "stdin_graph_constrained_sp", "template": "discount_coupons_dijkstra",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_DISCOUNT_SP, "slow_code": SLOW_DISCOUNT_SP,
        }
    else:
        def _mk(n: int, m: int, k: int, force_impossible: bool = False):
            edges = []
            if not force_impossible:
                perm = list(range(2, n))
                rng.shuffle(perm)
                chain = [1] + perm[: min(len(perm), max(1, n // 3))] + [n]
                tolls_used = 0
                for a, b in zip(chain, chain[1:]):
                    c = 1 if (tolls_used < k and rng.random() < 0.45) else 0
                    tolls_used += c
                    edges.append((a, b, rng.randint(1, 50), c))
            while len(edges) < m:
                u = rng.randint(1, n)
                v = rng.randint(1, n)
                if u == v:
                    continue
                if force_impossible and (u == n or v == n):
                    edges.append((u, v, rng.randint(1, 20), 1))
                else:
                    edges.append((u, v, rng.randint(1, 80), 1 if rng.random() < 0.4 else 0))
            lines = [f"{n} {len(edges)} {k}"] + [f"{u} {v} {w} {c}" for u, v, w, c in edges]
            return "\n".join(lines) + "\n", _solve_toll_sp(n, k, edges), edges

        pub = []
        for _ in range(2):
            n = rng.randint(5, 8)
            k = rng.randint(1, 2)
            sin, exp, ed = _mk(n, rng.randint(n + 2, n * 2), k)
            assert _bf_toll_sp(n, k, ed) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        sin_imp, exp_imp, ed_imp = _mk(6, 10, 0, force_impossible=True)
        assert _bf_toll_sp(6, 0, ed_imp) == int(exp_imp) == -1
        hid.append({"stdin": sin_imp, "expected": exp_imp})
        for _ in range(4):
            sin, exp, _ = _mk(rng.randint(15, 40), rng.randint(40, 120), rng.randint(0, 3))
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(1500, 4500, 3)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Toll-Limited Shortest Road",
            "An undirected road map has N cities (1 to N) and M bidirectional roads. Each road connects u_i and v_i with travel time w_i and a toll indicator c_i in {0, 1} (1 means it is a toll road, 0 means free). Find the minimum travel time from city 1 to city N using at most K toll roads in total, or print -1 if no valid route exists.",
            "First line: three integers N, M, K (2 <= N <= 2500, 0 <= M <= 8000, 0 <= K <= 3).\nNext M lines: four integers u_i v_i w_i c_i (1 <= u_i, v_i <= N, 1 <= w_i <= 10^6, c_i in {0, 1}).",
            "Print one integer: the minimum valid travel time from 1 to N, or -1 if impossible.",
            pub,
        )
        return {
            "id": f"v6_gr_toll_{idx:04d}", "subfamily": "stdin_graph_constrained_sp", "template": "toll_cap_bfs_dijkstra",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_TOLL_SP, "slow_code": SLOW_TOLL_SP,
        }


# =========================================================================== #
# Family 3: stdin_greedy_sweep_intervals (2 templates)
# =========================================================================== #
def _solve_moore_hodgson(jobs: list[tuple[int, int]]) -> str:
    jobs_s = sorted(jobs, key=lambda x: x[1])
    pq: list[int] = []
    tot = 0
    for d, ddl in jobs_s:
        tot += d
        heapq.heappush(pq, -d)
        if tot > ddl:
            tot += heapq.heappop(pq)
    return str(len(pq))


def _brute_moore_hodgson(jobs: list[tuple[int, int]]) -> int:
    jobs_s = sorted(jobs, key=lambda x: x[1])
    n = len(jobs_s)
    best = 0
    for mask in range(1 << n):
        cnt = mask.bit_count()
        if cnt <= best:
            continue
        t = 0
        ok = True
        for i in range(n):
            if (mask >> i) & 1:
                t += jobs_s[i][0]
                if t > jobs_s[i][1]:
                    ok = False
                    break
        if ok:
            best = cnt
    return best


GOLD_MOORE_HODGSON = """import sys, heapq

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n = next(it)
    jobs = [(next(it), next(it)) for _ in range(n)]
    jobs.sort(key=lambda x: x[1])
    pq = []
    tot = 0
    for d, ddl in jobs:
        tot += d
        heapq.heappush(pq, -d)
        if tot > ddl:
            tot += heapq.heappop(pq)
    print(len(pq))

if __name__ == "__main__":
    main()
"""

SLOW_MOORE_HODGSON = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n = next(it)
jobs = sorted([(next(it), next(it)) for _ in range(n)], key=lambda x: x[1])
best = 0
for mask in range(1 << n):
    t = 0; ok = True; c = 0
    for i in range(n):
        if (mask >> i) & 1:
            t += jobs[i][0]; c += 1
            if t > jobs[i][1]: ok = False; break
    if ok and c > best: best = c
print(best)
"""


def _solve_buffered_rooms(b: int, ivs: list[tuple[int, int]]) -> str:
    ev = []
    for l, r in ivs:
        ev.append((l, 1))
        ev.append((r + b, -1))
    ev.sort(key=lambda x: (x[0], x[1]))  # departures (-1) before arrivals (+1) at equal time!
    cur = best = 0
    for _, delta in ev:
        cur += delta
        if cur > best:
            best = cur
    return str(best)


def _brute_buffered_rooms(b: int, ivs: list[tuple[int, int]]) -> int:
    pts = sorted({l for l, _ in ivs})
    best = 0
    for t in pts:
        c = sum(1 for l, r in ivs if l <= t < r + b)
        if c > best:
            best = c
    return best


GOLD_BUFFERED_ROOMS = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n, b = next(it), next(it)
    ev = []
    for _ in range(n):
        l, r = next(it), next(it)
        ev.append((l, 1))
        ev.append((r + b, -1))
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        if cur > best:
            best = cur
    print(best)

if __name__ == "__main__":
    main()
"""

SLOW_BUFFERED_ROOMS = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n, b = next(it), next(it)
ivs = [(next(it), next(it)) for _ in range(n)]
best = 0
for l0, _ in ivs:
    c = sum(1 for l, r in ivs if l <= l0 < r + b)
    if c > best: best = c
print(best)
"""


def gen_greedy_sweep_intervals(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        def _mk(n: int):
            jobs = []
            for _ in range(n):
                d = rng.randint(1, 25)
                ddl = rng.randint(max(1, d - 3), max(d + 2, n * 7))
                jobs.append((d, ddl))
            lines = [str(n)] + [f"{d} {t}" for d, t in jobs]
            return "\n".join(lines) + "\n", _solve_moore_hodgson(jobs), jobs

        pub = []
        for _ in range(2):
            sin, exp, jobs = _mk(rng.randint(4, 7))
            assert _brute_moore_hodgson(jobs) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # edge: all impossible (d > ddl), identical deadlines
        e1 = [(10, 5), (8, 4), (3, 2)]
        assert _brute_moore_hodgson(e1) == 0
        hid.append({"stdin": "3\n10 5\n8 4\n3 2\n", "expected": "0"})
        for _ in range(4):
            sin, exp, _ = _mk(rng.randint(15, 80))
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(30000)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Maximum Deadline Jobs",
            "You have N independent tasks. Task i requires d_i uninterrupted hours to complete and must finish at or before deadline t_i. Starting at time 0, you can work on at most one task at a time (without preemption) and may complete chosen tasks in any order. Find the maximum number of tasks you can complete on time.",
            "First line: integer N (1 <= N <= 50000).\nNext N lines: two integers d_i t_i (1 <= d_i, t_i <= 10^9).",
            "Print one integer: the maximum number of tasks that can be completed by their deadlines.",
            pub,
        )
        return {
            "id": f"v6_gr_mh_{idx:04d}", "subfamily": "stdin_greedy_sweep_intervals", "template": "moore_hodgson_deadlines",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_MOORE_HODGSON, "slow_code": SLOW_MOORE_HODGSON,
        }
    else:
        def _mk(n: int, b: int, span: int):
            ivs = []
            for _ in range(n):
                l = rng.randint(0, span)
                r = l + rng.randint(1, max(2, span // 4))
                ivs.append((l, r))
            lines = [f"{n} {b}"] + [f"{l} {r}" for l, r in ivs]
            return "\n".join(lines) + "\n", _solve_buffered_rooms(b, ivs), ivs

        pub = []
        for _ in range(2):
            b = rng.randint(0, 5)
            sin, exp, ivs = _mk(rng.randint(5, 9), b, 20)
            assert _brute_buffered_rooms(b, ivs) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # exact boundary touching r + B == next l -> can reuse room!
        e_ivs = [(0, 5), (8, 12), (15, 20), (5, 8)]
        assert _brute_buffered_rooms(3, e_ivs) == int(_solve_buffered_rooms(3, e_ivs))
        hid.append({"stdin": "4 3\n0 5\n8 12\n15 20\n5 8\n", "expected": _solve_buffered_rooms(3, e_ivs)})
        for _ in range(4):
            sin, exp, _ = _mk(rng.randint(20, 100), rng.randint(0, 20), 200)
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(30000, 15, 100000)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Conference Rooms with Cleanup Buffer",
            "There are N events. Event i occupies a room during the half-open interval [L_i, R_i). After an event ends at R_i, the room requires a mandatory cleanup buffer of B minutes before another event may begin in that same room (so another event can start in the same room at time t if and only if t >= R_i + B). Find the minimum number of rooms needed to host all N events.",
            "First line: two integers N and B (1 <= N <= 50000, 0 <= B <= 10^6).\nNext N lines: two integers L_i R_i (0 <= L_i < R_i <= 10^9).",
            "Print one integer: the minimum number of rooms required.",
            pub,
        )
        return {
            "id": f"v6_gr_rm_{idx:04d}", "subfamily": "stdin_greedy_sweep_intervals", "template": "buffered_rooms_sweep",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_BUFFERED_ROOMS, "slow_code": SLOW_BUFFERED_ROOMS,
        }


# =========================================================================== #
# Family 4: stdin_binary_search_answer (2 templates)
# =========================================================================== #
def _solve_split_overhead(k: int, c: int, arr: list[int]) -> str:
    lo = max(arr) + c
    hi = sum(arr) + c
    while lo < hi:
        mid = (lo + hi) // 2
        segs = 1
        cur = c
        for x in arr:
            if cur + x <= mid:
                cur += x
            else:
                segs += 1
                cur = c + x
        if segs <= k:
            hi = mid
        else:
            lo = mid + 1
    return str(lo)


def _dp_split_overhead(k: int, c: int, arr: list[int]) -> int:
    n = len(arr)
    pref = [0] * (n + 1)
    for i, x in enumerate(arr):
        pref[i + 1] = pref[i] + x
    INF = 10**18
    dp = [[INF] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0
    for j in range(1, k + 1):
        for i in range(1, n + 1):
            for p in range(j - 1, i):
                cost = max(dp[j - 1][p], pref[i] - pref[p] + c)
                if cost < dp[j][i]:
                    dp[j][i] = cost
    return min(dp[j][n] for j in range(1, min(k, n) + 1))


GOLD_SPLIT_OVERHEAD = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n, k, c = next(it), next(it), next(it)
    arr = [next(it) for _ in range(n)]
    lo = max(arr) + c
    hi = sum(arr) + c
    while lo < hi:
        mid = (lo + hi) // 2
        segs = 1
        cur = c
        for x in arr:
            if cur + x <= mid:
                cur += x
            else:
                segs += 1
                cur = c + x
        if segs <= k:
            hi = mid
        else:
            lo = mid + 1
    print(lo)

if __name__ == "__main__":
    main()
"""

SLOW_SPLIT_OVERHEAD = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n, k, c = next(it), next(it), next(it)
arr = [next(it) for _ in range(n)]
ans = max(arr) + c
while True:
    segs = 1; cur = c
    for x in arr:
        if cur + x <= ans: cur += x
        else: segs += 1; cur = c + x
    if segs <= k:
        print(ans); break
    ans += 1
"""


def _solve_min_rate(h: int, arr: list[int]) -> str:
    lo, hi = 1, max(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        hrs = 0
        for x in arr:
            hrs += (x + mid - 1) // mid
            if hrs > h:
                break
        if hrs <= h:
            hi = mid
        else:
            lo = mid + 1
    return str(lo)


def _linear_min_rate(h: int, arr: list[int]) -> int:
    v = 1
    while True:
        if sum((x + v - 1) // v for x in arr) <= h:
            return v
        v += 1


GOLD_MIN_RATE = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n, h = next(it), next(it)
    arr = [next(it) for _ in range(n)]
    lo, hi = 1, max(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        hrs = 0
        for x in arr:
            hrs += (x + mid - 1) // mid
            if hrs > h:
                break
        if hrs <= h:
            hi = mid
        else:
            lo = mid + 1
    print(lo)

if __name__ == "__main__":
    main()
"""

SLOW_MIN_RATE = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n, h = next(it), next(it)
arr = [next(it) for _ in range(n)]
v = 1
while sum((x + v - 1) // v for x in arr) > h:
    v += 1
print(v)
"""


def gen_binary_search_answer(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        def _mk(n: int, k: int, c: int, vmax: int):
            arr = [rng.randint(1, vmax) for _ in range(n)]
            sin = f"{n} {k} {c}\n" + " ".join(map(str, arr)) + "\n"
            return sin, _solve_split_overhead(k, c, arr), arr

        pub = []
        for _ in range(2):
            n = rng.randint(5, 9)
            k = rng.randint(2, min(4, n))
            c = rng.randint(0, 10)
            sin, exp, arr = _mk(n, k, c, 25)
            assert _dp_split_overhead(k, c, arr) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # k == 1, k >= n
        sin1, exp1, a1 = _mk(6, 1, 7, 20)
        assert _dp_split_overhead(1, 7, a1) == int(exp1)
        hid.append({"stdin": sin1, "expected": exp1})
        sin2, exp2, a2 = _mk(6, 10, 5, 20)
        assert _dp_split_overhead(10, 5, a2) == int(exp2)
        hid.append({"stdin": sin2, "expected": exp2})
        for _ in range(3):
            n = rng.randint(30, 100)
            sin, exp, _ = _mk(n, rng.randint(2, 15), rng.randint(0, 500), 10000)
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(35000, 120, 5000, 10**6)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Batch Partition with Setup Overhead",
            "You have an ordered array of N positive task weights a_1, ..., a_N. You must split the array into at most K non-empty contiguous batches. The cost of a batch is (sum of weights in the batch) + C, where C is a fixed per-batch setup overhead. Find the minimum possible value of the maximum batch cost across all batches.",
            "First line: three integers N, K, C (1 <= N <= 50000, 1 <= K <= N, 0 <= C <= 10^9).\nSecond line: N positive integers a_1 ... a_N (1 <= a_i <= 10^9).",
            "Print one integer: the minimum achievable maximum batch cost.",
            pub,
        )
        return {
            "id": f"v6_bs_ov_{idx:04d}", "subfamily": "stdin_binary_search_answer", "template": "split_array_overhead",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_SPLIT_OVERHEAD, "slow_code": SLOW_SPLIT_OVERHEAD,
        }
    else:
        def _mk(n: int, vmax: int, h_mult: float):
            arr = [rng.randint(1, vmax) for _ in range(n)]
            h = max(n, int(n * h_mult))
            sin = f"{n} {h}\n" + " ".join(map(str, arr)) + "\n"
            return sin, _solve_min_rate(h, arr), arr, h

        pub = []
        for _ in range(2):
            sin, exp, arr, h = _mk(rng.randint(4, 7), 30, rng.uniform(1.3, 2.5))
            assert _linear_min_rate(h, arr) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # edge: h == n -> answer must be max(arr)
        sin_eq, exp_eq, a_eq, h_eq = _mk(6, 50, 1.0)
        assert int(exp_eq) == max(a_eq)
        hid.append({"stdin": sin_eq, "expected": exp_eq})
        for _ in range(4):
            sin, exp, _, _ = _mk(rng.randint(25, 100), 10**5, rng.uniform(1.1, 3.0))
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _, _ = _mk(35000, 10**9, 2.2)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Minimum Throughput Rate",
            "There are N data shards with sizes a_1, ..., a_N. A server processes shards one by one at a constant integer rate v >= 1 units per hour. Each shard i takes ceil(a_i / v) hours (any remaining fraction of an hour after finishing a shard is idle before starting the next shard). Given a deadline H >= N hours, find the smallest integer rate v such that all N shards finish within H hours.",
            "First line: two integers N and H (1 <= N <= 50000, N <= H <= 10^12).\nSecond line: N integers a_1 ... a_N (1 <= a_i <= 10^9).",
            "Print one integer: the minimum feasible integer rate v.",
            pub,
        )
        return {
            "id": f"v6_bs_rt_{idx:04d}", "subfamily": "stdin_binary_search_answer", "template": "min_rate_deadline",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_MIN_RATE, "slow_code": SLOW_MIN_RATE,
        }


# =========================================================================== #
# Family 5: stdin_prefix_subarray_mod (2 templates)
# =========================================================================== #
def _solve_subarray_mod_r(m: int, r: int, arr: list[int]) -> str:
    cnt: dict[int, int] = {0: 1}
    pref = 0
    ans = 0
    for x in arr:
        pref = (pref + x) % m
        need = (pref - r) % m
        ans += cnt.get(need, 0)
        cnt[pref] = cnt.get(pref, 0) + 1
    return str(ans)


def _brute_subarray_mod_r(m: int, r: int, arr: list[int]) -> int:
    n = len(arr)
    ans = 0
    for i in range(n):
        s = 0
        for j in range(i, n):
            s += arr[j]
            if s % m == r:
                ans += 1
    return ans


GOLD_SUBARRAY_MOD_R = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n, m, r = next(it), next(it), next(it)
    r %= m
    cnt = {0: 1}
    pref = 0
    ans = 0
    for _ in range(n):
        pref = (pref + next(it)) % m
        need = (pref - r) % m
        ans += cnt.get(need, 0)
        cnt[pref] = cnt.get(pref, 0) + 1
    print(ans)

if __name__ == "__main__":
    main()
"""

SLOW_SUBARRAY_MOD_R = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n, m, r = next(it), next(it), next(it)
arr = [next(it) for _ in range(n)]
ans = 0
for i in range(n):
    s = 0
    for j in range(i, n):
        s += arr[j]
        if s % m == r: ans += 1
print(ans)
"""


def _solve_exact_k_thresh(k: int, x_th: int, arr: list[int]) -> str:
    cnt: dict[int, int] = {0: 1}
    pref = 0
    ans = 0
    for v in arr:
        if v >= x_th:
            pref += 1
        ans += cnt.get(pref - k, 0)
        cnt[pref] = cnt.get(pref, 0) + 1
    return str(ans)


def _brute_exact_k_thresh(k: int, x_th: int, arr: list[int]) -> int:
    n = len(arr)
    ans = 0
    for i in range(n):
        c = 0
        for j in range(i, n):
            if arr[j] >= x_th:
                c += 1
            if c == k:
                ans += 1
    return ans


GOLD_EXACT_K_THRESH = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n, k, x_th = next(it), next(it), next(it)
    cnt = {0: 1}
    pref = 0
    ans = 0
    for _ in range(n):
        if next(it) >= x_th:
            pref += 1
        ans += cnt.get(pref - k, 0)
        cnt[pref] = cnt.get(pref, 0) + 1
    print(ans)

if __name__ == "__main__":
    main()
"""

SLOW_EXACT_K_THRESH = """import sys
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n, k, x_th = next(it), next(it), next(it)
arr = [next(it) for _ in range(n)]
ans = 0
for i in range(n):
    c = 0
    for j in range(i, n):
        if arr[j] >= x_th: c += 1
        if c == k: ans += 1
print(ans)
"""


def gen_prefix_subarray_mod(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        def _mk(n: int, m: int, r: int):
            arr = [rng.randint(-50, 50) for _ in range(n)]
            sin = f"{n} {m} {r}\n" + " ".join(map(str, arr)) + "\n"
            return sin, _solve_subarray_mod_r(m, r, arr), arr

        pub = []
        for _ in range(2):
            m = rng.randint(3, 11)
            r = rng.randint(0, m - 1)
            sin, exp, arr = _mk(rng.randint(5, 10), m, r)
            assert _brute_subarray_mod_r(m, r, arr) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # edge: negative numbers with r=0 and r=m-1
        e_arr = [-3, -4, 7, -14, 2, -9]
        assert _brute_subarray_mod_r(7, 5, e_arr) == int(_solve_subarray_mod_r(7, 5, e_arr))
        hid.append({"stdin": "6 7 5\n-3 -4 7 -14 2 -9\n", "expected": _solve_subarray_mod_r(7, 5, e_arr)})
        for _ in range(4):
            m = rng.randint(2, 500)
            r = rng.randint(0, m - 1)
            sin, exp, _ = _mk(rng.randint(30, 120), m, r)
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(40000, 997, rng.randint(0, 996))
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Subarrays with Target Remainder",
            "Given an array of N integers a_1, ..., a_N (which may be negative, zero, or positive), a positive modulus M, and a target remainder R (0 <= R < M), count the number of non-empty contiguous subarrays a[l..r] whose sum S satisfies (S mod M) == R (using non-negative mathematical modulo in [0, M-1]).",
            "First line: three integers N, M, R (1 <= N <= 60000, 1 <= M <= 10^5, 0 <= R < M).\nSecond line: N integers a_1 ... a_N (-10^9 <= a_i <= 10^9).",
            "Print one integer: the count of valid contiguous subarrays.",
            pub,
        )
        return {
            "id": f"v6_pf_mod_{idx:04d}", "subfamily": "stdin_prefix_subarray_mod", "template": "subarray_sum_mod_r",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_SUBARRAY_MOD_R, "slow_code": SLOW_SUBARRAY_MOD_R,
        }
    else:
        def _mk(n: int, k: int, x_th: int):
            arr = [rng.randint(-20, 40) for _ in range(n)]
            sin = f"{n} {k} {x_th}\n" + " ".join(map(str, arr)) + "\n"
            return sin, _solve_exact_k_thresh(k, x_th, arr), arr

        pub = []
        for _ in range(2):
            k = rng.randint(1, 3)
            x_th = rng.randint(5, 25)
            sin, exp, arr = _mk(rng.randint(6, 10), k, x_th)
            assert _brute_exact_k_thresh(k, x_th, arr) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # edge: k=0 (subarrays with zero elements >= x_th)
        e_arr = [1, 10, 2, 3, 15, 4]
        assert _brute_exact_k_thresh(0, 10, e_arr) == int(_solve_exact_k_thresh(0, 10, e_arr))
        hid.append({"stdin": "6 0 10\n1 10 2 3 15 4\n", "expected": _solve_exact_k_thresh(0, 10, e_arr)})
        for _ in range(4):
            n = rng.randint(30, 120)
            sin, exp, _ = _mk(n, rng.randint(0, 10), rng.randint(0, 30))
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(40000, 12, 15)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Subarrays with Exactly K High Readings",
            "You are given N sensor readings a_1, ..., a_N, a non-negative integer K, and a threshold X. Count the number of non-empty contiguous subarrays that contain EXACTLY K elements greater than or equal to X.",
            "First line: three integers N, K, X (1 <= N <= 60000, 0 <= K <= N, -10^9 <= X <= 10^9).\nSecond line: N integers a_1 ... a_N (-10^9 <= a_i <= 10^9).",
            "Print one integer: the number of contiguous subarrays with exactly K elements >= X.",
            pub,
        )
        return {
            "id": f"v6_pf_kth_{idx:04d}", "subfamily": "stdin_prefix_subarray_mod", "template": "exact_k_threshold_subarrays",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_EXACT_K_THRESH, "slow_code": SLOW_EXACT_K_THRESH,
        }


# =========================================================================== #
# Family 6: stdin_stack_monotonic (2 templates)
# =========================================================================== #
def _solve_subarray_ranges(arr: list[int], mod: int = MOD_1E97) -> str:
    n = len(arr)
    def _contrib(is_max: bool) -> int:
        left = [0] * n
        right = [0] * n
        st: list[int] = []
        for i in range(n):
            if is_max:
                while st and arr[st[-1]] <= arr[i]:
                    st.pop()
            else:
                while st and arr[st[-1]] >= arr[i]:
                    st.pop()
            left[i] = i - (st[-1] if st else -1)
            st.append(i)
        st.clear()
        for i in range(n - 1, -1, -1):
            if is_max:
                while st and arr[st[-1]] < arr[i]:
                    st.pop()
            else:
                while st and arr[st[-1]] > arr[i]:
                    st.pop()
            right[i] = (st[-1] if st else n) - i
            st.append(i)
        tot = 0
        for i in range(n):
            tot = (tot + arr[i] * left[i] * right[i]) % mod
        return tot
    return str((_contrib(True) - _contrib(False)) % mod)


def _brute_subarray_ranges(arr: list[int], mod: int = MOD_1E97) -> int:
    n = len(arr)
    tot = 0
    for i in range(n):
        mn = mx = arr[i]
        for j in range(i, n):
            if arr[j] < mn:
                mn = arr[j]
            if arr[j] > mx:
                mx = arr[j]
            tot = (tot + mx - mn) % mod
    return tot


GOLD_SUBARRAY_RANGES = """import sys

def main():
    MOD = 1000000007
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    n = data[0]
    arr = data[1 : 1 + n]
    def contrib(is_max):
        left = [0] * n
        right = [0] * n
        st = []
        for i in range(n):
            if is_max:
                while st and arr[st[-1]] <= arr[i]:
                    st.pop()
            else:
                while st and arr[st[-1]] >= arr[i]:
                    st.pop()
            left[i] = i - (st[-1] if st else -1)
            st.append(i)
        st.clear()
        for i in range(n - 1, -1, -1):
            if is_max:
                while st and arr[st[-1]] < arr[i]:
                    st.pop()
            else:
                while st and arr[st[-1]] > arr[i]:
                    st.pop()
            right[i] = (st[-1] if st else n) - i
            st.append(i)
        tot = 0
        for i in range(n):
            tot = (tot + arr[i] * left[i] * right[i]) % MOD
        return tot
    print((contrib(True) - contrib(False)) % MOD)

if __name__ == "__main__":
    main()
"""

SLOW_SUBARRAY_RANGES = """import sys
MOD = 1000000007
data = list(map(int, sys.stdin.read().split()))
n = data[0]; arr = data[1:1+n]
tot = 0
for i in range(n):
    mn = mx = arr[i]
    for j in range(i, n):
        if arr[j] < mn: mn = arr[j]
        if arr[j] > mx: mx = arr[j]
        tot = (tot + mx - mn) % MOD
print(tot)
"""


def _solve_weighted_nge(arr: list[int], mod: int = MOD_1E97) -> str:
    st: list[int] = []
    tot = 0
    for j, v in enumerate(arr):
        while st and arr[st[-1]] < v:
            i = st.pop()
            tot = (tot + (j - i) * arr[i]) % mod
        st.append(j)
    return str(tot % mod)


def _brute_weighted_nge(arr: list[int], mod: int = MOD_1E97) -> int:
    n = len(arr)
    tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            if arr[j] > arr[i]:
                tot = (tot + (j - i) * arr[i]) % mod
                break
    return tot


GOLD_WEIGHTED_NGE = """import sys

def main():
    MOD = 1000000007
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    n = data[0]
    arr = data[1 : 1 + n]
    st = []
    tot = 0
    for j, v in enumerate(arr):
        while st and arr[st[-1]] < v:
            i = st.pop()
            tot = (tot + (j - i) * arr[i]) % MOD
        st.append(j)
    print(tot % MOD)

if __name__ == "__main__":
    main()
"""

SLOW_WEIGHTED_NGE = """import sys
MOD = 1000000007
data = list(map(int, sys.stdin.read().split()))
n = data[0]; arr = data[1:1+n]
tot = 0
for i in range(n):
    for j in range(i + 1, n):
        if arr[j] > arr[i]:
            tot = (tot + (j - i) * arr[i]) % MOD
            break
print(tot)
"""


def gen_stack_monotonic(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        def _mk(n: int, lo: int = -20, hi: int = 40):
            arr = [rng.randint(lo, hi) for _ in range(n)]
            return f"{n}\n" + " ".join(map(str, arr)) + "\n", _solve_subarray_ranges(arr), arr

        pub = []
        for _ in range(2):
            sin, exp, arr = _mk(rng.randint(4, 8), -10, 20)
            assert _brute_subarray_ranges(arr) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # edge: duplicate elements! (catches strict/non-strict boundary double-counting)
        dup = [5, 5, 2, 5, 2, 2, 8, 5]
        assert _brute_subarray_ranges(dup) == int(_solve_subarray_ranges(dup))
        hid.append({"stdin": f"{len(dup)}\n" + " ".join(map(str, dup)) + "\n", "expected": _solve_subarray_ranges(dup)})
        for _ in range(4):
            sin, exp, _ = _mk(rng.randint(25, 100), -10**5, 10**5)
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(35000, -10**6, 10**6)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Total Subarray Spread Modulo 10^9+7",
            "Given an array of N integers a_1, ..., a_N (which may contain duplicates and negative numbers), define the spread of a contiguous subarray a[l..r] as max(a[l..r]) - min(a[l..r]). Compute the sum of spreads over all N*(N+1)/2 non-empty contiguous subarrays, modulo 1000000007.",
            "First line: integer N (1 <= N <= 50000).\nSecond line: N integers a_1 ... a_N (-10^9 <= a_i <= 10^9).",
            "Print one integer: the sum of all subarray spreads modulo 1000000007.",
            pub,
        )
        return {
            "id": f"v6_stk_rng_{idx:04d}", "subfamily": "stdin_stack_monotonic", "template": "sum_subarray_ranges_mod",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_SUBARRAY_RANGES, "slow_code": SLOW_SUBARRAY_RANGES,
        }
    else:
        def _mk(n: int, lo: int = 1, hi: int = 50):
            arr = [rng.randint(lo, hi) for _ in range(n)]
            return f"{n}\n" + " ".join(map(str, arr)) + "\n", _solve_weighted_nge(arr), arr

        pub = []
        for _ in range(2):
            sin, exp, arr = _mk(rng.randint(5, 9), 1, 20)
            assert _brute_weighted_nge(arr) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # strictly decreasing -> 0; duplicates -> strictly greater
        dec = [9, 8, 8, 5, 2, 1]
        assert _brute_weighted_nge(dec) == 0
        hid.append({"stdin": "6\n9 8 8 5 2 1\n", "expected": "0"})
        for _ in range(4):
            sin, exp, _ = _mk(rng.randint(30, 120), 1, 10**6)
            hid.append({"stdin": sin, "expected": exp})
        # worst-case for O(N^2): mostly decreasing with peak at end
        arr_st = [40000 - i for i in range(34999)] + [100000]
        sin_st = f"{len(arr_st)}\n" + " ".join(map(str, arr_st)) + "\n"
        stress = [{"stdin": sin_st, "expected": _solve_weighted_nge(arr_st)}]

        prompt = _fmt_prompt(
            "Weighted Next-Greater Wait Sum",
            "Given an array of N positive integers a_1, ..., a_N, for each index i (1 <= i <= N), let j > i be the SMALLEST index such that a_j > a_i (strictly greater). If such a j exists, index i contributes (j - i) * a_i; otherwise it contributes 0. Compute the total sum of contributions across all i, modulo 1000000007.",
            "First line: integer N (1 <= N <= 50000).\nSecond line: N integers a_1 ... a_N (1 <= a_i <= 10^9).",
            "Print one integer: the weighted sum modulo 1000000007.",
            pub,
        )
        return {
            "id": f"v6_stk_nge_{idx:04d}", "subfamily": "stdin_stack_monotonic", "template": "weighted_next_greater_mod",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_WEIGHTED_NGE, "slow_code": SLOW_WEIGHTED_NGE,
        }


# =========================================================================== #
# Family 7: stdin_combinatorics_mod (2 templates)
# =========================================================================== #
def _prep_fact(maxn: int, mod: int) -> tuple[list[int], list[int]]:
    fact = [1] * (maxn + 1)
    for i in range(1, maxn + 1):
        fact[i] = (fact[i - 1] * i) % mod
    invf = [1] * (maxn + 1)
    invf[maxn] = pow(fact[maxn], mod - 2, mod)
    for i in range(maxn, 0, -1):
        invf[i - 1] = (invf[i] * i) % mod
    return fact, invf


def _solve_blocked_grid(queries: list[tuple[int, int, int, int]], mod: int = MOD_1E97) -> str:
    maxn = max((r + c for r, c, _, _ in queries), default=1)
    fact, invf = _prep_fact(maxn, mod)
    def ncr(n: int, k: int) -> int:
        if k < 0 or k > n:
            return 0
        return fact[n] * invf[k] % mod * invf[n - k] % mod
    out = []
    for r, c, br, bc in queries:
        if (br == 0 and bc == 0) or (br == r and bc == c):
            out.append("0")
        elif 0 <= br <= r and 0 <= bc <= c:
            tot = ncr(r + c, r)
            bad = ncr(br + bc, br) * ncr((r - br) + (c - bc), r - br) % mod
            out.append(str((tot - bad) % mod))
        else:
            out.append(str(ncr(r + c, r)))
    return "\n".join(out)


def _dp_blocked_grid(r: int, c: int, br: int, bc: int, mod: int = MOD_1E97) -> int:
    dp = [[0] * (c + 1) for _ in range(r + 1)]
    if not (br == 0 and bc == 0):
        dp[0][0] = 1
    for i in range(r + 1):
        for j in range(c + 1):
            if i == br and j == bc:
                dp[i][j] = 0
                continue
            if i > 0:
                dp[i][j] = (dp[i][j] + dp[i - 1][j]) % mod
            if j > 0:
                dp[i][j] = (dp[i][j] + dp[i][j - 1]) % mod
    return dp[r][c]


GOLD_BLOCKED_GRID = """import sys

def main():
    MOD = 1000000007
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    qs = [(next(it), next(it), next(it), next(it)) for _ in range(t)]
    maxn = max((r + c for r, c, _, _ in qs), default=1)
    fact = [1] * (maxn + 1)
    for i in range(1, maxn + 1):
        fact[i] = (fact[i - 1] * i) % MOD
    invf = [1] * (maxn + 1)
    invf[maxn] = pow(fact[maxn], MOD - 2, MOD)
    for i in range(maxn, 0, -1):
        invf[i - 1] = (invf[i] * i) % MOD
    def ncr(n, k):
        if k < 0 or k > n:
            return 0
        return fact[n] * invf[k] % MOD * invf[n - k] % MOD
    out = []
    for r, c, br, bc in qs:
        if (br == 0 and bc == 0) or (br == r and bc == c):
            out.append("0")
        elif 0 <= br <= r and 0 <= bc <= c:
            tot = ncr(r + c, r)
            bad = ncr(br + bc, br) * ncr((r - br) + (c - bc), r - br) % MOD
            out.append(str((tot - bad) % MOD))
        else:
            out.append(str(ncr(r + c, r)))
    sys.stdout.write("\\n".join(out) + "\\n")

if __name__ == "__main__":
    main()
"""

SLOW_BLOCKED_GRID = """import sys
MOD = 1000000007
data = list(map(int, sys.stdin.read().split()))
it = iter(data); t = next(it)
for _ in range(t):
    r, c, br, bc = next(it), next(it), next(it), next(it)
    dp = [[0] * (c + 1) for _ in range(r + 1)]
    if not (br == 0 and bc == 0): dp[0][0] = 1
    for i in range(r + 1):
        for j in range(c + 1):
            if i == br and j == bc: dp[i][j] = 0; continue
            if i > 0: dp[i][j] = (dp[i][j] + dp[i-1][j]) % MOD
            if j > 0: dp[i][j] = (dp[i][j] + dp[i][j-1]) % MOD
    print(dp[r][c])
"""


def _solve_exact_transitions(queries: list[tuple[int, int, int]], mod: int = MOD_998) -> str:
    maxn = max((n for n, _, _ in queries), default=1)
    fact, invf = _prep_fact(maxn, mod)
    out = []
    for n, a, k in queries:
        if k < 0 or k > n - 1:
            out.append("0")
        elif a == 1:
            out.append("1" if k == 0 else "0")
        else:
            c = fact[n - 1] * invf[k] % mod * invf[n - 1 - k] % mod
            ans = a % mod * c % mod * pow(a - 1, k, mod) % mod
            out.append(str(ans))
    return "\n".join(out)


def _dp_exact_transitions(n: int, a: int, k: int, mod: int = MOD_998) -> int:
    dp = [0] * (k + 1)
    dp[0] = a % mod
    for _ in range(n - 1):
        ndp = [0] * (k + 1)
        for j in range(k + 1):
            ndp[j] = (ndp[j] + dp[j]) % mod
            if j + 1 <= k:
                ndp[j + 1] = (ndp[j + 1] + dp[j] * (a - 1)) % mod
        dp = ndp
    return dp[k]


GOLD_EXACT_TRANSITIONS = """import sys

def main():
    MOD = 998244353
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    qs = [(next(it), next(it), next(it)) for _ in range(t)]
    maxn = max((n for n, _, _ in qs), default=1)
    fact = [1] * (maxn + 1)
    for i in range(1, maxn + 1):
        fact[i] = (fact[i - 1] * i) % MOD
    invf = [1] * (maxn + 1)
    invf[maxn] = pow(fact[maxn], MOD - 2, MOD)
    for i in range(maxn, 0, -1):
        invf[i - 1] = (invf[i] * i) % MOD
    out = []
    for n, a, k in qs:
        if k < 0 or k > n - 1:
            out.append("0")
        elif a == 1:
            out.append("1" if k == 0 else "0")
        else:
            c = fact[n - 1] * invf[k] % MOD * invf[n - 1 - k] % MOD
            ans = (a % MOD) * c % MOD * pow(a - 1, k, MOD) % MOD
            out.append(str(ans))
    sys.stdout.write("\\n".join(out) + "\\n")

if __name__ == "__main__":
    main()
"""

SLOW_EXACT_TRANSITIONS = """import sys
MOD = 998244353
data = list(map(int, sys.stdin.read().split()))
it = iter(data); t = next(it)
for _ in range(t):
    n, a, k = next(it), next(it), next(it)
    dp = [0] * (k + 1); dp[0] = a % MOD
    for _ in range(n - 1):
        ndp = [0] * (k + 1)
        for j in range(k + 1):
            ndp[j] = (ndp[j] + dp[j]) % MOD
            if j + 1 <= k: ndp[j + 1] = (ndp[j + 1] + dp[j] * (a - 1)) % MOD
        dp = ndp
    print(dp[k])
"""


def gen_combinatorics_mod(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        def _mk(qs: list[tuple[int, int, int, int]]):
            sin = f"{len(qs)}\n" + "\n".join(f"{r} {c} {br} {bc}" for r, c, br, bc in qs) + "\n"
            return sin, _solve_blocked_grid(qs)

        pub = []
        for _ in range(2):
            qs = []
            for _ in range(3):
                r, c = rng.randint(2, 7), rng.randint(2, 7)
                br, bc = rng.randint(0, r), rng.randint(0, c)
                qs.append((r, c, br, bc))
                assert _dp_blocked_grid(r, c, br, bc) == int(_solve_blocked_grid([(r, c, br, bc)]))
            sin, exp = _mk(qs)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        e_qs = [(4, 4, 0, 0), (4, 4, 4, 4), (5, 0, 2, 0), (5, 6, 3, 2)]
        for r, c, br, bc in e_qs:
            assert _dp_blocked_grid(r, c, br, bc) == int(_solve_blocked_grid([(r, c, br, bc)]))
        sin_e, exp_e = _mk(e_qs)
        hid.append({"stdin": sin_e, "expected": exp_e})
        for _ in range(3):
            qs = [(rng.randint(10, 200), rng.randint(10, 200), rng.randint(1, 10), rng.randint(1, 10)) for _ in range(5)]
            sin, exp = _mk(qs)
            hid.append({"stdin": sin, "expected": exp})
        qs_st = [(rng.randint(8000, 15000), rng.randint(8000, 15000), rng.randint(1, 7000), rng.randint(1, 7000)) for _ in range(250)]
        sin_st, exp_st = _mk(qs_st)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Grid Paths Avoiding a Hazard Cell",
            "Answer T independent queries. In each query, count the number of monotonic lattice paths from (0, 0) to (R, C) moving only +1 in row or +1 in column at each step, such that the path NEVER visits the single blocked cell (br, bc). Output each count modulo 1000000007. (If (br, bc) is (0, 0) or (R, C), the answer is 0.)",
            "First line: integer T (1 <= T <= 500).\nNext T lines: four integers R C br bc (0 <= br <= R <= 25000, 0 <= bc <= C <= 25000).",
            "For each query, print one integer: the valid path count modulo 1000000007.",
            pub,
        )
        return {
            "id": f"v6_cb_grd_{idx:04d}", "subfamily": "stdin_combinatorics_mod", "template": "blocked_grid_paths_mod",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_BLOCKED_GRID, "slow_code": SLOW_BLOCKED_GRID,
        }
    else:
        def _mk(qs: list[tuple[int, int, int]]):
            sin = f"{len(qs)}\n" + "\n".join(f"{n} {a} {k}" for n, a, k in qs) + "\n"
            return sin, _solve_exact_transitions(qs)

        pub = []
        for _ in range(2):
            qs = []
            for _ in range(3):
                n = rng.randint(2, 9)
                a = rng.randint(2, 6)
                k = rng.randint(0, n - 1)
                qs.append((n, a, k))
                assert _dp_exact_transitions(n, a, k) == int(_solve_exact_transitions([(n, a, k)]))
            sin, exp = _mk(qs)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        e_qs = [(1, 5, 0), (5, 1, 0), (5, 1, 2), (6, 4, 5)]
        for n, a, k in e_qs:
            assert _dp_exact_transitions(n, a, k) == int(_solve_exact_transitions([(n, a, k)]))
        sin_e, exp_e = _mk(e_qs)
        hid.append({"stdin": sin_e, "expected": exp_e})
        for _ in range(3):
            qs = [(rng.randint(10, 500), rng.randint(2, 10**6), rng.randint(0, 9)) for _ in range(5)]
            sin, exp = _mk(qs)
            hid.append({"stdin": sin, "expected": exp})
        qs_st = [(rng.randint(5000, 30000), rng.randint(2, 10**8), rng.randint(1000, 4900)) for _ in range(300)]
        sin_st, exp_st = _mk(qs_st)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Colorings with Exact Adjacent Transitions",
            "Answer T independent queries. In each query, count the number of sequences (s_1, s_2, ..., s_N) of length N whose elements lie in {1, 2, ..., A} such that there are EXACTLY K indices i in {1, ..., N-1} where s_i != s_{i+1}. Output each count modulo 998244353.",
            "First line: integer T (1 <= T <= 500).\nNext T lines: three integers N A K (1 <= N <= 50000, 1 <= A <= 10^9, 0 <= K <= N - 1).",
            "For each query, print one integer: the number of valid sequences modulo 998244353.",
            pub,
        )
        return {
            "id": f"v6_cb_trn_{idx:04d}", "subfamily": "stdin_combinatorics_mod", "template": "exact_k_transitions_mod",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_EXACT_TRANSITIONS, "slow_code": SLOW_EXACT_TRANSITIONS,
        }


# =========================================================================== #
# Family 8: stdin_bitmask_state_bfs (2 templates)
# =========================================================================== #
def _solve_assignment_dp(cost: list[list[int]]) -> str:
    n = len(cost)
    INF = 10**18
    dp = [INF] * (1 << n)
    dp[0] = 0
    for mask in range(1 << n):
        i = mask.bit_count()
        if i >= n:
            continue
        base = dp[mask]
        row = cost[i]
        rem = ((1 << n) - 1) ^ mask
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            nv = base + row[j]
            nm = mask | lsb
            if nv < dp[nm]:
                dp[nm] = nv
            rem ^= lsb
    return str(dp[(1 << n) - 1])


def _brute_assignment(cost: list[list[int]]) -> int:
    n = len(cost)
    return min(sum(cost[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n)))


GOLD_ASSIGNMENT_DP = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n = next(it)
    cost = [[next(it) for _ in range(n)] for _ in range(n)]
    INF = 10**18
    dp = [INF] * (1 << n)
    dp[0] = 0
    full = (1 << n) - 1
    for mask in range(full):
        i = mask.bit_count()
        base = dp[mask]
        row = cost[i]
        rem = full ^ mask
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            nv = base + row[j]
            nm = mask | lsb
            if nv < dp[nm]:
                dp[nm] = nv
            rem ^= lsb
    print(dp[full])

if __name__ == "__main__":
    main()
"""

SLOW_ASSIGNMENT_DP = """import sys, itertools
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n = next(it)
cost = [[next(it) for _ in range(n)] for _ in range(n)]
print(min(sum(cost[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n))))
"""


def _solve_prec_tsp(n: int, w: list[list[int]], prereqs: list[tuple[int, int]]) -> str:
    req = [0] * n
    for a, b in prereqs:
        req[b] |= (1 << a)
    if req[0] != 0:
        return "-1"
    INF = 10**18
    full = (1 << n) - 1
    dp = [[INF] * n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1, full + 1):
        if not (mask & 1):
            continue
        row = dp[mask]
        rem = full ^ mask
        if not rem:
            continue
        avail = []
        r = rem
        while r:
            lsb = r & -r
            nxt = lsb.bit_length() - 1
            if (mask & req[nxt]) == req[nxt]:
                avail.append((nxt, lsb))
            r ^= lsb
        if not avail:
            continue
        for u in range(n):
            base = row[u]
            if base == INF:
                continue
            wu = w[u]
            for nxt, lsb in avail:
                nv = base + wu[nxt]
                nm = mask | lsb
                if nv < dp[nm][nxt]:
                    dp[nm][nxt] = nv
    ans = min(dp[full])
    return str(-1 if ans >= INF else ans)


def _brute_prec_tsp(n: int, w: list[list[int]], prereqs: list[tuple[int, int]]) -> int:
    INF = 10**18
    best = INF
    for perm in itertools.permutations(range(1, n)):
        order = (0,) + perm
        pos = {v: i for i, v in enumerate(order)}
        if any(pos[a] > pos[b] for a, b in prereqs):
            continue
        c = sum(w[order[i]][order[i + 1]] for i in range(n - 1))
        if c < best:
            best = c
    return -1 if best >= INF else best


GOLD_PREC_TSP = """import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    it = iter(data)
    n, m = next(it), next(it)
    w = [[next(it) for _ in range(n)] for _ in range(n)]
    req = [0] * n
    for _ in range(m):
        a, b = next(it), next(it)
        req[b] |= (1 << a)
    if req[0] != 0:
        print(-1)
        return
    INF = 10**18
    full = (1 << n) - 1
    dp = [[INF] * n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1, full):
        if not (mask & 1):
            continue
        row = dp[mask]
        rem = full ^ mask
        avail = []
        r = rem
        while r:
            lsb = r & -r
            nxt = lsb.bit_length() - 1
            if (mask & req[nxt]) == req[nxt]:
                avail.append((nxt, lsb))
            r ^= lsb
        if not avail:
            continue
        for u in range(n):
            base = row[u]
            if base == INF:
                continue
            wu = w[u]
            for nxt, lsb in avail:
                nv = base + wu[nxt]
                nm = mask | lsb
                if nv < dp[nm][nxt]:
                    dp[nm][nxt] = nv
    ans = min(dp[full])
    print(-1 if ans >= INF else ans)

if __name__ == "__main__":
    main()
"""

SLOW_PREC_TSP = """import sys, itertools
data = list(map(int, sys.stdin.read().split()))
it = iter(data); n, m = next(it), next(it)
w = [[next(it) for _ in range(n)] for _ in range(n)]
prs = [(next(it), next(it)) for _ in range(m)]
INF = 10**18; best = INF
for perm in itertools.permutations(range(1, n)):
    order = (0,) + perm
    pos = {v: i for i, v in enumerate(order)}
    if any(pos[a] > pos[b] for a, b in prs): continue
    c = sum(w[order[i]][order[i+1]] for i in range(n - 1))
    if c < best: best = c
print(-1 if best >= INF else best)
"""


def gen_bitmask_state_bfs(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        def _mk(n: int, vmax: int = 100):
            cost = [[rng.randint(1, vmax) for _ in range(n)] for _ in range(n)]
            sin = f"{n}\n" + "\n".join(" ".join(map(str, r)) for r in cost) + "\n"
            return sin, _solve_assignment_dp(cost), cost

        pub = []
        for _ in range(2):
            sin, exp, c = _mk(rng.randint(3, 5), 30)
            assert _brute_assignment(c) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        sin1, exp1, c1 = _mk(1, 50)
        assert _brute_assignment(c1) == int(exp1)
        hid.append({"stdin": sin1, "expected": exp1})
        for _ in range(4):
            sin, exp, _ = _mk(rng.randint(6, 10), 1000)
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _ = _mk(13, 10000)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Minimum Cost Exact Worker Assignment",
            "There are N workers and N distinct jobs (1 <= N <= 14). Assigning worker i to job j incurs cost C[i][j]. Each worker must be assigned to exactly one distinct job. Find the minimum possible total assignment cost.",
            "First line: integer N (1 <= N <= 14).\nNext N lines: N space-separated integers giving row i of cost matrix C (1 <= C[i][j] <= 10^6).",
            "Print one integer: the minimum total cost of a one-to-one assignment.",
            pub,
        )
        return {
            "id": f"v6_bm_asg_{idx:04d}", "subfamily": "stdin_bitmask_state_bfs", "template": "assignment_min_cost",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_ASSIGNMENT_DP, "slow_code": SLOW_ASSIGNMENT_DP,
        }
    else:
        def _mk(n: int, m: int, force_cycle: bool = False):
            w = [[0 if i == j else rng.randint(1, 80) for j in range(n)] for i in range(n)]
            if force_cycle:
                prs = [(1, 2), (2, 1)]
            else:
                # sample DAG edges consistent with a random topological order starting with 0
                topo = [0] + rng.sample(range(1, n), n - 1)
                cands = [(topo[i], topo[j]) for i in range(1, n) for j in range(i + 1, n)]
                rng.shuffle(cands)
                prs = cands[: min(m, len(cands))]
            lines = [f"{n} {len(prs)}"] + [" ".join(map(str, r)) for r in w] + [f"{a} {b}" for a, b in prs]
            return "\n".join(lines) + "\n", _solve_prec_tsp(n, w, prs), w, prs

        pub = []
        for _ in range(2):
            n = rng.randint(4, 6)
            sin, exp, w, prs = _mk(n, rng.randint(1, 3))
            assert _brute_prec_tsp(n, w, prs) == int(exp)
            pub.append({"stdin": sin, "expected": exp})
        hid = []
        # cycle -> -1
        sin_c, exp_c, wc, prc = _mk(5, 2, force_cycle=True)
        assert _brute_prec_tsp(5, wc, prc) == int(exp_c) == -1
        hid.append({"stdin": sin_c, "expected": exp_c})
        for _ in range(4):
            n = rng.randint(6, 9)
            sin, exp, _, _ = _mk(n, rng.randint(1, 6))
            hid.append({"stdin": sin, "expected": exp})
        sin_st, exp_st, _, _ = _mk(12, 8)
        stress = [{"stdin": sin_st, "expected": exp_st}]

        prompt = _fmt_prompt(
            "Ordered Drone Inspection Route",
            "A drone starts at checkpoint 0 and must visit every checkpoint 0, 1, ..., N-1 EXACTLY once (it does NOT need to return to 0). Flying directly from checkpoint u to checkpoint v costs W[u][v]. There are M precedence rules (a, b), each requiring checkpoint a to be visited strictly before checkpoint b. Find the minimum total travel cost, or print -1 if no valid route exists.",
            "First line: two integers N and M (2 <= N <= 13, 0 <= M <= 30).\nNext N lines: N integers per line giving the directed cost matrix W (0 <= W[u][v] <= 10^6).\nNext M lines: two 0-indexed integers a b (0 <= a, b < N, a != b).",
            "Print one integer: the minimum total route cost, or -1 if impossible.",
            pub,
        )
        return {
            "id": f"v6_bm_tsp_{idx:04d}", "subfamily": "stdin_bitmask_state_bfs", "template": "precedence_tsp_path",
            "prompt": prompt, "public_cases": pub, "hidden_cases": hid, "stress_cases": stress,
            "stress_budget_s": 0.45, "gold_code": GOLD_PREC_TSP, "slow_code": SLOW_PREC_TSP,
        }


GENERATORS = [
    ("stdin_dp_state_machine", gen_dp_state_machine),
    ("stdin_graph_constrained_sp", gen_graph_constrained_sp),
    ("stdin_greedy_sweep_intervals", gen_greedy_sweep_intervals),
    ("stdin_binary_search_answer", gen_binary_search_answer),
    ("stdin_prefix_subarray_mod", gen_prefix_subarray_mod),
    ("stdin_stack_monotonic", gen_stack_monotonic),
    ("stdin_combinatorics_mod", gen_combinatorics_mod),
    ("stdin_bitmask_state_bfs", gen_bitmask_state_bfs),
]


def _qhash(txt: str) -> str:
    return hashlib.sha256(txt.strip().encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 100% Procedural V6 Stdin/Stdout Competitive Algorithmic Dataset")
    ap.add_argument("--per-family", type=int, default=120, help="Train tasks per family (x8 families)")
    ap.add_argument("--holdout-per-family", type=int, default=15, help="Held-out eval tasks per family (x8 families)")
    ap.add_argument("--seed", type=int, default=202606)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "v6_stdin_algo_tasks.jsonl"))
    ap.add_argument("--verify-templates", action="store_true", default=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = random.Random(args.seed)
    total_per = args.per_family + args.holdout_per_family

    all_tasks: list[dict[str, Any]] = []
    seen_templates: set[str] = set()
    gold_pass = 0
    slow_fail = 0
    pub_parse_ok = 0

    for fam_name, fn in GENERATORS:
        for i in range(total_per):
            split = "rlvr_train" if i < args.per_family else "holdout_eval"
            task = fn(rng, i)
            task["split"] = split
            task["source"] = "procedural_v6_stdin_algo"

            # Verify prompt-only public sample parser extracts BOTH samples cleanly!
            spec = extract_public_samples_from_prompt(task["prompt"])
            assert spec["mode"] == "stdin" and len(spec["samples"]) == len(task["public_cases"]), (
                f"Public sample parser mismatch on {task['id']}: got {spec}"
            )
            pub_parse_ok += 1

            # Verify gold passes 100% AND slow/naive FAILS (TLE/timeout) on every single unique template!
            tpl = task["template"]
            if args.verify_templates and tpl not in seen_templates:
                seen_templates.add(tpl)
                g_res = grade_v6_stdin_plain(task, f"```python\n{task['gold_code']}\n```", total_timeout=6.0)
                assert g_res["correct"], f"GOLD FAILED on {task['id']} ({tpl}): {g_res}"
                gold_pass += 1

                s_res = grade_v6_stdin_plain(task, f"```python\n{task['slow_code']}\n```", total_timeout=1.6)
                assert not s_res["correct"], f"SLOW/BRUTE UNEXPECTEDLY PASSED on {task['id']} ({tpl}): {s_res}"
                slow_fail += 1
                print(
                    f"  [verified tpl] {fam_name:28s} / {tpl:26s} | "
                    f"gold={g_res['passed']}/{g_res['total']} ({g_res['max_dt']*1000:.1f}ms) | "
                    f"slow={s_res['error_kind']} (REJECTED!)",
                    flush=True,
                )

            # Strip gold/slow code from saved JSONL only? Keep gold_code out of prompt (stored as reference meta)
            all_tasks.append(task)
        print(f"[v6_build] Generated {total_per} tasks for {fam_name}", flush=True)

    # Strict SHA-256 zero-overlap audit against BOTH dev_2026 AND lockbox_99999!
    from eval_frontier_hard import ALL_SUITES, load_suite_items
    from eval_lockbox_holdout import load_strictly_disjoint_lockbox

    ext_hashes: set[str] = set()
    for s in ALL_SUITES:
        for it in load_suite_items(s, limit=30, seed=2026):
            ext_hashes.add(_qhash(it.get("prompt") or it.get("question") or ""))
        for it in load_strictly_disjoint_lockbox(s, limit=25, dev_limit=30, dev_seed=2026, lock_seed=99999):
            ext_hashes.add(_qhash(it.get("prompt") or it.get("question") or ""))

    v6_hashes = {_qhash(t["prompt"]) for t in all_tasks}
    overlap = len(v6_hashes & ext_hashes)
    assert overlap == 0, f"Contamination detected: {overlap} hashes overlapped!"

    with open(args.out, "w", encoding="utf-8") as f:
        for t in all_tasks:
            # Drop slow_code from persisted jsonl to keep file lean
            row = {k: v for k, v in t.items() if k != "slow_code"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_tr = sum(1 for t in all_tasks if t["split"] == "rlvr_train")
    n_ho = sum(1 for t in all_tasks if t["split"] == "holdout_eval")
    print(
        f"\n[v6_build] DONE -> {args.out}\n"
        f"  Total={len(all_tasks)} (rlvr_train={n_tr}, holdout_eval={n_ho}, unique_prompts={len(v6_hashes)})\n"
        f"  Templates verified: gold_pass={gold_pass}/16, slow_rejected={slow_fail}/16\n"
        f"  Prompt-only public sample extraction: {pub_parse_ok}/{len(all_tasks)} (100.0%)\n"
        f"  SHA-256 overlap vs dev_2026 + lockbox_99999 ({len(ext_hashes)} external items): {overlap} (ZERO!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
