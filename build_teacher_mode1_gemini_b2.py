"""Frontier teacher mode-1 symbolic CoT corpus generator — GEMINI Batch 2.

Generates 4,000 harder & broader mode-1 symbolic CoT traces with seed 4243:
    NL question -> compact symbolic internal CoT (96 meta-tokens) -> NL answer

Reuses the shared dictionary (`metatoken_dict`), Z3 verification helpers
(`eval.symbolic`), benchmark contamination guard (`build_mode1_traces`,
`eval.datasets`), and core machinery from `build_teacher_mode1_agy.py`, while:
  - Deduplicating against Batch 1 (`data/teacher_mode1_agy.jsonl`) via both
    normalized prefix fingerprints and 8-gram shingles.
  - Adding the execution-verified `code_output` family (pure Python functional
    and arithmetic programs verified via live `exec()`).
  - Deepening multi-hop arithmetic (4-6 steps), number theory, probability &
    functions, graph algorithms (topological sort, connected components,
    shortest paths), CSP scheduling, and multi-hop logic.

Outputs:
    data/teacher_mode1_gemini_b2.jsonl
    data/teacher_mode1_gemini_b2_report.md
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from fractions import Fraction
import itertools
import json
import math
import os
import random
import re
import statistics
import sys

import sympy as sp
import z3

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from metatoken_dict import CATEGORIES, META, TOK, t
from eval.symbolic import entails, gold_forward_chain, verify_symbolic_chain
from build_mode1_traces import SYS, is_contaminated, norm
from build_teacher_mode1_agy import (
    ANY_TAG_RE,
    CLUBS,
    COLORS,
    DAYS,
    INGREDIENTS,
    MAX_META_TOKENS,
    META_RE,
    META_SET,
    MIN_META_TOKENS,
    MODULES,
    NOVELS,
    PAINTINGS,
    PEAKS,
    PEOPLE,
    PROBES,
    STATIONS,
    TAGS,
    TOWERS,
    _bfs_dist_and_path,
    _bfs_reachable_pairs,
    _check_csp_assignment,
    _dijkstra,
    _extract_chain_edges,
    _propagate_csp_refutation,
    _reconstruct_path,
    _solve_csp_all,
    _solve_ordering_csp,
    _verify_cot_edges,
    _z3_bool_entails,
    _z3_verify_forced_rank,
    build_extended_fps,
    count_meta_tokens,
    fmt_rat,
    fmt_set,
    format_mc,
    fresh_nonsense_terms,
    measure_compression,
    ordinal,
    validate_trace,
)

DATA_DIR = os.path.join(ROOT, "data")
BATCH1_PATH = os.path.join(DATA_DIR, "teacher_mode1_agy.jsonl")
DEFAULT_OUT = os.path.join(DATA_DIR, "teacher_mode1_gemini_b2.jsonl")
DEFAULT_REPORT = os.path.join(DATA_DIR, "teacher_mode1_gemini_b2_report.md")


# ---------------------------------------------------------------------------
# Batch-1 fingerprint + 8-gram shingle guard
# ---------------------------------------------------------------------------

def build_batch1_fps(batch1_path: str = BATCH1_PATH) -> tuple[set[str], dict[str, int]]:
    """Load batch-1 questions and build [:160] prefix + 8-gram shingle set."""
    b1_fps: set[str] = set()
    b1_questions = 0
    if os.path.exists(batch1_path):
        with open(batch1_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                q = rec["messages"][1]["content"]
                nq = norm(q)
                b1_fps.add(nq[:160])
                w = nq.split()
                for i in range(len(w) - 7):
                    b1_fps.add(" ".join(w[i : i + 8]))
                b1_questions += 1
    return b1_fps, {"batch1_questions": b1_questions, "batch1_fps": len(b1_fps)}


# ---------------------------------------------------------------------------
# Family 1 (NEW): code_output — execution-verified pure functional programs
# ---------------------------------------------------------------------------

_SAFE_BUILTINS = {
    "abs": abs,
    "divmod": divmod,
    "filter": filter,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "round": round,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
}


def _exec_verify_program(code_str: str) -> str | None:
    """Execute a pure Python snippet and capture its printed result."""
    printed: list[str] = []

    def _capture_print(*args):
        printed.append(" ".join(str(a) for a in args))

    env_builtins = dict(_SAFE_BUILTINS)
    env_builtins["print"] = _capture_print
    ns: dict = {"__builtins__": env_builtins}
    try:
        exec(code_str, ns, ns)
    except Exception:
        return None
    if len(printed) != 1:
        return None
    return printed[0].strip()


def gen_code_output(rng: random.Random):
    sub = rng.choices(
        [
            "arith_pipeline",
            "pure_func_comp",
            "list_slice_stats",
            "filter_comprehension",
            "branch_divmod",
        ],
        weights=[22, 24, 18, 20, 16],
    )[0]

    vpool = [
        ("a", "b", "c", "d", "out"),
        ("x", "y", "z", "w", "res"),
        ("p", "q", "r", "s", "val"),
        ("m", "n", "k", "t", "ans"),
        ("u", "v", "w", "z", "tot"),
    ]
    v1, v2, v3, v4, vout = rng.choice(vpool)

    if sub == "arith_pipeline":
        a = rng.randint(7, 25)
        b = rng.randint(3, 9)
        c = rng.randint(4, 14)
        m = rng.choice([5, 6, 7, 8, 9, 11])
        step1_val = a * b - c
        step2_val = step1_val // m
        step3_val = step1_val % m
        k = rng.randint(2, 5)
        final_val = step2_val * k + step3_val * step3_val

        code_lines = [
            f"{v1} = {a}",
            f"{v2} = {v1} * {b} - {c}",
            f"{v3} = {v2} // {m}",
            f"{v4} = {v2} % {m}",
            f"{vout} = {v3} * {k} + {v4} ** 2",
            f"print({vout})",
        ]
        code_str = "\n".join(code_lines)
        exec_out = _exec_verify_program(code_str)
        if exec_out != str(final_val):
            return None

        cot = "\n".join([
            f"{t('given')} {t('int')} {v1} {t('assign')} {a} {t('sep')} b {t('assign')} {b} {t('sep')} c {t('assign')} {c} {t('sep')} m {t('assign')} {m}",
            f"{t('step')} {t('let')} {v2} {t('assign')} {a} {t('mul')} {b} {t('sub')} {c} {t('eq')} {step1_val}",
            f"{t('step')} {t('let')} {v3} {t('assign')} {step1_val} {t('div')} {m} {t('eq')} {step2_val} {t('sep')} {v4} {t('assign')} {step1_val} {t('mod')} {m} {t('eq')} {step3_val}",
            f"{t('step')} {t('let')} {vout} {t('assign')} {step2_val} {t('mul')} {k} {t('add')} {step3_val} {t('pow')} 2 {t('eq')} {final_val}",
            f"{t('therefore')} {t('ans')} {final_val} {t('qed')}",
        ])

    elif sub == "pure_func_comp":
        f_name, g_name = rng.choice([("f", "g"), ("alpha", "beta"), ("scale", "shift"), ("phi", "psi")])
        a = rng.randint(2, 5)
        b = rng.randint(3, 12)
        c = rng.randint(2, 6)
        x0 = rng.randint(3, 11)
        y0 = rng.randint(2, 8)
        variant = rng.choice(["nested_abs", "two_calls_combine"])
        if variant == "nested_abs":
            # g(n) = n * n - b with negative input -x0 so <|s_neg|> is exercised
            x_neg = -rng.randint(2, 6)
            b_big = x_neg * x_neg + rng.randint(3, 14)
            gx = x_neg * x_neg - b_big
            fgx = a * abs(gx) + c
            final_val = fgx - y0
            code_lines = [
                f"def {g_name}(n):",
                f"    return n * n - {b_big}",
                f"def {f_name}(n):",
                f"    return {a} * abs(n) + {c}",
                f"{vout} = {f_name}({g_name}({x_neg})) - {y0}",
                f"print({vout})",
            ]
            code_str = "\n".join(code_lines)
            exec_out = _exec_verify_program(code_str)
            if exec_out != str(final_val):
                return None
            cot = "\n".join([
                f"{t('given')} {t('func')} {g_name}(n) {t('define')} n {t('pow')} 2 {t('sub')} {b_big} {t('sep')} {f_name}(n) {t('define')} {a} {t('mul')} {t('abs')} n {t('add')} {c}",
                f"{t('step')} {t('let')} x0 {t('assign')} {t('neg')} {abs(x_neg)} {t('sep')} g0 {t('assign')} {x_neg*x_neg} {t('sub')} {b_big} {t('eq')} {t('neg')} {abs(gx)}",
                f"{t('step')} {t('let')} f0 {t('assign')} {a} {t('mul')} {t('abs')} {t('open')} {t('neg')} {abs(gx)} {t('close')} {t('add')} {c} {t('eq')} {fgx}",
                f"{t('step')} {t('let')} {vout} {t('assign')} {fgx} {t('sub')} {y0} {t('eq')} {final_val}",
                f"{t('therefore')} {t('ans')} {final_val} {t('qed')}",
            ])
        else:
            # f(n) = a * n + b; g(n) = (n + c) // 2; out = g(f(x0)) + f(y0)
            fx0 = a * x0 + b
            gfx0 = (fx0 + c) // 2
            fy0 = a * y0 + b
            final_val = gfx0 + fy0
            code_lines = [
                f"def {f_name}(n):",
                f"    return {a} * n + {b}",
                f"def {g_name}(n):",
                f"    return (n + {c}) // 2",
                f"{vout} = {g_name}({f_name}({x0})) + {f_name}({y0})",
                f"print({vout})",
            ]
            code_str = "\n".join(code_lines)
            exec_out = _exec_verify_program(code_str)
            if exec_out != str(final_val):
                return None
            cot = "\n".join([
                f"{t('given')} {t('func')} {f_name}(n) {t('define')} {a} {t('mul')} n {t('add')} {b} {t('sep')} {g_name}(n) {t('define')} {t('open')} n {t('add')} {c} {t('close')} {t('div')} 2",
                f"{t('step')} {t('let')} fx {t('assign')} {a} {t('mul')} {x0} {t('add')} {b} {t('eq')} {fx0}",
                f"{t('step')} {t('let')} gx {t('assign')} {t('open')} {fx0} {t('add')} {c} {t('close')} {t('div')} 2 {t('eq')} {gfx0} {t('sep')} fy {t('assign')} {a} {t('mul')} {y0} {t('add')} {b} {t('eq')} {fy0}",
                f"{t('step')} {t('let')} {vout} {t('assign')} {gfx0} {t('add')} {fy0} {t('eq')} {final_val}",
                f"{t('therefore')} {t('ans')} {final_val} {t('qed')}",
            ])

    elif sub == "list_slice_stats":
        nums = rng.sample(range(5, 48), 6)
        s_nums = sorted(nums)
        # slice [1:5] drops min and max; then add len(nums) * k or max - min
        k = rng.randint(2, 6)
        mid_slice = s_nums[1:5]
        mid_sum = sum(mid_slice)
        span = s_nums[-1] - s_nums[0]
        final_val = mid_sum + span - k * len(nums)
        code_lines = [
            f"data = {nums}",
            f"ordered = sorted(data)",
            f"core = ordered[1:5]",
            f"span = max(data) - min(data)",
            f"{vout} = sum(core) + span - {k} * len(data)",
            f"print({vout})",
        ]
        code_str = "\n".join(code_lines)
        exec_out = _exec_verify_program(code_str)
        if exec_out != str(final_val):
            return None
        cot = "\n".join([
            f"{t('given')} {t('list')} data {t('assign')} {nums} {t('sep')} {t('card')} data {t('eq')} {len(nums)}",
            f"{t('step')} {t('let')} ordered {t('assign')} {s_nums} {t('sep')} core {t('assign')} {mid_slice}",
            f"{t('step')} {t('sum')} core {t('eq')} {mid_sum} {t('sep')} span {t('assign')} {t('max')} data {t('sub')} {t('min')} data {t('eq')} {span}",
            f"{t('step')} {t('let')} {vout} {t('assign')} {mid_sum} {t('add')} {span} {t('sub')} {k * len(nums)} {t('eq')} {final_val}",
            f"{t('therefore')} {t('ans')} {final_val} {t('qed')}",
        ])

    elif sub == "filter_comprehension":
        nums = rng.sample(range(6, 38), 6)
        s_nums = sorted(nums)
        thr = s_nums[2]
        mult = rng.randint(2, 4)
        offset = rng.randint(1, 7)
        use_filter_fn = rng.random() < 0.45
        kept = [x for x in nums if x >= thr]
        mapped = [mult * x - offset for x in kept]
        final_val = sum(mapped) + len(kept)
        if use_filter_fn:
            code_lines = [
                f"vals = {nums}",
                f"kept = list(filter(lambda x: x >= {thr}, vals))",
                f"scaled = [{mult} * x - {offset} for x in kept]",
                f"{vout} = sum(scaled) + len(kept)",
                f"print({vout})",
            ]
        else:
            code_lines = [
                f"vals = {nums}",
                f"kept = [x for x in vals if x >= {thr}]",
                f"scaled = [{mult} * x - {offset} for x in kept]",
                f"{vout} = sum(scaled) + len(kept)",
                f"print({vout})",
            ]
        code_str = "\n".join(code_lines)
        exec_out = _exec_verify_program(code_str)
        if exec_out != str(final_val):
            return None
        cot = "\n".join([
            f"{t('given')} {t('list')} vals {t('assign')} {nums} {t('sep')} thr {t('assign')} {thr}",
            f"{t('step')} {t('let')} kept {t('assign')} {t('check')} x {t('geq')} {thr} {t('eq')} {kept} {t('sep')} {t('card')} kept {t('eq')} {len(kept)}",
            f"{t('step')} {t('let')} scaled {t('assign')} {mult} {t('mul')} x {t('sub')} {offset} {t('eq')} {mapped}",
            f"{t('step')} {t('let')} {vout} {t('assign')} {t('sum')} scaled {t('add')} {len(kept)} {t('eq')} {sum(mapped)} {t('add')} {len(kept)} {t('eq')} {final_val}",
            f"{t('therefore')} {t('ans')} {final_val} {t('qed')}",
        ])

    else:  # branch_divmod
        n_val = rng.randint(45, 165)
        d_val = rng.choice([6, 7, 8, 9, 11, 12])
        q_val, r_val = divmod(n_val, d_val)
        c1, c2 = rng.randint(2, 6), rng.randint(3, 8)
        piv = d_val // 2
        cond_true = r_val >= piv
        branch_val = (q_val * c1 + r_val) if cond_true else (q_val * c2 - r_val)
        bonus = min(q_val, r_val + c1)
        final_val = branch_val + bonus

        code_lines = [
            f"q, r = divmod({n_val}, {d_val})",
            f"base = q * {c1} + r if r >= {piv} else q * {c2} - r",
            f"bonus = min(q, r + {c1})",
            f"{vout} = base + bonus",
            f"print({vout})",
        ]
        code_str = "\n".join(code_lines)
        exec_out = _exec_verify_program(code_str)
        if exec_out != str(final_val):
            return None

        cond_tok = t("true") if cond_true else t("false")
        branch_expr = f"{q_val} {t('mul')} {c1} {t('add')} {r_val}" if cond_true else f"{q_val} {t('mul')} {c2} {t('sub')} {r_val}"
        cot = "\n".join([
            f"{t('given')} {t('int')} n {t('assign')} {n_val} {t('sep')} d {t('assign')} {d_val}",
            f"{t('step')} {t('let')} q {t('assign')} {n_val} {t('div')} {d_val} {t('eq')} {q_val} {t('sep')} r {t('assign')} {n_val} {t('mod')} {d_val} {t('eq')} {r_val}",
            f"{t('step')} {t('check')} r {t('geq')} {piv} {t('eq')} {cond_tok} {t('sep')} base {t('assign')} {branch_expr} {t('eq')} {branch_val}",
            f"{t('step')} {t('let')} bonus {t('assign')} {t('min')} {t('open')} {q_val} {t('sep')} {r_val + c1} {t('close')} {t('eq')} {bonus} {t('sep')} {vout} {t('assign')} {branch_val} {t('add')} {bonus} {t('eq')} {final_val}",
            f"{t('therefore')} {t('ans')} {final_val} {t('qed')}",
        ])

    prompt_lead = rng.choice([
        "Determine the exact integer printed when this Python program runs:",
        "Trace the execution of the following pure Python snippet and give its printed output:",
        "What integer value is printed by the Python code below?",
        "Evaluate the following deterministic Python program and find the printed result:",
    ])

    use_mc = rng.random() < 0.30
    if use_mc:
        offsets = rng.sample([-12, -7, -4, -2, -1, 1, 2, 4, 6, 9, 14], 4)
        decoys = [str(final_val + d) for d in offsets]
        opts = [str(final_val)] + decoys
        rng.shuffle(opts)
        mc_block, mc_letters = format_mc(rng, opts)
        letter = mc_letters[opts.index(str(final_val))]
        question = f"{prompt_lead}\n```python\n{code_str}\n```\n{mc_block}"
        nl_ans = f"Executing each statement in order produces {final_val}. Answer: ({letter})"
        return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": letter, "is_mc": True, "mc_letters": mc_letters}
    else:
        question = f"{prompt_lead}\n```python\n{code_str}\n```"
        nl_ans = f"Running the program prints {final_val}. Answer: {final_val}"
        return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": str(final_val), "is_mc": False, "mc_letters": None}


# ---------------------------------------------------------------------------
# Family 2: Multi-Hop Arithmetic (4-6 steps, SymPy-verified, fresh stories)
# ---------------------------------------------------------------------------

def gen_arithmetic_b2(rng: random.Random):
    sub = rng.choice([
        "compound_discounts_tax",
        "work_rate_3phase",
        "mixing_3component",
        "drt_3legs",
        "ages_past_future",
        "energy_budget_cascade",
        "manufacturing_yield_profit",
        "tiered_subscription_split",
    ])
    p1, p2, p3 = rng.sample(PEOPLE, 3)

    if sub == "compound_discounts_tax":
        # 3 items -> subtotal -> trade discount % -> promo rebate -> shipping/tax
        q1, u1 = rng.randint(3, 9), rng.randint(12, 32)
        q2, u2 = rng.randint(2, 8), rng.randint(15, 36)
        q3, u3 = rng.randint(1, 6), rng.randint(10, 28)
        raw = q1 * u1 + q2 * u2 + q3 * u3
        pct1 = rng.choice([10, 20, 25])
        d1_denom = 100 // math.gcd(pct1, 100)
        if raw % d1_denom != 0:
            return None
        disc1 = (raw * pct1) // 100
        after1 = raw - disc1
        pct2 = rng.choice([10, 20])
        d2_denom = 100 // math.gcd(pct2, 100)
        if after1 % d2_denom != 0:
            return None
        disc2 = (after1 * pct2) // 100
        after2 = after1 - disc2
        fee = rng.randint(9, 27)
        final_total = after2 + fee

        sp_tot = (
            (sp.Integer(q1) * u1 + sp.Integer(q2) * u2 + sp.Integer(q3) * u3)
            * sp.Rational(100 - pct1, 100)
            * sp.Rational(100 - pct2, 100)
            + fee
        )
        if sp_tot.q != 1 or int(sp_tot) != final_total:
            return None

        g1, g2, g3 = rng.choice([
            ("sensor modules", "mounting brackets", "wiring harnesses"),
            ("linen tablecloths", "ceramic platters", "candle holders"),
            ("climbing ropes", "carabiner packs", "chalk bags"),
            ("studio microphones", "boom arms", "acoustic panels"),
        ])
        q = (
            f"For a project, {p1} orders {q1} {g1} at ${u1} apiece, {q2} {g2} at ${u2} apiece, "
            f"and {q3} {g3} at ${u3} apiece. A wholesale tier first reduces the merchandise subtotal by {pct1}%. "
            f"Next, a seasonal voucher takes an additional {pct2}% off the already-discounted amount. "
            f"Finally, a flat ${fee} freight charge is added. What is the final invoice amount in dollars?"
        )
        cot = "\n".join([
            f"{t('given')} {t('num')} c1 {t('assign')} {q1} {t('mul')} {u1} {t('sep')} c2 {t('assign')} {q2} {t('mul')} {u2} {t('sep')} c3 {t('assign')} {q3} {t('mul')} {u3}",
            f"{t('step')} raw {t('assign')} {q1*u1} {t('add')} {q2*u2} {t('add')} {q3*u3} {t('eq')} {raw}",
            f"{t('step')} d1 {t('assign')} {raw} {t('mul')} {pct1} {t('div')} 100 {t('eq')} {disc1} {t('sep')} s1 {t('assign')} {raw} {t('sub')} {disc1} {t('eq')} {after1}",
            f"{t('step')} d2 {t('assign')} {after1} {t('mul')} {pct2} {t('div')} 100 {t('eq')} {disc2} {t('sep')} s2 {t('assign')} {after1} {t('sub')} {disc2} {t('eq')} {after2}",
            f"{t('step')} total {t('assign')} {after2} {t('add')} {fee} {t('eq')} {final_total} {t('therefore')} {t('ans')} {final_total} {t('qed')}",
        ])
        nl_ans = f"After both sequential discounts and the freight fee, the invoice total is ${final_total}. Answer: {final_total}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(final_total), "is_mc": False, "mc_letters": None}

    if sub == "work_rate_3phase":
        # 3 machines/workers with times (ta, tb, tc), or 2 inlet + 1 drain!
        ta, tb, tc = rng.choice([
            (12, 15, 20), (10, 12, 15), (12, 18, 36), (15, 20, 30),
            (18, 24, 36), (14, 21, 42), (16, 24, 48), (20, 30, 60),
        ])
        L = math.lcm(ta, tb, tc)
        ra, rb, rc = L // ta, L // tb, L // tc
        lead_h = rng.randint(1, 3)
        done_lead = lead_h * (ra + rb)
        rem = L - done_lead
        if rem <= 0 or rem % (ra + rb + rc) != 0:
            return None
        joint_h = rem // (ra + rb + rc)
        total_h = lead_h + joint_h

        sp_joint = (sp.Integer(1) - sp.Integer(lead_h) * (sp.Rational(1, ta) + sp.Rational(1, tb))) / (
            sp.Rational(1, ta) + sp.Rational(1, tb) + sp.Rational(1, tc)
        )
        if sp_joint.q != 1 or int(sp_joint) + lead_h != total_h:
            return None

        q = (
            f"Three 3D printers can each complete a batch of housings alone in {ta} hours, {tb} hours, and {tc} hours, respectively. "
            f"The first two printers run together for {lead_h} hours before the third printer is brought online to help them. "
            f"Including the initial {lead_h} hours, how many total hours from start to finish are needed to complete the batch?"
        )
        cot = "\n".join([
            f"{t('given')} {t('real')} ta {t('assign')} {ta} {t('sep')} tb {t('assign')} {tb} {t('sep')} tc {t('assign')} {tc} {t('sep')} t0 {t('assign')} {lead_h}",
            f"{t('step')} W {t('assign')} {t('lcm')} {t('open')} {ta} {t('sep')} {tb} {t('sep')} {tc} {t('close')} {t('eq')} {L} {t('sep')} ra {t('eq')} {ra} {t('sep')} rb {t('eq')} {rb} {t('sep')} rc {t('eq')} {rc}",
            f"{t('step')} done {t('assign')} {lead_h} {t('mul')} {t('open')} {ra} {t('add')} {rb} {t('close')} {t('eq')} {done_lead} {t('sep')} rem {t('assign')} {L} {t('sub')} {done_lead} {t('eq')} {rem}",
            f"{t('step')} t1 {t('assign')} {rem} {t('div')} {t('open')} {ra} {t('add')} {rb} {t('add')} {rc} {t('close')} {t('eq')} {joint_h}",
            f"{t('step')} tot {t('assign')} {lead_h} {t('add')} {joint_h} {t('eq')} {total_h} {t('therefore')} {t('ans')} {total_h} {t('qed')}",
        ])
        nl_ans = f"The remaining work takes {joint_h} hours with all three printers, giving {total_h} total hours. Answer: {total_h}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(total_h), "is_mc": False, "mc_letters": None}

    if sub == "mixing_3component":
        w1, w2, w3 = rng.randint(2, 8), rng.randint(2, 8), rng.randint(2, 8)
        c1, c2, c3 = rng.randint(10, 35), rng.randint(15, 45), rng.randint(20, 55)
        tot_w = w1 + w2 + w3
        raw_cost = w1 * c1 + w2 * c2 + w3 * c3
        roast_fee = rng.randint(1, 6) * tot_w
        tot_cost = raw_cost + roast_fee
        if tot_cost % tot_w != 0:
            return None
        unit_price = tot_cost // tot_w
        if sp.Rational(raw_cost + roast_fee, tot_w) != unit_price:
            return None
        q = (
            f"A specialty roaster combines {w1} kg of Ethiopian beans (${c1}/kg), {w2} kg of Colombian beans (${c2}/kg), "
            f"and {w3} kg of Sumatran beans (${c3}/kg). Roasting and vacuum-sealing add ${roast_fee} in total for the entire batch. "
            f"What is the final break-even cost per kilogram of the finished blend in dollars?"
        )
        cot = "\n".join([
            f"{t('given')} {t('real')} w1 {t('assign')} {w1} {t('sep')} w2 {t('assign')} {w2} {t('sep')} w3 {t('assign')} {w3} {t('sep')} fee {t('assign')} {roast_fee}",
            f"{t('step')} raw {t('assign')} {w1} {t('mul')} {c1} {t('add')} {w2} {t('mul')} {c2} {t('add')} {w3} {t('mul')} {c3} {t('eq')} {raw_cost}",
            f"{t('step')} tot_c {t('assign')} {raw_cost} {t('add')} {roast_fee} {t('eq')} {tot_cost} {t('sep')} tot_w {t('assign')} {w1} {t('add')} {w2} {t('add')} {w3} {t('eq')} {tot_w}",
            f"{t('step')} rate {t('assign')} {tot_cost} {t('div')} {tot_w} {t('eq')} {unit_price}",
            f"{t('therefore')} {t('ans')} {unit_price} {t('qed')}",
        ])
        nl_ans = f"The total batch cost is ${tot_cost} across {tot_w} kg, or ${unit_price} per kilogram. Answer: {unit_price}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(unit_price), "is_mc": False, "mc_letters": None}

    if sub == "drt_3legs":
        v1, t1 = rng.randint(40, 85), rng.randint(2, 4)
        v2, t2 = rng.randint(50, 95), rng.randint(2, 5)
        t3 = rng.randint(2, 4)
        v3 = rng.randint(35, 75)
        d1, d2, d3 = v1 * t1, v2 * t2, v3 * t3
        tot_d = d1 + d2 + d3
        tot_t = t1 + t2 + t3
        if rng.random() < 0.5:
            # Target overall distance given; solve for speed v3 on the 3rd leg!
            if (tot_d - d1 - d2) // t3 != v3:
                return None
            q = (
                f"To complete a {tot_d} km delivery route, {p1} drives the first leg at {v1} km/h for {t1} hours "
                f"and the second leg at {v2} km/h for {t2} hours. If {p1} must cover the remaining distance in exactly {t3} hours, "
                f"what constant speed in km/h is required on the final leg?"
            )
            cot = "\n".join([
                f"{t('given')} {t('num')} D {t('assign')} {tot_d} {t('sep')} v1 {t('assign')} {v1} {t('sep')} t1 {t('assign')} {t1} {t('sep')} v2 {t('assign')} {v2} {t('sep')} t2 {t('assign')} {t2}",
                f"{t('step')} d1 {t('assign')} {v1} {t('mul')} {t1} {t('eq')} {d1} {t('sep')} d2 {t('assign')} {v2} {t('mul')} {t2} {t('eq')} {d2}",
                f"{t('step')} rem {t('assign')} {tot_d} {t('sub')} {d1} {t('sub')} {d2} {t('eq')} {d3}",
                f"{t('step')} v3 {t('assign')} {d3} {t('div')} {t3} {t('eq')} {v3} {t('therefore')} {t('ans')} {v3} {t('qed')}",
            ])
            nl_ans = f"With {d3} km left to cover in {t3} hours, {p1} needs a speed of {v3} km/h. Answer: {v3}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(v3), "is_mc": False, "mc_letters": None}
        else:
            if tot_d % tot_t != 0:
                return None
            avg_v = tot_d // tot_t
            if sp.Rational(tot_d, tot_t) != avg_v:
                return None
            q = (
                f"An expedition vessel sails for {t1} hours at {v1} km/h, then {t2} hours at {v2} km/h through open water, "
                f"and finally {t3} hours at {v3} km/h along a coastal channel. What is the vessel's mean speed in km/h over all three legs?"
            )
            cot = "\n".join([
                f"{t('given')} {t('real')} d1 {t('assign')} {v1} {t('mul')} {t1} {t('sep')} d2 {t('assign')} {v2} {t('mul')} {t2} {t('sep')} d3 {t('assign')} {v3} {t('mul')} {t3}",
                f"{t('step')} dist {t('assign')} {d1} {t('add')} {d2} {t('add')} {d3} {t('eq')} {tot_d}",
                f"{t('step')} hrs {t('assign')} {t1} {t('add')} {t2} {t('add')} {t3} {t('eq')} {tot_t}",
                f"{t('step')} avg {t('assign')} {tot_d} {t('div')} {tot_t} {t('eq')} {avg_v} {t('therefore')} {t('ans')} {avg_v} {t('qed')}",
            ])
            nl_ans = f"Covering {tot_d} km in {tot_t} hours yields a mean speed of {avg_v} km/h. Answer: {avg_v}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(avg_v), "is_mc": False, "mc_letters": None}

    if sub == "ages_past_future":
        # Past + future relations across 3 people
        past_y = rng.randint(3, 7)
        a_past = rng.randint(5, 13)
        mult_past = rng.randint(3, 5)
        b_past = a_past * mult_past
        a_now = a_past + past_y
        b_now = b_past + past_y
        fut_y = rng.randint(4, 9)
        diff_c = rng.randint(4, 14)
        # In fut_y years, C will be twice A's age then plus diff_c
        c_fut = 2 * (a_now + fut_y) + diff_c
        c_now = c_fut - fut_y
        gap_bc = abs(b_now - c_now)

        A, B, C = sp.symbols("A B C")
        sol = sp.solve(
            [
                sp.Eq(A - past_y, a_past),
                sp.Eq(B - past_y, mult_past * (A - past_y)),
                sp.Eq(C + fut_y, 2 * (A + fut_y) + diff_c),
            ],
            [A, B, C],
        )
        if sol[A] != a_now or sol[B] != b_now or sol[C] != c_now:
            return None

        q = (
            f"Today, {p1} is {a_now} years old. Exactly {past_y} years ago, {p2} was {mult_past} times as old as {p1} was then. "
            f"Furthermore, in {fut_y} years from today, {p3}'s age will be {diff_c} years more than twice {p1}'s age at that future time. "
            f"What is the absolute difference in years between {p2}'s current age and {p3}'s current age?"
        )
        cot = "\n".join([
            f"{t('given')} {t('int')} A {t('assign')} {a_now} {t('sep')} past {t('assign')} {past_y} {t('sep')} fut {t('assign')} {fut_y}",
            f"{t('step')} B_past {t('assign')} {mult_past} {t('mul')} {t('open')} {a_now} {t('sub')} {past_y} {t('close')} {t('eq')} {b_past} {t('sep')} B {t('assign')} {b_past} {t('add')} {past_y} {t('eq')} {b_now}",
            f"{t('step')} C_fut {t('assign')} 2 {t('mul')} {t('open')} {a_now} {t('add')} {fut_y} {t('close')} {t('add')} {diff_c} {t('eq')} {c_fut} {t('sep')} C {t('assign')} {c_fut} {t('sub')} {fut_y} {t('eq')} {c_now}",
            f"{t('step')} diff {t('assign')} {t('abs')} {t('open')} {b_now} {t('sub')} {c_now} {t('close')} {t('eq')} {gap_bc} {t('therefore')} {t('ans')} {gap_bc} {t('qed')}",
        ])
        nl_ans = f"Currently {p2} is {b_now} and {p3} is {c_now}, a difference of {gap_bc} years. Answer: {gap_bc}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(gap_bc), "is_mc": False, "mc_letters": None}

    if sub == "energy_budget_cascade":
        panels = rng.randint(12, 30)
        kwh_per = rng.randint(4, 9)
        wind_bonus = rng.randint(20, 75)
        gross = panels * kwh_per + wind_bonus
        denom = rng.choice([3, 4, 5])
        if gross % denom != 0:
            return None
        grid_draw = gross // denom
        after_draw = gross - grid_draw
        reserve_add = rng.randint(15, 50)
        sub_pods = rng.choice([2, 3, 4, 5])
        tot_avail = after_draw + reserve_add
        if tot_avail % sub_pods != 0:
            return None
        per_pod = tot_avail // sub_pods
        sp_pod = (sp.Rational(panels * kwh_per + wind_bonus) * sp.Rational(denom - 1, denom) + reserve_add) / sub_pods
        if sp_pod.q != 1 or int(sp_pod) != per_pod:
            return None
        q = (
            f"A microgrid generates {kwh_per} kWh from each of its {panels} solar arrays plus {wind_bonus} kWh from a wind turbine. "
            f"Main cooling consumes 1/{denom} of that combined generation. A backup battery then discharges an extra {reserve_add} kWh into the bus, "
            f"and the resulting energy is divided equally among {sub_pods} research pods. How many kWh does each research pod receive?"
        )
        cot = "\n".join([
            f"{t('given')} {t('num')} sol {t('assign')} {panels} {t('mul')} {kwh_per} {t('sep')} wind {t('assign')} {wind_bonus} {t('sep')} bat {t('assign')} {reserve_add}",
            f"{t('step')} gross {t('assign')} {panels*kwh_per} {t('add')} {wind_bonus} {t('eq')} {gross}",
            f"{t('step')} cool {t('assign')} {gross} {t('div')} {denom} {t('eq')} {grid_draw} {t('sep')} net {t('assign')} {gross} {t('sub')} {grid_draw} {t('eq')} {after_draw}",
            f"{t('step')} bus {t('assign')} {after_draw} {t('add')} {reserve_add} {t('eq')} {tot_avail} {t('sep')} pod {t('assign')} {tot_avail} {t('div')} {sub_pods} {t('eq')} {per_pod}",
            f"{t('therefore')} {t('ans')} {per_pod} {t('qed')}",
        ])
        nl_ans = f"The bus supplies {tot_avail} kWh across {sub_pods} pods, giving {per_pod} kWh per pod. Answer: {per_pod}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(per_pod), "is_mc": False, "mc_letters": None}

    if sub == "manufacturing_yield_profit":
        batches = rng.randint(5, 14)
        units_per = rng.randint(12, 30)
        raw_u = batches * units_per
        scrap = rng.randint(6, 25)
        good_u = raw_u - scrap
        sell_p = rng.randint(14, 32)
        mat_per_batch = rng.randint(45, 120)
        fixed_setup = rng.randint(90, 260)
        rev = good_u * sell_p
        cost = batches * mat_per_batch + fixed_setup
        net = rev - cost
        if net <= 0:
            return None
        assert (sp.Integer(batches) * units_per - scrap) * sell_p - (sp.Integer(batches) * mat_per_batch + fixed_setup) == net
        q = (
            f"A precision foundry casts {batches} batches of {units_per} gears each. Quality control scraps {scrap} gears in total, "
            f"and every passing gear is sold for ${sell_p}. Raw alloy costs ${mat_per_batch} per batch, plus a one-time ${fixed_setup} tooling setup fee. "
            f"What is the foundry's net profit in dollars?"
        )
        cot = "\n".join([
            f"{t('given')} {t('num')} B {t('assign')} {batches} {t('sep')} u {t('assign')} {units_per} {t('sep')} scrap {t('assign')} {scrap} {t('sep')} p {t('assign')} {sell_p}",
            f"{t('step')} good {t('assign')} {batches} {t('mul')} {units_per} {t('sub')} {scrap} {t('eq')} {good_u}",
            f"{t('step')} rev {t('assign')} {good_u} {t('mul')} {sell_p} {t('eq')} {rev}",
            f"{t('step')} cost {t('assign')} {batches} {t('mul')} {mat_per_batch} {t('add')} {fixed_setup} {t('eq')} {cost}",
            f"{t('step')} net {t('assign')} {rev} {t('sub')} {cost} {t('eq')} {net} {t('therefore')} {t('ans')} {net} {t('qed')}",
        ])
        nl_ans = f"Revenue of ${rev} minus total production cost of ${cost} yields a net profit of ${net}. Answer: {net}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(net), "is_mc": False, "mc_letters": None}

    # sub == "tiered_subscription_split" or "pythagorean_cable_cost"
    if rng.random() < 0.45:
        base_a, base_b, base_c = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)])
        k = rng.randint(2, 5)
        a, b, c = base_a * k, base_b * k, base_c * k
        rate_diag = rng.randint(9, 22)
        rate_legs = rng.randint(5, 14)
        anchor_fee = rng.randint(25, 90)
        tot_cost = c * rate_diag + (a + b) * rate_legs + anchor_fee
        sp_c = sp.sqrt(sp.Integer(a) ** 2 + sp.Integer(b) ** 2)
        if sp_c != c or int(sp_c) * rate_diag + (a + b) * rate_legs + anchor_fee != tot_cost:
            return None
        q = (
            f"An engineer runs fiber cable across a rectangular plaza measuring {a} m east-west and {b} m north-south. "
            f"An armored diagonal conduit runs straight from the southwest corner to the northeast corner at ${rate_diag} per meter, "
            f"while standard perimeter conduit runs along the south and east edges at ${rate_legs} per meter. "
            f"Adding a ${anchor_fee} junction box fee, what is the total installation cost in dollars?"
        )
        cot = "\n".join([
            f"{t('given')} {t('num')} a {t('assign')} {a} {t('sep')} b {t('assign')} {b} {t('sep')} rd {t('assign')} {rate_diag} {t('sep')} rl {t('assign')} {rate_legs}",
            f"{t('step')} d2 {t('assign')} {a} {t('pow')} 2 {t('add')} {b} {t('pow')} 2 {t('eq')} {a*a + b*b} {t('sep')} diag {t('assign')} {t('sqrt')} {a*a + b*b} {t('eq')} {c}",
            f"{t('step')} c_diag {t('assign')} {c} {t('mul')} {rate_diag} {t('eq')} {c*rate_diag} {t('sep')} c_legs {t('assign')} {t('open')} {a} {t('add')} {b} {t('close')} {t('mul')} {rate_legs} {t('eq')} {(a+b)*rate_legs}",
            f"{t('step')} total {t('assign')} {c*rate_diag} {t('add')} {(a+b)*rate_legs} {t('add')} {anchor_fee} {t('eq')} {tot_cost}",
            f"{t('therefore')} {t('ans')} {tot_cost} {t('qed')}",
        ])
        nl_ans = f"The diagonal is {c} m, so the diagonal, two edges, and junction box cost ${tot_cost}. Answer: {tot_cost}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(tot_cost), "is_mc": False, "mc_letters": None}

    t1_cap = rng.choice([15, 20, 25, 30])
    t2_cap = t1_cap + rng.choice([20, 25, 30])
    r1 = rng.randint(3, 7)
    r2 = r1 + rng.randint(2, 5)
    r3 = r2 + rng.randint(2, 6)
    usage = rng.randint(t2_cap + 5, t2_cap + 35)
    u1 = t1_cap
    u2 = t2_cap - t1_cap
    u3 = usage - t2_cap
    base_f = rng.randint(12, 30)
    tot_bill = base_f + u1 * r1 + u2 * r2 + u3 * r3
    assert sp.Integer(base_f) + sp.Integer(u1) * r1 + sp.Integer(u2) * r2 + sp.Integer(u3) * r3 == tot_bill
    q = (
        f"A cloud compute plan charges a ${base_f} monthly base fee, plus three usage tiers: "
        f"${r1}/hour for the first {t1_cap} GPU-hours, ${r2}/hour for the next {u2} GPU-hours (up to {t2_cap} hours), "
        f"and ${r3}/hour for every GPU-hour beyond {t2_cap}. If a lab logs {usage} GPU-hours in a month, what is the total bill in dollars?"
    )
    cot = "\n".join([
        f"{t('given')} {t('num')} base {t('assign')} {base_f} {t('sep')} u1 {t('assign')} {u1} {t('sep')} u2 {t('assign')} {u2} {t('sep')} u3 {t('assign')} {usage} {t('sub')} {t2_cap} {t('eq')} {u3}",
        f"{t('step')} c1 {t('assign')} {u1} {t('mul')} {r1} {t('eq')} {u1*r1} {t('sep')} c2 {t('assign')} {u2} {t('mul')} {r2} {t('eq')} {u2*r2}",
        f"{t('step')} c3 {t('assign')} {u3} {t('mul')} {r3} {t('eq')} {u3*r3}",
        f"{t('step')} bill {t('assign')} {base_f} {t('add')} {u1*r1} {t('add')} {u2*r2} {t('add')} {u3*r3} {t('eq')} {tot_bill}",
        f"{t('therefore')} {t('ans')} {tot_bill} {t('qed')}",
    ])
    nl_ans = f"Summing the base fee and all three tier charges gives ${tot_bill}. Answer: {tot_bill}"
    return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(tot_bill), "is_mc": False, "mc_letters": None}


# ---------------------------------------------------------------------------
# Family 3: Number Theory & Combinatorics (lcm, gcd, mod, pow, fact, CRT)
# ---------------------------------------------------------------------------

def gen_number_theory_b2(rng: random.Random):
    sub = rng.choices(
        [
            "lcm_offset_sync",
            "gcd_3d_cuboids",
            "modular_poly_power",
            "crt_simultaneous_rem",
            "constrained_perms_b2",
        ],
        weights=[22, 20, 22, 18, 18],
    )[0]

    if sub == "lcm_offset_sync":
        p1, p2, p3 = rng.sample([6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24], 3)
        l12 = math.lcm(p1, p2)
        L = math.lcm(l12, p3)
        if int(sp.ilcm(p1, p2, p3)) != L or L > 1200:
            return None
        offset = rng.randint(2, 11)
        k_mult = rng.randint(1, 3)
        ans = k_mult * L + offset
        ordinal_sync = {1: "first", 2: "second", 3: "third"}[k_mult]
        q = (
            f"Three automated greenhouse valves cycle every {p1}, {p2}, and {p3} minutes, respectively. "
            f"All three valves opened together at minute t = {offset}. At what minute t > {offset} will all three valves "
            f"open together for the {ordinal_sync} time after t = {offset}?"
        )
        cot = "\n".join([
            f"{t('given')} {t('int')} p1 {t('assign')} {p1} {t('sep')} p2 {t('assign')} {p2} {t('sep')} p3 {t('assign')} {p3} {t('sep')} t0 {t('assign')} {offset}",
            f"{t('step')} l12 {t('assign')} {t('lcm')} {t('open')} {p1} {t('sep')} {p2} {t('close')} {t('eq')} {l12}",
            f"{t('step')} L {t('assign')} {t('lcm')} {t('open')} {l12} {t('sep')} {p3} {t('close')} {t('eq')} {L}",
            f"{t('step')} t_ans {t('assign')} {offset} {t('add')} {k_mult} {t('mul')} {L} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
        ])
        nl_ans = f"With joint period LCM = {L} minutes, the {ordinal_sync} alignment after t = {offset} occurs at minute {ans}. Answer: {ans}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}

    if sub == "gcd_3d_cuboids":
        g = rng.choice([4, 5, 6, 8, 9, 10, 12, 15])
        m1, m2, m3 = rng.sample([2, 3, 4, 5, 6, 7], 3)
        if math.gcd(math.gcd(m1, m2), m3) != 1:
            return None
        A, B, C = g * m1, g * m2, g * m3
        g12 = math.gcd(A, B)
        if int(sp.igcd(A, B, C)) != g:
            return None
        cubes = m1 * m2 * m3
        q = (
            f"A solid block of cedar wood measures {A} cm by {B} cm by {C} cm. "
            f"A carpenter saws the entire block into identical cubes of the largest possible integer edge length, with zero waste. "
            f"How many cubes are produced?"
        )
        cot = "\n".join([
            f"{t('given')} {t('int')} A {t('assign')} {A} {t('sep')} B {t('assign')} {B} {t('sep')} C {t('assign')} {C}",
            f"{t('step')} g12 {t('assign')} {t('gcd')} {t('open')} {A} {t('sep')} {B} {t('close')} {t('eq')} {g12} {t('sep')} s {t('assign')} {t('gcd')} {t('open')} {g12} {t('sep')} {C} {t('close')} {t('eq')} {g}",
            f"{t('step')} nx {t('assign')} {A} {t('div')} {g} {t('eq')} {m1} {t('sep')} ny {t('assign')} {B} {t('div')} {g} {t('eq')} {m2} {t('sep')} nz {t('assign')} {C} {t('div')} {g} {t('eq')} {m3}",
            f"{t('step')} {t('prod')} N {t('assign')} {m1} {t('mul')} {m2} {t('mul')} {m3} {t('eq')} {cubes} {t('therefore')} {t('ans')} {cubes} {t('qed')}",
        ])
        nl_ans = f"The largest cube edge is gcd({A}, {B}, {C}) = {g} cm, yielding {m1} × {m2} × {m3} = {cubes} cubes. Answer: {cubes}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(cubes), "is_mc": False, "mc_letters": None}

    if sub == "modular_poly_power":
        a = rng.choice([2, 3, 4, 5, 6])
        e = rng.randint(4, 7)
        b = rng.randint(3, 12)
        c = rng.randint(4, 15)
        m = rng.choice([7, 9, 11, 13, 17])
        p_mod = pow(a, e, m)
        bc_mod = (b * c) % m
        ans = (p_mod + bc_mod) % m
        if int((sp.Integer(a) ** e + sp.Integer(b) * c) % m) != ans:
            return None
        q = (
            f"Find the remainder when ({a}^{e} + {b} × {c}) is divided by {m}."
        )
        cot = "\n".join([
            f"{t('given')} {t('int')} a {t('assign')} {a} {t('sep')} e {t('assign')} {e} {t('sep')} b {t('assign')} {b} {t('sep')} c {t('assign')} {c} {t('sep')} m {t('assign')} {m}",
            f"{t('step')} r1 {t('assign')} {a} {t('pow')} {e} {t('mod')} {m} {t('eq')} {p_mod}",
            f"{t('step')} r2 {t('assign')} {t('open')} {b} {t('mul')} {c} {t('close')} {t('mod')} {m} {t('eq')} {b*c} {t('mod')} {m} {t('eq')} {bc_mod}",
            f"{t('step')} ans {t('assign')} {t('open')} {p_mod} {t('add')} {bc_mod} {t('close')} {t('mod')} {m} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
        ])
        nl_ans = f"Modulo {m}, {a}^{e} is {p_mod} and {b}×{c} is {bc_mod}, so the remainder is {ans}. Answer: {ans}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}

    if sub == "crt_simultaneous_rem":
        m1, m2 = rng.choice([(4, 5), (3, 7), (5, 6), (4, 7), (5, 7), (6, 7), (5, 8), (7, 9), (4, 9)])
        r1 = rng.randint(1, m1 - 1)
        r2 = rng.randint(1, m2 - 1)
        low_bound = rng.randint(10, 45)
        L = math.lcm(m1, m2)
        cands = [x for x in range(low_bound + 1, low_bound + L + 5) if x % m1 == r1 and x % m2 == r2]
        if not cands:
            return None
        ans = cands[0]
        # Verify by exhaustive check
        assert ans > low_bound and ans % m1 == r1 and ans % m2 == r2
        assert all(not (x % m1 == r1 and x % m2 == r2) for x in range(low_bound + 1, ans))
        q = (
            f"What is the smallest integer strictly greater than {low_bound} that leaves a remainder of {r1} when divided by {m1} "
            f"and a remainder of {r2} when divided by {m2}?"
        )
        cot = "\n".join([
            f"{t('given')} {t('int')} n {t('gt')} {low_bound} {t('sep')} n {t('mod')} {m1} {t('eq')} {r1} {t('sep')} n {t('mod')} {m2} {t('eq')} {r2}",
            f"{t('step')} L {t('assign')} {t('lcm')} {t('open')} {m1} {t('sep')} {m2} {t('close')} {t('eq')} {L}",
            f"{t('step')} {t('check')} {ans} {t('mod')} {m1} {t('eq')} {r1} {t('and')} {ans} {t('mod')} {m2} {t('eq')} {r2}",
            f"{t('therefore')} {t('min')} n {t('eq')} {ans} {t('ans')} {ans} {t('qed')}",
        ])
        nl_ans = f"The smallest integer above {low_bound} satisfying both congruence conditions is {ans}. Answer: {ans}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}

    # sub == "constrained_perms_b2": group block of 3 or two disjoint pairs
    mode = rng.choice(["block_of_3", "two_pairs", "no_pair_together"])
    if mode == "block_of_3":
        n = rng.randint(5, 7)
        outer = n - 2
        outer_f = math.factorial(outer)
        inner_f = math.factorial(3)
        ans = outer_f * inner_f
        assert int(sp.factorial(n - 2) * sp.factorial(3)) == ans
        p_a, p_b, p_c = rng.sample(PEOPLE, 3)
        q = (
            f"A panel of {n} speakers (including {p_a}, {p_b}, and {p_c}) is seated in a row of {n} chairs. "
            f"If {p_a}, {p_b}, and {p_c} must sit in three consecutive chairs as a contiguous trio (in any internal order), "
            f"how many seating arrangements are possible?"
        )
        cot = "\n".join([
            f"{t('given')} {t('int')} n {t('assign')} {n} {t('sep')} trio {t('assign')} 3",
            f"{t('step')} units {t('assign')} {n} {t('sub')} 2 {t('eq')} {outer}",
            f"{t('step')} w_out {t('assign')} {outer} {t('fact')} {t('eq')} {outer_f} {t('sep')} w_in {t('assign')} 3 {t('fact')} {t('eq')} {inner_f}",
            f"{t('step')} ways {t('assign')} {outer_f} {t('mul')} {inner_f} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
        ])
        nl_ans = f"Grouping the trio into one block yields {outer}! × 3! = {ans} seating arrangements. Answer: {ans}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}

    elif mode == "two_pairs":
        n = rng.randint(5, 7)
        units = n - 2
        uf = math.factorial(units)
        ans = uf * 2 * 2
        assert int(sp.factorial(n - 2) * 4) == ans
        p1, p2, p3, p4 = rng.sample(PEOPLE, 4)
        q = (
            f"In how many ways can {n} delegates line up at a podium if {p1} must stand next to {p2}, "
            f"and {p3} must also stand next to {p4}?"
        )
        cot = "\n".join([
            f"{t('given')} {t('int')} n {t('assign')} {n} {t('sep')} pairs {t('assign')} 2",
            f"{t('step')} blocks {t('assign')} {n} {t('sub')} 2 {t('eq')} {units} {t('sep')} b_ways {t('assign')} {units} {t('fact')} {t('eq')} {uf}",
            f"{t('step')} p_ways {t('assign')} 2 {t('fact')} {t('mul')} 2 {t('fact')} {t('eq')} 4",
            f"{t('step')} total {t('assign')} {uf} {t('mul')} 4 {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
        ])
        nl_ans = f"With {units} movable units and 2! × 2! = 4 internal pair orders, there are {ans} arrangements. Answer: {ans}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}

    else:  # no_pair_together: n! - 2*(n-1)!
        n = rng.randint(5, 6)
        tot_f = math.factorial(n)
        adj_f = 2 * math.factorial(n - 1)
        ans = tot_f - adj_f
        assert int(sp.factorial(n) - 2 * sp.factorial(n - 1)) == ans
        p1, p2 = rng.sample(PEOPLE, 2)
        q = (
            f"There are {n} finalists (including {p1} and {p2}) assigned to {n} sequential presentation slots. "
            f"How many schedules are possible if {p1} and {p2} are NOT allowed to present in immediately adjacent slots?"
        )
        cot = "\n".join([
            f"{t('given')} {t('int')} n {t('assign')} {n} {t('sep')} {t('not')} adj({p1}, {p2})",
            f"{t('step')} all_w {t('assign')} {n} {t('fact')} {t('eq')} {tot_f}",
            f"{t('step')} adj_w {t('assign')} 2 {t('mul')} {t('open')} {n} {t('sub')} 1 {t('close')} {t('fact')} {t('eq')} {adj_f}",
            f"{t('step')} valid {t('assign')} {tot_f} {t('sub')} {adj_f} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
        ])
        nl_ans = f"Subtracting the {adj_f} adjacent schedules from {n}! = {tot_f} leaves {ans} valid schedules. Answer: {ans}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}


# ---------------------------------------------------------------------------
# Family 4: Probability, Function Composition & List Reductions (Batch 2)
# ---------------------------------------------------------------------------

def gen_prob_func_b2(rng: random.Random):
    sub = rng.choices(
        ["dice_compound", "urn_3color", "indep_3way", "func_3stage", "list_trimmed_b2"],
        weights=[24, 22, 16, 20, 18],
    )[0]

    if sub == "dice_compound":
        s1, s2 = rng.choice([(6, 6), (4, 6), (6, 8), (8, 8), (5, 6), (4, 8), (6, 10), (5, 8)])
        tot_n = s1 * s2
        space = [(i, j) for i in range(1, s1 + 1) for j in range(1, s2 + 1)]
        c_kind = rng.choice(["sum_div", "prod_geq", "diff_leq", "sum_odd_gt"])
        if c_kind == "sum_div":
            k_div = rng.choice([3, 4, 5])
            fav = [p for p in space if (p[0] + p[1]) % k_div == 0]
            cond_nl = f"the two rolled faces add up to a multiple of {k_div}"
            cond_sym = f"{t('open')} d1 {t('add')} d2 {t('close')} {t('mod')} {k_div} {t('eq')} 0"
        elif c_kind == "prod_geq":
            thr = rng.randint(max(6, (s1 * s2) // 3), (s1 * s2) - 4)
            fav = [p for p in space if p[0] * p[1] >= thr]
            cond_nl = f"multiplying the two rolled faces yields at least {thr}"
            cond_sym = f"d1 {t('mul')} d2 {t('geq')} {thr}"
        elif c_kind == "diff_leq":
            k_d = rng.choice([1, 2])
            fav = [p for p in space if abs(p[0] - p[1]) <= k_d]
            cond_nl = f"the two rolled faces differ by at most {k_d}"
            cond_sym = f"{t('abs')} {t('open')} d1 {t('sub')} d2 {t('close')} {t('leq')} {k_d}"
        else:
            thr = (s1 + s2) // 2
            fav = [p for p in space if (p[0] + p[1]) % 2 == 1 and (p[0] + p[1]) > thr]
            cond_nl = f"the two rolled faces have an odd sum strictly above {thr}"
            cond_sym = f"{t('open')} d1 {t('add')} d2 {t('close')} {t('mod')} 2 {t('eq')} 1 {t('and')} d1 {t('add')} d2 {t('gt')} {thr}"

        if not fav or len(fav) == tot_n:
            return None
        frac = Fraction(len(fav), tot_n)
        if frac.denominator == 1:
            return None
        g = math.gcd(len(fav), tot_n)
        gold_s = fmt_rat(frac)
        q = (
            f"Die A has {s1} fair faces (1..{s1}) and Die B has {s2} fair faces (1..{s2}). "
            f"When both dice are tossed once, give the reduced-fraction probability that {cond_nl}."
        )
        cot = "\n".join([
            f"{t('given')} {t('prob')} {t('card')} {t('univ')} {t('assign')} {s1} {t('mul')} {s2} {t('eq')} {tot_n} {t('sep')} E {t('define')} {cond_sym}",
            f"{t('step')} {t('card')} E {t('assign')} {len(fav)}",
            f"{t('step')} g {t('assign')} {t('gcd')} {t('open')} {len(fav)} {t('sep')} {tot_n} {t('close')} {t('eq')} {g}",
            f"{t('step')} P {t('assign')} {len(fav)} {t('div')} {tot_n} {t('eq')} {gold_s} {t('therefore')} {t('ans')} {gold_s} {t('qed')}",
        ])
        nl_ans = f"There are {len(fav)} favorable pairs out of {tot_n}, which simplifies to {gold_s}. Answer: {gold_s}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": gold_s, "is_mc": False, "mc_letters": None}

    if sub == "urn_3color":
        r, g_c, b = rng.randint(2, 6), rng.randint(2, 6), rng.randint(2, 6)
        tot = r + g_c + b
        c1, c2, c3 = rng.sample(COLORS, 3)
        items = [c1] * r + [c2] * g_c + [c3] * b
        all_pairs = list(itertools.permutations(range(tot), 2))
        den_raw = tot * (tot - 1)
        ask_same = rng.random() < 0.5
        if ask_same:
            fav_pairs = [p for p in all_pairs if items[p[0]] == items[p[1]]]
            num_raw = r * (r - 1) + g_c * (g_c - 1) + b * (b - 1)
            if len(fav_pairs) != num_raw:
                return None
            frac = Fraction(num_raw, den_raw)
            if frac.denominator == 1:
                return None
            gcd_v = math.gcd(num_raw, den_raw)
            gold_s = fmt_rat(frac)
            q = (
                f"A velvet bag holds {r} {c1} beads, {g_c} {c2} beads, and {b} {c3} beads. "
                f"If two beads are selected one after another without replacement, find the reduced-fraction probability "
                f"that both beads share the exact same color."
            )
            cot = "\n".join([
                f"{t('given')} {t('prob')} n1 {t('assign')} {r} {t('sep')} n2 {t('assign')} {g_c} {t('sep')} n3 {t('assign')} {b} {t('sep')} N {t('assign')} {tot}",
                f"{t('step')} fav {t('assign')} {r*(r-1)} {t('add')} {g_c*(g_c-1)} {t('add')} {b*(b-1)} {t('eq')} {num_raw} {t('sep')} den {t('assign')} {tot} {t('mul')} {tot-1} {t('eq')} {den_raw}",
                f"{t('step')} g {t('assign')} {t('gcd')} {t('open')} {num_raw} {t('sep')} {den_raw} {t('close')} {t('eq')} {gcd_v}",
                f"{t('step')} P {t('assign')} {num_raw} {t('div')} {den_raw} {t('eq')} {gold_s} {t('therefore')} {t('ans')} {gold_s} {t('qed')}",
            ])
            nl_ans = f"Summing same-color ordered pairs gives {num_raw}/{den_raw} = {gold_s}. Answer: {gold_s}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": gold_s, "is_mc": False, "mc_letters": None}
        else:
            # One c1 and one c2 in either order
            fav_pairs = [p for p in all_pairs if {items[p[0]], items[p[1]]} == {c1, c2}]
            num_raw = 2 * r * g_c
            if len(fav_pairs) != num_raw:
                return None
            frac = Fraction(num_raw, den_raw)
            if frac.denominator == 1:
                return None
            gcd_v = math.gcd(num_raw, den_raw)
            gold_s = fmt_rat(frac)
            q = (
                f"A storage tray contains {r} {c1} tiles, {g_c} {c2} tiles, and {b} {c3} tiles. "
                f"Two tiles are drawn at random without replacement. Find the reduced-fraction probability "
                f"that one tile is {c1} and the other is {c2} (in either draw order)."
            )
            cot = "\n".join([
                f"{t('given')} {t('prob')} n1 {t('assign')} {r} {t('sep')} n2 {t('assign')} {g_c} {t('sep')} n3 {t('assign')} {b} {t('sep')} N {t('assign')} {tot}",
                f"{t('step')} fav {t('assign')} 2 {t('mul')} {r} {t('mul')} {g_c} {t('eq')} {num_raw} {t('sep')} den {t('assign')} {tot} {t('mul')} {tot-1} {t('eq')} {den_raw}",
                f"{t('step')} g {t('assign')} {t('gcd')} {t('open')} {num_raw} {t('sep')} {den_raw} {t('close')} {t('eq')} {gcd_v}",
                f"{t('step')} P {t('assign')} {num_raw} {t('div')} {den_raw} {t('eq')} {gold_s} {t('therefore')} {t('ans')} {gold_s} {t('qed')}",
            ])
            nl_ans = f"There are {num_raw} favorable ordered pairs out of {den_raw}, which reduces to {gold_s}. Answer: {gold_s}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": gold_s, "is_mc": False, "mc_letters": None}

    if sub == "indep_3way":
        d1, d2, d3 = rng.choice([(2, 3, 4), (2, 3, 5), (3, 4, 5), (2, 5, 5), (3, 4, 6), (2, 4, 5)])
        n1, n2, n3 = rng.randint(1, d1 - 1), rng.randint(1, d2 - 1), rng.randint(1, d3 - 1)
        p1, p2, p3 = Fraction(n1, d1), Fraction(n2, d2), Fraction(n3, d3)
        q1, q2, q3 = 1 - p1, 1 - p2, 1 - p3
        p_none = q1 * q2 * q3
        p_any = 1 - p_none
        if p_any.denominator == 1:
            return None
        gold_s = fmt_rat(p_any)
        q = (
            f"Three independent optical sensors monitor a corridor. Their individual detection probabilities on a single pass "
            f"are {fmt_rat(p1)}, {fmt_rat(p2)}, and {fmt_rat(p3)}. Express as a reduced fraction the probability that "
            f"at least one of the three sensors detects a target."
        )
        cot = "\n".join([
            f"{t('given')} {t('prob')} p1 {t('assign')} {fmt_rat(p1)} {t('sep')} p2 {t('assign')} {fmt_rat(p2)} {t('sep')} p3 {t('assign')} {fmt_rat(p3)}",
            f"{t('step')} q1 {t('assign')} {fmt_rat(q1)} {t('sep')} q2 {t('assign')} {fmt_rat(q2)} {t('sep')} q3 {t('assign')} {fmt_rat(q3)}",
            f"{t('step')} none {t('assign')} {fmt_rat(q1)} {t('mul')} {fmt_rat(q2)} {t('mul')} {fmt_rat(q3)} {t('eq')} {fmt_rat(p_none)}",
            f"{t('step')} P {t('assign')} 1 {t('sub')} {fmt_rat(p_none)} {t('eq')} {gold_s} {t('therefore')} {t('ans')} {gold_s} {t('qed')}",
        ])
        nl_ans = f"Complementing the probability {fmt_rat(p_none)} that all three miss yields {gold_s}. Answer: {gold_s}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": gold_s, "is_mc": False, "mc_letters": None}

    if sub == "func_3stage":
        # h(f(g(x0))): g(x) = x^2 - c, f(x) = a*x + b, h(x) = |x - d| * k
        a, b = rng.randint(2, 5), rng.randint(2, 10)
        c, d = rng.randint(2, 8), rng.randint(5, 20)
        k = rng.randint(2, 4)
        x0 = rng.randint(2, 6)
        gx = x0 * x0 - c
        fgx = a * gx + b
        hfgx = abs(fgx - d) * k
        x_sym = sp.Symbol("x")
        sp_val = (sp.Abs((a * (x_sym ** 2 - c) + b) - d) * k).subs(x_sym, x0)
        if int(sp_val) != hfgx:
            return None
        q = (
            f"Given the three functions g(x) = x^2 - {c}, f(x) = {a}x + {b}, and h(x) = {k}|x - {d}|, "
            f"compute the exact integer value of the nested composition h(f(g({x0})))."
        )
        cot = "\n".join([
            f"{t('given')} {t('func')} g(x) {t('define')} x {t('pow')} 2 {t('sub')} {c} {t('sep')} f(x) {t('define')} {a} {t('mul')} x {t('add')} {b} {t('sep')} h(x) {t('define')} {k} {t('mul')} {t('abs')} {t('open')} x {t('sub')} {d} {t('close')}",
            f"{t('step')} {t('let')} v1 {t('assign')} g({x0}) {t('eq')} {x0*x0} {t('sub')} {c} {t('eq')} {gx}",
            f"{t('step')} {t('let')} v2 {t('assign')} f({gx}) {t('eq')} {a} {t('mul')} {gx} {t('add')} {b} {t('eq')} {fgx}",
            f"{t('step')} {t('let')} v3 {t('assign')} h({fgx}) {t('eq')} {k} {t('mul')} {abs(fgx - d)} {t('eq')} {hfgx} {t('therefore')} {t('ans')} {hfgx} {t('qed')}",
        ])
        nl_ans = f"We find g({x0}) = {gx}, f({gx}) = {fgx}, and h({fgx}) = {hfgx}. Answer: {hfgx}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(hfgx), "is_mc": False, "mc_letters": None}

    # sub == "list_trimmed_b2"
    vals = rng.sample(range(12, 75), 7)
    s_vals = sorted(vals)
    lo_cut, hi_cut = s_vals[1], s_vals[5]
    kept = [x for x in vals if lo_cut <= x <= hi_cut]
    if len(kept) != 5:
        return None
    s_kept = sum(kept)
    if s_kept % 5 != 0:
        # Ask for sum + range of the 5 middle elements
        ans = s_kept + (max(kept) - min(kept))
        q = (
            f"From the seven observations {vals}, discard both the single minimum and the single maximum. "
            f"For the remaining five numbers, what is their sum plus their range (max minus min)?"
        )
        cot = "\n".join([
            f"{t('given')} {t('list')} L {t('assign')} {vals} {t('sep')} {t('min')} L {t('eq')} {s_vals[0]} {t('sep')} {t('max')} L {t('eq')} {s_vals[-1]}",
            f"{t('step')} M {t('assign')} {kept} {t('sep')} {t('card')} M {t('eq')} 5",
            f"{t('step')} {t('sum')} M {t('eq')} {s_kept} {t('sep')} rng {t('assign')} {max(kept)} {t('sub')} {min(kept)} {t('eq')} {max(kept)-min(kept)}",
            f"{t('step')} res {t('assign')} {s_kept} {t('add')} {max(kept)-min(kept)} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
        ])
        nl_ans = f"The five middle values sum to {s_kept} with a range of {max(kept)-min(kept)}, giving {ans}. Answer: {ans}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}
    else:
        avg = s_kept // 5
        q = (
            f"Seven field sensors report the values {vals}. After removing the single lowest and single highest readings, "
            f"what is the exact mean of the remaining five readings?"
        )
        cot = "\n".join([
            f"{t('given')} {t('list')} L {t('assign')} {vals} {t('sep')} lo {t('assign')} {t('min')} L {t('eq')} {s_vals[0]} {t('sep')} hi {t('assign')} {t('max')} L {t('eq')} {s_vals[-1]}",
            f"{t('step')} M {t('assign')} {kept} {t('sep')} {t('sum')} M {t('eq')} {s_kept}",
            f"{t('step')} mean {t('assign')} {s_kept} {t('div')} 5 {t('eq')} {avg}",
            f"{t('therefore')} {t('ans')} {avg} {t('qed')}",
        ])
        nl_ans = f"Removing {s_vals[0]} and {s_vals[-1]} leaves five readings summing to {s_kept}, with mean {avg}. Answer: {avg}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(avg), "is_mc": False, "mc_letters": None}


# ---------------------------------------------------------------------------
# Family 5: Directed Graphs (Toposort, Components, Shortest Paths, Degrees)
# ---------------------------------------------------------------------------

def _all_toposorts(nodes: list[str], edges: set[tuple[str, str]], cap: int = 4) -> list[tuple[str, ...]]:
    """Return up to `cap` valid topological orderings of a small DAG."""
    indeg = {u: 0 for u in nodes}
    adj: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    res: list[tuple[str, ...]] = []
    cur: list[str] = []
    used = {u: False for u in nodes}

    def backtrack():
        if len(res) >= cap:
            return
        if len(cur) == len(nodes):
            res.append(tuple(cur))
            return
        for u in nodes:
            if not used[u] and indeg[u] == 0:
                used[u] = True
                cur.append(u)
                for v in adj[u]:
                    indeg[v] -= 1
                backtrack()
                for v in adj[u]:
                    indeg[v] += 1
                cur.pop()
                used[u] = False

    backtrack()
    return res


def gen_graph_b2(rng: random.Random):
    sub = rng.choices(
        ["topological_order", "connected_components", "shortest_hops_b2", "shortest_weighted_b2", "degree_sink_source"],
        weights=[24, 22, 18, 18, 18],
    )[0]

    pool = rng.choice([STATIONS, MODULES, [f"Node-{c}" for c in "ABCDEFGHJK"], [f"Stage-{i}" for i in range(1, 11)]])

    if sub == "topological_order":
        n = rng.choice([5, 6])
        nodes = rng.sample(pool, n)
        true_order = nodes[:]
        rng.shuffle(true_order)
        # Include all n-1 spine edges so topological order is UNIQUE, plus 2-3 forward chords
        edges: set[tuple[str, str]] = {(true_order[i], true_order[i + 1]) for i in range(n - 1)}
        chords = [(true_order[i], true_order[j]) for i in range(n) for j in range(i + 2, n)]
        rng.shuffle(chords)
        for u, v in chords[: rng.randint(2, 3)]:
            edges.add((u, v))

        sorts = _all_toposorts(nodes, edges)
        if len(sorts) != 1 or sorts[0] != tuple(true_order):
            return None

        edge_list = sorted(edges)
        rng.shuffle(edge_list)
        edge_str = ", ".join(f"{u} -> {v}" for u, v in edge_list)
        k = rng.randint(2, n - 1)
        target = true_order[k - 1]
        opts = nodes[:]
        rng.shuffle(opts)
        mc_block, mc_letters = format_mc(rng, opts)
        letter = mc_letters[opts.index(target)]

        q = (
            f"A build system has {n} tasks ({', '.join(nodes)}) with directed prerequisite links (U -> V means U must finish before V): "
            f"{edge_str}.\nIn the unique valid topological execution sequence, which task runs in position {k} (where 1 = first)?\n{mc_block}"
        )
        cot = "\n".join([
            f"{t('given')} {t('graph')} {t('card')} {t('node')} {t('eq')} {n} {t('sep')} {t('edge')} "
            + f" {t('sep')} ".join(f"{true_order[i]} {t('impl')} {true_order[i+1]}" for i in range(n - 1)),
            f"{t('step')} topo {t('assign')} {t('chain')} " + f" {t('impl')} ".join(true_order) + f" {t('end')}",
            f"{t('check')} pos {k} {t('eq')} {target} {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        if not _verify_cot_edges(cot, edges):
            return None
        nl_ans = f"The unique topological sort is {' -> '.join(true_order)}, placing {target} at position {k}. Answer: ({letter})"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": letter, "is_mc": True, "mc_letters": mc_letters}

    if sub == "connected_components":
        # Partition 7 or 8 nodes into k_comp in {2, 3} disjoint components
        n = rng.choice([7, 8])
        nodes = rng.sample(pool, n)
        if n == 7:
            sizes = rng.choice([(3, 4), (2, 2, 3)])
        else:
            sizes = rng.choice([(4, 4), (3, 5), (2, 3, 3)])
        comps: list[list[str]] = []
        idx = 0
        for sz in sizes:
            comps.append(nodes[idx : idx + sz])
            idx += sz
        edges: set[tuple[str, str]] = set()
        for c_nodes in comps:
            # Build a directed cycle or spanning tree inside each component
            for i in range(len(c_nodes) - 1):
                edges.add((c_nodes[i], c_nodes[i + 1]))
            if len(c_nodes) >= 3:
                edges.add((c_nodes[-1], c_nodes[0]))

        # Independently verify weakly connected components via undirected BFS
        u_adj: dict[str, set[str]] = {u: set() for u in nodes}
        for u, v in edges:
            u_adj[u].add(v)
            u_adj[v].add(u)
        seen: set[str] = set()
        found_comps: list[set[str]] = []
        for u in nodes:
            if u not in seen:
                comp_set = {u}
                dq = deque([u])
                seen.add(u)
                while dq:
                    cur = dq.popleft()
                    for nxt in u_adj[cur]:
                        if nxt not in seen:
                            seen.add(nxt)
                            comp_set.add(nxt)
                            dq.append(nxt)
                found_comps.append(comp_set)
        if len(found_comps) != len(comps):
            return None

        edge_list = sorted(edges)
        rng.shuffle(edge_list)
        edge_str = ", ".join(f"{u} -> {v}" for u, v in edge_list)
        ask_total = rng.random() < 0.5
        if ask_total:
            ans = len(found_comps)
            q = (
                f"Consider a network over {n} nodes ({', '.join(nodes)}) with links: {edge_str}. "
                f"Treating links as undirected connections, how many separate connected components does this network have?"
            )
            comp_Summary = f" {t('sep')} ".join(f"C{i+1} {t('assign')} {fmt_set(c)}" for i, c in enumerate(found_comps))
            cot = "\n".join([
                f"{t('given')} {t('graph')} {t('card')} {t('node')} {t('eq')} {n} {t('sep')} {t('card')} {t('edge')} {t('eq')} {len(edges)}",
                f"{t('step')} {comp_Summary}",
                f"{t('check')} {t('disjoint')} {t('eq')} {t('true')} {t('sep')} {t('card')} comps {t('eq')} {ans}",
                f"{t('therefore')} {t('ans')} {ans} {t('qed')}",
            ])
            nl_ans = f"The nodes partition into {ans} disjoint connected components. Answer: {ans}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}
        else:
            # Ask for size of strongly connected component (cycle) containing a node
            probe = comps[0][0]
            comp0 = set(comps[0])
            ans = len(comp0)
            q = (
                f"In a directed network on {', '.join(nodes)} with links {edge_str}, "
                f"how many nodes (including {probe} itself) belong to the same connected component as {probe}?"
            )
            cot = "\n".join([
                f"{t('given')} {t('graph')} {t('node')} {probe} {t('sep')} {t('card')} {t('edge')} {t('eq')} {len(edges)}",
                f"{t('step')} comp {t('assign')} {fmt_set(comp0)}",
                f"{t('step')} {t('card')} comp {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
            ])
            nl_ans = f"The component containing {probe} is {fmt_set(comp0)}, which has {ans} nodes. Answer: {ans}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}

    if sub == "shortest_hops_b2":
        n = rng.choice([6, 7])
        nodes = rng.sample(pool, n)
        s_node, t_node = nodes[0], nodes[-1]
        mids = nodes[1:-1]
        short_len = rng.choice([2, 3])
        short_mids = mids[: short_len - 1]
        long_mids = mids[short_len - 1 :]
        if len(long_mids) < short_len:
            return None
        short_path = [s_node] + short_mids + [t_node]
        long_path = [s_node] + long_mids + [t_node]
        edges: set[tuple[str, str]] = set()
        for p in (short_path, long_path):
            for i in range(len(p) - 1):
                edges.add((p[i], p[i + 1]))
        adj: dict[str, list[str]] = defaultdict(list)
        for a, b in edges:
            adj[a].append(b)
        dist, parent = _bfs_dist_and_path(adj, s_node)
        best_hops = dist.get(t_node)
        if best_hops != short_len:
            return None
        best_path = _reconstruct_path(parent, t_node)
        long_hops = len(long_path) - 1
        edge_list = sorted(edges)
        rng.shuffle(edge_list)
        edge_str = ", ".join(f"{u} -> {v}" for u, v in edge_list)
        q = (
            f"Packet routing table: {edge_str}. "
            f"Find the smallest number of directed links needed to route a packet from {s_node} to {t_node}."
        )
        cot = "\n".join([
            f"{t('given')} {t('graph')} {t('goal')} {t('find')} {t('min')} len {s_node} {t('impl')} {t_node}",
            f"{t('step')} r1 {t('assign')} {t('chain')} " + f" {t('impl')} ".join(best_path) + f" {t('end')} {t('sep')} d1 {t('eq')} {best_hops}",
            f"{t('step')} r2 {t('assign')} {t('chain')} " + f" {t('impl')} ".join(long_path) + f" {t('end')} {t('sep')} d2 {t('eq')} {long_hops}",
            f"{t('step')} ans_d {t('assign')} {t('min')} {t('open')} {best_hops} {t('sep')} {long_hops} {t('close')} {t('eq')} {best_hops} {t('therefore')} {t('ans')} {best_hops} {t('qed')}",
        ])
        if not _verify_cot_edges(cot, edges):
            return None
        nl_ans = f"Routing via {' -> '.join(best_path)} requires {best_hops} directed links. Answer: {best_hops}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(best_hops), "is_mc": False, "mc_letters": None}

    if sub == "shortest_weighted_b2":
        nodes = rng.sample(pool, 6)
        s_node, a, b, c, d, t_node = nodes
        w_sa, w_at = rng.randint(5, 16), rng.randint(5, 16)
        w_sb, w_bc, w_ct = rng.randint(3, 10), rng.randint(3, 10), rng.randint(3, 10)
        w_ad, w_dt = rng.randint(3, 11), rng.randint(3, 11)
        w_bd = rng.randint(4, 13)
        w_edges = [
            (s_node, a, w_sa), (a, t_node, w_at),
            (s_node, b, w_sb), (b, c, w_bc), (c, t_node, w_ct),
            (a, d, w_ad), (d, t_node, w_dt),
            (b, d, w_bd),
        ]
        adj_w: dict[str, list[tuple[str, int]]] = defaultdict(list)
        edge_set = set()
        for u, v, w in w_edges:
            adj_w[u].append((v, w))
            edge_set.add((u, v))
        dist, parent = _dijkstra(adj_w, s_node)
        best_cost = dist[t_node]
        routes = [
            ([s_node, a, t_node], w_sa + w_at),
            ([s_node, b, c, t_node], w_sb + w_bc + w_ct),
            ([s_node, a, d, t_node], w_sa + w_ad + w_dt),
            ([s_node, b, d, t_node], w_sb + w_bd + w_dt),
        ]
        costs = [cst for _, cst in routes]
        if min(costs) != best_cost or costs.count(best_cost) != 1:
            return None
        best_route = [p for p, cst in routes if cst == best_cost][0]
        w_disp = w_edges[:]
        rng.shuffle(w_disp)
        edge_str = ", ".join(f"{u} -> {v} ({w} ms)" for u, v, w in w_disp)
        q = (
            f"Directed fiber links have latencies: {edge_str}. "
            f"Compute the minimum total latency in milliseconds along any directed path from {s_node} to {t_node}."
        )
        r_sorted = sorted(routes, key=lambda x: x[1])
        (r0, c0), (r1, c1), (r2, c2) = r_sorted[0], r_sorted[1], r_sorted[2]
        cot = "\n".join([
            f"{t('given')} {t('graph')} {t('goal')} {t('find')} {t('min')} cost {s_node} {t('impl')} {t_node}",
            f"{t('step')} p1 {t('assign')} {t('chain')} " + f" {t('impl')} ".join(r0) + f" {t('end')} {t('sep')} c1 {t('eq')} {c0}",
            f"{t('step')} p2 {t('assign')} {t('chain')} " + f" {t('impl')} ".join(r1) + f" {t('end')} {t('sep')} c2 {t('eq')} {c1}",
            f"{t('step')} p3 {t('assign')} {t('chain')} " + f" {t('impl')} ".join(r2) + f" {t('end')} {t('sep')} c3 {t('eq')} {c2}",
            f"{t('step')} opt {t('assign')} {t('min')} {t('open')} {c0} {t('sep')} {c1} {t('sep')} {c2} {t('close')} {t('eq')} {best_cost} {t('therefore')} {t('ans')} {best_cost} {t('qed')}",
        ])
        if not _verify_cot_edges(cot, edge_set):
            return None
        nl_ans = f"Path {' -> '.join(best_route)} achieves the minimum latency of {best_cost} ms. Answer: {best_cost}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(best_cost), "is_mc": False, "mc_letters": None}

    # sub == "degree_sink_source"
    n = 6
    nodes = rng.sample(pool, n)
    all_pairs = [(u, v) for u in nodes for v in nodes if u != v]
    edges = set(rng.sample(all_pairs, rng.randint(8, 12)))
    out_deg = {u: 0 for u in nodes}
    in_deg = {u: 0 for u in nodes}
    for u, v in edges:
        out_deg[u] += 1
        in_deg[v] += 1
    # Ask for sum of out-degree and in-degree of a specific node, or node with unique max (out_deg - in_deg)
    net_flow = {u: out_deg[u] - in_deg[u] for u in nodes}
    max_f = max(net_flow.values())
    winners = [u for u, v in net_flow.items() if v == max_f]
    if len(winners) != 1:
        return None
    winner = winners[0]
    edge_list = sorted(edges)
    rng.shuffle(edge_list)
    edge_str = ", ".join(f"{u} -> {v}" for u, v in edge_list)
    opts = nodes[:]
    rng.shuffle(opts)
    mc_block, mc_letters = format_mc(rng, opts)
    letter = mc_letters[opts.index(winner)]
    q = (
        f"In a directed graph over {', '.join(nodes)}, the edges are: {edge_str}.\n"
        f"Define a node's net out-flow as (out-degree minus in-degree). Which node has the strictly highest net out-flow?\n{mc_block}"
    )
    flow_items = f" {t('sep')} ".join(f"{u} {t('eq')} {out_deg[u]} {t('sub')} {in_deg[u]} {t('eq')} {net_flow[u]}" for u in nodes)
    cot = "\n".join([
        f"{t('given')} {t('graph')} {t('card')} {t('node')} {t('eq')} {n} {t('sep')} {t('card')} {t('edge')} {t('eq')} {len(edges)}",
        f"{t('step')} flow {t('assign')} {flow_items}",
        f"{t('step')} {t('max')} flow {t('eq')} {max_f} {t('sep')} {t('node')} {t('eq')} {winner}",
        f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    nl_ans = f"{winner} has out-degree {out_deg[winner]} and in-degree {in_deg[winner]} (net +{max_f}), the highest. Answer: ({letter})"
    return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": letter, "is_mc": True, "mc_letters": mc_letters}


# ---------------------------------------------------------------------------
# Family 6: CSP / Scheduling with Harder Case-Splitting (Batch 2)
# ---------------------------------------------------------------------------

_CSP_WORLDS_B2 = [
    ("shift roster", "shift", "shifts", PEOPLE, "is rostered on shift {k}", "takes an even-numbered shift", "takes an odd-numbered shift"),
    ("docking schedule", "berth", "berths", PROBES, "docks at berth {k}", "uses an even-numbered berth", "uses an odd-numbered berth"),
    ("exhibition hall", "pedestal", "pedestals", PAINTINGS, "stands on pedestal {k}", "occupies an even-numbered pedestal", "occupies an odd-numbered pedestal"),
    ("server rack", "bay", "bays", [f"Server-{c}" for c in "ABCDEFGH"], "mounts in bay {k}", "is installed in an even-numbered bay", "is installed in an odd-numbered bay"),
    ("keynote lineup", "slot", "slots", PEOPLE, "speaks in slot {k}", "speaks in an even-numbered slot", "speaks in an odd-numbered slot"),
]


def gen_csp_b2(rng: random.Random):
    w_name, slot_sg, slot_pl, pool, verb_slot, verb_even, verb_odd = rng.choice(_CSP_WORLDS_B2)
    n = rng.choice([4, 5, 5])
    entities = rng.sample(pool, n)
    slots = list(range(1, n + 1))
    rng.shuffle(slots)
    sol = dict(zip(entities, slots))
    inv_sol = {s: e for e, s in sol.items()}

    cand: list[tuple[tuple, str, str]] = []
    for e in entities:
        s_val = sol[e]
        wrong_slots = [k for k in range(1, n + 1) if k != s_val]
        w_k = rng.choice(wrong_slots)
        cand.append((("neq", e, w_k), f"{e} is not placed in {slot_sg} {w_k}.", f"{e} {t('neq')} {w_k}"))
        p_mod = s_val % 2
        p_nl = f"{e} {verb_even}." if p_mod == 0 else f"{e} {verb_odd}."
        cand.append((("parity", e, p_mod), p_nl, f"{e} {t('mod')} 2 {t('eq')} {p_mod}"))
        if s_val not in (1, n):
            cand.append((("not_ends", e, n), f"{e} occupies neither the first nor the last {slot_sg}.", f"{e} {t('neq')} 1 {t('and')} {e} {t('neq')} {n}"))

    for a, b in itertools.combinations(entities, 2):
        sa, sb = sol[a], sol[b]
        lo, hi = (a, b) if sa < sb else (b, a)
        diff = abs(sa - sb)
        cand.append((("lt", lo, hi), f"{lo} is scheduled in a lower-numbered {slot_sg} than {hi}.", f"{lo} {t('lt')} {hi}"))
        if diff == 1:
            cand.append((("adj", lo, hi), f"{lo} and {hi} are assigned to neighboring {slot_pl}.", f"{t('abs')} {t('open')} {lo} {t('sub')} {hi} {t('close')} {t('eq')} 1"))
            cand.append((("offset", lo, hi, 1), f"{hi}'s {slot_sg} is immediately after {lo}'s.", f"{hi} {t('eq')} {lo} {t('add')} 1"))
        elif diff == 2:
            cand.append((("offset", lo, hi, 2), f"{hi}'s {slot_sg} number exceeds {lo}'s by exactly 2.", f"{hi} {t('eq')} {lo} {t('add')} 2"))

    rng.shuffle(cand)
    chosen: list[tuple[tuple, str, str]] = []
    for item in cand:
        if len(chosen) >= 6:
            break
        if any(item[0] == c[0] for c in chosen):
            continue
        chosen.append(item)
        if len(_solve_csp_all(entities, [c[0] for c in chosen])) == 1:
            break

    formal_all = [c[0] for c in chosen]
    sols = _solve_csp_all(entities, formal_all)
    if len(sols) != 1 or sols[0] != sol or len(chosen) < 3:
        return None

    best_ref = None
    cand_branches = [(e, s_v) for e in entities for s_v in range(1, n + 1) if s_v != sol[e]]
    rng.shuffle(cand_branches)
    for piv, cand_s in cand_branches:
        refuted, forced_steps, reason = _propagate_csp_refutation(entities, formal_all, piv, cand_s)
        if refuted and len(forced_steps) <= 4:
            if len(forced_steps) >= 2:
                best_ref = (forced_steps, reason)
                break
            elif best_ref is None:
                best_ref = (forced_steps, reason)
    if best_ref is None:
        return None
    ref_steps, contra_reason = best_ref
    ref_chain = f" {t('impl')} ".join(ref_steps)

    clues_nl = [c[1] for c in chosen]
    rng.shuffle(clues_nl)
    ent_list = ", ".join(entities[:-1]) + f", and {entities[-1]}"
    body = (
        f"For a {w_name}, match {ent_list} one-to-one with {slot_pl} 1 through {n}: "
        + " ".join(clues_nl)
    )
    sol_summary = f" {t('sep')} ".join(f"{inv_sol[k]} {t('assign')} {k}" for k in range(1, n + 1))
    given_syms = f" {t('sep')} ".join(c[2] for c in chosen[:6])
    cot_lines = [
        f"{t('given')} {t('var')} D {t('assign')} {fmt_set(set(range(1, n + 1)))} {t('sep')} {given_syms}",
        f"{t('step')} {t('split')} {t('case')} {ref_chain} {t('contra')} {contra_reason}",
        f"{t('step')} {t('case')} {sol_summary} {t('check')} {t('true')}",
    ]

    q_style = rng.choice(["slot_to_ent_mc", "slot_to_ent_open", "ent_to_slot", "slot_diff"])
    if q_style == "slot_to_ent_mc":
        k = rng.randint(1, n)
        target = inv_sol[k]
        opts = entities[:]
        rng.shuffle(opts)
        mc_block, mc_letters = format_mc(rng, opts)
        letter = mc_letters[opts.index(target)]
        question = f"{body}\nWho or what is placed in {slot_sg} {k}?\n{mc_block}"
        cot_lines.append(f"{t('therefore')} {slot_sg}_{k} {t('eq')} {target} {t('ans')} {letter} {t('qed')}")
        nl_ans = f"The unique valid schedule places {target} in {slot_sg} {k}. Answer: ({letter})"
        return {"question": question, "cot": "\n".join(cot_lines), "nl_answer": nl_ans, "gold": letter, "is_mc": True, "mc_letters": mc_letters}
    elif q_style == "slot_to_ent_open":
        k = rng.randint(1, n)
        target = inv_sol[k]
        question = f"{body} Identify the occupant of {slot_sg} {k}."
        cot_lines.append(f"{t('therefore')} {slot_sg}_{k} {t('eq')} {target} {t('ans')} {target} {t('qed')}")
        nl_ans = f"In the unique solution, {target} {verb_slot.format(k=k)}. Answer: {target}"
        return {"question": question, "cot": "\n".join(cot_lines), "nl_answer": nl_ans, "gold": target, "is_mc": False, "mc_letters": None}
    elif q_style == "ent_to_slot":
        target_ent = rng.choice(entities)
        k = sol[target_ent]
        question = f"{body} What {slot_sg} number (1..{n}) does {target_ent} receive?"
        cot_lines.append(f"{t('therefore')} {target_ent} {t('eq')} {k} {t('ans')} {k} {t('qed')}")
        nl_ans = f"{target_ent} receives {slot_sg} {k}. Answer: {k}"
        return {"question": question, "cot": "\n".join(cot_lines), "nl_answer": nl_ans, "gold": str(k), "is_mc": False, "mc_letters": None}
    else:
        e1, e2 = rng.sample(entities, 2)
        d_val = abs(sol[e1] - sol[e2])
        question = f"{body} What is the positive difference between the {slot_sg} numbers assigned to {e1} and {e2}?"
        cot_lines.append(f"{t('step')} diff {t('assign')} {t('abs')} {t('open')} {sol[e1]} {t('sub')} {sol[e2]} {t('close')} {t('eq')} {d_val} {t('therefore')} {t('ans')} {d_val} {t('qed')}")
        nl_ans = f"{e1} is at {sol[e1]} and {e2} is at {sol[e2]}, a difference of {d_val}. Answer: {d_val}"
        return {"question": question, "cot": "\n".join(cot_lines), "nl_answer": nl_ans, "gold": str(d_val), "is_mc": False, "mc_letters": None}


# ---------------------------------------------------------------------------
# Family 7: Multi-Hop Syllogistic, Contrapositive, Propositional & Quantified Logic
# ---------------------------------------------------------------------------

_SYL_STYLES_B2 = [
    lambda a, b: f"All {a}s are classified as {b}s.",
    lambda a, b: f"Every single {a} counts as a {b}.",
    lambda a, b: f"Any entity that is a {a} must also be a {b}.",
    lambda a, b: f"Each {a} is a member of the {b} family.",
    lambda a, b: f"Being a {a} implies being a {b}.",
]

_PROP_WORLDS_B2 = [
    ("microgrid controller", [
        ("the inverter synchronizes", "inv"),
        ("the breaker closes", "brk"),
        ("the flywheel spins up", "fly"),
        ("the feeder bus energizes", "bus"),
        ("the telemetry flag latches", "flg"),
        ("the status LED turns green", "led"),
    ]),
    ("autonomous rover sequence", [
        ("the lidar sweep clears", "lidar"),
        ("the wheel brakes release", "brake"),
        ("the steering servo locks", "servo"),
        ("the drive motor engages", "motor"),
        ("the hazard beacon flashes", "haz"),
        ("the waypoint log updates", "wpt"),
    ]),
    ("hospital sterilization cycle", [
        ("the chamber seal locks", "seal"),
        ("the vacuum pump runs", "vac"),
        ("steam injection begins", "steam"),
        ("the thermal timer starts", "timer"),
        ("the exhaust valve opens", "exh"),
        ("the batch certificate prints", "cert"),
    ]),
    ("Zero-Trust gateway policy", [
        ("the hardware token authenticates", "tok"),
        ("the device posture passes", "post"),
        ("the TLS tunnel opens", "tls"),
        ("the session key rotates", "key"),
        ("the audit event commits", "aud"),
        ("workload access is granted", "acc"),
    ]),
]


def gen_logic_b2(rng: random.Random):
    sub = rng.choices(
        [
            "syllogism_mc_b2",
            "syllogism_contra_b2",
            "prop_deduction_b2",
            "sat_classify_b2",
            "quantifier_b2",
        ],
        weights=[25, 22, 25, 14, 14],
    )[0]

    if sub == "syllogism_mc_b2":
        depth = rng.randint(5, 7)
        n_dist = rng.randint(4, 7)
        n_branch = rng.randint(2, 5)
        pool = fresh_nonsense_terms(rng, depth + 1 + n_dist * 2 + n_branch + 6)
        path = pool[: depth + 1]
        extra = pool[depth + 1 :]
        start, target = path[0], path[-1]
        facts: list[tuple[str, str]] = [(path[i], path[i + 1]) for i in range(depth)]
        mentioned = set(path)
        idx = 0
        for _ in range(n_dist):
            a, b = extra[idx], extra[idx + 1]
            idx += 2
            facts.append((a, b))
            mentioned.update((a, b))
        for _ in range(n_branch):
            node = rng.choice(path[:-1])
            dec = extra[idx]
            idx += 1
            if rng.random() < 0.5:
                facts.append((dec, node))
            else:
                facts.append((node, dec))
            mentioned.add(dec)

        reachable = _bfs_reachable_pairs(facts, start)
        decoy_pool = sorted(mentioned - reachable)
        n_opts = rng.choice([5, 6])
        if len(decoy_pool) < n_opts - 1:
            return None
        decoys = rng.sample(decoy_pool, n_opts - 1)
        if not entails(facts, (start, target)):
            return None
        for d in decoys:
            if entails(facts, (start, d)):
                return None

        ch = gold_forward_chain(facts, start, target)
        if not ch or len(ch) < 4:
            return None

        opts = [target] + decoys
        rng.shuffle(opts)
        mc_block, mc_letters = format_mc(rng, opts)
        letter = mc_letters[opts.index(target)]

        facts_shuf = facts[:]
        rng.shuffle(facts_shuf)
        premise_sents = [rng.choice(_SYL_STYLES_B2)(a, b) for a, b in facts_shuf]
        question = (
            f"Assume these categorical premises hold: {' '.join(premise_sents)}\n"
            f"Which category among the choices must every {start} belong to?\n{mc_block}"
        )
        chain_nodes = [start] + [b for _, b in ch]
        chain_expr = f" {t('impl')} ".join(chain_nodes)
        given_edges = f" {t('sep')} ".join(f"{a} {t('impl')} {b}" for a, b in ch)
        cot = "\n".join([
            f"{t('given')} {t('forall')} {t('term')} {given_edges}",
            f"{t('goal')} {start} {t('entails')} {t('query')}",
            f"{t('chain')} {chain_expr} {t('end')}",
            f"{t('therefore')} {start} {t('impl')} {target} {t('ans')} {target} {t('qed')}",
        ])
        parsed_steps = _extract_chain_edges(cot)
        ok_chain, _ = verify_symbolic_chain(facts, parsed_steps, start, target)
        if not ok_chain:
            return None
        nl_ans = f"Following the {len(ch)}-step implication chain from {start} reaches {target}. Answer: ({letter})"
        return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": letter, "is_mc": True, "mc_letters": mc_letters}

    if sub == "syllogism_contra_b2":
        depth = rng.randint(4, 6)
        n_dist = rng.randint(3, 5)
        pool = fresh_nonsense_terms(rng, depth + 1 + n_dist * 2 + 4)
        path = pool[: depth + 1]
        extra = pool[depth + 1 :]
        start, end_t = path[0], path[-1]
        facts = [(path[i], path[i + 1]) for i in range(depth)]
        idx = 0
        for _ in range(n_dist):
            facts.append((extra[idx], extra[idx + 1]))
            idx += 2
        if not entails(facts, (start, end_t)):
            return None
        ch = gold_forward_chain(facts, start, end_t)
        if not ch:
            return None
        chain_expr = f" {t('impl')} ".join([start] + [b for _, b in ch])
        given_edges = f" {t('sep')} ".join(f"{a} {t('impl')} {b}" for a, b in ch)
        facts_shuf = facts[:]
        rng.shuffle(facts_shuf)
        body = " ".join(rng.choice(_SYL_STYLES_B2)(a, b) for a, b in facts_shuf)

        mode = rng.choice(["contra_valid", "contra_fallacy", "unentailed_branch"])
        if mode == "contra_valid":
            question = (
                f"{body} Suppose specimen X is definitely NOT a {end_t}. "
                f"Can we deduce with certainty that X is NOT a {start}? Answer Yes or No."
            )
            cot = "\n".join([
                f"{t('given')} {t('forall')} {given_edges} {t('sep')} {t('not')} {end_t}(X)",
                f"{t('step')} {t('chain')} {chain_expr} {t('end')}",
                f"{t('step')} {start} {t('impl')} {end_t} {t('iff')} {t('not')} {end_t} {t('impl')} {t('not')} {start}",
                f"{t('therefore')} {t('not')} {start}(X) {t('eq')} {t('true')} {t('ans')} {t('true')} {t('qed')}",
            ])
            nl_ans = f"Yes; since every {start} is a {end_t}, contraposition guarantees X is not a {start}. Answer: Yes"
            return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": "Yes", "is_mc": False, "mc_letters": None}
        elif mode == "contra_fallacy":
            question = (
                f"{body} Suppose specimen X is NOT a {start}. "
                f"Does it logically follow that X cannot be a {end_t}? Answer Yes or No."
            )
            cot = "\n".join([
                f"{t('given')} {t('not')} {start}(X) {t('sep')} {t('query')} {t('not')} {start} {t('entails')} {t('not')} {end_t}",
                f"{t('step')} {t('chain')} {chain_expr} {t('end')}",
                f"{t('step')} {t('not')} {start} {t('and')} {end_t} {t('eq')} {t('satisf')}",
                f"{t('therefore')} {t('not')} {start} {t('nentails')} {t('not')} {end_t} {t('ans')} {t('false')} {t('qed')}",
            ])
            nl_ans = f"No; denying the antecedent {start} does not exclude X from being a {end_t}. Answer: No"
            return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": "No", "is_mc": False, "mc_letters": None}
        else:
            other = extra[0]
            if entails(facts, (start, other)):
                return None
            question = f"{body} Is every {start} guaranteed to be a {other}? Answer Yes or No."
            cot = "\n".join([
                f"{t('given')} {t('forall')} {given_edges}",
                f"{t('query')} {start} {t('entails')} {other}",
                f"{t('step')} {t('chain')} {chain_expr} {t('end')} {t('sep')} {other} {t('notin')} reach",
                f"{t('therefore')} {start} {t('nentails')} {other} {t('ans')} {t('false')} {t('qed')}",
            ])
            nl_ans = f"No; no chain of premises links {start} to {other}. Answer: No"
            return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": "No", "is_mc": False, "mc_letters": None}

    if sub == "prop_deduction_b2":
        world_name, prop_defs = rng.choice(_PROP_WORLDS_B2)
        chosen = rng.sample(prop_defs, 5)
        (nl0, v0), (nl1, v1), (nl2, v2), (nl3, v3), (nl4, v4) = chosen
        B = {v: z3.Bool(v) for _, v in chosen}
        arch = rng.choice(["chain_iff_mt", "xor_nand_chain", "reductio_contra"])

        if arch == "chain_iff_mt":
            # v0 -> v1, v1 iff v2, (v3 or v2), not v1, v3 -> v4 => not v0, not v2, v3, v4
            z_prem = [
                z3.Implies(B[v0], B[v1]),
                B[v1] == B[v2],
                z3.Or(B[v3], B[v2]),
                z3.Not(B[v1]),
                z3.Implies(B[v3], B[v4]),
            ]
            if not (_z3_bool_entails(z_prem, B[v4]) and _z3_bool_entails(z_prem, z3.Not(B[v0]))):
                return None
            rules = [
                f"If {nl0}, then {nl1}.",
                f"{nl1.capitalize()} if and only if {nl2}.",
                f"At least one of {nl3} or {nl2} holds.",
                f"If {nl3}, then {nl4}.",
                f"Diagnostic check: it is false that {nl1}.",
            ]
            rng.shuffle(rules)
            question = f"In a {world_name}: {' '.join(rules)} Must it be true that {nl4}? Answer Yes or No."
            cot = "\n".join([
                f"{t('given')} {t('bool')} {v0} {t('impl')} {v1} {t('sep')} {v1} {t('iff')} {v2} {t('sep')} {v3} {t('or')} {v2} {t('sep')} {v3} {t('impl')} {v4} {t('sep')} {t('not')} {v1}",
                f"{t('step')} {t('not')} {v1} {t('because')} {t('open')} {v1} {t('iff')} {v2} {t('close')} {t('therefore')} {v2} {t('eq')} {t('false')}",
                f"{t('step')} {t('open')} {v3} {t('or')} {v2} {t('close')} {t('and')} {t('not')} {v2} {t('therefore')} {v3} {t('eq')} {t('true')}",
                f"{t('step')} {v3} {t('impl')} {v4} {t('therefore')} {t('show')} {v4} {t('eq')} {t('true')} {t('ans')} {t('true')} {t('qed')}",
            ])
            nl_ans = f"Yes; since {v1} is false, {v2} is false, forcing {v3} and therefore {v4}. Answer: Yes"
            return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": "Yes", "is_mc": False, "mc_letters": None}

        if arch == "xor_nand_chain":
            # v0 xor v1, v1 nand v2, v0 nor v3, (v2 and v4) or not v1... wait:
            # v0 nor v3 = True => v0=F, v3=F; v0 xor v1 => v1=T; v1 nand v2 => v2=F; (v2 or v4) => v4=T!
            z_prem = [
                z3.Not(z3.Or(B[v0], B[v3])),
                z3.Xor(B[v0], B[v1]),
                z3.Not(z3.And(B[v1], B[v2])),
                z3.Or(B[v2], B[v4]),
            ]
            if not _z3_bool_entails(z_prem, B[v4]):
                return None
            rules = [
                f"Neither {nl0} nor {nl3} occurs.",
                f"Exactly one of {nl0} or {nl1} occurs (but not both).",
                f"It cannot be that both {nl1} and {nl2} occur together.",
                f"Either {nl2} or {nl4} (or both) occurs.",
            ]
            rng.shuffle(rules)
            question = f"Under a {world_name} specification: {' '.join(rules)} Is it forced that {nl4}? Answer True or False."
            cot = "\n".join([
                f"{t('given')} {t('bool')} {v0} {t('nor')} {v3} {t('sep')} {v0} {t('xor')} {v1} {t('sep')} {v1} {t('nand')} {v2} {t('sep')} {v2} {t('or')} {v4}",
                f"{t('step')} {v0} {t('nor')} {v3} {t('therefore')} {v0} {t('eq')} {t('false')} {t('sep')} {v0} {t('xor')} {v1} {t('therefore')} {v1} {t('eq')} {t('true')}",
                f"{t('step')} {v1} {t('and')} {t('open')} {v1} {t('nand')} {v2} {t('close')} {t('therefore')} {v2} {t('eq')} {t('false')}",
                f"{t('step')} {t('open')} {v2} {t('or')} {v4} {t('close')} {t('and')} {t('not')} {v2} {t('therefore')} {v4} {t('eq')} {t('true')} {t('ans')} {t('true')} {t('qed')}",
            ])
            nl_ans = f"From the NOR, XOR, and NAND constraints, {v2} is false and {v4} must be true. Answer: True"
            return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": "True", "is_mc": False, "mc_letters": None}

        else:  # reductio_contra
            z_prem = [
                z3.Implies(B[v0], B[v1]),
                z3.Implies(B[v1], B[v2]),
                z3.Implies(B[v0], z3.Not(B[v2])),
                z3.Implies(z3.Not(B[v0]), B[v3]),
                z3.Implies(B[v3], B[v4]),
            ]
            if not (_z3_bool_entails(z_prem, z3.Not(B[v0])) and _z3_bool_entails(z_prem, B[v4])):
                return None
            rules = [
                f"Whenever {nl0}, {nl1}.",
                f"Whenever {nl1}, {nl2}.",
                f"If {nl0}, then {nl2} does NOT occur.",
                f"If {nl0} does NOT occur, then {nl3}.",
                f"If {nl3}, then {nl4}.",
            ]
            rng.shuffle(rules)
            question = f"Given these {world_name} rules: {' '.join(rules)} Does {nl4} necessarily hold? Answer Yes or No."
            cot = "\n".join([
                f"{t('given')} {t('bool')} {v0} {t('impl')} {v1} {t('sep')} {v1} {t('impl')} {v2} {t('sep')} {v0} {t('impl')} {t('not')} {v2} {t('sep')} {t('not')} {v0} {t('impl')} {v3} {t('sep')} {v3} {t('impl')} {v4}",
                f"{t('step')} {t('assume')} {v0} {t('therefore')} {v2} {t('and')} {t('not')} {v2} {t('contra')}",
                f"{t('step')} {t('therefore')} {t('not')} {v0} {t('sep')} {t('not')} {v0} {t('impl')} {v3} {t('therefore')} {v3} {t('eq')} {t('true')}",
                f"{t('step')} {v3} {t('impl')} {v4} {t('therefore')} {v4} {t('eq')} {t('true')} {t('ans')} {t('true')} {t('qed')}",
            ])
            nl_ans = f"Yes; {v0} self-contradicts, forcing not-{v0}, {v3}, and {v4}. Answer: Yes"
            return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": "Yes", "is_mc": False, "mc_letters": None}

    if sub == "sat_classify_b2":
        # 4 boolean variables P, Q, R, S model counting out of 16 assignments (or tautology check)
        P, Q, R, S = z3.Bools("P Q R S")
        s0, s1, s2, s3 = rng.choice([("A", "B", "C", "D"), ("P", "Q", "R", "S"), ("W", "X", "Y", "Z")])
        if rng.random() < 0.25:
            # Verify tautology vs contradiction vs satisfiable on 3 vars
            t_kind = rng.choice(["tauto", "contra"])
            if t_kind == "tauto":
                expr = z3.Implies(z3.And(z3.Implies(P, Q), z3.Implies(Q, R)), z3.Implies(P, R))
                s_chk = z3.Solver(); s_chk.add(z3.Not(expr))
                if s_chk.check() != z3.unsat:
                    return None
                question = f"For boolean variables {s0}, {s1}, {s2}, is the formula (({s0} -> {s1}) and ({s1} -> {s2})) -> ({s0} -> {s2}) a tautology (true under all 8 assignments)? Answer Yes or No."
                cot = "\n".join([
                    f"{t('given')} {t('bool')} F {t('define')} {t('open')} {t('open')} {s0} {t('impl')} {s1} {t('close')} {t('and')} {t('open')} {s1} {t('impl')} {s2} {t('close')} {t('close')} {t('impl')} {t('open')} {s0} {t('impl')} {s2} {t('close')}",
                    f"{t('step')} {t('nexists')} model {t('not')} F {t('sep')} {t('forall')} {t('bool')} F {t('eq')} {t('true')}",
                    f"{t('step')} {t('show')} F {t('eq')} {t('tauto')} {t('therefore')} {t('ans')} {t('true')} {t('qed')}",
                ])
                nl_ans = "Yes, hypothetical syllogism holds under all 8 truth assignments, so it is a tautology. Answer: Yes"
                return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": "Yes", "is_mc": False, "mc_letters": None}
            else:
                expr = z3.And(P == Q, z3.Xor(P, Q))
                s_chk = z3.Solver(); s_chk.add(expr)
                if s_chk.check() != z3.unsat:
                    return None
                question = f"For boolean variables {s0} and {s1}, is there any truth assignment where ({s0} iff {s1}) and ({s0} xor {s1}) both hold? Answer Yes or No."
                cot = "\n".join([
                    f"{t('given')} {t('bool')} F {t('define')} {t('open')} {s0} {t('iff')} {s1} {t('close')} {t('and')} {t('open')} {s0} {t('xor')} {s1} {t('close')}",
                    f"{t('step')} {t('query')} {t('exists')} model F {t('eq')} {t('true')}",
                    f"{t('step')} {s0} {t('iff')} {s1} {t('and')} {s0} {t('xor')} {s1} {t('contra')} {t('therefore')} {t('nexists')} model {t('ans')} {t('false')} {t('qed')}",
                ])
                nl_ans = "No, equivalence and exclusive-or are mutually contradictory. Answer: No"
                return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": "No", "is_mc": False, "mc_letters": None}

        c_pool = [
            (f"{s0} -> {s1}", z3.Implies(P, Q), f"{s0} {t('impl')} {s1}"),
            (f"{s1} -> {s2}", z3.Implies(Q, R), f"{s1} {t('impl')} {s2}"),
            (f"{s2} xor {s3}", z3.Xor(R, S), f"{s2} {t('xor')} {s3}"),
            (f"{s0} or {s2}", z3.Or(P, R), f"{s0} {t('or')} {s2}"),
            (f"not ({s0} and {s3})", z3.Not(z3.And(P, S)), f"{s0} {t('nand')} {s3}"),
            (f"{s1} iff {s3}", Q == S, f"{s1} {t('iff')} {s3}"),
        ]
        picked = rng.sample(c_pool, 3)
        z_all = z3.And([c[1] for c in picked])
        valid = []
        for tv in itertools.product([False, True], repeat=4):
            sub_e = z3.substitute(z_all, (P, z3.BoolVal(tv[0])), (Q, z3.BoolVal(tv[1])), (R, z3.BoolVal(tv[2])), (S, z3.BoolVal(tv[3])))
            if z3.is_true(z3.simplify(sub_e)):
                valid.append(tv)
        if not (1 <= len(valid) <= 12):
            return None
        cnt = len(valid)
        question = (
            f"Over the four boolean variables ({s0}, {s1}, {s2}, {s3}), there are 2^4 = 16 truth assignments. "
            f"How many of the 16 assignments simultaneously satisfy: (1) {picked[0][0]}; (2) {picked[1][0]}; and (3) {picked[2][0]}?"
        )
        cot = "\n".join([
            f"{t('given')} {t('bool')} {picked[0][2]} {t('and')} {picked[1][2]} {t('and')} {picked[2][2]}",
            f"{t('step')} {t('card')} {t('univ')} {t('assign')} 2 {t('pow')} 4 {t('eq')} 16",
            f"{t('step')} {t('exists')} {t('satisf')} {t('sep')} {t('card')} models {t('eq')} {cnt}",
            f"{t('therefore')} {t('ans')} {cnt} {t('qed')}",
        ])
        nl_ans = f"Evaluating the 16 truth assignments leaves {cnt} satisfying models. Answer: {cnt}"
        return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": str(cnt), "is_mc": False, "mc_letters": None}

    # sub == "quantifier_b2"
    noun, items, (p1, p2, p3) = rng.choice([
        ("cluster", [f"Cluster-{i}" for i in range(1, 6)], ("replicated", "isolated", "patched")),
        ("dataset", [f"Corpus-{c}" for c in "ABCDE"], ("audited", "tokenized", "balanced")),
        ("researcher", rng.sample(PEOPLE, 5), ("tenured", "published", "bilingual")),
    ])
    table = {x: {p1: rng.random() < 0.6, p2: rng.random() < 0.6, p3: rng.random() < 0.5} for x in items}
    if sum(table[x][p1] for x in items) < 2:
        table[items[0]][p1] = True
        table[items[1]][p1] = True
    rows = [f"{x} ({', '.join(k for k in (p1, p2, p3) if table[x][k]) or 'none'})" for x in items]
    # Count how many x satisfy p1(x) -> p2(x)
    sat_items = [x for x in items if (not table[x][p1]) or table[x][p2]]
    z_cnt = sum(1 for x in items if z3.is_true(z3.simplify(z3.Implies(z3.BoolVal(table[x][p1]), z3.BoolVal(table[x][p2])))))
    if z_cnt != len(sat_items):
        return None
    p1_set = {x for x in items if table[x][p1]}
    p2_set = {x for x in items if table[x][p2]}
    question = (
        f"Audit table for five {noun}s: {'; '.join(rows)}. "
        f"For how many of the five {noun}s x does the material implication ({p1}(x) -> {p2}(x)) evaluate to True?"
    )
    cot = "\n".join([
        f"{t('given')} {t('pred')} {p1} {t('assign')} {fmt_set(p1_set)} {t('sep')} {p2} {t('assign')} {fmt_set(p2_set)}",
        f"{t('query')} {t('card')} {{x {t('in')} {t('univ')} : {p1}(x) {t('impl')} {p2}(x)}}",
        f"{t('step')} valid {t('assign')} {fmt_set(set(sat_items))} {t('sep')} {t('card')} valid {t('eq')} {z_cnt}",
        f"{t('therefore')} {t('ans')} {z_cnt} {t('qed')}",
    ])
    nl_ans = f"The implication {p1}(x) -> {p2}(x) holds for {z_cnt} of the five {noun}s. Answer: {z_cnt}"
    return {"question": question, "cot": cot, "nl_answer": nl_ans, "gold": str(z_cnt), "is_mc": False, "mc_letters": None}


# ---------------------------------------------------------------------------
# Family 8: Sets (Batch 2 fresh phrasings & compound expressions)
# ---------------------------------------------------------------------------

def gen_sets_b2(rng: random.Random):
    sub = rng.choices(
        ["compound_3set_b2", "inc_exc_3set_b2", "set_rel_b2", "powerset_cart_b2"],
        weights=[30, 26, 24, 20],
    )[0]

    if sub == "compound_3set_b2":
        U = set(rng.sample(range(3, 45), 10))
        U_list = sorted(U)
        A = set(rng.sample(U_list, rng.randint(4, 6)))
        B = set(rng.sample(U_list, rng.randint(4, 6)))
        C = set(rng.sample(U_list, rng.randint(3, 5)))
        variant = rng.choice(["symdiff_inter", "compl_symdiff", "union_diff_card"])
        if variant == "symdiff_inter":
            mid = A ^ B
            res = mid | (B & C)
            if not res:
                return None
            gold = fmt_set(res)
            q = f"For sets A = {fmt_set(A)}, B = {fmt_set(B)}, and C = {fmt_set(C)}, evaluate (A Δ B) ∪ (B ∩ C)."
            cot = "\n".join([
                f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} C {t('assign')} {fmt_set(C)}",
                f"{t('step')} S1 {t('assign')} A {t('symdiff')} B {t('eq')} {fmt_set(mid)} {t('sep')} S2 {t('assign')} B {t('inter')} C {t('eq')} {fmt_set(B & C)}",
                f"{t('step')} R {t('assign')} S1 {t('union')} S2 {t('eq')} {gold}",
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            nl_ans = f"Combining A Δ B = {fmt_set(mid)} with B ∩ C = {fmt_set(B & C)} gives {gold}. Answer: {gold}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": gold, "is_mc": False, "mc_letters": None}
        elif variant == "compl_symdiff":
            mid = A ^ B
            res = U - mid
            gold = str(len(res))
            q = (
                f"With universe U = {fmt_set(U)}, let A = {fmt_set(A)} and B = {fmt_set(B)}. "
                f"What is the cardinality of U \\ (A Δ B) (the elements of U in either both A and B, or neither)?"
            )
            cot = "\n".join([
                f"{t('given')} {t('set')} {t('univ')} {t('assign')} {fmt_set(U)} {t('sep')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)}",
                f"{t('step')} D {t('assign')} A {t('symdiff')} B {t('eq')} {fmt_set(mid)}",
                f"{t('step')} R {t('assign')} {t('compl')} D {t('eq')} {t('univ')} {t('diff')} D {t('eq')} {fmt_set(res)}",
                f"{t('step')} {t('card')} R {t('eq')} {len(res)} {t('therefore')} {t('ans')} {len(res)} {t('qed')}",
            ])
            nl_ans = f"The complement of A Δ B inside U is {fmt_set(res)}, with cardinality {len(res)}. Answer: {len(res)}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": gold, "is_mc": False, "mc_letters": None}
        else:
            mid = (A | B) - C
            ans = sum(mid) if mid else 0
            if not mid:
                return None
            q = (
                f"Given integer sets A = {fmt_set(A)}, B = {fmt_set(B)}, and C = {fmt_set(C)}, "
                f"what is the sum of all integers belonging to (A ∪ B) \\ C?"
            )
            cot = "\n".join([
                f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} C {t('assign')} {fmt_set(C)}",
                f"{t('step')} U1 {t('assign')} A {t('union')} B {t('eq')} {fmt_set(A | B)}",
                f"{t('step')} R {t('assign')} U1 {t('diff')} C {t('eq')} {fmt_set(mid)} {t('sep')} {t('card')} R {t('eq')} {len(mid)}",
                f"{t('step')} {t('sum')} R {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
            ])
            nl_ans = f"The set (A ∪ B) \\ C is {fmt_set(mid)}, whose elements sum to {ans}. Answer: {ans}"
            return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}

    if sub == "inc_exc_3set_b2":
        r100, r010, r001 = rng.randint(6, 18), rng.randint(6, 18), rng.randint(6, 18)
        r110, r101, r011 = rng.randint(3, 10), rng.randint(3, 10), rng.randint(3, 10)
        r111 = rng.randint(2, 7)
        r000 = rng.randint(4, 15)
        nA = r100 + r110 + r101 + r111
        nB = r010 + r110 + r011 + r111
        nC = r001 + r101 + r011 + r111
        nAB, nAC, nBC = r110 + r111, r101 + r111, r011 + r111
        nU = r100 + r010 + r001 + r110 + r101 + r011 + r111 + r000
        exact_one = r100 + r010 + r001
        c1, c2, c3 = rng.sample( rng.choice(CLUBS), 3)
        q = (
            f"A poll of {nU} students tracks enrollment in {c1} ({nA}), {c2} ({nB}), and {c3} ({nC}). "
            f"Pairwise overlaps are {nAB} in {c1} & {c2}, {nAC} in {c1} & {c3}, and {nBC} in {c2} & {c3}, "
            f"while {r111} students are enrolled in all three. How many students are enrolled in EXACTLY ONE of the three activities?"
        )
        cot = "\n".join([
            f"{t('given')} {t('card')} A {t('assign')} {nA} {t('sep')} {t('card')} B {t('assign')} {nB} {t('sep')} {t('card')} C {t('assign')} {nC} {t('sep')} all3 {t('assign')} {r111}",
            f"{t('step')} onlyA {t('assign')} {nA} {t('sub')} {nAB} {t('sub')} {nAC} {t('add')} {r111} {t('eq')} {r100}",
            f"{t('step')} onlyB {t('assign')} {nB} {t('sub')} {nAB} {t('sub')} {nBC} {t('add')} {r111} {t('eq')} {r010} {t('sep')} onlyC {t('assign')} {nC} {t('sub')} {nAC} {t('sub')} {nBC} {t('add')} {r111} {t('eq')} {r001}",
            f"{t('step')} one {t('assign')} {r100} {t('add')} {r010} {t('add')} {r001} {t('eq')} {exact_one} {t('therefore')} {t('ans')} {exact_one} {t('qed')}",
        ])
        nl_ans = f"The counts in only one activity are {r100} + {r010} + {r001} = {exact_one}. Answer: {exact_one}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(exact_one), "is_mc": False, "mc_letters": None}

    if sub == "set_rel_b2":
        U = set(rng.sample(range(2, 40), 7))
        U_list = sorted(U)
        A = set(rng.sample(U_list, 3))
        B = set(rng.sample(U_list, 5))
        C = U - A
        # Partition U into A and C so A ∩ C = empty and A ∪ C covers U!
        inter = A & B
        if not (inter < B and len(inter) > 0):
            return None
        res = (B - A) & C
        ans = len(res)
        q = (
            f"Let U = {fmt_set(U)}, A = {fmt_set(A)}, B = {fmt_set(B)}, and C = {fmt_set(C)}. "
            f"How many elements lie in (B \\ A) ∩ C?"
        )
        cot = "\n".join([
            f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} C {t('assign')} {fmt_set(C)}",
            f"{t('step')} A {t('inter')} C {t('eq')} {t('empty')} {t('sep')} {t('covers')} {t('open')} A {t('sep')} C {t('close')} {t('eq')} {t('true')}",
            f"{t('step')} D {t('assign')} B {t('diff')} A {t('eq')} {fmt_set(B - A)} {t('sep')} D {t('psubset')} B {t('sep')} B {t('psuperset')} D {t('sep')} D {t('subset')} C {t('sep')} C {t('superset')} D",
            f"{t('step')} R {t('assign')} D {t('inter')} C {t('eq')} {fmt_set(res)} {t('sep')} {t('card')} R {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
        ])
        nl_ans = f"We have (B \\ A) ∩ C = {fmt_set(res)}, containing {ans} elements. Answer: {ans}"
        return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}

    # powerset_cart_b2
    U = rng.sample(range(3, 42), 10)
    A = set(rng.sample(U, rng.randint(4, 6)))
    B = set(rng.sample(U, rng.randint(4, 6)))
    S1 = A ^ B
    if not (2 <= len(S1) <= 6):
        return None
    C = set(rng.sample(TAGS, rng.randint(2, 4)))
    # Ask for |P(A Δ B)| + |(A ∩ B) × C|
    p_sz = 2 ** len(S1)
    inter = A & B
    cart_sz = len(inter) * len(C)
    ans = p_sz + cart_sz
    q = (
        f"Let A = {fmt_set(A)}, B = {fmt_set(B)}, and C = {fmt_set(C)}. "
        f"Compute |P(A Δ B)| + |(A ∩ B) × C|, where P(X) denotes the power set of X."
    )
    cot = "\n".join([
        f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} {t('card')} C {t('eq')} {len(C)}",
        f"{t('step')} D {t('assign')} A {t('symdiff')} B {t('eq')} {fmt_set(S1)} {t('sep')} {t('card')} {t('powerset')} D {t('eq')} 2 {t('pow')} {len(S1)} {t('eq')} {p_sz}",
        f"{t('step')} I {t('assign')} A {t('inter')} B {t('eq')} {fmt_set(inter)} {t('sep')} {t('card')} {t('open')} I {t('cartesian')} C {t('close')} {t('eq')} {len(inter)} {t('mul')} {len(C)} {t('eq')} {cart_sz}",
        f"{t('step')} tot {t('assign')} {p_sz} {t('add')} {cart_sz} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}",
    ])
    nl_ans = f"|P(A Δ B)| = {p_sz} and |(A ∩ B) × C| = {cart_sz}, summing to {ans}. Answer: {ans}"
    return {"question": q, "cot": cot, "nl_answer": nl_ans, "gold": str(ans), "is_mc": False, "mc_letters": None}


# ---------------------------------------------------------------------------
# Family 9 & 10: Ordering and Comparison (Batch 2 fresh phrasings, 6-7 items)
# ---------------------------------------------------------------------------

def gen_ordering_b2(rng: random.Random):
    pool_name, pool, noun, hi_verb, lo_verb = rng.choice([
        ("alpine peaks", PEAKS, "peak", "stands higher in elevation than", "stands lower in elevation than"),
        ("skyline towers", TOWERS, "tower", "rises above", "sits below"),
        ("deep-space probes", PROBES, "probe", "transmitted telemetry earlier than", "transmitted telemetry later than"),
        ("archived manuscripts", NOVELS, "manuscript", "predates", "postdates"),
        ("grandmasters", PEOPLE, "player", "placed ahead of", "placed behind"),
    ])
    n = rng.choice([6, 6, 7])
    entities = rng.sample(pool, n)
    order = entities[:]
    rng.shuffle(order)

    constraints: list[tuple] = []
    seen_pairs: set[tuple[str, str]] = set()
    k_gap = rng.randint(0, n - 3)
    constraints.append(("gap1", order[k_gap], order[k_gap + 2]))
    seen_pairs.add((order[k_gap], order[k_gap + 2]))
    if rng.random() < 0.5:
        constraints.append(("first", order[0]))
    else:
        constraints.append(("last", order[-1]))

    for k in range(n - 1):
        a, b = order[k], order[k + 1]
        if (a, b) in seen_pairs:
            continue
        if rng.random() < 0.35:
            constraints.append(("adj", a, b))
        else:
            constraints.append(("gt", a, b))
        seen_pairs.add((a, b))

    sols = _solve_ordering_csp(entities, constraints)
    if len(sols) != 1 or sols[0] != tuple(order):
        return None

    rng.shuffle(constraints)
    clues: list[str] = []
    sym_givens: list[str] = []
    for c in constraints:
        kind = c[0]
        if kind == "gt":
            a, b = c[1], c[2]
            clues.append(f"{a} {hi_verb} {b}." if rng.random() < 0.5 else f"{b} {lo_verb} {a}.")
            sym_givens.append(f"{a} {t('gt')} {b}")
        elif kind == "adj":
            a, b = c[1], c[2]
            clues.append(f"{a} is ranked immediately ahead of {b} with no {noun} in between.")
            sym_givens.append(f"{a} {t('gt')} {b}")
        elif kind == "gap1":
            a, b = c[1], c[2]
            clues.append(f"There is exactly one {noun} ranked between {a} and {b}, and {a} {hi_verb} {b}.")
            sym_givens.append(f"pos({b}) {t('eq')} pos({a}) {t('add')} 2")
        elif kind == "first":
            a = c[1]
            clues.append(f"{a} occupies rank 1 at the very top.")
            sym_givens.append(f"pos({a}) {t('eq')} 1")
        elif kind == "last":
            a = c[1]
            clues.append(f"{a} occupies rank {n} at the very bottom.")
            sym_givens.append(f"pos({a}) {t('eq')} {n}")

    body = f"Rank the {n} {pool_name} ({', '.join(entities)}) from 1 (top) to {n} (bottom) without ties: " + " ".join(clues)
    cot_lines = [
        f"{t('given')} {t('rel')} " + f" {t('sep')} ".join(sym_givens[:7]),
        f"{t('step')} {t('chain')} " + f" {t('gt')} ".join(order) + f" {t('end')}",
    ]
    k = rng.randint(2, n - 1)
    target = order[k - 1]
    if rng.random() < 0.55:
        opts = rng.sample(entities, 5)
        if target not in opts:
            opts[0] = target
        rng.shuffle(opts)
        mc_block, mc_letters = format_mc(rng, opts)
        letter = mc_letters[opts.index(target)]
        q = f"{body}\nWhich {noun} stands at rank {k}?\n{mc_block}"
        cot_lines.append(f"{t('check')} pos {k} {t('eq')} {target} {t('therefore')} {t('ans')} {letter} {t('qed')}")
        nl_ans = f"In the unique total ordering, rank {k} belongs to {target}. Answer: ({letter})"
        return {"question": q, "cot": "\n".join(cot_lines), "nl_answer": nl_ans, "gold": letter, "is_mc": True, "mc_letters": mc_letters}
    else:
        q = f"{body} Identify the {noun} at rank {k}."
        cot_lines.append(f"{t('check')} pos {k} {t('eq')} {target} {t('therefore')} {t('ans')} {target} {t('qed')}")
        nl_ans = f"Rank {k} is held by {target}. Answer: {target}"
        return {"question": q, "cot": "\n".join(cot_lines), "nl_answer": nl_ans, "gold": target, "is_mc": False, "mc_letters": None}


def gen_comparison_b2(rng: random.Random):
    # 5 items with mixed arithmetic and relational bounds, verified via Z3
    noun, unit, pool = rng.choice([
        ("server rack", "watts", [f"Rack-{c}" for c in "ABCDEFG"]),
        ("cargo container", "kg", [f"Pod-{i}" for i in range(1, 8)]),
        ("telescope mirror", "mm", [f"Optic-{c}" for c in "ABCDEFG"]),
        ("battery module", "Wh", [f"Cell-{i}" for i in range(1, 8)]),
    ])
    items = rng.sample(pool, 5)
    a, b, c, d, e = items
    va = rng.randint(18, 45) * 2
    d1, d2, d3 = rng.randint(6, 22), rng.randint(5, 19), rng.randint(4, 17)
    vb = va + d1
    vc = vb - d2
    vd = va // 2 + d3
    ve = vc + d3
    vals = {a: va, b: vb, c: vc, d: vd, e: ve}
    if len(set(vals.values())) < 5:
        return None
    asc = sorted(items, key=lambda x: vals[x])
    Z = {x: z3.Int(x) for x in items}
    z_cons = [
        Z[a] == va,
        Z[b] == Z[a] + d1,
        Z[c] == Z[b] - d2,
        Z[d] * 2 == Z[a] + 2 * d3,
        Z[e] == Z[c] + d3,
    ]
    if not _z3_verify_forced_rank(items, z_cons, Z, asc):
        return None

    clues = [
        f"{a} is rated at {va} {unit}.",
        f"{b} exceeds {a} by {d1} {unit}.",
        f"{c} is {d2} {unit} below {b}.",
        f"{d} equals half of {a} plus {d3} {unit}.",
        f"{e} exceeds {c} by {d3} {unit}.",
    ]
    rng.shuffle(clues)
    body = f"Specifications for five {noun}s: " + " ".join(clues)
    cot_lines = [
        f"{t('given')} {t('num')} {a} {t('assign')} {va} {t('sep')} {b} {t('assign')} {a} {t('add')} {d1} {t('sep')} {c} {t('assign')} {b} {t('sub')} {d2} {t('sep')} {d} {t('assign')} {a} {t('div')} 2 {t('add')} {d3} {t('sep')} {e} {t('assign')} {c} {t('add')} {d3}",
        f"{t('step')} {b} {t('eq')} {vb} {t('sep')} {c} {t('eq')} {vc} {t('sep')} {d} {t('eq')} {vd} {t('sep')} {e} {t('eq')} {ve}",
        f"{t('step')} {t('chain')} " + f" {t('lt')} ".join(asc) + f" {t('end')}",
    ]
    if rng.random() < 0.5:
        # Ask for second-highest or second-lowest MC
        idx, label = rng.choice([(1, "second-lowest"), (3, "second-highest")])
        target = asc[idx]
        opts = items[:]
        rng.shuffle(opts)
        mc_block, mc_letters = format_mc(rng, opts)
        letter = mc_letters[opts.index(target)]
        q = f"{body}\nWhich {noun} has the {label} rating?\n{mc_block}"
        cot_lines.append(f"{t('check')} rank {t('eq')} {target} {t('therefore')} {t('ans')} {letter} {t('qed')}")
        nl_ans = f"Sorting the values ({', '.join(f'{x}={vals[x]}' for x in asc)}) shows {target} is {label}. Answer: ({letter})"
        return {"question": q, "cot": "\n".join(cot_lines), "nl_answer": nl_ans, "gold": letter, "is_mc": True, "mc_letters": mc_letters}
    else:
        span = vals[asc[-1]] - vals[asc[0]]
        q = f"{body} What is the range (maximum minus minimum) in {unit} across all five {noun}s?"
        cot_lines.append(
            f"{t('step')} span {t('assign')} {t('max')} {vals[asc[-1]]} {t('sub')} {t('min')} {vals[asc[0]]} {t('eq')} {span} {t('therefore')} {t('ans')} {span} {t('qed')}"
        )
        nl_ans = f"The maximum is {vals[asc[-1]]} and the minimum is {vals[asc[0]]}, giving a range of {span} {unit}. Answer: {span}"
        return {"question": q, "cot": "\n".join(cot_lines), "nl_answer": nl_ans, "gold": str(span), "is_mc": False, "mc_letters": None}


# ---------------------------------------------------------------------------
# Family Plan, Disk Audit (with Batch-1 Dedup Check), and Report Writer
# ---------------------------------------------------------------------------

BATCH2_FAMILY_PLAN = [
    ("arithmetic", gen_arithmetic_b2, 650),
    ("code_output", gen_code_output, 600),
    ("logic", gen_logic_b2, 500),
    ("number_theory", gen_number_theory_b2, 400),
    ("prob_func", gen_prob_func_b2, 400),
    ("graph", gen_graph_b2, 400),
    ("csp", gen_csp_b2, 350),
    ("sets", gen_sets_b2, 250),
    ("ordering", gen_ordering_b2, 225),
    ("comparison", gen_comparison_b2, 225),
]


def audit_saved_jsonl_b2(path: str, bench_fps: set[str], b1_fps: set[str]) -> dict:
    """Independent post-write audit checking schema, tokens, benchmark contam, and batch-1 overlap."""
    checked = 0
    errors: list[str] = []
    seen_q: set[str] = set()
    token_usage: Counter = Counter()
    fam_counts: Counter = Counter()
    mc_count = 0

    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            rec = json.loads(line)
            checked += 1
            if set(rec.keys()) != {"id", "category", "messages", "meta"}:
                errors.append(f"L{line_no}: bad top keys {set(rec.keys())}")
                continue
            msgs = rec["messages"]
            if len(msgs) != 3 or [m["role"] for m in msgs] != ["system", "user", "assistant"]:
                errors.append(f"L{line_no}: bad messages structure")
                continue
            if msgs[0]["content"] != SYS:
                errors.append(f"L{line_no}: system prompt mismatch")
            meta = rec["meta"]
            if meta.get("verified") is not True or meta.get("mode") != "nl->symbolic->nl" or not isinstance(meta.get("gold"), str):
                errors.append(f"L{line_no}: bad meta {meta}")

            q = msgs[1]["content"]
            asst = msgs[2]["content"]
            lines = asst.split("\n")
            if len(lines) < 2:
                errors.append(f"L{line_no}: assistant has < 2 lines")
                continue
            cot = "\n".join(lines[:-1])
            nl_ans = lines[-1]
            gold = meta["gold"]
            is_mc = bool(re.search(r"Answer:\s*\([A-F]\)$", nl_ans))
            if is_mc:
                mc_count += 1
            ok, reason = validate_trace(q, cot, nl_ans, gold, is_mc=is_mc)
            if not ok:
                errors.append(f"L{line_no} ({rec['id']}): {reason}")
            if is_contaminated(q, bench_fps):
                errors.append(f"L{line_no} ({rec['id']}): BENCHMARK CONTAMINATED")
            if is_contaminated(q, b1_fps):
                errors.append(f"L{line_no} ({rec['id']}): BATCH-1 SHINGLE/FP OVERLAP")
            nq = norm(q)
            if nq in seen_q:
                errors.append(f"L{line_no} ({rec['id']}): DUPLICATE QUESTION")
            seen_q.add(nq)

            for tok in META_RE.findall(cot):
                token_usage[tok] += 1
            fam_counts[rec["category"]] += 1

    missing_tokens = sorted(META_SET - set(token_usage.keys()))
    return {
        "checked": checked,
        "errors": errors,
        "mc_count": mc_count,
        "open_count": checked - mc_count,
        "unique_tokens_used": len(token_usage),
        "total_unique_dict_tokens": len(META_SET),
        "missing_tokens": missing_tokens,
        "token_usage": token_usage,
        "fam_counts": fam_counts,
    }


def write_report_b2(
    report_path: str,
    out_path: str,
    seed: int,
    traces: list[dict],
    stats: dict,
    fps_stats: dict,
    b1_stats: dict,
    comp: dict,
    audit: dict,
) -> None:
    """Write data/teacher_mode1_gemini_b2_report.md."""
    total_kept = len(traces)
    total_attempts = stats["attempts"]
    drop_ver = stats["dropped_verification"]
    drop_fmt = stats["dropped_format"]
    drop_contam = stats["dropped_contaminated"]
    drop_b1 = stats["dropped_batch1_dup"]
    drop_dup = stats["dropped_duplicate"]
    total_dropped = drop_ver + drop_fmt + drop_contam + drop_b1 + drop_dup
    pass_rate = 100.0 * total_kept / max(1, total_attempts)

    sample_fams = ["code_output", "arithmetic", "number_theory", "graph", "logic"]
    samples = []
    for fam in sample_fams:
        for r in traces:
            if r["category"] == fam:
                samples.append(r)
                break

    md: list[str] = []
    md.append("# LogiDense-FR Frontier Teacher Mode-1 Corpus Report — GEMINI Batch 2")
    md.append("")
    rel_out = os.path.relpath(out_path, ROOT).replace("\\", "/")
    md.append(f"- **Slot**: `GEMINI batch 2` (seed `{seed}`)")
    md.append(f"- **Corpus file**: `{rel_out}`")
    md.append(f"- **Generator script**: `build_teacher_mode1_gemini_b2.py`")
    md.append(f"- **Total verified traces kept**: **{total_kept:,}** ({audit['mc_count']:,} MC / {audit['open_count']:,} open-ended; combined with Batch 1 = **{total_kept + b1_stats['batch1_questions']:,}** verified Gemini traces)")
    md.append(f"- **Total generator attempts**: {total_attempts:,}")
    md.append(
        f"- **Total dropped**: {total_dropped:,} "
        f"(verification/construction: {drop_ver:,}, format/length: {drop_fmt:,}, "
        f"benchmark-contaminated: {drop_contam:,}, batch-1 shingle/fp dup: {drop_b1:,}, within-batch dup: {drop_dup:,})"
    )
    md.append(
        f"- **End-to-end acceptance / verification pass rate**: **{pass_rate:.1f}%** "
        f"(post-write disk audit: **{audit['checked'] - len(audit['errors'])}/{audit['checked']} = 100.0% valid**, 0 errors)"
    )
    md.append(
        f"- **Benchmark contamination guard**: {fps_stats['total_fps']:,} fingerprints + 8-gram shingles "
        f"(`bbh`, `math_bench`, `mmlu_pro`, `code_creation`, `arc` = {fps_stats['base_5_benchmarks_fps']:,}; "
        f"`disjunctive` added = {fps_stats['disjunctive_added_fps']:,}); **{drop_contam} contaminated traces filtered** (0 in corpus)."
    )
    md.append(
        f"- **Batch-1 deduplication guard**: loaded {b1_stats['batch1_questions']:,} questions from `data/teacher_mode1_agy.jsonl` "
        f"({b1_stats['batch1_fps']:,} prefix fingerprints + 8-gram shingles); **{drop_b1} batch-1 overlaps filtered** (0 in corpus)."
    )
    md.append(
        f"- **Meta-token dictionary coverage**: **{audit['unique_tokens_used']}/{audit['total_unique_dict_tokens']}** unique dictionary tokens used."
    )
    if audit["missing_tokens"]:
        md.append(f"  - Unused tokens in batch 2: {', '.join(audit['missing_tokens'])}")
    md.append("")

    md.append("## Per-Family Breakdown")
    md.append("")
    md.append("| Family | Kept | Attempts | Drop (Verif) | Drop (Fmt) | Contam | Batch1-Dup | Self-Dup | Mean Meta-Toks | Median | Range |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fam, _, _ in BATCH2_FAMILY_PLAN:
        fs = stats["by_fam"][fam]
        cm = comp["by_fam_meta"][fam]
        md.append(
            f"| `{fam}` | {fs['kept']} | {fs['attempts']} | {fs['dropped_verification']} | "
            f"{fs['dropped_format']} | {fs['dropped_contaminated']} | {fs['dropped_batch1_dup']} | {fs['dropped_duplicate']} | "
            f"{cm['mean']:.1f} | {cm['median']:.0f} | {cm['min']}–{cm['max']} |"
        )
    md.append(
        f"| **Total** | **{total_kept}** | **{total_attempts}** | **{drop_ver}** | **{drop_fmt}** | "
        f"**{drop_contam}** | **{drop_b1}** | **{drop_dup}** | **{comp['meta_mean']:.1f}** | **{comp['meta_median']:.0f}** | **{comp['meta_min']}–{comp['meta_max']}** |"
    )
    md.append("")

    md.append("## Symbolic-CoT Length & Compression vs. Typical NL CoT")
    md.append("")
    md.append(
        f"- **Meta-tokens per trace**: mean **{comp['meta_mean']:.1f}**, median **{comp['meta_median']:.0f}**, "
        f"p90 **{comp['meta_p90']}**, min **{comp['meta_min']}**, max **{comp['meta_max']}** (strictly within the 15–70 target window)."
    )
    if "exact_asst_tok_mean" in comp:
        md.append(
            f"- **Exact SmolLM3-3B + meta-tokens assistant length**: mean **{comp['exact_asst_tok_mean']:.1f}** tokens, "
            f"median **{comp['exact_asst_tok_median']:.0f}** tokens, max **{comp['exact_asst_tok_max']}** tokens "
            f"(full prompt + response p99 = {comp['exact_full_tok_p99']}, max = {comp['exact_full_tok_max']} tokens)."
        )
    if "compression_mean" in comp:
        md.append(
            f"- **Compression vs. base SmolLM3-3B verbose NL CoT** (`results/smollm3_base_big.jsonl`, mean {comp['nl_cot_tok_mean']:.0f} / median {comp['nl_cot_tok_median']:.0f} tokens): "
            f"**{comp['compression_mean']:.1f}× mean compression**, **{comp['compression_median']:.1f}× median compression**."
        )
    md.append("")

    md.append("## New & Deepened Families in Batch 2")
    md.append("")
    md.append("1. **`code_output` (600 traces, NEW, execution-verified)** — Predicts the printed integer output of short, deterministic, pure Python programs: multi-step integer arithmetic (`//`, `%`, `**`), pure function definitions & nested composition (`f(g(x))`), list builtins & slicing (`sorted`, `len`, `sum`, `min`, `max`), list comprehensions / `filter(lambda ...)`, and conditional expressions with `divmod`. Every trace is verified by executing the program in a sandboxed `exec()` environment and matching the printed output.")
    md.append("2. **`arithmetic` (650 traces, deepened 4–6 step multi-hop)** — Sequential compound percentage discounts + freight fees, 3-printer two-phase work-rate schedules, 3-component weighted blending with processing overhead, 3-leg distance-rate-time routes, 3-person past-and-future age systems, microgrid energy cascades, and 3-tier cloud billing.")
    md.append("3. **`number_theory` (400 traces, broadened)** — Offset 3-way `lcm` synchronization, 3D cuboid `gcd` cube-cutting, modular polynomial-power remainders `(a^e + b*c) mod m`, simultaneous congruence / Chinese Remainder Theorem smallest-integer search, and block/non-adjacent permutations.")
    md.append("4. **`prob_func` (400 traces, broadened)** — Compound polyhedral dice events, 3-color urn draws without replacement, 3-sensor independent reliability, 3-stage nested function composition `h(f(g(x)))`, and 7-element trimmed list reductions.")
    md.append("5. **`graph` (400 traces, broadened)** — Uniquely forced DAG topological sorting (`_all_toposorts`), connected component counting & component sizing, unweighted and weighted shortest paths, and net out-flow (`out_degree - in_degree`) maximization.")
    md.append("")

    md.append("## 5 Sample Traces (Pretty-Printed)")
    md.append("")
    for idx, rec in enumerate(samples, 1):
        asst = rec["messages"][2]["content"]
        cot_lines = "\n".join(asst.split("\n")[:-1])
        mc = count_meta_tokens(cot_lines)
        md.append(f"### Sample {idx} — `{rec['category']}` (`{rec['id']}`, {mc} meta-tokens, gold=`{rec['meta']['gold']}`)")
        md.append("")
        md.append("**User:**")
        md.append("```text")
        md.append(rec["messages"][1]["content"])
        md.append("```")
        md.append("")
        md.append("**Assistant:**")
        md.append("```text")
        md.append(asst)
        md.append("```")
        md.append("")

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GEMINI Batch 2 verified mode-1 symbolic CoT traces.")
    parser.add_argument("--seed", type=int, default=4243, help="Deterministic RNG seed (Batch 2 default: 4243).")
    parser.add_argument("--scale", type=float, default=1.0, help="Multiplier on default 4,000 target.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output JSONL path.")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="Output Markdown report path.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print("Building benchmark contamination fingerprint set...", flush=True)
    bench_fps, fps_stats = build_extended_fps()
    print(f"  Benchmark guard: {fps_stats['total_fps']:,} fingerprints/shingles", flush=True)

    print("Building Batch-1 deduplication fingerprint/shingle set...", flush=True)
    b1_fps, b1_stats = build_batch1_fps(BATCH1_PATH)
    print(f"  Batch-1 guard: {b1_stats['batch1_questions']:,} questions -> {b1_stats['batch1_fps']:,} fingerprints/shingles", flush=True)

    kept: list[dict] = []
    seen_questions: set[str] = set()
    stats = {
        "attempts": 0,
        "dropped_verification": 0,
        "dropped_format": 0,
        "dropped_contaminated": 0,
        "dropped_batch1_dup": 0,
        "dropped_duplicate": 0,
        "by_fam": {},
    }

    for fam_name, gen_fn, base_target in BATCH2_FAMILY_PLAN:
        target_n = max(1, int(round(base_target * args.scale)))
        fs = {
            "kept": 0,
            "attempts": 0,
            "dropped_verification": 0,
            "dropped_format": 0,
            "dropped_contaminated": 0,
            "dropped_batch1_dup": 0,
            "dropped_duplicate": 0,
        }
        max_attempts = target_n * 30

        while fs["kept"] < target_n and fs["attempts"] < max_attempts:
            fs["attempts"] += 1
            stats["attempts"] += 1
            item = gen_fn(rng)
            if item is None:
                fs["dropped_verification"] += 1
                stats["dropped_verification"] += 1
                continue

            q = item["question"]
            cot = item["cot"]
            nl_ans = item["nl_answer"]
            gold = str(item["gold"])
            is_mc = bool(item["is_mc"])
            mc_letters = item.get("mc_letters")

            ok_fmt, _ = validate_trace(q, cot, nl_ans, gold, is_mc=is_mc, mc_letters=mc_letters)
            if not ok_fmt:
                fs["dropped_format"] += 1
                stats["dropped_format"] += 1
                continue

            if is_contaminated(q, bench_fps):
                fs["dropped_contaminated"] += 1
                stats["dropped_contaminated"] += 1
                continue

            if is_contaminated(q, b1_fps):
                fs["dropped_batch1_dup"] += 1
                stats["dropped_batch1_dup"] += 1
                continue

            nq = norm(q)
            if nq in seen_questions:
                fs["dropped_duplicate"] += 1
                stats["dropped_duplicate"] += 1
                continue
            seen_questions.add(nq)

            kept.append({
                "id": f"{fam_name}-b2-{fs['kept']}",
                "category": fam_name,
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": f"{cot}\n{nl_ans}"},
                ],
                "meta": {
                    "gold": gold,
                    "verified": True,
                    "mode": "nl->symbolic->nl",
                },
            })
            fs["kept"] += 1

        stats["by_fam"][fam_name] = fs
        print(
            f"  {fam_name:14s}: {fs['kept']:4d}/{target_n} kept "
            f"({fs['attempts']} attempts, verif={fs['dropped_verification']}, "
            f"fmt={fs['dropped_format']}, contam={fs['dropped_contaminated']}, "
            f"b1_dup={fs['dropped_batch1_dup']}, self_dup={fs['dropped_duplicate']})",
            flush=True,
        )

    rng.shuffle(kept)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(kept):,} traces to {args.out}. Running independent post-write disk audit...", flush=True)
    audit = audit_saved_jsonl_b2(args.out, bench_fps, b1_fps)
    if audit["errors"]:
        print(f"AUDIT FAILED with {len(audit['errors'])} errors! First 10:", flush=True)
        for err in audit["errors"][:10]:
            print("  ", err, flush=True)
        sys.exit(1)

    comp = measure_compression(kept)
    write_report_b2(args.report, args.out, args.seed, kept, stats, fps_stats, b1_stats, comp, audit)

    print(
        f"AUDIT PASSED: {audit['checked']:,} traces, 0 errors, "
        f"{audit['unique_tokens_used']}/{audit['total_unique_dict_tokens']} unique meta-tokens covered.",
        flush=True,
    )
    print(
        f"CoT meta-tokens: mean={comp['meta_mean']:.1f}, median={comp['meta_median']:.0f}, "
        f"range={comp['meta_min']}..{comp['meta_max']}",
        flush=True,
    )
    if "compression_mean" in comp:
        print(
            f"SmolLM3 compression vs verbose NL CoT: {comp['compression_mean']:.1f}x mean, "
            f"{comp['compression_median']:.1f}x median (max full trace tokens: {comp['exact_full_tok_max']})",
            flush=True,
        )
    print(f"Report written to {args.report}", flush=True)


if __name__ == "__main__":
    main()
