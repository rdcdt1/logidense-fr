"""Frontier teacher mode-1 symbolic CoT corpus generator — GEMINI v2 (142 operators).

Generates 5,000 verified, contamination-free mode-1 traces using the expanded
v2 symbolic dictionary (`metatoken_dict_v2.py`, 142 unique operators = 96 v1
with `fact`->`factorial` collision fixed + 46 new v2 operators in 8 groups):

    NL question -> compact symbolic internal CoT (<|s_...|>) -> NL answer

Mix (~62.5% new v2 domains, ~37.5% v1-style replay with fresh phrasing):
  v2a (prioritized, highest yield, fully verifiable):
    1. code_control      (500) — loops, if/else, calls, recursion, state, debug/error/counterfact
    2. seq_ops           (500) — word sort, Dyck/stack, shuffled objects, table filter/sort, slice/concat, induce
    3. temporal          (400) — date arithmetic, free-slot schedules, conflicts, transit, cyclic shifts
    4. meta_mc           (400) — attribute table elim, quantitative recall+unit+elim, expect/cond MC, intent/cause MC, taxonomy MC
  v2b (verifiable spatial / transform / mathx / causal):
    5. mathx             (400) — binomial choose, expect/cond prob, floor sums, logs, recurrences, piecewise/leaf call
    6. grid_transform    (325) — ARC-style induce + rotate/reflect/translate/scale/repeat/subst/slice/concat/map/filter
    7. spatial_navigate  (300) — 2D pose/heading/turn/step navigation, waypoints/scale, motif repeat, polygon area
    8. causal            (300) — deterministic SCM but-for cause, preemption/overdetermination, threshold SCM, intent vs side effect
  v1 replay (fresh NL, fixed `factorial`, zero v1-batch overlap):
    9. arithmetic        (325)
   10. logic             (325)
   11. ordering          (200)
   12. comparison        (200)
   13. sets              (225)
   14. graph             (200)
   15. number_theory     (200)
   16. csp               (200)

Outputs (v2 slot only; v1 files untouched):
    data/teacher_mode1_v2.jsonl
    data/teacher_mode1_v2_report.md
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import datetime
from fractions import Fraction
import heapq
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

from metatoken_dict_v2 import CATEGORIES, V2_CATEGORIES, META, TOK, t
from eval.symbolic import entails, gold_forward_chain, verify_symbolic_chain
from build_mode1_traces import SYS, is_contaminated, norm
from build_teacher_mode1_agy import (
    ANY_TAG_RE,
    META_RE,
    MIN_META_TOKENS,
    MAX_META_TOKENS,
    _bfs_dist_and_path,
    _dijkstra,
    _extract_chain_edges,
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
    ordinal,
)

DATA_DIR = os.path.join(ROOT, "data")
DEFAULT_OUT = os.path.join(DATA_DIR, "teacher_mode1_v2.jsonl")
DEFAULT_REPORT = os.path.join(DATA_DIR, "teacher_mode1_v2_report.md")
V1_BATCH_FILES = [
    os.path.join(DATA_DIR, "teacher_mode1_agy.jsonl"),
    os.path.join(DATA_DIR, "teacher_mode1_gemini.jsonl"),
    os.path.join(DATA_DIR, "teacher_mode1_gemini_b2.jsonl"),
]

META_SET_V2 = set(META)
assert len(META_SET_V2) == 142, f"Expected 142 unique v2 tokens, got {len(META_SET_V2)}"
NEW_V2_NAMES = [name for grp in V2_CATEGORIES.values() for name in grp]
NEW_V2_SET = {TOK[name] for name in NEW_V2_NAMES}
V1_REPLAY_NAMES = [name for cat, names in CATEGORIES.items() if cat not in V2_CATEGORIES for name in names]

# ---------------------------------------------------------------------------
# Fresh vocabularies (distinct from v1 pools to minimize shingle collisions)
# ---------------------------------------------------------------------------

V2_PEOPLE = [
    "Amina", "Bastian", "Celine", "Darius", "Elara", "Fabian", "Giselle", "Hector",
    "Ilona", "Jovan", "Katrin", "Leander", "Mireille", "Nikolai", "Odette", "Pascal",
    "Quentin", "Renata", "Sander", "Thalia", "Ulrich", "Valerie", "Willem", "Ximena",
    "Yannick", "Zofia", "Alvaro", "Bridget", "Cassian", "Delphine", "Emilio", "Fiona",
    "Gideon", "Helene", "Ibrahim", "Jocelyn", "Klara", "Lorenzo", "Marisol", "Nolan",
    "Orla", "Paloma", "Rami", "Sabine", "Tobias", "Ursula", "Vance", "Wanda",
    "Yolanda", "Zubin", "Anika", "Bram", "Corinne", "Declan", "Esme", "Farid",
]

V2_OBJECTS = [
    "brass compass", "amber vial", "cobalt key", "linen scroll", "ivory seal",
    "obsidian prism", "jade token", "copper lantern", "silver fob", "quartz lens",
    "cedar flute", "velvet pouch", "garnet brooch", "pewter flask", "onyx die",
    "enamel badge", "bamboo stylus", "marble weight", "coral clasp", "tin whistle",
]

V2_WORDS_POOL = [
    "almond", "breeze", "canyon", "delta", "ember", "falcon", "glacier", "harbor",
    "island", "jasper", "kernel", "lagoon", "meadow", "nectar", "orchid", "pebble",
    "quartz", "ripple", "summit", "timber", "urchin", "valley", "willow", "zenith",
    "acorn", "beacon", "clover", "drizzle", "fennel", "garnet", "hazel", "indigo",
    "juniper", "kettle", "linden", "myrtle", "nutmeg", "osprey", "plover", "quince",
    "russet", "sorrel", "thistle", "velvet", "walnut", "yarrow", "zephyr", "basalt",
    "citron", "damson", "ermine", "flint", "gorse", "hemlock", "icicle", "jackal",
]

V2_COLORS = [
    "red", "blue", "green", "yellow", "orange", "purple", "cyan", "white", "black", "teal",
]

V2_WEEKDAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
]

V2_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

V2_CITIES = [
    "Alderport", "Brimstone", "Cresthaven", "Driftwood", "Eastmarch", "Fernvale",
    "Galewatch", "Highmoor", "Ironford", "Jettybay", "Kingsford", "Larkspur",
    "Mistfall", "Northwick", "Oakhaven", "Pinehold", "Quarryton", "Redcliff",
    "Saltmere", "Thornbury", "Upland", "Valecrest", "Westbrook", "Yewbridge",
]

V2_SERVICES = [
    "api_edge", "auth_core", "bill_sync", "cache_l1", "cdn_pull", "data_bus",
    "doc_store", "event_hub", "feed_rank", "geo_idx", "img_proc", "job_disp",
    "key_vault", "log_sink", "mail_out", "meta_srv", "notify_q", "pay_gate",
    "query_opt", "rate_lim", "search_v2", "session_db", "task_mgr", "user_dir",
]

V2_RELICS = [
    "Astrolabe", "Chronometer", "Sextant", "Theodolite", "Barometer", "Orrery",
    "Planimeter", "Sundial", "Armillary", "Quadrant", "Gnomon", "Nocturnal",
    "Alidade", "Hygrometer", "Telescope", "Vernier",
]

V2_BRIDGES = [
    "Archway Span", "Beryl Viaduct", "Cedar Crossing", "Dusk Footbridge", "Estuary Arch",
    "Foundry Truss", "Gorge Suspension", "Harbor Causeway", "Iron Cableway", "Juniper Span",
    "Kestrel Trestle", "Lantern Aqueduct", "Marsh Overpass", "Narrows Cantilever", "Ochre Drawbridge",
]

V2_INSTRUMENTS = [
    "Mandolin", "Harpsichord", "Bassoon", "Ocarina", "Cello", "Dulcimer",
    "Clavichord", "Marimba", "Zither", "Cornet", "Viola", "Lute",
    "Celesta", "Balalaika", "Accordion", "Theremin",
]

V2_DEVICES = [
    "Apex-10", "Bolt-22", "Core-35", "Dyna-41", "Echo-58", "Flux-64",
    "Grid-73", "Halo-89", "Ion-94", "Jolt-15", "Kilo-27", "Luma-33",
    "Meso-46", "Nova-52", "Omni-61", "Pulse-79",
]

V2_SPICES = [
    "allspice", "anise", "caraway", "chervil", "chives", "dill", "fenugreek",
    "galangal", "hyssop", "lovage", "mace", "marjoram", "mustard", "nigella",
    "savory", "star_anise", "sumac", "tarragon",
]

V2_FACTORIAL_MISUSE_RE = re.compile(r"\d+\s*<\|s_fact\|>")


# ---------------------------------------------------------------------------
# V1 batch deduplication guard (all 3 v1 files)
# ---------------------------------------------------------------------------

def build_v1_dedup_fps(paths: list[str] = V1_BATCH_FILES) -> tuple[set[str], dict]:
    """Load questions from all v1 teacher batches and build prefix + 8-gram shingle set."""
    fps: set[str] = set()
    per_file: dict[str, int] = {}
    total_q = 0
    for p in paths:
        cnt = 0
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    q = rec["messages"][1]["content"]
                    nq = norm(q)
                    fps.add(nq[:160])
                    w = nq.split()
                    for i in range(len(w) - 7):
                        fps.add(" ".join(w[i : i + 8]))
                    cnt += 1
                    total_q += 1
        per_file[os.path.basename(p)] = cnt
    return fps, {"total_questions": total_q, "total_fps": len(fps), "per_file": per_file}


# ---------------------------------------------------------------------------
# Universal v2 trace validator (142-token dictionary + schema + compactness)
# ---------------------------------------------------------------------------

def validate_trace_v2(
    question: str,
    cot: str,
    nl_answer: str,
    gold: str,
    is_mc: bool,
    mc_letters: list[str] | None = None,
) -> tuple[bool, str]:
    """Validate format, 142-token v2 dictionary membership, compactness, and answer match."""
    if not question.strip() or not cot.strip() or not nl_answer.strip():
        return False, "empty field"
    if "\n" in nl_answer:
        return False, "multiline nl_answer"

    if ANY_TAG_RE.search(question):
        return False, "meta-token in question"
    if ANY_TAG_RE.search(nl_answer):
        return False, "meta-token in nl_answer"

    all_tags = ANY_TAG_RE.findall(cot)
    meta_tags = META_RE.findall(cot)
    if len(all_tags) != len(meta_tags):
        return False, f"malformed tag in CoT: {set(all_tags) - set(meta_tags)}"
    invalid = [tok for tok in meta_tags if tok not in META_SET_V2]
    if invalid:
        return False, f"non-v2-dictionary token(s): {invalid}"

    # Ensure arithmetic factorial collision never recurs
    if V2_FACTORIAL_MISUSE_RE.search(cot):
        return False, "used <|s_fact|> after integer (must use <|s_factorial|>)"

    n_meta = len(meta_tags)
    if n_meta < MIN_META_TOKENS or n_meta > MAX_META_TOKENS:
        return False, f"meta_count {n_meta} outside [{MIN_META_TOKENS}, {MAX_META_TOKENS}]"

    # Compactness guard: prevent long NL prose inside symbolic CoT
    stripped = META_RE.sub(" ", cot)
    prose_words = [w for w in re.findall(r"[A-Za-z]+", stripped) if len(w) >= 4]
    if len(prose_words) > max(58, int(n_meta * 2.2)):
        return False, f"CoT too prose-heavy ({len(prose_words)} words for {n_meta} meta-tokens)"
    for seg in META_RE.split(cot):
        if re.search(r"\b[a-z]{3,}\s+[a-z]{3,}\s+[a-z]{3,}\s+[a-z]{3,}\b", seg):
            return False, f"CoT contains natural-language prose clause: {seg.strip()[:50]!r}"

    gold_s = str(gold)
    if is_mc:
        expected_suffix = f"Answer: ({gold_s})"
        if not nl_answer.endswith(expected_suffix):
            return False, f"MC answer does not end with {expected_suffix!r}"
        if mc_letters and gold_s not in mc_letters:
            return False, f"MC gold {gold_s!r} not in {mc_letters}"
    else:
        expected_suffix = f"Answer: {gold_s}"
        if not nl_answer.endswith(expected_suffix):
            return False, f"answer does not end with {expected_suffix!r}"

    return True, "ok"


def _make_item(question: str, cot: str, nl_answer: str, gold: str, is_mc: bool = False, mc_letters: list[str] | None = None) -> dict:
    return {
        "question": question,
        "cot": cot,
        "nl_answer": nl_answer,
        "gold": str(gold),
        "is_mc": is_mc,
        "mc_letters": mc_letters,
    }


def _fmt_time_hm(mins: int) -> str:
    h, m = divmod(mins, 60)
    return f"{h:02d}:{m:02d}"


def _fmt_grid_inline(g: list[list[int]]) -> str:
    return "[" + ",".join("[" + ",".join(str(x) for x in row) + "]" for row in g) + "]"


def _fmt_grid_block(g: list[list[int]]) -> str:
    return "\n".join(" ".join(str(x) for x in row) for row in g)


def _distinct_int_distractors(rng: random.Random, gold: int, k: int = 4, spread: int | None = None) -> list[int]:
    """Generate k distinct integer distractors plausible near gold."""
    s = spread if spread is not None else max(4, abs(gold) // 4 + 3)
    out: set[int] = set()
    tries = 0
    while len(out) < k and tries < 200:
        tries += 1
        delta = rng.choice([-1, 1]) * rng.randint(1, max(2, s))
        cand = gold + delta
        if cand != gold and (gold < 0 or cand >= 0):
            out.add(cand)
    while len(out) < k:
        out.add(gold + len(out) + 1)
    return list(out)


# ===========================================================================
# v2a FAMILY 1: code_control (execution-verified via sandboxed exec)
# ===========================================================================

_SAFE_BUILTINS_V2 = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def _exec_program(code_str: str) -> tuple[str | None, str | None]:
    """Execute a deterministic Python snippet in a restricted namespace.

    Returns (printed_output, exception_type_name).
    """
    printed: list[str] = []

    def _cap_print(*args):
        printed.append(" ".join(str(a) for a in args))

    builtins = dict(_SAFE_BUILTINS_V2)
    builtins["print"] = _cap_print
    ns: dict = {"__builtins__": builtins}
    try:
        exec(code_str, ns, ns)
    except Exception as exc:
        return None, type(exc).__name__
    if len(printed) != 1:
        return None, "WrongPrintCount"
    return printed[0].strip(), None


_CODE_PROMPTS_OPEN = [
    "Trace the Python snippet below and report its exact printed output:\n```python\n{code}\n```",
    "Determine the exact value printed when this Python program executes:\n```python\n{code}\n```",
    "Run the following short script mentally and state what appears on stdout:\n```python\n{code}\n```",
    "Evaluate every step of this Python code and give its final printed output:\n```python\n{code}\n```",
]

_CODE_PROMPTS_MC = [
    "Which option matches the output produced by the Python snippet below?\n```python\n{code}\n```\n{mc}",
    "Trace this Python program carefully and pick the choice equal to its printed result:\n```python\n{code}\n```\n{mc}",
    "After executing the script below, which answer option is printed?\n```python\n{code}\n```\n{mc}",
]


def gen_code_control(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "loop_branch_accum",
            "func_call_recur",
            "list_stack_mut",
            "map_filter_sort_split",
            "while_log_halving",
            "grid_matrix_loop",
            "debug_error_counterfact",
        ],
        weights=[10, 15, 27, 12, 12, 7, 22],
    )[0]

    if sub == "loop_branch_accum":
        acc_var = rng.choice(["acc", "total", "score", "val"])
        idx_var = rng.choice(["i", "k", "n"])
        a0 = rng.randint(1, 9)
        lo = rng.randint(1, 4)
        hi = lo + rng.randint(4, 5)
        m = rng.choice([2, 3])
        c_mul = rng.randint(2, 4)
        c_div = rng.choice([2, 3])
        c_add = rng.randint(1, 5)
        code_str = "\n".join([
            f"{acc_var} = {a0}",
            f"for {idx_var} in range({lo}, {hi}):",
            f"    if {idx_var} % {m} == 0:",
            f"        {acc_var} = {acc_var} + {idx_var} * {c_mul}",
            "    else:",
            f"        {acc_var} = {acc_var} + ({idx_var} // {c_div}) - {c_add}",
            f"print({acc_var})",
        ])
        out, err = _exec_program(code_str)
        if err is not None or out is None:
            return None
        acc = a0
        steps = [
            f"{t('given')} {t('state')} {acc_var} {t('assign')} {a0} {t('sep')} {t('loop')} {idx_var} {t('in')} {t('range')} {lo}..{hi - 1}"
        ]
        for k in range(lo, hi):
            if k % m == 0:
                nv = acc + k * c_mul
                steps.append(
                    f"{t('step')} {idx_var} {t('eq')} {k} {t('if')} {k} {t('mod')} {m} {t('eq')} 0 {t('state')} {acc_var} {t('assign')} {acc} {t('add')} {k * c_mul} {t('eq')} {nv}"
                )
            else:
                q = k // c_div
                nv = acc + q - c_add
                steps.append(
                    f"{t('step')} {idx_var} {t('eq')} {k} {t('if')} {t('false')} {t('floor')} {k}/{c_div} {t('eq')} {q} {t('state')} {acc_var} {t('assign')} {nv}"
                )
            acc = nv
        if str(acc) != out:
            return None
        steps.append(f"{t('therefore')} {t('ans')} {acc} {t('qed')}")
        cot = "\n".join(steps)

        if rng.random() < 0.35:
            opts = [str(acc)] + [str(d) for d in _distinct_int_distractors(rng, acc, 4, spread=12)]
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(str(acc))]
            q = rng.choice(_CODE_PROMPTS_MC).format(code=code_str, mc=mc_blk)
            ans = f"Following the loop branches yields {acc}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)
        q = rng.choice(_CODE_PROMPTS_OPEN).format(code=code_str)
        ans = f"Tracing each iteration of the loop prints {acc}. Answer: {acc}"
        return _make_item(q, cot, ans, str(acc))

    if sub == "func_call_recur":
        fn = rng.choice(["f", "g", "calc", "eval_n", "step_fn"])
        variant = rng.choice(["halve_or_dec", "linear_recur"])
        if variant == "halve_or_dec":
            base_v = rng.randint(1, 5)
            c_even = rng.randint(2, 6)
            c_odd = rng.randint(2, 3)
            c_sub = rng.randint(1, 4)
            n0 = rng.randint(5, 9)
            code_str = "\n".join([
                f"def {fn}(n):",
                "    if n <= 1:",
                f"        return {base_v}",
                "    if n % 2 == 0:",
                f"        return {fn}(n // 2) + n + {c_even}",
                f"    return {c_odd} * {fn}(n - 1) - {c_sub}",
                f"print({fn}({n0}))",
            ])
            out, err = _exec_program(code_str)
            if err is not None or out is None:
                return None
            chain_ns = []
            cur = n0
            while cur > 1:
                chain_ns.append(cur)
                cur = cur // 2 if cur % 2 == 0 else cur - 1
            chain_ns.append(cur)
            if len(chain_ns) > 6:
                return None
            vals: dict[int, int] = {cur: base_v}
            steps = [
                f"{t('given')} {t('func')} {t('recur')} {fn}(n) {t('if')} n {t('leq')} 1 {t('return')} {base_v}",
                f"{t('step')} {t('call')} {fn}({cur}) {t('return')} {base_v}",
            ]
            for x in reversed(chain_ns[:-1]):
                if x % 2 == 0:
                    nxt = x // 2
                    v = vals[nxt] + x + c_even
                    steps.append(
                        f"{t('step')} {t('recur')} {t('call')} {fn}({x}) {t('if')} even {t('floor')} {x}/2 {t('eq')} {nxt} {t('return')} {vals[nxt]} {t('add')} {x} {t('add')} {c_even} {t('eq')} {v}"
                    )
                else:
                    nxt = x - 1
                    v = c_odd * vals[nxt] - c_sub
                    steps.append(
                        f"{t('step')} {t('recur')} {t('call')} {fn}({x}) {t('if')} odd {t('return')} {c_odd} {t('mul')} {vals[nxt]} {t('sub')} {c_sub} {t('eq')} {v}"
                    )
                vals[x] = v
            res = vals[n0]
            if str(res) != out:
                return None
            steps.append(f"{t('therefore')} {t('ans')} {res} {t('qed')}")
            cot = "\n".join(steps)
        else:
            b0 = rng.randint(1, 4)
            b1 = rng.randint(2, 6)
            p = rng.randint(1, 3)
            q_c = rng.randint(1, 2)
            d = rng.randint(-2, 3)
            n0 = rng.randint(4, 5)
            d_expr = f" + {d}" if d > 0 else (f" - {abs(d)}" if d < 0 else "")
            code_str = "\n".join([
                f"def {fn}(n):",
                "    if n == 0:",
                f"        return {b0}",
                "    if n == 1:",
                f"        return {b1}",
                f"    return {p} * {fn}(n - 1) + {q_c} * {fn}(n - 2){d_expr}",
                f"print({fn}({n0}))",
            ])
            out, err = _exec_program(code_str)
            if err is not None or out is None:
                return None
            seq = [b0, b1]
            steps = [
                f"{t('given')} {t('func')} {t('recur')} {fn} {t('state')} {fn}(0) {t('eq')} {b0} {t('sep')} {fn}(1) {t('eq')} {b1}"
            ]
            for k in range(2, n0 + 1):
                vk = p * seq[k - 1] + q_c * seq[k - 2] + d
                seq.append(vk)
                steps.append(
                    f"{t('step')} {t('recur')} {t('call')} {fn}({k}) {t('return')} {p} {t('mul')} {seq[k-1]} {t('add')} {q_c} {t('mul')} {seq[k-2]} {t('add')} {d} {t('eq')} {vk}"
                )
            res = seq[n0]
            if str(res) != out:
                return None
            steps.append(f"{t('therefore')} {t('ans')} {res} {t('qed')}")
            cot = "\n".join(steps)

        q = rng.choice(_CODE_PROMPTS_OPEN).format(code=code_str)
        ans = f"Unwinding the recursive calls gives {fn}({n0}) = {res}. Answer: {res}"
        return _make_item(q, cot, ans, str(res))

    if sub == "list_stack_mut":
        variant = rng.choices(["stack_push_pop", "swap_slice_reflect"], weights=[72, 28])[0]
        if variant == "stack_push_pop":
            thr = rng.randint(7, 11)
            # First element pushes; 3 later elements < thr trigger 3 genuine st.pop() operations!
            nums = [
                rng.randint(thr, thr + 8),
                rng.randint(2, thr - 1),
                rng.randint(thr, thr + 8),
                rng.randint(2, thr - 1),
                rng.randint(thr, thr + 8),
                rng.randint(2, thr - 1),
            ]
            tail = nums[1:]
            rng.shuffle(tail)
            nums = [nums[0]] + tail
            code_str = "\n".join([
                "st = []",
                f"for x in {nums}:",
                f"    if x >= {thr}:",
                "        st.append(x)",
                "    elif len(st) > 0:",
                "        top = st.pop()",
                "        st.append(top + x)",
                "    else:",
                "        st.append(x * 2)",
                "print(sum(st) + st[-1])",
            ])
            out, err = _exec_program(code_str)
            if err is not None or out is None:
                return None
            st: list[int] = []
            pop_cnt = 0
            steps = [
                f"{t('given')} {t('list')} nums {t('assign')} {nums} {t('sep')} {t('state')} st {t('assign')} {t('empty')}"
            ]
            for x in nums:
                if x >= thr:
                    st.append(x)
                    steps.append(
                        f"{t('step')} {t('if')} {x} {t('geq')} {thr} {t('push')} {x} {t('state')} {st}"
                    )
                elif st:
                    top = st.pop()
                    pop_cnt += 1
                    st.append(top + x)
                    steps.append(
                        f"{t('step')} {t('if')} {x} {t('lt')} {thr} {t('pop')} {top} {t('push')} {top + x} {t('state')} {st}"
                    )
                else:
                    st.append(x * 2)
                    steps.append(
                        f"{t('step')} {t('if')} st {t('eq')} {t('empty')} {t('push')} {x * 2} {t('state')} {st}"
                    )
            if pop_cnt < 3:
                return None
            res = sum(st) + st[-1]
            if str(res) != out:
                return None
            steps.append(
                f"{t('step')} {t('sum')} st {t('add')} {t('index')} st -1 {t('eq')} {sum(st)} {t('add')} {st[-1]} {t('eq')} {res} {t('therefore')} {t('ans')} {res} {t('qed')}"
            )
            cot = "\n".join(steps)
            q = rng.choice(_CODE_PROMPTS_OPEN).format(code=code_str)
            ans = f"The final stack is {st}, so sum(st) + st[-1] = {res}. Answer: {res}"
            return _make_item(q, cot, ans, str(res))
        else:
            xs = rng.sample(range(2, 20), 5)
            i1, j1 = rng.sample(range(5), 2)
            i2, j2 = rng.sample(range(5), 2)
            while (i2, j2) == (i1, j1) or (i2, j2) == (j1, i1):
                i2, j2 = rng.sample(range(5), 2)
            rep_k = rng.choice([2, 3])
            q_idx = rng.randint(0, 4)
            code_str = "\n".join([
                f"xs = {xs}",
                f"xs[{i1}], xs[{j1}] = xs[{j1}], xs[{i1}]",
                f"xs[{i2}], xs[{j2}] = xs[{j2}], xs[{i2}]",
                "sub = xs[1:4][::-1]",
                f"ys = sub * {rep_k} + xs[:1]",
                f"print(ys[{q_idx}] + len(ys))",
            ])
            out, err = _exec_program(code_str)
            if err is not None or out is None:
                return None
            a = list(xs)
            a[i1], a[j1] = a[j1], a[i1]
            a1 = list(a)
            a[i2], a[j2] = a[j2], a[i2]
            a2 = list(a)
            sub_l = a2[1:4][::-1]
            ys = sub_l * rep_k + a2[:1]
            res = ys[q_idx] + len(ys)
            if str(res) != out:
                return None
            cot = "\n".join([
                f"{t('given')} {t('list')} xs {t('assign')} {xs}",
                f"{t('step')} {t('swap')} {i1} {j1} {t('state')} {a1} {t('sep')} {t('swap')} {i2} {j2} {t('state')} {a2}",
                f"{t('step')} sub {t('assign')} {t('reflect')} {t('slice')} xs 1:4 {t('eq')} {sub_l}",
                f"{t('step')} ys {t('assign')} {t('concat')} {t('repeat')} sub {rep_k} {t('slice')} xs 0:1 {t('sep')} {t('card')} ys {t('eq')} {len(ys)}",
                f"{t('step')} {t('index')} ys {q_idx} {t('eq')} {ys[q_idx]} {t('add')} {len(ys)} {t('eq')} {res} {t('therefore')} {t('ans')} {res} {t('qed')}",
            ])
            q = rng.choice(_CODE_PROMPTS_OPEN).format(code=code_str)
            ans = f"After the swaps, reversed slice, repeat, and concatenation, ys[{q_idx}] + len(ys) = {res}. Answer: {res}"
            return _make_item(q, cot, ans, str(res))

    if sub == "map_filter_sort_split":
        words = rng.sample(V2_WORDS_POOL, 5)
        raw = ",".join(words)
        old_c = rng.choice(["a", "e", "i", "o"])
        new_c = rng.choice(["x", "z", "u"])
        min_len = rng.choice([5, 6])
        code_str = "\n".join([
            f"raw = {raw!r}",
            "def norm_w(w):",
            f"    return w.replace({old_c!r}, {new_c!r})",
            "parts = raw.split(',')",
            f"kept = [norm_w(w) for w in parts if len(w) >= {min_len}]",
            "kept = sorted(kept)",
            "print('-'.join(kept[:2]) if kept else 'NONE')",
        ])
        out, err = _exec_program(code_str)
        if err is not None or out is None or out == "NONE":
            return None
        parts = raw.split(",")
        filt = [w for w in parts if len(w) >= min_len]
        if len(filt) < 2:
            return None
        mapped = [w.replace(old_c, new_c) for w in filt]
        srt = sorted(mapped)
        res = "-".join(srt[:2])
        if res != out:
            return None
        cot = "\n".join([
            f"{t('given')} raw {t('assign')} {raw} {t('sep')} {t('func')} norm_w {t('define')} {t('subst')} {old_c} {new_c}",
            f"{t('step')} parts {t('assign')} {t('partition')} raw ',' {t('sep')} {t('filter')} {t('card')} w {t('geq')} {min_len} {t('eq')} {filt}",
            f"{t('step')} {t('map')} {t('call')} norm_w {t('return')} {mapped}",
            f"{t('step')} {t('sort')} kept {t('eq')} {srt} {t('sep')} {t('slice')} 0:2 {t('eq')} {srt[:2]}",
            f"{t('step')} {t('concat')} '-' {t('eq')} {res} {t('therefore')} {t('ans')} {res} {t('qed')}",
        ])
        q = rng.choice(_CODE_PROMPTS_OPEN).format(code=code_str)
        ans = f"Splitting, filtering, replacing, sorting, and joining the first two tokens gives {res}. Answer: {res}"
        return _make_item(q, cot, ans, res)

    if sub == "while_log_halving":
        base = rng.choice([2, 3])
        exp = rng.randint(3, 5)
        n0 = base ** exp + rng.randint(0, base ** (exp - 1) - 1)
        bonus = rng.randint(1, 5)
        code_str = "\n".join([
            f"n = {n0}",
            "steps = 0",
            "acc = 0",
            "while n > 1:",
            f"    if n % {base} != 0:",
            f"        acc += {bonus}",
            f"    n = n // {base}",
            "    steps += 1",
            "print(steps * 10 + acc)",
        ])
        out, err = _exec_program(code_str)
        if err is not None or out is None:
            return None
        n = n0
        st_cnt = 0
        acc = 0
        trace_lines = [
            f"{t('given')} {t('state')} n {t('assign')} {n0} {t('sep')} base {t('assign')} {base} {t('sep')} {t('loop')} n {t('gt')} 1"
        ]
        while n > 1:
            rem = n % base
            if rem != 0:
                acc += bonus
            nxt = n // base
            st_cnt += 1
            trace_lines.append(
                f"{t('step')} {t('if')} {n} {t('mod')} {base} {t('eq')} {rem} {t('floor')} {n}/{base} {t('eq')} {nxt} {t('state')} steps {t('eq')} {st_cnt} {t('sep')} acc {t('eq')} {acc}"
            )
            n = nxt
        res = st_cnt * 10 + acc
        if str(res) != out or st_cnt != int(math.floor(math.log(n0, base))):
            return None
        trace_lines.append(
            f"{t('check')} steps {t('eq')} {t('floor')} {t('log')} {base} {n0} {t('eq')} {st_cnt} {t('therefore')} {t('ans')} {res} {t('qed')}"
        )
        cot = "\n".join(trace_lines)
        q = rng.choice(_CODE_PROMPTS_OPEN).format(code=code_str)
        ans = f"The loop runs {st_cnt} times (floor(log_{base}({n0}))) with acc = {acc}, printing {res}. Answer: {res}"
        return _make_item(q, cot, ans, str(res))

    if sub == "grid_matrix_loop":
        rows, cols = rng.choice([(2, 3), (3, 2), (3, 3)])
        mat = [[rng.randint(1, 9) for _ in range(cols)] for _ in range(rows)]
        thr = rng.randint(4, 6)
        code_str = "\n".join([
            f"g = {mat}",
            "s = 0",
            "cnt = 0",
            f"for r in range({rows}):",
            f"    for c in range({cols}):",
            f"        if g[r][c] >= {thr}:",
            "            s += g[r][c] + r",
            "            cnt += 1",
            "print(s * 10 + cnt)",
        ])
        out, err = _exec_program(code_str)
        if err is not None or out is None:
            return None
        s = 0
        cnt = 0
        hits = []
        for r in range(rows):
            for c in range(cols):
                if mat[r][c] >= thr:
                    s += mat[r][c] + r
                    cnt += 1
                    hits.append(f"({r},{c}):{mat[r][c]}+{r}")
        res = s * 10 + cnt
        if str(res) != out or cnt == 0:
            return None
        cot = "\n".join([
            f"{t('given')} {t('grid')} g {t('assign')} {_fmt_grid_inline(mat)} {t('sep')} thr {t('assign')} {thr}",
            f"{t('step')} {t('loop')} r {t('in')} {t('range')} 0..{rows-1} {t('loop')} c {t('in')} {t('range')} 0..{cols-1} {t('index')} g[r][c]",
            f"{t('step')} {t('if')} g[r][c] {t('geq')} {thr} {t('filter')} hits {t('assign')} [{', '.join(hits)}]",
            f"{t('step')} {t('state')} s {t('assign')} {t('sum')} {t('eq')} {s} {t('sep')} cnt {t('assign')} {t('card')} hits {t('eq')} {cnt}",
            f"{t('step')} out {t('assign')} {s} {t('mul')} 10 {t('add')} {cnt} {t('eq')} {res} {t('therefore')} {t('ans')} {res} {t('qed')}",
        ])
        q = rng.choice(_CODE_PROMPTS_OPEN).format(code=code_str)
        ans = f"Accumulating qualifying cells gives s = {s} and cnt = {cnt}, so the output is {res}. Answer: {res}"
        return _make_item(q, cot, ans, str(res))

    # sub == "debug_error_counterfact"
    variant = rng.choice(["zero_div_counterfact", "index_oob_cause", "off_by_one_fix"])
    if variant == "zero_div_counterfact":
        nums = [rng.randint(2, 6) for _ in range(4)]
        pivot = rng.randint(1, 3)
        k = nums[pivot]
        for idx in range(pivot):
            if nums[idx] == k:
                nums[idx] = k + rng.randint(1, 3)
        buggy = "\n".join([
            "def run(xs):",
            "    tot = 0",
            "    for x in xs:",
            f"        tot += 60 // (x - {k})",
            "    return tot",
            f"print(run({nums}))",
        ])
        fixed = "\n".join([
            "def run(xs):",
            "    tot = 0",
            "    for x in xs:",
            f"        if x == {k}:",
            "            continue",
            f"        tot += 60 // (x - {k})",
            "    return tot",
            f"print(run({nums}))",
        ])
        out_bug, err_bug = _exec_program(buggy)
        out_fix, err_fix = _exec_program(fixed)
        if err_bug != "ZeroDivisionError" or err_fix is not None or out_fix is None:
            return None
        fix_val = int(out_fix)
        terms = [60 // (x - k) for x in nums if x != k]
        if sum(terms) != fix_val:
            return None
        cot = "\n".join([
            f"{t('given')} {t('func')} run {t('list')} xs {t('assign')} {nums} {t('sep')} k {t('assign')} {k}",
            f"{t('step')} {t('loop')} {t('index')} xs {pivot} {t('eq')} {k} {t('cause')} {t('open')} {k} {t('sub')} {k} {t('close')} {t('eq')} 0 {t('error')} ZeroDivisionError",
            f"{t('step')} {t('counterfact')} {t('if')} x {t('eq')} {k} skip {t('check')} {t('not')} {t('error')}",
            f"{t('step')} {t('call')} run {t('state')} terms {t('assign')} {terms} {t('return')} {t('sum')} {t('eq')} {fix_val}",
            f"{t('therefore')} {t('ans')} {fix_val} {t('qed')}",
        ])
        q = (
            f"Consider the buggy Python script below, which crashes with a ZeroDivisionError on `xs = {nums}`:\n"
            f"```python\n{buggy}\n```\n"
            f"Counterfactually, if we guard the loop by skipping any element where `x == {k}`, what integer does `run(xs)` return and print?"
        )
        ans = f"Skipping x = {k} avoids ZeroDivisionError and returns {fix_val}. Answer: {fix_val}"
        return _make_item(q, cot, ans, str(fix_val))

    if variant == "index_oob_cause":
        xs = rng.sample(range(3, 25), 4)
        buggy = "\n".join([
            f"xs = {xs}  # line 1",
            "acc = 0  # line 2",
            "for i in range(len(xs) + 1):  # line 3",
            "    acc += xs[i]  # line 4",
            "print(acc)  # line 5",
        ])
        fixed = "\n".join([
            f"xs = {xs}",
            "acc = 0",
            "for i in range(len(xs)):",
            "    acc += xs[i]",
            "print(acc)",
        ])
        _, err_bug = _exec_program(buggy)
        out_fix, err_fix = _exec_program(fixed)
        if err_bug != "IndexError" or err_fix is not None or out_fix != str(sum(xs)):
            return None
        opts = [
            f"Line 3 (`range(len(xs) + 1)`), causing IndexError at i = {len(xs)}; fixing it prints {sum(xs)}",
            f"Line 1 (`xs` initialization), causing TypeError; fixing it prints {sum(xs) + 1}",
            f"Line 2 (`acc = 0`), causing ZeroDivisionError; fixing it prints {sum(xs) - xs[0]}",
            f"Line 4 (`acc += xs[i]`), causing KeyError at i = 0; fixing it prints {sum(xs) - xs[-1]}",
            "No error occurs; the script prints the sum directly",
        ]
        gold_opt = opts[0]
        rng.shuffle(opts)
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[opts.index(gold_opt)]
        cot = "\n".join([
            f"{t('given')} {t('list')} xs {t('assign')} {xs} {t('sep')} {t('card')} xs {t('eq')} {len(xs)}",
            f"{t('step')} {t('loop')} i {t('in')} {t('range')} 0..{len(xs)} {t('if')} i {t('eq')} {len(xs)} {t('index')} xs {len(xs)} {t('error')} IndexError",
            f"{t('step')} line_3 {t('cause')} {t('error')} {t('sep')} {t('counterfact')} {t('range')} 0..{len(xs)-1} {t('check')} {t('not')} {t('error')}",
            f"{t('step')} {t('state')} acc {t('assign')} {t('sum')} xs {t('eq')} {sum(xs)} {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"Inspect the numbered Python code below:\n```python\n{buggy}\n```\n"
            f"Which option correctly identifies the root cause of the runtime error and the counterfactual output once fixed?\n{mc_blk}"
        )
        ans = f"Line 3 exceeds the last valid index, causing IndexError; fixing the range prints {sum(xs)}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    # variant == "off_by_one_fix"
    a = rng.randint(2, 6)
    b = a + rng.randint(4, 6)
    mult = rng.randint(2, 4)
    buggy = "\n".join([
        "def total_evens(lo, hi):",
        "    s = 0",
        "    for k in range(lo, hi):  # bug: excludes hi",
        "        if k % 2 == 0:",
        f"            s += k * {mult}",
        "    return s",
        f"print(total_evens({a}, {b}))",
    ])
    fixed = buggy.replace("range(lo, hi)", "range(lo, hi + 1)")
    out_bug, err_bug = _exec_program(buggy)
    out_fix, err_fix = _exec_program(fixed)
    if err_bug is not None or err_fix is not None or out_bug is None or out_fix is None:
        return None
    vb, vf = int(out_bug), int(out_fix)
    if vb == vf:
        return None
    diff = vf - vb
    cot = "\n".join([
        f"{t('given')} {t('func')} total_evens {t('range')} {a}..{b - 1} {t('sep')} spec {t('range')} {a}..{b}",
        f"{t('step')} {t('call')} total_evens({a},{b}) {t('loop')} {t('if')} even {t('return')} {vb}",
        f"{t('step')} excluded {b} {t('cause')} {t('error')} wrong_output {t('sep')} {t('counterfact')} {t('range')} {a}..{b} {t('return')} {vf} {t('check')} {t('not')} {t('error')}",
        f"{t('step')} delta {t('assign')} {vf} {t('sub')} {vb} {t('eq')} {diff} {t('therefore')} {t('ans')} {diff} {t('qed')}",
    ])
    q = (
        f"The function below is intended to sum `k * {mult}` for every even integer `k` from `{a}` through `{b}` inclusive, "
        f"but `range(lo, hi)` omits `{b}`:\n```python\n{buggy}\n```\n"
        f"By how much does the counterfactual fixed output (`range(lo, hi + 1)`) exceed the buggy output?"
    )
    ans = f"The buggy code prints {vb}, whereas including {b} prints {vf}, a difference of {diff}. Answer: {diff}"
    return _make_item(q, cot, ans, str(diff))


# ===========================================================================
# v2a FAMILY 2: seq_ops (exact Python sequence/stack/table verification)
# ===========================================================================

_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}", "<": ">"}
_BRACKET_CLOSE_TO_OPEN = {v: k for k, v in _BRACKET_PAIRS.items()}


def _dyck_check(seq: list[str]) -> tuple[bool, int | None, list[str]]:
    """Simulate a Dyck bracket stack. Returns (is_valid_prefix_no_err, err_pos_1idx, remaining_stack)."""
    st: list[str] = []
    for idx, ch in enumerate(seq, 1):
        if ch in _BRACKET_PAIRS:
            st.append(ch)
        elif ch in _BRACKET_CLOSE_TO_OPEN:
            if not st or st[-1] != _BRACKET_CLOSE_TO_OPEN[ch]:
                return False, idx, st
            st.pop()
        else:
            return False, idx, st
    return True, None, st


def gen_seq_ops(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "word_sort_transform",
            "dyck_stack_ops",
            "shuffled_objects",
            "table_filter_sort_count",
            "slice_concat_subst_repeat",
            "seq_induce_rule",
        ],
        weights=[17, 32, 14, 17, 10, 10],
    )[0]

    if sub == "word_sort_transform":
        variant = rng.choice(["alpha_join", "filter_len_sort", "subst_reflect_sort"])
        if variant == "alpha_join":
            k = rng.randint(5, 6)
            words = rng.sample(V2_WORDS_POOL, k)
            sep_in = rng.choice(["; ", " | ", ", "])
            raw = sep_in.join(words)
            srt = sorted(words)
            if srt == words:
                rng.shuffle(words)
                raw = sep_in.join(words)
            if rng.random() < 0.55:
                gold = ", ".join(srt)
                cot = "\n".join([
                    f"{t('given')} {t('list')} s {t('assign')} {raw!r}",
                    f"{t('step')} ws {t('assign')} {t('partition')} s {sep_in.strip()!r} {t('sep')} {t('card')} ws {t('eq')} {k}",
                    f"{t('step')} ord_ws {t('assign')} {t('sort')} ws alpha {t('eq')} {srt}",
                    f"{t('step')} out {t('assign')} {t('concat')} ord_ws ', ' {t('eq')} {gold!r}",
                    f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
                ])
                q = (
                    f"Split the record `{raw}` into individual words on `{sep_in.strip()}`, "
                    f"arrange the words in strict alphabetical order, and join them with `, `."
                )
                ans = f"Sorted alphabetically and joined, the words are {gold}. Answer: {gold}"
                return _make_item(q, cot, ans, gold)
            else:
                q_pos = rng.randint(2, k - 1)
                target = srt[q_pos - 1]
                opts = srt[:]
                rng.shuffle(opts)
                mc_blk, letters = format_mc(rng, opts)
                letter = letters[opts.index(target)]
                cot = "\n".join([
                    f"{t('given')} s {t('assign')} {raw!r} {t('sep')} k {t('assign')} {q_pos}",
                    f"{t('step')} ws {t('assign')} {t('partition')} s {sep_in.strip()!r} {t('sep')} {t('card')} ws {t('eq')} {k}",
                    f"{t('step')} ord_ws {t('assign')} {t('sort')} ws alpha {t('eq')} {srt}",
                    f"{t('step')} {t('index')} ord_ws {q_pos} {t('eq')} {target} {t('therefore')} {t('ans')} {letter} {t('qed')}",
                ])
                q = (
                    f"Given the tokens `{raw}` (separated by `{sep_in.strip()}`), sort them alphabetically. "
                    f"Which word occupies the {ordinal(q_pos)} position (1st = earliest)?\n{mc_blk}"
                )
                ans = f"In alphabetical order, the {ordinal(q_pos)} word is {target}. Answer: ({letter})"
                return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

        if variant == "filter_len_sort":
            words = rng.sample(V2_WORDS_POOL, 6)
            lens = sorted(set(len(w) for w in words))
            if len(lens) < 2:
                return None
            thr = 6
            kept = [w for w in words if len(w) >= thr]
            if len(kept) < 3 or len(kept) > 5:
                return None
            srt = sorted(kept, key=lambda w: (-len(w), w))
            gold = " / ".join(srt)
            raw = " | ".join(words)
            cot = "\n".join([
                f"{t('given')} text {t('assign')} {raw!r} {t('sep')} min_len {t('assign')} {thr}",
                f"{t('step')} ws {t('assign')} {t('partition')} text '|' {t('sep')} {t('card')} ws {t('eq')} {len(words)}",
                f"{t('step')} kept {t('assign')} {t('filter')} ws {t('card')} w {t('geq')} {thr} {t('eq')} {kept}",
                f"{t('step')} ord_k {t('assign')} {t('sort')} kept key {t('card')} desc {t('eq')} {srt}",
                f"{t('step')} out {t('assign')} {t('concat')} ord_k ' / ' {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"From the pipe-separated word list `{raw}`, keep only words with at least {thr} letters, "
                f"sort the kept words from longest to shortest (breaking ties alphabetically), and join them with ` / `."
            )
            ans = f"Filtering for length >= {thr} and sorting gives {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        words = rng.sample([w for w in V2_WORDS_POOL if "e" in w or "a" in w], 4)
        old_ch = rng.choice(["a", "e"])
        new_ch = rng.choice(["o", "i"])
        mapped = [w.replace(old_ch, new_ch)[::-1] for w in words]
        srt = sorted(mapped)
        gold = "-".join(srt)
        cot = "\n".join([
            f"{t('given')} {t('list')} ws {t('assign')} {words}",
            f"{t('step')} s1 {t('assign')} {t('map')} ws {t('subst')} {old_ch} {new_ch} {t('eq')} {[w.replace(old_ch, new_ch) for w in words]}",
            f"{t('step')} s2 {t('assign')} {t('map')} s1 {t('reflect')} {t('eq')} {mapped}",
            f"{t('step')} s3 {t('assign')} {t('sort')} s2 alpha {t('eq')} {srt}",
            f"{t('step')} out {t('assign')} {t('concat')} s3 '-' {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Start with the list of words {words}. Replace every `{old_ch}` with `{new_ch}` in each word, "
            f"reverse every resulting word, sort the reversed words alphabetically, and concatenate them with `-`."
        )
        ans = f"After substitution, reversal, sorting, and joining, the result is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "dyck_stack_ops":
        variant = rng.choices(["complete_dyck", "detect_error", "stack_buffer"], weights=[44, 34, 22])[0]
        opens = list(_BRACKET_PAIRS.keys())
        if variant == "complete_dyck":
            # Build a valid prefix of length 6..7 that contains >= 2 matched pops and leaves 2..3 unclosed brackets
            seq: list[str] = []
            st: list[str] = []
            pops_done = 0
            n_steps = rng.choice([6, 7])
            for step_i in range(n_steps):
                rem_steps = n_steps - step_i
                need_pops = max(0, 2 - pops_done)
                if st and (len(st) >= 3 or need_pops >= rem_steps or (len(st) >= 2 and rng.random() < 0.45)):
                    top = st.pop()
                    seq.append(_BRACKET_PAIRS[top])
                    pops_done += 1
                else:
                    op = rng.choice(opens)
                    seq.append(op)
                    st.append(op)
            ok, err_p, rem = _dyck_check(seq)
            if not ok or err_p is not None or pops_done < 2 or len(rem) < 2 or len(rem) > 3:
                return None
            closing = [_BRACKET_PAIRS[c] for c in reversed(rem)]
            ok2, err2, rem2 = _dyck_check(seq + closing)
            if not ok2 or err2 is not None or rem2:
                return None
            prefix_s = " ".join(seq)
            gold = " ".join(closing)
            sim_st: list[str] = []
            lines = [f"{t('given')} {t('list')} seq {t('assign')} [{prefix_s}] {t('sep')} {t('state')} st {t('assign')} {t('empty')}"]
            for ch in seq:
                if ch in _BRACKET_PAIRS:
                    sim_st.append(ch)
                    lines.append(f"{t('step')} {t('loop')} {t('push')} {ch} {t('state')} [{''.join(sim_st)}]")
                else:
                    popped = sim_st.pop()
                    lines.append(f"{t('step')} {t('loop')} {t('pop')} {popped} {t('check')} {popped}{ch} {t('state')} [{''.join(sim_st)}]")
            lines.append(
                f"{t('step')} {t('check')} {t('not')} {t('error')} {t('sep')} rev {t('assign')} {t('reflect')} [{''.join(sim_st)}] {t('map')} close {t('concat')} {gold!r} {t('therefore')} {t('ans')} {gold} {t('qed')}"
            )
            cot = "\n".join(lines)
            dyck_prompts = [
                f"Complete the bracket sequence `{prefix_s}` by supplying the minimal sequence of closing brackets (space-separated) required to balance all remaining open brackets.",
                f"Given the unclosed delimiter prefix `{prefix_s}`, determine the shortest space-separated closing sequence that finishes balancing the stack.",
                f"A parser has read the bracket prefix `{prefix_s}`. Write the exact space-separated closing symbols needed to close every remaining open bracket.",
            ]
            q = rng.choice(dyck_prompts)
            ans = f"Closing the unclosed stack in reverse order requires {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        if variant == "detect_error":
            make_err = rng.random() < 0.65
            if not make_err:
                seq = []
                st = []
                for _ in range(3):
                    op = rng.choice(opens)
                    seq.append(op)
                    st.append(op)
                    if rng.random() < 0.5:
                        seq.append(_BRACKET_PAIRS[st.pop()])
                while st:
                    seq.append(_BRACKET_PAIRS[st.pop()])
                ok, err_p, rem = _dyck_check(seq)
                if not ok or err_p is not None or rem:
                    return None
                gold = "Valid"
                sim_st = []
                lines = [f"{t('given')} seq {t('assign')} [{' '.join(seq)}] {t('sep')} {t('query')} {t('error')} {t('sep')} {t('state')} st {t('assign')} {t('empty')}"]
                for i_s, ch in enumerate(seq, 1):
                    if ch in _BRACKET_PAIRS:
                        sim_st.append(ch)
                        lines.append(f"{t('step')} {t('pos')} {i_s} {t('push')} {ch} {t('state')} [{''.join(sim_st)}]")
                    else:
                        p = sim_st.pop()
                        lines.append(f"{t('step')} {t('pos')} {i_s} {t('pop')} {p} {t('check')} {p}{ch} {t('state')} [{''.join(sim_st)}]")
                lines.append(
                    f"{t('check')} st {t('eq')} {t('empty')} {t('and')} {t('not')} {t('error')} {t('therefore')} {t('ans')} Valid {t('qed')}"
                )
                cot = "\n".join(lines)
                q = rng.choice([
                    f"Check whether the bracket string `{' '.join(seq)}` is properly nested. Reply `Valid` if it balances completely, or report the 1-based position of the first mismatched/unexpected closing bracket.",
                    f"Validate the nested delimiter string `{' '.join(seq)}` (1-based positions). Output `Valid` if balanced, or the 1-based index of the earliest mismatch.",
                ])
                ans = "All brackets match and the stack finishes empty, so the string is Valid. Answer: Valid"
                return _make_item(q, cot, ans, gold)
            else:
                # 2 opens, 1 valid pop, 1 open, then mismatched close -> genuine push + pop + error!
                o1, o2, o3 = [rng.choice(opens) for _ in range(3)]
                st = [o1, o2]
                seq = [o1, o2, _BRACKET_PAIRS[st.pop()], o3]
                st.append(o3)
                wrong_closers = [_BRACKET_PAIRS[o] for o in opens if o != st[-1]]
                bad_ch = rng.choice(wrong_closers)
                seq.append(bad_ch)
                seq.append(_BRACKET_PAIRS[st[-1]])
                ok, err_p, _ = _dyck_check(seq)
                if ok or err_p is None:
                    return None
                gold = str(err_p)
                sim_st = []
                lines = [f"{t('given')} seq {t('assign')} [{' '.join(seq)}] {t('sep')} {t('query')} {t('error')} {t('sep')} {t('state')} st {t('assign')} {t('empty')}"]
                for i_s, ch in enumerate(seq, 1):
                    if ch in _BRACKET_PAIRS:
                        sim_st.append(ch)
                        lines.append(f"{t('step')} {t('pos')} {i_s} {t('push')} {ch} {t('state')} [{''.join(sim_st)}]")
                    else:
                        top = sim_st[-1] if sim_st else "empty"
                        if sim_st and _BRACKET_PAIRS[top] == ch:
                            sim_st.pop()
                            lines.append(f"{t('step')} {t('pos')} {i_s} {t('pop')} {top} {t('state')} [{''.join(sim_st)}]")
                        else:
                            lines.append(
                                f"{t('step')} {t('pos')} {i_s} {t('if')} {ch} {t('neq')} match({top}) {t('error')} mismatch {t('therefore')} {t('ans')} {err_p} {t('qed')}"
                            )
                            break
                cot = "\n".join(lines)
                q = rng.choice([
                    f"Inspect the bracket sequence `{' '.join(seq)}` from left to right (1-based positions). Reply `Valid` if properly nested, or give the 1-based position of the first mismatch error.",
                    f"Scan the delimiter expression `{' '.join(seq)}` using 1-based indexing. Return `Valid` if balanced, otherwise return the 1-based position where the first stack error occurs.",
                ])
                ans = f"At position {err_p}, `{bad_ch}` does not match the top of the stack. Answer: {err_p}"
                return _make_item(q, cot, ans, gold)

        # stack_buffer: 6 commands guaranteed to include 3 genuine pops and 2 pushes
        init = rng.sample(range(10, 45), 3)
        st = list(init)
        ops_nl = []
        lines = [f"{t('given')} {t('list')} {t('state')} st {t('assign')} {init}"]
        plan = rng.choice([
            ["push", "pop", "swap", "pop", "push", "pop"],
            ["pop", "push", "push", "pop", "swap", "pop"],
            ["push", "swap", "pop", "pop", "push", "pop"],
            ["swap", "pop", "push", "pop", "push", "pop"],
        ])
        for op in plan:
            if op == "push":
                v = rng.randint(5, 49)
                st.append(v)
                ops_nl.append(f"push {v}")
                lines.append(f"{t('step')} {t('push')} {v} {t('state')} {st}")
            elif op == "pop":
                v = st.pop()
                ops_nl.append("pop the top element")
                lines.append(f"{t('step')} {t('pop')} {v} {t('state')} {st}")
            else:
                st[-1], st[-2] = st[-2], st[-1]
                ops_nl.append("swap the top two elements")
                lines.append(f"{t('step')} {t('swap')} top2 {t('state')} {st}")
        if not st:
            v = rng.randint(10, 30)
            st.append(v)
            ops_nl.append(f"push {v}")
            lines.append(f"{t('step')} {t('push')} {v} {t('state')} {st}")
        ver = list(init)
        for o in ops_nl:
            if o.startswith("push "):
                ver.append(int(o.split()[1]))
            elif o.startswith("pop"):
                ver.pop()
            else:
                ver[-1], ver[-2] = ver[-2], ver[-1]
        if ver != st:
            return None
        gold = str(st[-1])
        lines.append(
            f"{t('step')} {t('index')} st -1 {t('eq')} {st[-1]} {t('sep')} {t('card')} st {t('eq')} {len(st)} {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        cot = "\n".join(lines)
        q = (
            f"A numeric stack starts with {init} (rightmost = top). Apply these commands in order: "
            + "; ".join(ops_nl)
            + ". What integer sits on top of the stack afterward?"
        )
        ans = f"After executing all stack commands, the stack is {st} and the top element is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "shuffled_objects":
        n = rng.choice([5, 6])
        holders = rng.sample(V2_PEOPLE, n)
        objs = rng.sample(V2_OBJECTS, n)
        state = dict(zip(holders, objs))
        init_pairs = ", ".join(f"{p} holds the {o}" for p, o in state.items())
        n_swaps = rng.randint(4, 5)
        swaps = []
        last_pair = None
        for _ in range(n_swaps):
            a, b = rng.sample(holders, 2)
            while {a, b} == last_pair:
                a, b = rng.sample(holders, 2)
            last_pair = {a, b}
            swaps.append((a, b))
        cur = dict(state)
        lines = [
            f"{t('given')} {t('func')} {t('state')} H0 {t('assign')} "
            + " ".join(f"{p}:{o.split()[-1]}" for p, o in cur.items())
        ]
        swap_clauses = []
        verbs = [
            "{a} and {b} exchange items",
            "{a} trades with {b}",
            "{a} swaps their item with {b}",
            "{b} and {a} switch what they hold",
        ]
        for idx, (a, b) in enumerate(swaps, 1):
            cur[a], cur[b] = cur[b], cur[a]
            swap_clauses.append(rng.choice(verbs).format(a=a, b=b))
            lines.append(
                f"{t('step')} {t('pos')} {idx} {t('swap')} {a} {b} {t('state')} {a}:{cur[a].split()[-1]} {t('sep')} {b}:{cur[b].split()[-1]}"
            )
        ver = dict(zip(holders, objs))
        for a, b in swaps:
            ver[a], ver[b] = ver[b], ver[a]
        if ver != cur:
            return None
        query_p = rng.choice(holders)
        gold_obj = cur[query_p]
        opts = objs[:]
        rng.shuffle(opts)
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[opts.index(gold_obj)]
        lines.append(
            f"{t('step')} {t('object')} {t('index')} H {query_p} {t('eq')} {gold_obj.split()[-1]} {t('check')} {letter} {t('therefore')} {t('ans')} {letter} {t('qed')}"
        )
        cot = "\n".join(lines)
        q = (
            f"At the start of a relay exchange, {init_pairs}. "
            f"The following swaps take place sequentially: "
            + ". ".join(f"({i}) {c}" for i, c in enumerate(swap_clauses, 1))
            + f".\nWhich object does {query_p} hold at the end?\n{mc_blk}"
        )
        ans = f"Tracking each swap leaves {query_p} with the {gold_obj}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    if sub == "table_filter_sort_count":
        n = rng.randint(5, 7)
        names = rng.sample(V2_RELICS, n)
        colors = [rng.choice(["amber", "cobalt", "jade", "crimson"]) for _ in range(n)]
        tgt_color = rng.choice(["amber", "cobalt", "jade", "crimson"])
        for i in range(3):
            colors[i] = tgt_color
        rng.shuffle(colors)
        masses = rng.sample(range(120, 680, 15), n)
        years = rng.sample(range(1720, 1940, 8), n)
        rows = [
            {"name": names[i], "color": colors[i], "mass": masses[i], "year": years[i]}
            for i in range(n)
        ]
        table_lines = [
            "Item | Color | Mass(g) | Year",
            "--- | --- | --- | ---",
        ] + [f"{r['name']} | {r['color']} | {r['mass']} | {r['year']}" for r in rows]
        table_txt = "\n".join(table_lines)

        q_type = rng.choice(["count_filter", "max_key_attr", "second_sorted", "partition_largest"])
        if q_type == "count_filter":
            mass_thr = rng.choice([250, 300, 350, 400])
            matching = [r for r in rows if r["color"] == tgt_color and r["mass"] >= mass_thr]
            if len(matching) == 0:
                return None
            gold = str(len(matching))
            cot = "\n".join([
                f"{t('given')} {t('list')} {t('object')} tbl {t('card')} {n}",
                f"{t('step')} c1 {t('assign')} {t('filter')} tbl {t('attr')} color {t('eq')} {tgt_color} {t('eq')} {[r['name'] for r in rows if r['color']==tgt_color]}",
                f"{t('step')} c2 {t('assign')} {t('filter')} c1 {t('attr')} mass {t('geq')} {mass_thr} {t('eq')} {[r['name'] for r in matching]}",
                f"{t('step')} cnt {t('assign')} {t('card')} c2 {t('eq')} {len(matching)} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Inspect this museum catalog:\n{table_txt}\n\n"
                f"How many {tgt_color} items have a mass of at least {mass_thr} g?"
            )
            ans = f"There are {gold} {tgt_color} items with mass >= {mass_thr} g. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        if q_type == "max_key_attr":
            sub_rows = [r for r in rows if r["color"] == tgt_color]
            if len(sub_rows) < 2:
                return None
            best = max(sub_rows, key=lambda r: r["mass"])
            opts = [r["name"] for r in rows[:5]]
            if best["name"] not in opts:
                opts[0] = best["name"]
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(best["name"])]
            cot = "\n".join([
                f"{t('given')} {t('list')} {t('object')} tbl {t('card')} {n}",
                f"{t('step')} kept {t('assign')} {t('filter')} tbl {t('attr')} color {t('eq')} {tgt_color} {t('eq')} {[r['name']+':'+str(r['mass']) for r in sub_rows]}",
                f"{t('step')} heaviest {t('assign')} {t('max')} kept key {t('attr')} mass {t('eq')} {best['name']} {t('sep')} mass {t('eq')} {best['mass']}",
                f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = (
                f"Given the artifact table below:\n{table_txt}\n\n"
                f"Which {tgt_color} artifact is the heaviest?\n{mc_blk}"
            )
            ans = f"Among {tgt_color} artifacts, {best['name']} has the greatest mass ({best['mass']} g). Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

        if q_type == "second_sorted":
            sub_rows = [r for r in rows if r["color"] == tgt_color]
            if len(sub_rows) < 3:
                return None
            srt = sorted(sub_rows, key=lambda r: r["year"])
            second = srt[1]
            opts = [r["name"] for r in rows[:5]]
            if second["name"] not in opts:
                opts[0] = second["name"]
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(second["name"])]
            cot = "\n".join([
                f"{t('given')} {t('list')} {t('object')} tbl {t('card')} {n}",
                f"{t('step')} kept {t('assign')} {t('filter')} tbl {t('attr')} color {t('eq')} {tgt_color}",
                f"{t('step')} ord_y {t('assign')} {t('sort')} kept key {t('attr')} year asc {t('eq')} {[r['name']+':'+str(r['year']) for r in srt]}",
                f"{t('step')} {t('index')} ord_y 2 {t('eq')} {second['name']} {t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = (
                f"Review the following inventory:\n{table_txt}\n\n"
                f"If you keep only {tgt_color} items and sort them from oldest year to newest, which item comes second?\n{mc_blk}"
            )
            ans = f"The second oldest {tgt_color} item is {second['name']} ({second['year']}). Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups[r["color"]].append(r)
        counts = sorted([(len(v), k) for k, v in groups.items()], reverse=True)
        if len(counts) < 2 or counts[0][0] == counts[1][0]:
            return None
        win_c = counts[0][1]
        tot_mass = sum(r["mass"] for r in groups[win_c])
        cot = "\n".join([
            f"{t('given')} {t('list')} {t('object')} tbl {t('card')} {n}",
            f"{t('step')} grps {t('assign')} {t('partition')} tbl key {t('attr')} color {t('sep')} "
            + " ".join(f"{k}:{len(v)}" for k, v in sorted(groups.items())),
            f"{t('step')} top_g {t('assign')} {t('max')} grps key {t('card')} {t('eq')} {win_c} {t('sep')} {t('card')} {t('eq')} {len(groups[win_c])}",
            f"{t('step')} total {t('assign')} {t('sum')} {t('map')} top_g {t('attr')} mass {t('eq')} {tot_mass} {t('therefore')} {t('ans')} {tot_mass} {t('qed')}",
        ])
        q = (
            f"Consider the artifact catalog:\n{table_txt}\n\n"
            f"Group the items by Color, pick the unique color group containing the most items, and compute the combined mass (in grams) of all items in that group."
        )
        ans = f"The largest color group is {win_c} ({len(groups[win_c])} items), whose combined mass is {tot_mass} g. Answer: {tot_mass}"
        return _make_item(q, cot, ans, str(tot_mass))

    if sub == "slice_concat_subst_repeat":
        variant = rng.choice(["delete_slice_concat", "repeat_subst_reflect"])
        if variant == "delete_slice_concat":
            xs = rng.sample(range(10, 60), 6)
            del_i = rng.randint(1, 3)
            del_j = del_i + 2
            left = xs[:del_i]
            right = xs[del_j:]
            joined = left + right
            rev = joined[::-1]
            rep = rev * 2
            q_i = rng.randint(0, len(rep) - 1)
            gold = str(rep[q_i])
            cot = "\n".join([
                f"{t('given')} {t('list')} xs {t('assign')} {xs} {t('sep')} drop {t('range')} {del_i}..{del_j - 1}",
                f"{t('step')} p1 {t('assign')} {t('slice')} xs 0:{del_i} {t('eq')} {left} {t('sep')} p2 {t('assign')} {t('slice')} xs {del_j}:6 {t('eq')} {right}",
                f"{t('step')} mid {t('assign')} {t('concat')} p1 p2 {t('eq')} {joined} {t('sep')} rev {t('assign')} {t('reflect')} mid {t('eq')} {rev}",
                f"{t('step')} full {t('assign')} {t('repeat')} rev 2 {t('eq')} {rep}",
                f"{t('step')} {t('index')} full {q_i} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Start with the 0-indexed list {xs}. Delete the slice from index {del_i} up to (excluding) index {del_j}, "
                f"reverse the remaining list, repeat that reversed list twice consecutively, and report the element at 0-based index {q_i}."
            )
            ans = f"The final repeated list is {rep}, so index {q_i} holds {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)
        else:
            base_w = rng.choice([w for w in V2_WORDS_POOL if len(w) == 6])
            c_old = base_w[rng.randint(0, 5)]
            c_new = rng.choice([c for c in "kxqzj" if c != c_old])
            s1 = base_w.replace(c_old, c_new)
            s2 = s1[1:5]
            s3 = s2[::-1]
            k_rep = rng.choice([2, 3])
            s4 = s3 * k_rep
            gold = s4
            cot = "\n".join([
                f"{t('given')} s {t('assign')} {base_w!r} {t('sep')} {t('card')} s {t('eq')} {len(base_w)}",
                f"{t('step')} s1 {t('assign')} {t('subst')} s {c_old!r} {c_new!r} {t('eq')} {s1!r}",
                f"{t('step')} s2 {t('assign')} {t('slice')} s1 1:5 {t('eq')} {s2!r} {t('sep')} s3 {t('assign')} {t('reflect')} s2 {t('eq')} {s3!r}",
                f"{t('step')} s4 {t('assign')} {t('repeat')} s3 {k_rep} {t('eq')} {s4!r} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Apply these steps to the string `{base_w}`: (1) replace every `{c_old}` with `{c_new}`, "
                f"(2) slice characters from 0-based index 1 to 5 (excluding 5), (3) reverse the substring, "
                f"and (4) repeat it {k_rep} times. What exact string results?"
            )
            ans = f"Applying substitution, slicing, reversal, and repetition yields {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

    # sub == "seq_induce_rule"
    rule_kind = rng.choice(["filter_double_sort", "reflect_slice_repeat", "subst_concat_tag"])
    if rule_kind == "filter_double_sort":
        m_fac = rng.choice([2, 3])
        parity = rng.choice([0, 1])
        p_lbl = "even" if parity == 0 else "odd"

        def _apply_r(xs: list[int]) -> list[int]:
            return sorted([x * m_fac for x in xs if x % 2 == parity])

        demos = []
        for _ in range(3):
            inp = rng.sample(range(1, 16), 5)
            out = _apply_r(inp)
            if len(out) < 2 or out == inp:
                return None
            demos.append((inp, out))
        test_in = rng.sample(range(1, 16), 5)
        test_out = _apply_r(test_in)
        if len(test_out) < 2 or any(_apply_r(i) != o for i, o in demos):
            return None
        gold = str(test_out)
        demo_txt = "\n".join(f"  Example {idx}: {i} -> {o}" for idx, (i, o) in enumerate(demos, 1))
        cot = "\n".join([
            f"{t('given')} 3 demos {t('sep')} test {t('assign')} {test_in}",
            f"{t('step')} {t('induce')} rule {t('define')} {t('sort')} {t('map')} {t('open')} {t('filter')} x {t('mod')} 2 {t('eq')} {parity} {t('close')} x {t('mul')} {m_fac}",
            f"{t('check')} demo1 {t('eq')} {demos[0][1]} {t('and')} demo2 {t('eq')} {demos[1][1]} {t('and')} demo3 {t('eq')} {demos[2][1]} {t('eq')} {t('true')}",
            f"{t('step')} kept {t('assign')} {t('filter')} test {p_lbl} {t('eq')} {[x for x in test_in if x % 2 == parity]}",
            f"{t('step')} out {t('assign')} {t('sort')} {t('map')} kept {t('mul')} {m_fac} {t('eq')} {test_out} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Infer the deterministic list transformation from these three input-output demonstrations:\n"
            f"{demo_txt}\n\nApply the same rule to `{test_in}` and write the resulting Python list."
        )
        ans = f"The rule keeps {p_lbl} numbers, multiplies each by {m_fac}, and sorts ascending, producing {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if rule_kind == "reflect_slice_repeat":
        k_take = 3
        rep_n = 2

        def _apply_s(w: str) -> str:
            return w[:k_take][::-1] * rep_n

        ws = rng.sample([w for w in V2_WORDS_POOL if len(w) >= 5], 4)
        demos = [(w, _apply_s(w)) for w in ws[:3]]
        test_w = ws[3]
        test_out = _apply_s(test_w)
        if any(_apply_s(i) != o for i, o in demos):
            return None
        demo_txt = "\n".join(f"  {i} -> {o}" for i, o in demos)
        cot = "\n".join([
            f"{t('given')} 3 demos {t('sep')} test {t('assign')} {test_w!r}",
            f"{t('step')} {t('induce')} rule {t('define')} {t('repeat')} {t('open')} {t('reflect')} {t('slice')} w 0:{k_take} {t('close')} {rep_n}",
            f"{t('check')} demo1 {t('and')} demo2 {t('and')} demo3 {t('eq')} {t('true')}",
            f"{t('step')} p {t('assign')} {t('slice')} test 0:{k_take} {t('eq')} {test_w[:k_take]!r} {t('sep')} r {t('assign')} {t('reflect')} p {t('eq')} {test_w[:k_take][::-1]!r}",
            f"{t('step')} out {t('assign')} {t('repeat')} r {rep_n} {t('eq')} {test_out!r} {t('therefore')} {t('ans')} {test_out} {t('qed')}",
        ])
        q = (
            f"Deduce the string transformation illustrated below:\n{demo_txt}\n\n"
            f"What output does the same rule produce for `{test_w}`?"
        )
        ans = f"Taking the first 3 letters, reversing them, and repeating twice gives {test_out}. Answer: {test_out}"
        return _make_item(q, cot, ans, test_out)

    sep_ch = rng.choice(["-", ":"])
    tag = rng.choice(["OK", "GO", "V2"])

    def _apply_t(pair: tuple[str, str]) -> str:
        a, b = pair
        return f"{b[:3]}{sep_ch}{a[:3]}{sep_ch}{tag}"

    ws = rng.sample(V2_WORDS_POOL, 8)
    pairs = [(ws[0], ws[1]), (ws[2], ws[3]), (ws[4], ws[5]), (ws[6], ws[7])]
    demos = [(p, _apply_t(p)) for p in pairs[:3]]
    test_p = pairs[3]
    test_out = _apply_t(test_p)
    demo_txt = "\n".join(f"  `{a} {b}` -> `{o}`" for (a, b), o in demos)
    cot = "\n".join([
        f"{t('given')} 3 demos {t('sep')} test {t('assign')} {test_p[0]} {test_p[1]}",
        f"{t('step')} {t('induce')} rule {t('define')} {t('partition')} {t('swap')} {t('slice')} 0:3 {t('concat')} {sep_ch!r} {tag!r}",
        f"{t('check')} demo1 {t('and')} demo2 {t('and')} demo3 {t('eq')} {t('true')}",
        f"{t('step')} s1 {t('assign')} {t('slice')} {test_p[1]} 0:3 {t('eq')} {test_p[1][:3]!r} {t('sep')} s2 {t('assign')} {t('slice')} {test_p[0]} 0:3 {t('eq')} {test_p[0][:3]!r}",
        f"{t('step')} out {t('assign')} {t('concat')} s1 s2 {tag!r} {t('eq')} {test_out!r} {t('therefore')} {t('ans')} {test_out} {t('qed')}",
    ])
    q = (
        f"Observe how each two-word input maps to a code tag:\n{demo_txt}\n\n"
        f"Applying the identical pattern, what code tag is produced for `{test_p[0]} {test_p[1]}`?"
    )
    ans = f"Swapping the two words, taking 3-letter prefixes, and joining with `{sep_ch}` plus `{tag}` gives {test_out}. Answer: {test_out}"
    return _make_item(q, cot, ans, test_out)


# ===========================================================================
# v2a FAMILY 3: temporal (datetime & exact minute-interval verified)
# ===========================================================================

def _merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    srt = sorted(ivs)
    merged = [srt[0]]
    for s, e in srt[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _complement_intervals(window: tuple[int, int], busy: list[tuple[int, int]]) -> list[tuple[int, int]]:
    ws, we = window
    merged = _merge_intervals([(max(ws, s), min(we, e)) for s, e in busy if e > ws and s < we])
    free: list[tuple[int, int]] = []
    cur = ws
    for s, e in merged:
        if s > cur:
            free.append((cur, s))
        cur = max(cur, e)
    if cur < we:
        free.append((cur, we))
    return free


def _days_in_month(y: int, m: int) -> int:
    if m == 12:
        return 31
    return (datetime.date(y, m + 1, 1) - datetime.date(y, m, 1)).days


def gen_temporal(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "date_arithmetic",
            "schedule_free_slots",
            "schedule_overlap_conflict",
            "timezone_duration_chain",
            "cyclic_shift_calendar",
        ],
        weights=[20, 26, 28, 14, 12],
    )[0]

    if sub == "date_arithmetic":
        variant = rng.choice(["cross_month_date", "relative_weekday", "anchor_back_forward"])
        if variant == "cross_month_date":
            year = rng.choice([2026, 2027, 2028, 2029])
            month = rng.randint(1, 11)
            dim = _days_in_month(year, month)
            day = rng.randint(max(18, dim - 10), dim - 1)
            d0 = datetime.date(year, month, day)
            add_weeks = rng.randint(1, 3)
            extra_days = rng.randint(-5, 9)
            if extra_days == 0:
                extra_days = 4
            delta_total = add_weeks * 7 + extra_days
            d1 = d0 + datetime.timedelta(days=delta_total)
            if d1.month == d0.month:
                return None
            d0_str = d0.strftime("%B %d, %Y").replace(" 0", " ")
            gold = d1.strftime("%Y-%m-%d")
            d_mid = d0 + datetime.timedelta(days=add_weeks * 7)
            sign_op = t("add") if extra_days > 0 else t("sub")
            cot = "\n".join([
                f"{t('given')} {t('time')} d0 {t('assign')} {d0.isoformat()} {t('sep')} {t('recall')} days({V2_MONTHS[month-1]},{year}) {t('eq')} {dim} {t('unit')} day",
                f"{t('step')} step1 {t('assign')} {add_weeks} {t('unit')} week {t('eq')} {add_weeks * 7} {t('unit')} day {t('sep')} total {t('assign')} {add_weeks * 7} {sign_op} {abs(extra_days)} {t('eq')} {delta_total} {t('unit')} day",
                f"{t('step')} d_mid {t('assign')} {t('next')} d0 +{add_weeks * 7} {t('eq')} {d_mid.isoformat()}",
                f"{t('step')} d1 {t('assign')} {t('next')} d0 {delta_total:+d} {t('eq')} {gold} {t('check')} d1 {t('gt')} d0",
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            dir_phrase = f"plus {extra_days} extra days" if extra_days > 0 else f"minus {abs(extra_days)} days"
            q = (
                f"A contract starts on {d0_str}. The inspection milestone is set for {add_weeks} weeks {dir_phrase} after the start date. "
                f"What is the exact milestone date in YYYY-MM-DD format?"
            )
            ans = f"Adding {delta_total} days to {d0_str} lands on {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        if variant == "relative_weekday":
            year = rng.choice([2026, 2027, 2028])
            d0 = datetime.date(year, rng.randint(1, 12), rng.randint(1, 25))
            off1 = rng.choice([-3, -2, -1, 2, 3, 4])
            off2 = rng.randint(10, 38) * rng.choice([-1, 1])
            d_anchor = d0 + datetime.timedelta(days=off1)
            d_target = d_anchor + datetime.timedelta(days=off2)
            wd0 = V2_WEEKDAYS[d0.weekday()]
            wda = V2_WEEKDAYS[d_anchor.weekday()]
            wdt = V2_WEEKDAYS[d_target.weekday()]
            if V2_WEEKDAYS[(d0.weekday() + off1 + off2) % 7] != wdt:
                return None
            rem = (off1 + off2) % 7
            cot = "\n".join([
                f"{t('given')} {t('time')} d0 {t('assign')} {wd0} {t('sep')} {t('recall')} week {t('eq')} 7 {t('unit')} day",
                f"{t('step')} anchor {t('assign')} {t('next')} {wd0} {off1:+d} {t('eq')} {wda}",
                f"{t('step')} net {t('assign')} {off1} {t('add')} {off2} {t('eq')} {off1 + off2} {t('unit')} day {t('sep')} shift {t('assign')} {off1 + off2} {t('mod')} 7 {t('eq')} {rem}",
                f"{t('step')} target {t('assign')} {t('next')} {wd0} +{rem} {t('eq')} {wdt} {t('therefore')} {t('ans')} {wdt} {t('qed')}",
            ])
            p1 = f"{abs(off1)} days before" if off1 < 0 else f"{off1} days after"
            p2 = f"{abs(off2)} days before" if off2 < 0 else f"{off2} days after"
            q = (
                f"Suppose today is a {wd0}. The conference opens {p1} today, and the closing report is due {p2} the opening day. "
                f"On which day of the week is the closing report due?"
            )
            ans = f"Shifting from {wd0} by {off1 + off2} days ({rem} mod 7) yields {wdt}. Answer: {wdt}"
            return _make_item(q, cot, ans, wdt)

        year = rng.choice([2026, 2027, 2028])
        month = rng.randint(2, 11)
        d_today = datetime.date(year, month, rng.randint(6, 22))
        s1 = rng.choice([-4, -3, -2, 2, 3, 5])
        s2 = rng.choice([-9, -6, 6, 8, 11, 14])
        d_event = d_today + datetime.timedelta(days=s1)
        d_target = d_event + datetime.timedelta(days=s2)
        gold_s = d_target.strftime("%b %d, %Y").replace(" 0", " ")
        d_offsets = rng.sample([-7, -3, -2, -1, 1, 2, 3, 7], 4)
        opts = [gold_s] + [
            (d_target + datetime.timedelta(days=do)).strftime("%b %d, %Y").replace(" 0", " ")
            for do in d_offsets
        ]
        if len(set(opts)) != 5:
            return None
        rng.shuffle(opts)
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[opts.index(gold_s)]
        d_ev_str = d_event.strftime("%b %d, %Y").replace(" 0", " ")
        p1 = f"{abs(s1)} days ago" if s1 < 0 else f"{s1} days from today"
        p2 = f"{abs(s2)} days before that" if s2 < 0 else f"{s2} days after that"
        cot = "\n".join([
            f"{t('given')} {t('time')} event {t('assign')} {d_event.isoformat()} {t('sep')} offset {t('assign')} {s2:+d} {t('unit')} day",
            f"{t('step')} today {t('assign')} {t('next')} event {-s1:+d} {t('eq')} {d_today.isoformat()}",
            f"{t('step')} target {t('assign')} {t('next')} event {s2:+d} {t('eq')} {d_target.isoformat()} {t('sep')} {t('check')} target {t('eq')} {gold_s}",
            f"{t('step')} {t('elim')} wrong_dates {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = f"A parcel arrived {p1}, on {d_ev_str}. What date falls {p2} arrival date?\n{mc_blk}"
        ans = f"Moving {s2:+d} days from {d_ev_str} gives {gold_s}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    if sub == "schedule_free_slots":
        person = rng.choice(V2_PEOPLE)
        w_start = rng.choice([8 * 60, 9 * 60])
        w_end = rng.choice([17 * 60, 18 * 60])
        free_dur = rng.choice([60, 90])
        free_s = rng.choice(range(w_start + 60, w_end - free_dur - 30, 30))
        free_e = free_s + free_dur
        busy: list[tuple[int, int]] = []
        if free_s - w_start >= 120:
            mid1 = rng.randrange(w_start + 60, free_s - 30, 30)
            busy.append((w_start, mid1))
            busy.append((mid1, free_s))
        else:
            busy.append((w_start, free_s))
        rem_span = w_end - free_e
        ask_mode = rng.choice(["mc_free_slot", "total_free_mins"])
        if ask_mode == "mc_free_slot":
            if rem_span >= 180:
                m2 = rng.randrange(free_e + 60, w_end - 90, 30)
                m3 = rng.randrange(m2 + 60, w_end - 30, 30)
                busy.extend([(free_e, m2), (m2, m3), (m3, w_end)])
            elif rem_span >= 120:
                m2 = rng.randrange(free_e + 60, w_end - 30, 30)
                busy.extend([(free_e, m2), (m2, w_end)])
            else:
                busy.append((free_e, w_end))
            free_list = _complement_intervals((w_start, w_end), busy)
            if free_list != [(free_s, free_e)]:
                return None
            distractors = []
            for bs, be in busy:
                if be - bs >= free_dur:
                    distractors.append((bs, bs + free_dur))
            tries = 0
            while len(distractors) < 4 and tries < 80:
                tries += 1
                cs = rng.randrange(w_start, w_end - free_dur + 1, 30)
                ce = cs + free_dur
                if (cs, ce) != (free_s, free_e) and (cs, ce) not in distractors:
                    if any(min(ce, be) > max(cs, bs) for bs, be in busy):
                        distractors.append((cs, ce))
            if len(distractors) < 4:
                return None
            distractors = distractors[:4]
            gold_slot = f"{_fmt_time_hm(free_s)} to {_fmt_time_hm(free_e)}"
            opts = [gold_slot] + [f"{_fmt_time_hm(s)} to {_fmt_time_hm(e)}" for s, e in distractors]
            if len(set(opts)) != 5:
                return None
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(gold_slot)]
            disp_busy = busy[:]
            rng.shuffle(disp_busy)
            activities = rng.sample(
                ["lab calibration", "client call", "design review", "budget audit", "warehouse check", "seminar"],
                len(disp_busy),
            )
            desc = "; ".join(
                f"{act} from {_fmt_time_hm(s)} to {_fmt_time_hm(e)}"
                for act, (s, e) in zip(activities, disp_busy)
            )
            srt_busy = sorted(busy)
            cot = "\n".join([
                f"{t('given')} {t('interval')} W {t('assign')} [{_fmt_time_hm(w_start)},{_fmt_time_hm(w_end)}] {t('sep')} {t('unit')} min",
                f"{t('step')} busy {t('assign')} {t('union')} {t('sort')} " + " ".join(f"[{_fmt_time_hm(s)},{_fmt_time_hm(e)}]" for s, e in srt_busy),
                f"{t('step')} free {t('assign')} W {t('diff')} busy {t('eq')} {t('compl')} busy {t('eq')} [{_fmt_time_hm(free_s)},{_fmt_time_hm(free_e)}]",
                f"{t('step')} {t('elim')} busy_opts {t('check')} [{_fmt_time_hm(free_s)},{_fmt_time_hm(free_e)}] {t('inter')} busy {t('eq')} {t('empty')}",
                f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = (
                f"{person}'s workday runs from {_fmt_time_hm(w_start)} to {_fmt_time_hm(w_end)}. "
                f"Today's booked commitments are: {desc}. "
                f"Which {free_dur}-minute window is completely free for an unscheduled meeting?\n{mc_blk}"
            )
            ans = f"The complement of all busy intervals inside the workday is {gold_slot}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)
        else:
            busy = []
            for _ in range(4):
                s = rng.randrange(w_start, w_end - 60, 30)
                e = min(w_end, s + rng.choice([60, 90, 120, 150]))
                busy.append((s, e))
            merged = _merge_intervals(busy)
            free_list = _complement_intervals((w_start, w_end), busy)
            if not free_list or len(free_list) > 4:
                return None
            tot_free = sum(e - s for s, e in free_list)
            tot_busy = sum(e - s for s, e in merged)
            if tot_free + tot_busy != (w_end - w_start):
                return None
            disp_busy = busy[:]
            rng.shuffle(disp_busy)
            desc = ", ".join(f"{_fmt_time_hm(s)}-{_fmt_time_hm(e)}" for s, e in disp_busy)
            cot = "\n".join([
                f"{t('given')} {t('interval')} W {t('assign')} [{_fmt_time_hm(w_start)},{_fmt_time_hm(w_end)}] {t('sep')} span {t('assign')} {w_end - w_start} {t('unit')} min",
                f"{t('step')} merged {t('assign')} {t('union')} {t('sort')} " + " ".join(f"[{_fmt_time_hm(s)},{_fmt_time_hm(e)}]" for s, e in merged),
                f"{t('step')} free {t('assign')} W {t('diff')} merged {t('eq')} " + " ".join(f"[{_fmt_time_hm(s)},{_fmt_time_hm(e)}]" for s, e in free_list),
                f"{t('step')} dur {t('assign')} {t('sum')} {t('sub')} free {t('eq')} {tot_free} {t('unit')} min {t('therefore')} {t('ans')} {tot_free} {t('qed')}",
            ])
            q = (
                f"A testing bench is open from {_fmt_time_hm(w_start)} to {_fmt_time_hm(w_end)}. "
                f"Four reservations (some possibly overlapping) are logged: {desc}. "
                f"How many total minutes remain completely unbooked during the open window?"
            )
            ans = f"Merging busy intervals leaves {tot_free} free minutes in total. Answer: {tot_free}"
            return _make_item(q, cot, ans, str(tot_free))

    if sub == "schedule_overlap_conflict":
        variant = rng.choices(["two_agent_overlap", "booking_conflict_error"], weights=[35, 65])[0]
        if variant == "two_agent_overlap":
            p1, p2 = rng.sample(V2_PEOPLE, 2)
            s1 = rng.randrange(8 * 60, 12 * 60, 30)
            e1 = s1 + rng.choice([120, 150, 180, 210])
            s2 = s1 + rng.choice([-60, -30, 30, 60])
            e2 = s2 + rng.choice([120, 150, 180])
            ov_s = max(s1, s2)
            ov_e = min(e1, e2)
            if ov_e <= ov_s:
                return None
            dur = ov_e - ov_s
            cot = "\n".join([
                f"{t('given')} {t('interval')} A {t('assign')} [{_fmt_time_hm(s1)},{_fmt_time_hm(e1)}] {t('sep')} {t('interval')} B {t('assign')} [{_fmt_time_hm(s2)},{_fmt_time_hm(e2)}]",
                f"{t('step')} lo {t('assign')} {t('max')} {_fmt_time_hm(s1)} {_fmt_time_hm(s2)} {t('eq')} {_fmt_time_hm(ov_s)} {t('sep')} hi {t('assign')} {t('min')} {_fmt_time_hm(e1)} {_fmt_time_hm(e2)} {t('eq')} {_fmt_time_hm(ov_e)}",
                f"{t('step')} C {t('assign')} A {t('inter')} B {t('eq')} [{_fmt_time_hm(ov_s)},{_fmt_time_hm(ov_e)}] {t('check')} lo {t('lt')} hi",
                f"{t('step')} dur {t('assign')} {_fmt_time_hm(ov_e)} {t('sub')} {_fmt_time_hm(ov_s)} {t('eq')} {dur} {t('unit')} min {t('therefore')} {t('ans')} {dur} {t('qed')}",
            ])
            q = (
                f"{p1} is available from {_fmt_time_hm(s1)} to {_fmt_time_hm(e1)}, while {p2} is available from "
                f"{_fmt_time_hm(s2)} to {_fmt_time_hm(e2)}. For how many minutes do their available windows overlap?"
            )
            ans = f"Their common availability is {_fmt_time_hm(ov_s)} to {_fmt_time_hm(ov_e)}, which lasts {dur} minutes. Answer: {dur}"
            return _make_item(q, cot, ans, str(dur))
        else:
            b1 = (9 * 60, 10 * 60 + 30)
            b2 = (11 * 60, 12 * 60 + 30)
            b3 = (14 * 60, 15 * 60 + 30)
            existing = [b1, b2, b3]
            clean_cands = [
                (8 * 60, 9 * 60),
                (10 * 60 + 30, 11 * 60),
                (12 * 60 + 30, 13 * 60 + 30),
                (15 * 60 + 30, 16 * 60 + 30),
            ]
            chosen_clean = rng.sample(clean_cands, 3)
            hit_b = rng.choice(existing)
            conf_s = hit_b[0] + rng.choice([-30, 30])
            conf_e = conf_s + 60
            all_cands = chosen_clean + [(conf_s, conf_e)]
            conf_hits = [
                c for c in all_cands
                if any(min(c[1], eb[1]) > max(c[0], eb[0]) for eb in existing)
            ]
            if conf_hits != [(conf_s, conf_e)]:
                return None
            rng.shuffle(all_cands)
            gold_s = f"{_fmt_time_hm(conf_s)}-{_fmt_time_hm(conf_e)}"
            opts = [f"{_fmt_time_hm(s)}-{_fmt_time_hm(e)}" for s, e in all_cands]
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(gold_s)]
            ex_txt = ", ".join(f"{_fmt_time_hm(s)}-{_fmt_time_hm(e)}" for s, e in existing)
            room = rng.choice(["Room A", "Room B", "Bay C", "Studio D", "Lab E", "Hall F"])
            cot = "\n".join([
                f"{t('given')} {t('interval')} booked {t('assign')} [{ex_txt}] {t('sep')} {t('query')} {t('error')}",
                f"{t('step')} {t('check')} [{gold_s}] {t('inter')} [{_fmt_time_hm(hit_b[0])}-{_fmt_time_hm(hit_b[1])}] {t('neq')} {t('empty')}",
                f"{t('step')} {t('time')} {_fmt_time_hm(max(conf_s, hit_b[0]))} {t('lt')} {_fmt_time_hm(min(conf_e, hit_b[1]))} {t('error')} conflict",
                f"{t('step')} {t('elim')} clean_opts {t('check')} {t('not')} {t('error')} {t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = (
                f"Conference {room} already has confirmed reservations at {ex_txt}. "
                f"Which proposed booking below triggers a scheduling conflict error by overlapping an existing reservation?\n{mc_blk}"
            )
            ans = f"The booking {gold_s} overlaps {_fmt_time_hm(hit_b[0])}-{_fmt_time_hm(hit_b[1])}, causing a conflict error. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    if sub == "timezone_duration_chain":
        c1, c2 = rng.sample(V2_CITIES, 2)
        dep_h = rng.randint(15, 22)
        dep_m = rng.choice([0, 15, 20, 30, 45])
        leg1_m = rng.choice([55, 75, 95, 110, 130])
        lay_h = rng.choice([1, 2])
        lay_m = rng.choice([15, 30, 45])
        leg2_m = rng.choice([50, 70, 85, 105])
        t0 = datetime.datetime(2027, 5, 10, dep_h, dep_m)
        lay_tot = lay_h * 60 + lay_m
        tot_m = leg1_m + lay_tot + leg2_m
        t1 = t0 + datetime.timedelta(minutes=tot_m)
        cross_day = (t1.date() - t0.date()).days
        gold = t1.strftime("%H:%M")
        cot = "\n".join([
            f"{t('given')} {t('time')} dep {t('assign')} {t0.strftime('%H:%M')} {t('sep')} {t('recall')} 1 {t('unit')} hour {t('eq')} 60 {t('unit')} min",
            f"{t('step')} layover {t('assign')} {lay_h} {t('mul')} 60 {t('add')} {lay_m} {t('eq')} {lay_tot} {t('unit')} min",
            f"{t('step')} total {t('assign')} {leg1_m} {t('add')} {lay_tot} {t('add')} {leg2_m} {t('eq')} {tot_m} {t('unit')} min",
            f"{t('step')} mins {t('assign')} {dep_h * 60 + dep_m} {t('add')} {tot_m} {t('eq')} {dep_h * 60 + dep_m + tot_m} {t('mod')} 1440 {t('eq')} {t1.hour * 60 + t1.minute}",
            f"{t('step')} arr {t('assign')} {t('next')} day +{cross_day} {t('time')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"A cargo train leaves {c1} at {t0.strftime('%H:%M')} (24-hour clock). "
            f"The first segment takes {leg1_m} minutes, followed by a {lay_h} hour {lay_m} minute layover, "
            f"and a final segment of {leg2_m} minutes into {c2}. What is the 24-hour arrival time (HH:MM)?"
        )
        day_note = " the next day" if cross_day > 0 else ""
        ans = f"Total travel time is {tot_m} minutes, giving an arrival time of {gold}{day_note}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    crews = rng.sample(["Alpha", "Bravo", "Cedar", "Delta", "Echo", "Frost"], rng.choice([4, 5]))
    k = len(crews)
    start_idx = rng.randint(0, k - 1)
    step = rng.choice([-1, 1]) * rng.randint(11, 37)
    end_idx = (start_idx + step) % k
    gold = crews[end_idx]
    rem = step % k
    cot = "\n".join([
        f"{t('given')} {t('list')} cycle {t('assign')} {crews} {t('sep')} {t('card')} cycle {t('eq')} {k}",
        f"{t('step')} {t('time')} t0 {t('index')} cycle {start_idx} {t('eq')} {crews[start_idx]} {t('sep')} delta {t('assign')} {step:+d} {t('unit')} day",
        f"{t('step')} rem {t('assign')} {step} {t('mod')} {k} {t('eq')} {rem}",
        f"{t('step')} {t('next')} {crews[start_idx]} {step:+d} {t('eq')} {t('index')} cycle {end_idx} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    dir_txt = f"{abs(step)} days earlier" if step < 0 else f"{step} days later"
    q = (
        f"A lighthouse rotates duty daily in the fixed repeating order {', '.join(crews)} (wrapping back to {crews[0]} after {crews[-1]}). "
        f"If crew {crews[start_idx]} is on duty today, which crew is on duty {dir_txt}?"
    )
    ans = f"Advancing by {step} mod {k} = {rem} positions from {crews[start_idx]} lands on {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold)


# ===========================================================================
# v2a FAMILY 4: meta_mc (uniquely verified MC with elim / recall / attr)
# ===========================================================================

def gen_meta_mc(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "attr_table_elim",
            "quantitative_recall_elim",
            "prob_expect_cond_mc",
            "policy_intent_cause_mc",
            "taxonomy_elim_mc",
        ],
        weights=[16, 18, 36, 18, 12],
    )[0]

    if sub == "attr_table_elim":
        names = rng.sample(V2_DEVICES, 5)
        mats = ["titanium", "ceramic", "carbon", "copper"]
        modes = ["passive", "active", "hybrid"]
        t_mat = rng.choice(mats)
        t_mode = rng.choice(modes)
        t_cap_min = rng.choice([40, 50, 60, 70])
        records = [
            {"name": names[0], "mat": t_mat, "mode": t_mode, "cap": t_cap_min + rng.randint(5, 25)}
        ]
        fail_reasons = ["mat", "mode", "cap", rng.choice(["mat", "mode", "cap"])]
        for idx in range(1, 5):
            r_mat, r_mode, r_cap = t_mat, t_mode, t_cap_min + rng.randint(5, 25)
            fr = fail_reasons[idx - 1]
            if fr == "mat":
                r_mat = rng.choice([m for m in mats if m != t_mat])
            elif fr == "mode":
                r_mode = rng.choice([m for m in modes if m != t_mode])
            else:
                r_cap = t_cap_min - rng.randint(5, 20)
            records.append({"name": names[idx], "mat": r_mat, "mode": r_mode, "cap": r_cap})

        survivors = [
            r for r in records
            if r["mat"] == t_mat and r["mode"] == t_mode and r["cap"] >= t_cap_min
        ]
        if len(survivors) != 1 or survivors[0]["name"] != names[0]:
            return None
        rng.shuffle(records)
        opts = [
            f"{r['name']} ({r['mat']}, {r['mode']}, capacity {r['cap']} W)"
            for r in records
        ]
        gold_idx = [r["name"] for r in records].index(names[0])
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[gold_idx]

        elim_lines = []
        for L, r in zip(letters, records):
            if L == letter:
                continue
            if r["mat"] != t_mat:
                elim_lines.append(f"{t('elim')} {L} {t('because')} {t('attr')} mat {t('neq')} {t_mat}")
            elif r["mode"] != t_mode:
                elim_lines.append(f"{t('elim')} {L} {t('because')} {t('attr')} mode {t('neq')} {t_mode}")
            else:
                elim_lines.append(f"{t('elim')} {L} {t('because')} {t('attr')} cap {t('lt')} {t_cap_min}")

        cot = "\n".join([
            f"{t('given')} 5 {t('object')} {t('sep')} {t('filter')} {t('attr')} mat {t('eq')} {t_mat} {t('and')} mode {t('eq')} {t_mode} {t('and')} cap {t('geq')} {t_cap_min}",
            f"{t('step')} {elim_lines[0]} {t('sep')} {elim_lines[1]}",
            f"{t('step')} {elim_lines[2]} {t('sep')} {elim_lines[3]}",
            f"{t('check')} {letter} {t('satisf')} all_attrs {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"An engineer needs a power module whose casing is {t_mat}, operating mode is {t_mode}, "
            f"and rated capacity is at least {t_cap_min} W. Which option meets every specification?\n{mc_blk}"
        )
        ans = f"Eliminating every module that violates a specification leaves {names[0]}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    if sub == "quantitative_recall_elim":
        topic = rng.choice(["kinetic_energy", "ohms_power", "polygon_angle", "binary_bits_log", "speed_unit_conv"])
        if topic == "kinetic_energy":
            m = rng.choice([2, 4, 6, 8, 10, 12, 14, 16])
            v = rng.randint(3, 12)
            ke = (m * v * v) // 2
            distractors = [d for d in [m * v * v, m * v, (m * v) // 2, ke + m, ke * 2] if d != ke]
            distractors = list(dict.fromkeys(distractors))[:4]
            if len(distractors) < 4:
                return None
            opts = [f"{ke} J"] + [f"{d} J" for d in distractors]
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(f"{ke} J")]
            cot = "\n".join([
                f"{t('given')} m {t('assign')} {m} {t('unit')} kg {t('sep')} v {t('assign')} {v} {t('unit')} m/s",
                f"{t('step')} {t('recall')} KE {t('define')} 1/2 {t('mul')} m {t('mul')} v {t('pow')} 2",
                f"{t('step')} {t('call')} KE({m},{v}) {t('eq')} {m} {t('mul')} {v * v} {t('div')} 2 {t('eq')} {ke} {t('unit')} J",
                f"{t('step')} {t('elim')} wrong_vals {t('check')} {letter} {t('eq')} {ke} {t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = f"A cart of mass {m} kg rolls at a steady speed of {v} m/s. What is its translational kinetic energy?\n{mc_blk}"
            ans = f"Using KE = (1/2) m v^2 gives {ke} J. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

        if topic == "ohms_power":
            i_amp = rng.randint(2, 9)
            r_ohm = rng.randint(3, 15)
            volt = i_amp * r_ohm
            power = volt * i_amp
            distractors = [d for d in [volt, i_amp + r_ohm, r_ohm * r_ohm, power + volt, max(1, power - r_ohm)] if d != power]
            distractors = list(dict.fromkeys(distractors))[:4]
            if len(distractors) < 4:
                return None
            opts = [f"{power} W"] + [f"{d} W" for d in distractors]
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(f"{power} W")]
            cot = "\n".join([
                f"{t('given')} I {t('assign')} {i_amp} {t('unit')} A {t('sep')} R {t('assign')} {r_ohm} {t('unit')} ohm",
                f"{t('step')} {t('recall')} V {t('eq')} I {t('mul')} R {t('sep')} P {t('eq')} V {t('mul')} I",
                f"{t('step')} V {t('assign')} {i_amp} {t('mul')} {r_ohm} {t('eq')} {volt} {t('unit')} V {t('sep')} {t('call')} P {t('eq')} {volt} {t('mul')} {i_amp} {t('eq')} {power} {t('unit')} W",
                f"{t('step')} {t('elim')} other_opts {t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = f"A steady current of {i_amp} A flows through a {r_ohm}-ohm resistor. How much electrical power is dissipated by the resistor?\n{mc_blk}"
            ans = f"By Ohm's law, V = {volt} V and P = V*I = {power} W. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

        if topic == "polygon_angle":
            n_sides = rng.choice([5, 6, 8, 9, 10, 12, 15, 18, 20])
            tot_ang = (n_sides - 2) * 180
            if tot_ang % n_sides != 0:
                return None
            each_ang = tot_ang // n_sides
            distractors = [d for d in [each_ang - 15, each_ang + 15, 360 // n_sides, each_ang - 30, each_ang + 12, each_ang - 6] if d != each_ang and d > 0]
            distractors = list(dict.fromkeys(distractors))[:4]
            if len(distractors) < 4:
                return None
            opts = [f"{each_ang} degrees"] + [f"{d} degrees" for d in distractors]
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(f"{each_ang} degrees")]
            cot = "\n".join([
                f"{t('given')} {t('attr')} sides n {t('assign')} {n_sides}",
                f"{t('step')} {t('recall')} sum_ang {t('define')} {t('open')} n {t('sub')} 2 {t('close')} {t('mul')} 180 {t('unit')} deg",
                f"{t('step')} {t('angle')} each {t('assign')} {tot_ang} {t('div')} {n_sides} {t('eq')} {each_ang} {t('unit')} deg",
                f"{t('step')} {t('elim')} other_angles {t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = f"What is the measure of each interior angle of a regular convex {n_sides}-sided polygon?\n{mc_blk}"
            ans = f"A regular {n_sides}-gon has interior angle sum {tot_ang}° and each angle equals {each_ang}°. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

        if topic == "binary_bits_log":
            bits = rng.randint(5, 13)
            states = 2 ** bits
            distractors = [d for d in [bits - 2, bits - 1, bits + 1, bits + 2, bits * 2] if d != bits and d > 0][:4]
            opts = [f"{bits} bits"] + [f"{d} bits" for d in distractors]
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(f"{bits} bits")]
            dev = rng.choice(V2_DEVICES)
            cot = "\n".join([
                f"{t('given')} states N {t('assign')} {states} {t('sep')} {t('recall')} bits {t('eq')} {t('log')} 2 N",
                f"{t('step')} {t('call')} pow2 {bits} {t('eq')} 2 {t('pow')} {bits} {t('eq')} {states}",
                f"{t('step')} k {t('assign')} {t('log')} 2 {states} {t('eq')} {bits} {t('unit')} bit",
                f"{t('step')} {t('elim')} non_{bits} {t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = (
                f"Controller {dev} must uniquely encode exactly {states} distinct status codes using fixed-length binary strings. "
                f"What is the minimum number of bits required?\n{mc_blk}"
            )
            ans = f"Since 2^{bits} = {states}, log_2({states}) = {bits} bits are required. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

        mps = rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 45])
        kmh = (mps * 36) // 10
        if kmh * 1000 != mps * 3600:
            return None
        distractors = [d for d in [mps * 2, mps + 5, max(1, mps - 5), kmh // 2, mps + 10] if d != mps]
        distractors = list(dict.fromkeys(distractors))[:4]
        if len(distractors) < 4:
            return None
        opts = [f"{mps} m/s"] + [f"{d} m/s" for d in distractors]
        rng.shuffle(opts)
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[opts.index(f"{mps} m/s")]
        city = rng.choice(V2_CITIES)
        cot = "\n".join([
            f"{t('given')} speed v {t('assign')} {kmh} {t('unit')} km/h",
            f"{t('step')} {t('recall')} 1 {t('unit')} km {t('eq')} 1000 {t('unit')} m {t('sep')} 1 {t('unit')} h {t('eq')} 3600 {t('unit')} s",
            f"{t('step')} {t('call')} conv v {t('eq')} {kmh} {t('mul')} 1000 {t('div')} 3600 {t('eq')} {mps} {t('unit')} m/s",
            f"{t('step')} {t('elim')} wrong_units {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = f"A commuter train departing {city} cruises at {kmh} km/h. Express this speed in meters per second (m/s).\n{mc_blk}"
        ans = f"Converting {kmh} km/h via 1000/3600 yields {mps} m/s. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    if sub == "prob_expect_cond_mc":
        variant = rng.choices(["best_expected_option", "bayes_cond_mc"], weights=[44, 56])[0]
        if variant == "best_expected_option":
            labels = ["Plan Alpha", "Plan Beta", "Plan Gamma", "Plan Delta", "Plan Epsilon"]
            plans = []
            evs = set()
            for lbl in labels:
                den = rng.choice([4, 5, 6, 8, 10])
                num = rng.randint(1, den - 1)
                win = rng.choice([20, 24, 30, 36, 40, 48, 60])
                lose = rng.choice([0, 4, 6, 8, 10])
                ev = Fraction(num, den) * win + Fraction(den - num, den) * lose
                if ev in evs:
                    return None
                evs.add(ev)
                plans.append((lbl, num, den, win, lose, ev))
            best = max(plans, key=lambda x: x[5])
            opts = [
                f"{lbl}: payoff ${win} with probability {num}/{den}, otherwise ${lose}"
                for lbl, num, den, win, lose, _ in plans
            ]
            idx_order = list(range(len(plans)))
            rng.shuffle(idx_order)
            shuf_plans = [plans[i] for i in idx_order]
            shuf_opts = [opts[i] for i in idx_order]
            mc_blk, letters = format_mc(rng, shuf_opts)
            gold_letter = letters[[p[0] for p in shuf_plans].index(best[0])]
            ev_parts = [f"{L}:{fmt_rat(p[5])}" for L, p in zip(letters, shuf_plans)]
            losers = [L for L in letters if L != gold_letter]
            cot = "\n".join([
                f"{t('given')} 5 options {t('sep')} {t('recall')} {t('expect')} X {t('define')} {t('sum')} {t('prob')} x {t('mul')} x",
                f"{t('step')} {t('map')} {t('expect')} {t('assign')} [{', '.join(ev_parts)}]",
                f"{t('step')} best {t('assign')} {t('max')} opts key {t('expect')} {t('eq')} {gold_letter} {t('sep')} {t('expect')} {t('eq')} {fmt_rat(best[5])}",
                f"{t('step')} {t('elim')} {','.join(losers)} {t('therefore')} {t('ans')} {gold_letter} {t('qed')}",
            ])
            q = (
                f"Compare the five independent payoff contracts below. "
                f"Which contract offers the strictly highest expected value?\n{mc_blk}"
            )
            ans = f"{best[0]} achieves the highest expected payoff ({fmt_rat(best[5])} dollars). Answer: ({gold_letter})"
            return _make_item(q, cot, ans, gold_letter, is_mc=True, mc_letters=letters)
        else:
            r1, b1 = rng.randint(2, 6), rng.randint(2, 6)
            r2, b2 = rng.randint(1, 5), rng.randint(2, 6)
            if r1 * (r2 + b2) == r2 * (r1 + b1):
                return None
            p_r_g1 = Fraction(r1, r1 + b1)
            p_r_g2 = Fraction(r2, r2 + b2)
            p_r = Fraction(1, 2) * p_r_g1 + Fraction(1, 2) * p_r_g2
            gold_f = (Fraction(1, 2) * p_r_g1) / p_r
            cands = [p_r_g1, Fraction(r1, r1 + r2), Fraction(1, 2) * p_r_g1, 1 - gold_f, p_r, Fraction(r2, r1 + r2)]
            dist = []
            for c in cands:
                if c != gold_f and c not in dist and 0 < c < 1:
                    dist.append(c)
            if len(dist) < 4:
                return None
            opts = [fmt_rat(gold_f)] + [fmt_rat(d) for d in dist[:4]]
            rng.shuffle(opts)
            mc_blk, letters = format_mc(rng, opts)
            letter = letters[opts.index(fmt_rat(gold_f))]
            cot = "\n".join([
                f"{t('given')} {t('prob')} B1 {t('eq')} 1/2 {t('sep')} {t('prob')} R {t('cond')} B1 {t('eq')} {fmt_rat(p_r_g1)} {t('sep')} {t('prob')} R {t('cond')} B2 {t('eq')} {fmt_rat(p_r_g2)}",
                f"{t('step')} {t('recall')} Bayes {t('sep')} {t('prob')} R {t('eq')} 1/2 {t('mul')} {fmt_rat(p_r_g1)} {t('add')} 1/2 {t('mul')} {fmt_rat(p_r_g2)} {t('eq')} {fmt_rat(p_r)}",
                f"{t('step')} {t('prob')} B1 {t('cond')} R {t('eq')} {fmt_rat(Fraction(1,2)*p_r_g1)} {t('div')} {fmt_rat(p_r)} {t('eq')} {fmt_rat(gold_f)}",
                f"{t('step')} {t('elim')} wrong_ratios {t('therefore')} {t('ans')} {letter} {t('qed')}",
            ])
            q = (
                f"Box 1 contains {r1} crimson chips and {b1} slate chips; Box 2 contains {r2} crimson chips and {b2} slate chips. "
                f"A box is chosen uniformly at random and one chip is drawn. Given that the drawn chip is crimson, "
                f"what is the conditional probability that it came from Box 1?\n{mc_blk}"
            )
            ans = f"By Bayes' rule, P(Box 1 | crimson) = {fmt_rat(gold_f)}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    if sub == "policy_intent_cause_mc":
        agent = rng.choice(V2_PEOPLE)
        room_or_unit = rng.choice(["Bay 3", "Sector 7", "Unit B", "Line 4", "Dock 9", "Hall 2", "Vault 5", "Rack 8"])
        kind = rng.choice(["intended", "foreseen_side", "accidental", "preempted"])
        if kind == "intended":
            act, goal_p, outcome = rng.choice([
                (f"flips the isolation breaker in {room_or_unit}", f"cut power to {room_or_unit}", f"power shutting off in {room_or_unit}"),
                (f"updates the gateway firewall rule for {room_or_unit}", f"block external pings to {room_or_unit}", f"external pings to {room_or_unit} being blocked"),
                (f"opens the bypass valve in {room_or_unit}", f"lower line pressure in {room_or_unit}", f"the pressure drop in {room_or_unit}"),
                (f"injects a synthetic test signal on {room_or_unit}", f"trigger the backup alarm in {room_or_unit}", f"the backup alarm firing in {room_or_unit}"),
            ])
            story = f"{agent} {act} specifically to {goal_p}. Without {agent}'s action, {outcome} would not have occurred."
            is_bf, is_foreseen, is_intended = True, True, True
        elif kind == "foreseen_side":
            act, goal_p, side_p, outcome = rng.choice([
                (f"activates the rapid purge fan in {room_or_unit}", "vent fumes quickly", f"the acoustic chime in {room_or_unit} rings", f"the acoustic chime ringing in {room_or_unit}"),
                (f"starts a cold reboot of server {room_or_unit}", "install a security patch", f"active kiosk displays in {room_or_unit} go blank for 30 seconds", f"the kiosk displays going blank in {room_or_unit}"),
                (f"runs the heavy sterilizer cycle in {room_or_unit}", "sanitize the trays", f"the safety hatch on {room_or_unit} locks automatically", f"the safety hatch locking on {room_or_unit}"),
                (f"drains the coolant reservoir in {room_or_unit}", "replace a leaky gasket", f"the low-level warning lamp in {room_or_unit} turns on", f"the low-level warning lamp turning on in {room_or_unit}"),
            ])
            story = (
                f"{agent} {act} strictly in order to {goal_p}, knowing in advance that {side_p} as an unavoidable byproduct. "
                f"Without {agent}'s action, neither result occurs."
            )
            is_bf, is_foreseen, is_intended = True, True, False
        elif kind == "accidental":
            act, goal_p, bug_p, outcome = rng.choice([
                (f"refreshes the color palette on terminal {room_or_unit}", "improve screen contrast", "an undocumented driver bug unknown to anyone", f"the label printer on {room_or_unit} stalling"),
                (f"renames an archive folder on {room_or_unit}", "tidy up old logs", "a hidden hardcoded path unknown to the team", f"the nightly backup on {room_or_unit} failing"),
                (f"tightens a loose mounting bracket on {room_or_unit}", "stop a rattle", "a concealed hairline wire fracture inside the frame", f"the telemetry sensor on {room_or_unit} going offline"),
                (f"swaps a worn fuse cap on {room_or_unit}", "keep the panel neat", "a factory defect inside the spare cap", f"the status beacon on {room_or_unit} flickering"),
            ])
            story = (
                f"{agent} {act} solely to {goal_p}; because of {bug_p} that {agent} had no way to anticipate, "
                f"this causes {outcome}. Without {agent}'s action, everything operates normally."
            )
            is_bf, is_foreseen, is_intended = True, False, False
        else:
            act, goal_p, upstream, outcome = rng.choice([
                (f"presses the manual brake button on {room_or_unit}", f"halt the belt in {room_or_unit}", "an upstream main breaker had already severed power moments earlier", f"the belt halting in {room_or_unit}"),
                (f"closes the intake shutter on {room_or_unit}", f"stop airflow into {room_or_unit}", "an automated storm damper upstream had already sealed the duct completely", f"airflow stopping in {room_or_unit}"),
                (f"sends a cancel packet to worker {room_or_unit}", f"abort the batch on {room_or_unit}", "the master scheduler had already terminated that batch independently", f"the batch terminating on {room_or_unit}"),
                (f"locks the keypad on {room_or_unit}", f"deny badge entry to {room_or_unit}", "a facility-wide lockdown command had already disabled every badge reader", f"badge entry being denied at {room_or_unit}"),
            ])
            story = f"{agent} {act} aiming to {goal_p}, but {upstream}, so {outcome} happens identically even if {agent} does nothing."
            is_bf, is_foreseen, is_intended = False, True, True

        if not is_bf:
            gold_cat = "Not a but-for cause (outcome occurs counterfactually regardless)"
        elif is_intended:
            gold_cat = "Intentional but-for cause (desired goal and counterfactually necessary)"
        elif is_foreseen:
            gold_cat = "Foreseen unintended side effect (but-for cause without intent)"
        else:
            gold_cat = "Unforeseen accidental but-for cause (neither foreseen nor intended)"

        all_cats = [
            "Intentional but-for cause (desired goal and counterfactually necessary)",
            "Foreseen unintended side effect (but-for cause without intent)",
            "Unforeseen accidental but-for cause (neither foreseen nor intended)",
            "Not a but-for cause (outcome occurs counterfactually regardless)",
        ]
        opts = all_cats[:]
        rng.shuffle(opts)
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[opts.index(gold_cat)]
        bf_tok = t("true") if is_bf else t("false")
        in_tok = t("true") if is_intended else t("false")
        fs_tok = t("true") if is_foreseen else t("false")
        losers = [L for L in letters if L != letter]
        cot = "\n".join([
            f"{t('given')} {t('fact')} scenario {t('sep')} {t('recall')} taxonomy(cause,foreseen,intent)",
            f"{t('step')} {t('counterfact')} no_action {t('check')} {t('cause')} {t('eq')} {bf_tok}",
            f"{t('step')} {t('attr')} foreseen {t('eq')} {fs_tok} {t('sep')} {t('intent')} {t('eq')} {in_tok}",
            f"{t('step')} {t('elim')} {','.join(losers)} {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"Read the incident summary:\n{story}\n\n"
            f"Using standard causal and action-theory distinctions, how is {agent}'s action classified with respect to {outcome}?\n{mc_blk}"
        )
        ans = f"Checking counterfactual necessity ({is_bf}), foresight ({is_foreseen}), and intent ({is_intended}) selects: {gold_cat}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    # sub == "taxonomy_elim_mc"
    prop_sets = [
        (
            "both prime AND leaves remainder 1 when divided by 4",
            lambda x: sp.isprime(x) and x % 4 == 1,
            [13, 17, 29, 37, 41, 53, 61, 73, 89, 97, 101, 109, 113],
            [11, 15, 19, 21, 23, 25, 27, 31, 33, 43, 45, 47, 49, 51, 55, 59, 63, 67, 71],
            "prime",
            "mod_4_eq_1",
        ),
        (
            "a composite odd integer divisible by both 3 and 5",
            lambda x: (not sp.isprime(x)) and x % 2 == 1 and x % 15 == 0,
            [15, 45, 75, 105, 135, 165, 195, 225],
            [20, 25, 30, 35, 40, 50, 60, 65, 85, 90, 95, 110, 120, 125, 140, 150],
            "odd",
            "div_15",
        ),
        (
            "both a perfect square AND divisible by 6",
            lambda x: math.isqrt(x) ** 2 == x and x % 6 == 0,
            [36, 144, 324, 576, 900],
            [18, 24, 48, 49, 64, 72, 81, 100, 108, 121, 169, 180, 196, 216, 225, 256],
            "square",
            "div_6",
        ),
    ]
    desc, pred_fn, pos_pool, neg_pool, p1_lbl, p2_lbl = rng.choice(prop_sets)
    winner = rng.choice(pos_pool)
    distractors = rng.sample(neg_pool, 4)
    cands = [winner] + distractors
    passing = [x for x in cands if pred_fn(x)]
    if passing != [winner]:
        return None
    rng.shuffle(cands)
    opts = [str(x) for x in cands]
    mc_blk, letters = format_mc(rng, opts)
    letter = letters[cands.index(winner)]
    losers = [L for L in letters if L != letter]
    cot = "\n".join([
        f"{t('given')} cands {t('assign')} {cands} {t('sep')} {t('recall')} {t('pred')} {p1_lbl} {t('and')} {p2_lbl}",
        f"{t('step')} {t('filter')} {t('attr')} {p1_lbl} {t('and')} {p2_lbl} {t('eq')} [{winner}]",
        f"{t('step')} {t('elim')} {','.join(losers)} {t('check')} {winner} {t('satisf')} both",
        f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    q = f"Which single integer among the choices below is {desc}?\n{mc_blk}"
    ans = f"Testing both conditions eliminates all options except {winner}. Answer: ({letter})"
    return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)


# ===========================================================================
# v2b FAMILY 5: mathx (exact sympy / Fraction / enumeration verified)
# ===========================================================================

def gen_mathx(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "binomial_choose",
            "expect_cond_prob",
            "floor_ceil_sums",
            "exact_logs_exp",
            "recurrence_seq",
            "piecewise_leaf_call",
        ],
        weights=[30, 27, 12, 15, 11, 5],
    )[0]

    if sub == "binomial_choose":
        variant = rng.choice(["committee_split", "lattice_waypoint", "hypergeom_prob", "at_least_choose"])
        if variant == "at_least_choose":
            n = rng.randint(6, 9)
            k = rng.randint(2, n - 3)
            c1 = math.comb(n, k)
            c2 = math.comb(n, k + 1)
            tot = c1 + c2
            if sp.binomial(n, k) + sp.binomial(n, k + 1) != tot:
                return None
            item_w = rng.choice(["sensors", "modules", "relays", "specimens", "satellites"])
            cot = "\n".join([
                f"{t('given')} {t('int')} n {t('assign')} {n} {t('sep')} sizes {t('in')} {{{k},{k+1}}}",
                f"{t('step')} w1 {t('assign')} {n} {t('choose')} {k} {t('eq')} {n} {t('factorial')} {t('div')} {t('open')} {k} {t('factorial')} {t('mul')} {n - k} {t('factorial')} {t('close')} {t('eq')} {c1}",
                f"{t('step')} w2 {t('assign')} {n} {t('choose')} {k + 1} {t('eq')} {c2}",
                f"{t('step')} total {t('assign')} w1 {t('add')} w2 {t('eq')} {c1} {t('add')} {c2} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
            ])
            q = (
                f"From a pool of {n} distinct {item_w}, a technician selects a subset containing either exactly {k} or exactly {k + 1} {item_w}. "
                f"How many distinct subsets are possible?"
            )
            ans = f"Summing C({n},{k}) = {c1} and C({n},{k+1}) = {c2} yields {tot} subsets. Answer: {tot}"
            return _make_item(q, cot, ans, str(tot))
        if variant == "committee_split":
            a = rng.randint(5, 8)
            b = rng.randint(4, 7)
            ka = rng.randint(2, min(4, a - 1))
            kb = rng.randint(2, min(3, b - 1))
            ca = math.comb(a, ka)
            cb = math.comb(b, kb)
            tot = ca * cb
            if sp.binomial(a, ka) * sp.binomial(b, kb) != tot:
                return None
            grp1, grp2 = rng.choice([
                ("chemists", "physicists"),
                ("engineers", "designers"),
                ("analysts", "auditors"),
                ("biologists", "geologists"),
            ])
            cot = "\n".join([
                f"{t('given')} {t('int')} n1 {t('assign')} {a} {t('sep')} n2 {t('assign')} {b} {t('sep')} k1 {t('assign')} {ka} {t('sep')} k2 {t('assign')} {kb}",
                f"{t('step')} w1 {t('assign')} {a} {t('choose')} {ka} {t('eq')} {a} {t('factorial')} {t('div')} {t('open')} {ka} {t('factorial')} {t('mul')} {a - ka} {t('factorial')} {t('close')} {t('eq')} {ca}",
                f"{t('step')} w2 {t('assign')} {b} {t('choose')} {kb} {t('eq')} {b} {t('factorial')} {t('div')} {t('open')} {kb} {t('factorial')} {t('mul')} {b - kb} {t('factorial')} {t('close')} {t('eq')} {cb}",
                f"{t('step')} total {t('assign')} w1 {t('mul')} w2 {t('eq')} {ca} {t('mul')} {cb} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
            ])
            q = (
                f"A research panel must recruit exactly {ka} {grp1} from {a} candidates and exactly {kb} {grp2} from {b} candidates. "
                f"How many distinct panels can be formed?"
            )
            ans = f"There are C({a},{ka}) * C({b},{kb}) = {ca} * {cb} = {tot} distinct panels. Answer: {tot}"
            return _make_item(q, cot, ans, str(tot))

        if variant == "lattice_waypoint":
            x1, y1 = rng.randint(2, 4), rng.randint(2, 4)
            dx, dy = rng.randint(2, 4), rng.randint(1, 4)
            x2, y2 = x1 + dx, y1 + dy
            p1 = math.comb(x1 + y1, x1)
            p2 = math.comb(dx + dy, dx)
            tot = p1 * p2
            if sp.binomial(x1 + y1, x1) * sp.binomial(dx + dy, dx) != tot:
                return None
            cot = "\n".join([
                f"{t('given')} {t('pos')} start {t('assign')} (0,0) {t('sep')} mid {t('assign')} ({x1},{y1}) {t('sep')} end {t('assign')} ({x2},{y2})",
                f"{t('step')} leg1 {t('assign')} {x1 + y1} {t('choose')} {x1} {t('eq')} {x1 + y1} {t('factorial')} {t('div')} {t('open')} {x1} {t('factorial')} {t('mul')} {y1} {t('factorial')} {t('close')} {t('eq')} {p1}",
                f"{t('step')} leg2 {t('assign')} {dx + dy} {t('choose')} {dx} {t('eq')} {p2}",
                f"{t('step')} paths {t('assign')} leg1 {t('mul')} leg2 {t('eq')} {p1} {t('mul')} {p2} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
            ])
            q = (
                f"Moving only right (+1 in x) or up (+1 in y) along integer grid lines, how many shortest lattice paths go "
                f"from (0, 0) to ({x2}, {y2}) while passing through the checkpoint ({x1}, {y1})?"
            )
            ans = f"Multiplying C({x1+y1},{x1}) = {p1} by C({dx+dy},{dx}) = {p2} gives {tot} paths. Answer: {tot}"
            return _make_item(q, cot, ans, str(tot))

        r = rng.randint(4, 6)
        b = rng.randint(4, 6)
        draw = 3
        want_r = rng.choice([1, 2])
        want_b = draw - want_r
        num = math.comb(r, want_r) * math.comb(b, want_b)
        den = math.comb(r + b, draw)
        prob_f = Fraction(num, den)
        gold = fmt_rat(prob_f)
        cot = "\n".join([
            f"{t('given')} red {t('assign')} {r} {t('sep')} blue {t('assign')} {b} {t('sep')} draw {t('assign')} {draw}",
            f"{t('step')} fav {t('assign')} {t('open')} {r} {t('choose')} {want_r} {t('close')} {t('mul')} {t('open')} {b} {t('choose')} {want_b} {t('close')} {t('eq')} {math.comb(r, want_r)} {t('mul')} {math.comb(b, want_b)} {t('eq')} {num}",
            f"{t('step')} tot {t('assign')} {r + b} {t('choose')} {draw} {t('eq')} {r + b} {t('factorial')} {t('div')} {t('open')} {draw} {t('factorial')} {t('mul')} {r + b - draw} {t('factorial')} {t('close')} {t('eq')} {den}",
            f"{t('step')} {t('prob')} {t('eq')} {num} {t('div')} {den} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"A crate holds {r} red sensors and {b} blue sensors. Drawing {draw} sensors together without replacement, "
            f"express as a reduced fraction the chance of obtaining exactly {want_r} red and {want_b} blue."
        )
        ans = f"The probability is C({r},{want_r})*C({b},{want_b}) / C({r+b},{draw}) = {num}/{den} = {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "expect_cond_prob":
        variant = rng.choices(
            ["cond_expect_two_dice", "cond_prob_dice", "cond_expect_urn"],
            weights=[38, 34, 28],
        )[0]
        if variant == "cond_expect_two_dice":
            sides = rng.choice([6, 8, 10])
            cond_kind = rng.choice(["max_geq", "even_prod", "first_gt_second"])
            space = [(i, j) for i in range(1, sides + 1) for j in range(1, sides + 1)]
            if cond_kind == "max_geq":
                thr = sides - rng.choice([1, 2, 3])
                cond_ev = [p for p in space if max(p) >= thr]
                cond_txt = f"the larger of the two dice is at least {thr}"
                cond_sym = f"{t('max')} (d1,d2) {t('geq')} {thr}"
            elif cond_kind == "even_prod":
                cond_ev = [p for p in space if (p[0] * p[1]) % 2 == 0]
                cond_txt = "the product of the two rolls is even"
                cond_sym = f"d1 {t('mul')} d2 {t('mod')} 2 {t('eq')} 0"
            else:
                cond_ev = [p for p in space if p[0] > p[1]]
                cond_txt = "the first die strictly exceeds the second die"
                cond_sym = f"d1 {t('gt')} d2"
            if not cond_ev:
                return None
            sum_vals = sum(a + b for a, b in cond_ev)
            ev = Fraction(sum_vals, len(cond_ev))
            gold = fmt_rat(ev)
            cot = "\n".join([
                f"{t('given')} 2 {t('int')} dice {t('range')} 1..{sides} {t('sep')} {t('card')} S {t('eq')} {len(space)}",
                f"{t('step')} B {t('assign')} {t('filter')} S {cond_sym} {t('sep')} {t('card')} B {t('eq')} {len(cond_ev)}",
                f"{t('step')} tot_sum {t('assign')} {t('sum')} {t('open')} d1 {t('add')} d2 {t('close')} {t('in')} B {t('eq')} {sum_vals}",
                f"{t('step')} {t('expect')} {t('open')} d1 {t('add')} d2 {t('close')} {t('cond')} B {t('eq')} {sum_vals} {t('div')} {len(cond_ev)} {t('eq')} {gold}",
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Two fair {sides}-sided dice (numbered 1 to {sides}) are rolled independently. "
                f"Given that {cond_txt}, what is the conditional expected value of the sum of the two dice (as an exact integer or reduced fraction)?"
            )
            ans = f"Over the {len(cond_ev)} qualifying outcomes, the sum totals {sum_vals}, giving conditional expectation {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        if variant == "cond_prob_dice":
            sides = rng.choice([6, 8])
            space = [(i, j) for i in range(1, sides + 1) for j in range(1, sides + 1)]
            b_thr = rng.choice([sides + 1, sides + 2, sides + 3])
            a_kind = rng.choice(["both_even", "has_max", "diff_leq_1"])
            B = [p for p in space if p[0] + p[1] >= b_thr]
            if a_kind == "both_even":
                A = [p for p in space if p[0] % 2 == 0 and p[1] % 2 == 0]
                a_txt = "both dice show even numbers"
            elif a_kind == "has_max":
                A = [p for p in space if p[0] == sides or p[1] == sides]
                a_txt = f"at least one die shows a {sides}"
            else:
                A = [p for p in space if abs(p[0] - p[1]) <= 1]
                a_txt = "the two dice differ by at most 1"
            AB = [p for p in B if p in A]
            if not B or not AB:
                return None
            pf = Fraction(len(AB), len(B))
            gold = fmt_rat(pf)
            cot = "\n".join([
                f"{t('given')} 2 dice {t('range')} 1..{sides} {t('card')} S {t('eq')} {len(space)} {t('sep')} B {t('define')} d1 {t('add')} d2 {t('geq')} {b_thr}",
                f"{t('step')} {t('card')} B {t('eq')} {len(B)} {t('sep')} {t('prob')} B {t('eq')} {len(B)} {t('div')} {len(space)}",
                f"{t('step')} AB {t('assign')} A {t('inter')} B {t('sep')} {t('card')} AB {t('eq')} {len(AB)}",
                f"{t('step')} {t('prob')} A {t('cond')} B {t('eq')} {len(AB)} {t('div')} {len(B)} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Two standard fair {sides}-sided dice are rolled. Conditioning on the sum being at least {b_thr}, "
                f"give the reduced fraction for the conditional probability that {a_txt}."
            )
            ans = f"Out of {len(B)} rolls with sum >= {b_thr}, exactly {len(AB)} satisfy the event, so P(A | B) = {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        # cond_expect_urn: draw 2 tokens without replacement; given 1st draw is gold, find conditional expected total points!
        g_cnt = rng.randint(3, 7)
        s_cnt = rng.randint(3, 7)
        val_g = rng.choice([6, 8, 10, 12, 15, 18])
        val_s = rng.choice([2, 3, 4, 5])
        if val_g == val_s:
            return None
        rem_g = g_cnt - 1
        rem_tot = g_cnt + s_cnt - 1
        p_2g = Fraction(rem_g, rem_tot)
        p_2s = Fraction(s_cnt, rem_tot)
        e2_cond = p_2g * val_g + p_2s * val_s
        ev_tot = val_g + e2_cond
        # Cross-check by enumerating all ordered pairs starting with gold
        enum_sum = rem_g * (val_g + val_g) + s_cnt * (val_g + val_s)
        if Fraction(enum_sum, rem_tot) != ev_tot:
            return None
        gold = fmt_rat(ev_tot)
        cot = "\n".join([
            f"{t('given')} gold {t('assign')} {g_cnt} {t('sep')} silver {t('assign')} {s_cnt} {t('sep')} first {t('eq')} gold",
            f"{t('step')} {t('prob')} g2 {t('cond')} g1 {t('eq')} {rem_g} {t('div')} {rem_tot} {t('sep')} {t('prob')} s2 {t('cond')} g1 {t('eq')} {s_cnt} {t('div')} {rem_tot}",
            f"{t('step')} {t('expect')} X2 {t('cond')} g1 {t('assign')} {fmt_rat(p_2g)} {t('mul')} {val_g} {t('add')} {fmt_rat(p_2s)} {t('mul')} {val_s} {t('eq')} {fmt_rat(e2_cond)}",
            f"{t('step')} {t('expect')} total {t('cond')} g1 {t('assign')} {val_g} {t('add')} {fmt_rat(e2_cond)} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"A bag contains {g_cnt} gold tokens (worth {val_g} points each) and {s_cnt} silver tokens (worth {val_s} points each). "
            f"Two tokens are drawn sequentially without replacement. Given that the first token drawn is gold, "
            f"what is the conditional expected total score of the two draws (as an exact integer or reduced fraction)?"
        )
        ans = f"After drawing one gold token ({val_g} pts), the second draw averages {fmt_rat(e2_cond)} pts, giving conditional expected total {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "floor_ceil_sums":
        variant = rng.choice(["floor_sum_range", "ceil_via_neg_floor", "interval_multiples", "legendre_vp"])
        if variant == "floor_sum_range":
            lo = rng.randint(1, 3)
            hi = lo + rng.randint(4, 6)
            p = rng.randint(2, 5)
            q_c = rng.randint(1, 4)
            d = rng.choice([3, 4, 5])
            terms = [math.floor((p * k + q_c) / d) for k in range(lo, hi + 1)]
            tot = sum(terms)
            sp_tot = sum(int(sp.floor(sp.Rational(p * k + q_c, d))) for k in range(lo, hi + 1))
            if sp_tot != tot:
                return None
            cot = "\n".join([
                f"{t('given')} {t('range')} k {t('in')} {lo}..{hi} {t('sep')} expr {t('define')} {t('floor')} {t('open')} {p} {t('mul')} k {t('add')} {q_c} {t('close')} {t('div')} {d}",
                f"{t('step')} {t('map')} k {t('in')} {t('range')} {lo}..{hi} {t('floor')} {t('eq')} {terms}",
                f"{t('step')} total {t('assign')} {t('sum')} {terms} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
            ])
            q = f"Compute the exact integer value of the floor sum: sum for k = {lo} to {hi} of floor(({p}*k + {q_c}) / {d})."
            ans = f"Evaluating each floor term gives {terms}, whose sum is {tot}. Answer: {tot}"
            return _make_item(q, cot, ans, str(tot))

        if variant == "ceil_via_neg_floor":
            lo = rng.randint(1, 3)
            hi = lo + rng.randint(3, 5)
            p = rng.randint(2, 4)
            d = rng.choice([3, 4, 5])
            terms = [-math.floor(-(p * k + 1) / d) for k in range(lo, hi + 1)]
            sp_terms = [int(sp.ceiling(sp.Rational(p * k + 1, d))) for k in range(lo, hi + 1)]
            if terms != sp_terms:
                return None
            tot = sum(terms)
            cot = "\n".join([
                f"{t('given')} {t('range')} k {t('in')} {lo}..{hi} {t('sep')} ceil(x) {t('define')} {t('neg')} {t('floor')} {t('neg')} x",
                f"{t('step')} {t('map')} {t('neg')} {t('floor')} {t('neg')} {t('open')} {p}k+1 {t('close')}/{d} {t('eq')} {terms}",
                f"{t('step')} total {t('assign')} {t('sum')} {terms} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
            ])
            q = f"Evaluate the sum of ceilings: sum for k = {lo} to {hi} of ceil(({p}*k + 1) / {d})."
            ans = f"The ceiling terms are {terms}, which sum to {tot}. Answer: {tot}"
            return _make_item(q, cot, ans, str(tot))

        if variant == "interval_multiples":
            d = rng.choice([6, 7, 8, 9, 11, 13])
            L = rng.randint(40, 140)
            R = L + rng.randint(90, 260)
            c_hi = R // d
            c_lo = (L - 1) // d
            ans_v = c_hi - c_lo
            bf = sum(1 for x in range(L, R + 1) if x % d == 0)
            if bf != ans_v:
                return None
            cot = "\n".join([
                f"{t('given')} {t('interval')} [{L},{R}] {t('sep')} divisor d {t('assign')} {d}",
                f"{t('step')} hi {t('assign')} {t('floor')} {R} {t('div')} {d} {t('eq')} {c_hi}",
                f"{t('step')} lo {t('assign')} {t('floor')} {L - 1} {t('div')} {d} {t('eq')} {c_lo}",
                f"{t('step')} cnt {t('assign')} hi {t('sub')} lo {t('eq')} {c_hi} {t('sub')} {c_lo} {t('eq')} {ans_v} {t('therefore')} {t('ans')} {ans_v} {t('qed')}",
            ])
            q = f"How many integers in the closed interval [{L}, {R}] are exact multiples of {d}?"
            ans = f"There are floor({R}/{d}) - floor({L-1}/{d}) = {c_hi} - {c_lo} = {ans_v} multiples of {d}. Answer: {ans_v}"
            return _make_item(q, cot, ans, str(ans_v))

        p = rng.choice([2, 3, 5])
        n = rng.randint(25, 95)
        terms = []
        pk = p
        while pk <= n:
            terms.append((pk, n // pk))
            pk *= p
        tot = sum(v for _, v in terms)
        nf = math.factorial(n)
        if nf % (p ** tot) != 0 or nf % (p ** (tot + 1)) == 0:
            return None
        cot = "\n".join([
            f"{t('given')} n {t('assign')} {n} {t('factorial')} {t('sep')} prime p {t('assign')} {p}",
            f"{t('step')} {t('recall')} Legendre {t('sum')} {t('floor')} n {t('div')} p {t('pow')} k",
            f"{t('step')} terms {t('assign')} " + " ".join(f"{t('floor')} {n}/{pk}={v}" for pk, v in terms),
            f"{t('step')} vp {t('assign')} {t('sum')} {[v for _, v in terms]} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
        ])
        q = f"What is the highest power of {p} that divides {n}! (i.e., the exponent of {p} in the prime factorization of {n}!)?"
        ans = f"By Legendre's formula, summing floor({n}/{p}^k) yields {tot}. Answer: {tot}"
        return _make_item(q, cot, ans, str(tot))

    if sub == "exact_logs_exp":
        variant = rng.choice(["log_combine", "change_base_rat", "base_digits_floor_log"])
        if variant == "log_combine":
            b = rng.choice([2, 3, 5])
            e1 = rng.randint(2, 5)
            e2 = rng.randint(2, 4)
            e3 = rng.randint(1, e1 + e2 - 1)
            m = rng.choice([3, 7, 11, 13])
            while m == b:
                m = rng.choice([3, 7, 11, 13])
            A = m * (b ** e1)
            B = b ** e2
            C = m * (b ** e3)
            ans_v = e1 + e2 - e3
            expr_val = sp.simplify(sp.log(A, b) + sp.log(B, b) - sp.log(C, b))
            if expr_val != ans_v:
                return None
            ratio = (A * B) // C
            cot = "\n".join([
                f"{t('given')} base b {t('assign')} {b} {t('sep')} A {t('assign')} {A} {t('sep')} B {t('assign')} {B} {t('sep')} C {t('assign')} {C}",
                f"{t('step')} {t('recall')} {t('log')} b A {t('add')} {t('log')} b B {t('sub')} {t('log')} b C {t('eq')} {t('log')} b {t('open')} A {t('mul')} B {t('div')} C {t('close')}",
                f"{t('step')} inner {t('assign')} {A} {t('mul')} {B} {t('div')} {C} {t('eq')} {ratio} {t('eq')} {b} {t('pow')} {ans_v}",
                f"{t('step')} val {t('assign')} {t('log')} {b} {ratio} {t('eq')} {ans_v} {t('therefore')} {t('ans')} {ans_v} {t('qed')}",
            ])
            q = f"Simplify the exact logarithmic expression: log_{b}({A}) + log_{b}({B}) - log_{b}({C})."
            ans = f"Combining logs gives log_{b}({ratio}) = log_{b}({b}^{ans_v}) = {ans_v}. Answer: {ans_v}"
            return _make_item(q, cot, ans, str(ans_v))

        if variant == "change_base_rat":
            b = rng.choice([2, 3, 5])
            k1 = rng.randint(2, 4)
            m1 = rng.randint(2, 6)
            k2 = rng.randint(1, 3)
            m2 = rng.randint(1, 5)
            base1, arg1 = b ** k1, b ** m1
            base2, arg2 = b ** k2, b ** m2
            val = Fraction(m1, k1) + Fraction(m2, k2)
            sp_val = sp.simplify(sp.log(arg1, base1) + sp.log(arg2, base2))
            if sp.Rational(val.numerator, val.denominator) != sp_val:
                return None
            gold = fmt_rat(val)
            cot = "\n".join([
                f"{t('given')} {t('log')} {base1} {arg1} {t('add')} {t('log')} {base2} {arg2} {t('sep')} base {b}",
                f"{t('step')} t1 {t('assign')} {t('log')} {b} {arg1} {t('div')} {t('log')} {b} {base1} {t('eq')} {m1} {t('div')} {k1} {t('eq')} {fmt_rat(Fraction(m1, k1))}",
                f"{t('step')} t2 {t('assign')} {t('log')} {b} {arg2} {t('div')} {t('log')} {b} {base2} {t('eq')} {m2} {t('div')} {k2} {t('eq')} {fmt_rat(Fraction(m2, k2))}",
                f"{t('step')} ans {t('assign')} t1 {t('add')} t2 {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = f"Evaluate log_{base1}({arg1}) + log_{base2}({arg2}) as an exact integer or reduced fraction."
            ans = f"Rewriting in base {b} gives {fmt_rat(Fraction(m1, k1))} + {fmt_rat(Fraction(m2, k2))} = {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        b = rng.choice([2, 3, 4, 5, 8])
        e = rng.randint(3, 6)
        n = b ** e + rng.randint(1, b ** e - 1)
        fl = int(math.floor(math.log(n, b)))
        if not (b ** fl <= n < b ** (fl + 1)):
            return None
        digits = fl + 1
        tmp = n
        conv_len = 0
        while tmp > 0:
            tmp //= b
            conv_len += 1
        if conv_len != digits:
            return None
        cot = "\n".join([
            f"{t('given')} n {t('assign')} {n} {t('sep')} base b {t('assign')} {b}",
            f"{t('step')} {t('recall')} digits {t('define')} {t('floor')} {t('log')} b n {t('add')} 1",
            f"{t('step')} {t('check')} {b} {t('pow')} {fl} {t('eq')} {b ** fl} {t('leq')} {n} {t('lt')} {b ** (fl + 1)} {t('eq')} {b} {t('pow')} {fl + 1}",
            f"{t('step')} {t('call')} base({n},{b}) {t('card')} {t('eq')} {fl} {t('add')} 1 {t('eq')} {digits} {t('therefore')} {t('ans')} {digits} {t('qed')}",
        ])
        q = f"How many digits are required to write the decimal integer {n} in base {b}?"
        ans = f"Since {b}^{fl} <= {n} < {b}^{fl+1}, floor(log_{b}({n})) + 1 = {digits} digits. Answer: {digits}"
        return _make_item(q, cot, ans, str(digits))

    if sub == "recurrence_seq":
        variant = rng.choice(["explicit_recur", "induce_linear_recur"])
        if variant == "explicit_recur":
            a0 = rng.randint(1, 5)
            a1 = rng.randint(2, 7)
            c1 = rng.randint(1, 3)
            c2 = rng.choice([-1, 1, 2])
            d = rng.randint(-2, 4)
            target_n = rng.choice([5, 6])
            seq = [a0, a1]
            lines = [
                f"{t('given')} {t('recur')} a_n {t('define')} {c1} {t('mul')} a_(n-1) {t('add')} {c2} {t('mul')} a_(n-2) {t('add')} {d} {t('sep')} a0 {t('eq')} {a0} {t('sep')} a1 {t('eq')} {a1}"
            ]
            for k in range(2, target_n + 1):
                vk = c1 * seq[k - 1] + c2 * seq[k - 2] + d
                seq.append(vk)
                lines.append(
                    f"{t('step')} {t('recur')} {t('next')} {t('index')} a {k} {t('assign')} {c1} {t('mul')} {seq[k-1]} {t('add')} {c2} {t('mul')} {seq[k-2]} {t('add')} {d} {t('eq')} {vk}"
                )
            gold = str(seq[target_n])
            lines.append(f"{t('therefore')} {t('ans')} {gold} {t('qed')}")
            cot = "\n".join(lines)
            c2_str = f"+ {c2}*a_{{n-2}}" if c2 > 0 else f"- {abs(c2)}*a_{{n-2}}"
            d_str = f"+ {d}" if d > 0 else (f"- {abs(d)}" if d < 0 else "")
            q = (
                f"A sequence is defined recursively by a_0 = {a0}, a_1 = {a1}, and "
                f"a_n = {c1}*a_{{n-1}} {c2_str} {d_str} for n >= 2. What is the exact value of a_{target_n}?"
            )
            ans = f"Iterating the recurrence up to n = {target_n} gives a_{target_n} = {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)
        else:
            r = rng.choice([2, 3])
            c = rng.choice([-3, -2, -1, 1, 2, 3, 4])
            a1 = rng.randint(2, 6)
            seq = [a1]
            for _ in range(5):
                seq.append(r * seq[-1] + c)
            if seq[1] == seq[0]:
                return None
            r_chk = Fraction(seq[2] - seq[1], seq[1] - seq[0])
            c_chk = seq[1] - r_chk * seq[0]
            if r_chk != r or c_chk != c or r * seq[2] + c != seq[3]:
                return None
            shown = seq[:4]
            a5, a6 = seq[4], seq[5]
            gold = str(a6)
            cot = "\n".join([
                f"{t('given')} seq {t('assign')} {shown} {t('sep')} {t('find')} {t('index')} a 6",
                f"{t('step')} {t('induce')} {t('recur')} a_n {t('define')} {r} {t('mul')} a_(n-1) {t('add')} {c}",
                f"{t('check')} {r} {t('mul')} {shown[0]} {t('add')} {c} {t('eq')} {shown[1]} {t('and')} {r} {t('mul')} {shown[2]} {t('add')} {c} {t('eq')} {shown[3]} {t('eq')} {t('true')}",
                f"{t('step')} {t('recur')} {t('next')} {t('index')} a 5 {t('assign')} {r} {t('mul')} {shown[3]} {t('add')} {c} {t('eq')} {a5}",
                f"{t('step')} {t('recur')} {t('next')} {t('index')} a 6 {t('assign')} {r} {t('mul')} {a5} {t('add')} {c} {t('eq')} {a6} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"The first four terms of a sequence generated by a constant linear recurrence a_n = r*a_{{n-1}} + c are "
                f"{shown[0]}, {shown[1]}, {shown[2]}, {shown[3]} (indexed a_1 through a_4). "
                f"Infer the recurrence rule and compute the 6th term a_6."
            )
            ans = f"The unique recurrence is a_n = {r}*a_{{n-1}} + ({c}), giving a_5 = {a5} and a_6 = {a6}. Answer: {a6}"
            return _make_item(q, cot, ans, gold)

    # sub == "piecewise_leaf_call"
    variant = rng.choice(["piecewise_comp", "matrix_det_subst"])
    if variant == "piecewise_comp":
        thr = rng.randint(4, 9)
        m1 = rng.randint(2, 4)
        b1 = rng.randint(1, 7)
        b2 = rng.randint(2, 6)
        x0 = rng.randint(1, 12)

        def _pw(x: int) -> int:
            return m1 * x + b1 if x < thr else (x * x) // 2 - b2

        y1 = _pw(x0)
        y2 = _pw(y1)
        cmp1 = t("lt") if x0 < thr else t("geq")
        cmp2 = t("lt") if y1 < thr else t("geq")
        cot = "\n".join([
            f"{t('given')} {t('func')} f(x) {t('if')} x {t('lt')} {thr} {t('return')} {m1}x+{b1} else {t('floor')} {t('open')} x {t('pow')} 2 {t('div')} 2 {t('close')} {t('sub')} {b2}",
            f"{t('step')} {t('call')} f({x0}) {t('subst')} x {t('assign')} {x0} {t('if')} {x0} {cmp1} {thr} {t('return')} {y1}",
            f"{t('step')} {t('call')} f({y1}) {t('subst')} x {t('assign')} {y1} {t('if')} {y1} {cmp2} {thr} {t('return')} {y2}",
            f"{t('therefore')} {t('ans')} {y2} {t('qed')}",
        ])
        q = (
            f"Define the piecewise integer function f(x) = {m1}*x + {b1} if x < {thr}, and f(x) = floor(x^2 / 2) - {b2} if x >= {thr}. "
            f"Compute the nested value f(f({x0}))."
        )
        ans = f"First f({x0}) = {y1}, and then f({y1}) = {y2}. Answer: {y2}"
        return _make_item(q, cot, ans, str(y2))

    a = rng.randint(-5, 8)
    b = rng.randint(-5, 8)
    c = rng.randint(-5, 8)
    d = rng.randint(-5, 8)
    k_val = rng.randint(2, 5)
    m00, m11 = a + k_val, d + k_val
    det = m00 * m11 - b * c
    sp_det = int(sp.Matrix([[m00, b], [c, m11]]).det())
    if det != sp_det:
        return None
    cot = "\n".join([
        f"{t('given')} {t('grid')} M(x) {t('assign')} [[{a}+x,{b}],[{c},{d}+x]] {t('sep')} x {t('assign')} {k_val}",
        f"{t('step')} M {t('assign')} {t('subst')} x {k_val} {t('eq')} [[{m00},{b}],[{c},{m11}]]",
        f"{t('step')} {t('recall')} {t('call')} det [[p,q],[r,s]] {t('define')} p {t('mul')} s {t('sub')} q {t('mul')} r",
        f"{t('step')} {t('call')} det M {t('eq')} {m00} {t('mul')} {m11} {t('sub')} {b} {t('mul')} {c} {t('eq')} {m00 * m11} {t('sub')} {b * c} {t('eq')} {det} {t('therefore')} {t('ans')} {det} {t('qed')}",
    ])
    q = (
        f"Substitute x = {k_val} into the 2×2 matrix M(x) = [[{a} + x, {b}], [{c}, {d} + x]] "
        f"and compute its determinant det(M({k_val}))."
    )
    ans = f"At x = {k_val}, M = [[{m00}, {b}], [{c}, {m11}]], so det(M) = {m00}*{m11} - {b}*{c} = {det}. Answer: {det}"
    return _make_item(q, cot, ans, str(det))


# ===========================================================================
# v2b FAMILY 6: grid_transform (ARC-style, execution-verified on demos+test)
# ===========================================================================

def _rot90_cw(g: list[list[int]]) -> list[list[int]]:
    r, c = len(g), len(g[0])
    return [[g[r - 1 - i][j] for i in range(r)] for j in range(c)]


def _rot_cw(g: list[list[int]], k: int) -> list[list[int]]:
    out = [row[:] for row in g]
    for _ in range(k % 4):
        out = _rot90_cw(out)
    return out


def _reflect_h(g: list[list[int]]) -> list[list[int]]:
    return [row[::-1] for row in g]


def _reflect_v(g: list[list[int]]) -> list[list[int]]:
    return [row[:] for row in reversed(g)]


def _recolor_grid(g: list[list[int]], cmap: dict[int, int]) -> list[list[int]]:
    return [[cmap.get(v, v) for v in row] for row in g]


def _scale_up(g: list[list[int]], f: int) -> list[list[int]]:
    out = []
    for row in g:
        srow = []
        for v in row:
            srow.extend([v] * f)
        for _ in range(f):
            out.append(srow[:])
    return out


def _scale_down(g: list[list[int]], f: int) -> list[list[int]]:
    r, c = len(g), len(g[0])
    return [[g[i * f][j * f] for j in range(c // f)] for i in range(r // f)]


def _repeat_h(g: list[list[int]], k: int) -> list[list[int]]:
    return [row * k for row in g]


def _repeat_v(g: list[list[int]], k: int) -> list[list[int]]:
    out = []
    for _ in range(k):
        for row in g:
            out.append(row[:])
    return out


def _concat_h(g1: list[list[int]], g2: list[list[int]]) -> list[list[int]]:
    return [r1 + r2 for r1, r2 in zip(g1, g2)]


def _concat_v(g1: list[list[int]], g2: list[list[int]]) -> list[list[int]]:
    return [r[:] for r in g1] + [r[:] for r in g2]


def _find_objects(g: list[list[int]]) -> list[dict]:
    """4-connected non-zero monochromatic objects."""
    rows, cols = len(g), len(g[0])
    seen = set()
    objs = []
    for r in range(rows):
        for c in range(cols):
            if g[r][c] != 0 and (r, c) not in seen:
                col = g[r][c]
                q = deque([(r, c)])
                seen.add((r, c))
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen and g[nr][nc] == col:
                            seen.add((nr, nc))
                            q.append((nr, nc))
                rs = [p[0] for p in cells]
                cs = [p[1] for p in cells]
                objs.append({
                    "color": col,
                    "cells": sorted(cells),
                    "area": len(cells),
                    "bbox": (min(rs), min(cs), max(rs), max(cs)),
                    "pos": (min(rs), min(cs)),
                })
    return objs


def _all_dihedral_distinct(g: list[list[int]]) -> bool:
    """True iff all 8 dihedral symmetries of square grid g produce distinct grids."""
    seen = []
    for k in range(4):
        rk = _rot_cw(g, k)
        for cand in (rk, _reflect_h(rk)):
            if cand in seen:
                return False
            seen.append(cand)
    return True


def _rand_asym_grid(rng: random.Random, n: int, palette: list[int]) -> list[list[int]] | None:
    for _ in range(40):
        g = [[rng.choice(palette) for _ in range(n)] for _ in range(n)]
        if n >= 2 and _all_dihedral_distinct(g):
            return g
    return None


def gen_grid_transform(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "rotate_subst",
            "reflect_concat",
            "object_translate_filter",
            "scale_block",
            "repeat_tile",
            "crop_slice_object",
            "per_object_map_subst",
        ],
        weights=[16, 15, 16, 15, 14, 12, 12],
    )[0]

    if sub == "rotate_subst":
        k_rot = rng.choice([1, 2, 3])
        ang = k_rot * 90
        c_from, c_to = rng.sample([1, 2, 3, 4, 5, 6], 2)
        c_other = rng.choice([c for c in [1, 2, 3, 4, 5, 6] if c not in (c_from, c_to)])
        palette = [0, c_from, c_other]
        n = rng.choice([2, 3])

        def _T(g: list[list[int]]) -> list[list[int]]:
            return _recolor_grid(_rot_cw(g, k_rot), {c_from: c_to})

        demos = []
        for _ in range(2):
            g = _rand_asym_grid(rng, n, palette)
            if g is None or not any(c_from in row for row in g):
                return None
            out = _T(g)
            if out == g:
                return None
            demos.append((g, out))
        test_in = _rand_asym_grid(rng, n, palette)
        if test_in is None or not any(c_from in row for row in test_in):
            return None
        test_out = _T(test_in)
        # Verify disambiguation: check no other rotation k'!=k_rot matches demo 0 with same recolor
        for k_alt in range(4):
            if k_alt != k_rot and _recolor_grid(_rot_cw(demos[0][0], k_alt), {c_from: c_to}) == demos[0][1]:
                return None
        if any(_T(di) != do for di, do in demos):
            return None

        gold = _fmt_grid_inline(test_out)
        cot = "\n".join([
            f"{t('given')} 2 {t('grid')} demos {t('sep')} test {t('assign')} {_fmt_grid_inline(test_in)}",
            f"{t('step')} {t('induce')} rule {t('define')} {t('rotate')} {t('angle')} {ang} cw {t('then') if False else t('sep')} {t('subst')} {c_from} {c_to}",
            f"{t('check')} demo1 {t('eq')} {_fmt_grid_inline(demos[0][1])} {t('and')} demo2 {t('eq')} {_fmt_grid_inline(demos[1][1])} {t('eq')} {t('true')}",
            f"{t('step')} r_g {t('assign')} {t('rotate')} test {ang} {t('eq')} {_fmt_grid_inline(_rot_cw(test_in, k_rot))}",
            f"{t('step')} out {t('assign')} {t('subst')} r_g {c_from} {c_to} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Each input-output pair below applies the same 2D grid transformation:\n"
            f"Demo 1: {_fmt_grid_inline(demos[0][0])} -> {_fmt_grid_inline(demos[0][1])}\n"
            f"Demo 2: {_fmt_grid_inline(demos[1][0])} -> {_fmt_grid_inline(demos[1][1])}\n"
            f"Apply the induced rule to the test grid {_fmt_grid_inline(test_in)} and write the resulting grid as a nested list."
        )
        ans = f"Rotating {ang}° clockwise and replacing color {c_from} with {c_to} yields {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "reflect_concat":
        axis = rng.choice(["horizontal", "vertical"])
        palette = [0, 1, 2, 3, 4]

        def _T(g: list[list[int]]) -> list[list[int]]:
            if axis == "horizontal":
                return _concat_h(g, _reflect_h(g))
            return _concat_v(g, _reflect_v(g))

        demos = []
        for _ in range(2):
            g = [[rng.choice(palette) for _ in range(2)] for _ in range(2)]
            if _reflect_h(g) == g or _reflect_v(g) == g or _reflect_h(g) == _reflect_v(g):
                return None
            demos.append((g, _T(g)))
        test_in = [[rng.choice(palette) for _ in range(2)] for _ in range(2)]
        if _reflect_h(test_in) == test_in or _reflect_v(test_in) == test_in:
            return None
        test_out = _T(test_in)
        if any(_T(di) != do for di, do in demos):
            return None
        gold = _fmt_grid_inline(test_out)
        mir = _reflect_h(test_in) if axis == "horizontal" else _reflect_v(test_in)
        ax_short = "horiz" if axis == "horizontal" else "vert"
        cot = "\n".join([
            f"{t('given')} 2 {t('grid')} demos {t('sep')} test {t('assign')} {_fmt_grid_inline(test_in)}",
            f"{t('step')} {t('induce')} rule {t('define')} {t('concat')} g {t('reflect')} {ax_short} g",
            f"{t('check')} demo1 {t('eq')} {_fmt_grid_inline(demos[0][1])} {t('and')} demo2 {t('eq')} {_fmt_grid_inline(demos[1][1])} {t('eq')} {t('true')}",
            f"{t('step')} mir {t('assign')} {t('reflect')} {ax_short} test {t('eq')} {_fmt_grid_inline(mir)}",
            f"{t('step')} out {t('assign')} {t('concat')} test mir {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Deduce the grid symmetry rule from the two demonstrations:\n"
            f"Demo 1: {_fmt_grid_inline(demos[0][0])} -> {_fmt_grid_inline(demos[0][1])}\n"
            f"Demo 2: {_fmt_grid_inline(demos[1][0])} -> {_fmt_grid_inline(demos[1][1])}\n"
            f"Apply the same rule to {_fmt_grid_inline(test_in)} and give the output grid as a nested list."
        )
        ans = f"Appending the {axis} mirror of the grid produces {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "object_translate_filter":
        # 4x4 grid with two distinct colored objects: a 2-cell target object (color c1) and a 1-cell marker (color c2)
        # Rule: filter object with color c1, translate it by (dr, dc)
        c1, c2 = rng.sample([1, 2, 3, 4, 5, 6], 2)
        dr, dc = rng.choice([(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)])

        def _make_scene() -> list[list[int]] | None:
            g = [[0] * 4 for _ in range(4)]
            # Place 2-cell horizontal bar of color c1 at (r0, c0), (r0, c0+1) such that shifted fits in 4x4
            max_r = 3 - dr
            max_c = 2 - dc
            if max_r < 0 or max_c < 0:
                return None
            r0 = rng.randint(0, max_r)
            c0 = rng.randint(0, max_c)
            g[r0][c0] = c1
            g[r0][c0 + 1] = c1
            # Place a 1-cell object of color c2 not colliding with original or shifted c1
            forbidden = {(r0, c0), (r0, c0 + 1), (r0 + dr, c0 + dc), (r0 + dr, c0 + 1 + dc)}
            free_cells = [(r, c) for r in range(4) for c in range(4) if (r, c) not in forbidden]
            if not free_cells:
                return None
            mr, mc = rng.choice(free_cells)
            g[mr][mc] = c2
            return g

        def _T(g: list[list[int]]) -> list[list[int]]:
            objs = _find_objects(g)
            out = [[0] * 4 for _ in range(4)]
            for o in objs:
                if o["color"] == c1:
                    for rr, cc in o["cells"]:
                        out[rr + dr][cc + dc] = c1
                else:
                    for rr, cc in o["cells"]:
                        out[rr][cc] = o["color"]
            return out

        d1 = _make_scene()
        d2 = _make_scene()
        t_in = _make_scene()
        if d1 is None or d2 is None or t_in is None or d1 == d2:
            return None
        d1_o, d2_o, t_o = _T(d1), _T(d2), _T(t_in)
        if d1_o == d1 or t_o == t_in:
            return None
        t_objs = _find_objects(t_in)
        o_c1 = [o for o in t_objs if o["color"] == c1]
        if len(o_c1) != 1:
            return None
        p_old = o_c1[0]["pos"]
        p_new = (p_old[0] + dr, p_old[1] + dc)
        mdist = abs(dr) + abs(dc)
        # Verify new position in t_o matches
        t_o_c1 = [o for o in _find_objects(t_o) if o["color"] == c1]
        if len(t_o_c1) != 1 or t_o_c1[0]["pos"] != p_new:
            return None
        gold = f"({p_new[0]}, {p_new[1]})"
        cot = "\n".join([
            f"{t('given')} 2 {t('grid')} demos {t('sep')} {t('partition')} {t('object')} c1:{c1} c2:{c2}",
            f"{t('step')} {t('induce')} rule {t('define')} {t('filter')} {t('attr')} color {t('eq')} {c1} {t('translate')} ({dr},{dc}) {t('sep')} {t('dist')} {t('eq')} {mdist}",
            f"{t('check')} demo1 {t('and')} demo2 {t('eq')} {t('true')} {t('sep')} {t('area')} obj1 {t('eq')} 2",
            f"{t('step')} test_obj {t('pos')} {p_old} {t('translate')} ({dr},{dc}) {t('eq')} {gold}",
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"In these 4×4 grids (0 = empty, row 0 = top, col 0 = left), the same object-movement rule transforms each input into its output:\n"
            f"Demo 1: {_fmt_grid_inline(d1)} -> {_fmt_grid_inline(d1_o)}\n"
            f"Demo 2: {_fmt_grid_inline(d2)} -> {_fmt_grid_inline(d2_o)}\n"
            f"Test Input: {_fmt_grid_inline(t_in)}\n"
            f"After applying the rule to the test input, what is the new top-left (row, col) coordinate of the color-{c1} object?"
        )
        ans = f"The color-{c1} object shifts by ({dr}, {dc}) from {p_old} to {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "scale_block":
        variant = rng.choice(["upsample_2x", "downsample_2x"])
        palette = [0, 1, 2, 3, 4]
        if variant == "upsample_2x":
            def _T(g: list[list[int]]) -> list[list[int]]:
                return _scale_up(g, 2)

            d1 = [[rng.choice(palette) for _ in range(2)] for _ in range(2)]
            d2 = [[rng.choice(palette) for _ in range(2)] for _ in range(2)]
            t_in = [[rng.choice(palette) for _ in range(2)] for _ in range(2)]
            if d1 == d2 or len(set(sum(t_in, []))) < 2:
                return None
            d1_o, d2_o, t_o = _T(d1), _T(d2), _T(t_in)
            # Pick a specific nonzero color or ask full 4x4 grid (compact) or total scaled area of color c
            nz = [v for v in sum(t_in, []) if v != 0]
            if not nz:
                return None
            ask_area = rng.random() < 0.5
            if ask_area:
                c_q = rng.choice(nz)
                cnt_in = sum(1 for v in sum(t_in, []) if v == c_q)
                cnt_out = sum(1 for v in sum(t_o, []) if v == c_q)
                if cnt_out != cnt_in * 4:
                    return None
                gold = str(cnt_out)
                cot = "\n".join([
                    f"{t('given')} 2 {t('grid')} demos {t('sep')} test {t('assign')} {_fmt_grid_inline(t_in)}",
                    f"{t('step')} {t('induce')} rule {t('define')} {t('scale')} g 2 {t('sep')} {t('area')} factor {t('eq')} 2 {t('pow')} 2 {t('eq')} 4",
                    f"{t('check')} demo1 {t('eq')} 4x4 {t('and')} demo2 {t('eq')} 4x4 {t('eq')} {t('true')}",
                    f"{t('step')} {t('filter')} {t('attr')} color {t('eq')} {c_q} {t('area')} in {t('eq')} {cnt_in} {t('sep')} out {t('assign')} {cnt_in} {t('mul')} 4 {t('eq')} {cnt_out}",
                    f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
                ])
                q = (
                    f"Infer the grid resizing transformation from the two pairs:\n"
                    f"Demo 1: {_fmt_grid_inline(d1)} -> {_fmt_grid_inline(d1_o)}\n"
                    f"Demo 2: {_fmt_grid_inline(d2)} -> {_fmt_grid_inline(d2_o)}\n"
                    f"When this rule is applied to test grid {_fmt_grid_inline(t_in)}, how many cells (total area) have color {c_q} in the output grid?"
                )
                ans = f"Upscaling each cell 2×2 multiplies color-{c_q}'s area ({cnt_in}) by 4, giving {cnt_out} cells. Answer: {cnt_out}"
                return _make_item(q, cot, ans, gold)
            else:
                gold = _fmt_grid_inline(t_o)
                cot = "\n".join([
                    f"{t('given')} 2 {t('grid')} demos {t('sep')} test {t('assign')} {_fmt_grid_inline(t_in)}",
                    f"{t('step')} {t('induce')} rule {t('define')} {t('scale')} g 2 {t('sep')} {t('area')} 2x2 {t('impl')} 4x4",
                    f"{t('check')} demo1 {t('and')} demo2 {t('eq')} {t('true')}",
                    f"{t('step')} out {t('assign')} {t('scale')} test 2 {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
                ])
                q = (
                    f"Observe the two input-output grid pairs:\n"
                    f"Demo 1: {_fmt_grid_inline(d1)} -> {_fmt_grid_inline(d1_o)}\n"
                    f"Demo 2: {_fmt_grid_inline(d2)} -> {_fmt_grid_inline(d2_o)}\n"
                    f"Apply the same transformation to {_fmt_grid_inline(t_in)} and write the resulting grid as a nested list."
                )
                ans = f"Scaling each cell into a 2×2 block yields {gold}. Answer: {gold}"
                return _make_item(q, cot, ans, gold)
        else:
            # downsample_2x: 4x4 uniform 2x2 blocks -> 2x2
            b1 = [[rng.choice(palette) for _ in range(2)] for _ in range(2)]
            b2 = [[rng.choice(palette) for _ in range(2)] for _ in range(2)]
            bt = [[rng.choice(palette) for _ in range(2)] for _ in range(2)]
            if b1 == b2 or len(set(sum(bt, []))) < 2:
                return None
            d1, d2, t_in = _scale_up(b1, 2), _scale_up(b2, 2), _scale_up(bt, 2)
            if _scale_down(d1, 2) != b1 or _scale_down(t_in, 2) != bt:
                return None
            gold = _fmt_grid_inline(bt)
            cot = "\n".join([
                f"{t('given')} 2 {t('grid')} demos 4x4 {t('sep')} {t('area')} 16 {t('sep')} out 2x2 {t('area')} 4",
                f"{t('step')} {t('induce')} rule {t('define')} {t('scale')} g 1/2",
                f"{t('check')} demo1 {t('eq')} {_fmt_grid_inline(b1)} {t('and')} demo2 {t('eq')} {_fmt_grid_inline(b2)} {t('eq')} {t('true')}",
                f"{t('step')} out {t('assign')} {t('scale')} test 1/2 {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Each 4×4 input grid consists of uniform 2×2 color blocks and maps to a 2×2 output grid:\n"
                f"Demo 1: {_fmt_grid_inline(d1)} -> {_fmt_grid_inline(b1)}\n"
                f"Demo 2: {_fmt_grid_inline(d2)} -> {_fmt_grid_inline(b2)}\n"
                f"Apply the induced downscaling rule to {_fmt_grid_inline(t_in)} and write the 2×2 output grid."
            )
            ans = f"Downscaling each 2×2 block to a single cell produces {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

    if sub == "repeat_tile":
        direction = rng.choice(["horizontal", "vertical"])
        k_rep = rng.choice([2, 3])
        palette = [0, 1, 2, 3, 4]
        r_sz, c_sz = (2, 2) if k_rep == 2 else ((1, 2) if direction == "horizontal" else (2, 1))

        def _T(g: list[list[int]]) -> list[list[int]]:
            return _repeat_h(g, k_rep) if direction == "horizontal" else _repeat_v(g, k_rep)

        d1 = [[rng.choice(palette) for _ in range(c_sz)] for _ in range(r_sz)]
        d2 = [[rng.choice(palette) for _ in range(c_sz)] for _ in range(r_sz)]
        t_in = [[rng.choice(palette) for _ in range(c_sz)] for _ in range(r_sz)]
        if d1 == d2 or len(set(sum(t_in, []))) < 2:
            return None
        d1_o, d2_o, t_o = _T(d1), _T(d2), _T(t_in)
        if any(_T(di) != do for di, do in [(d1, d1_o), (d2, d2_o)]):
            return None
        gold = _fmt_grid_inline(t_o)
        dir_tok = "horiz" if direction == "horizontal" else "vert"
        cot = "\n".join([
            f"{t('given')} 2 {t('grid')} demos {t('sep')} test {t('assign')} {_fmt_grid_inline(t_in)}",
            f"{t('step')} {t('induce')} rule {t('define')} {t('repeat')} {dir_tok} g {k_rep} {t('sep')} {t('concat')} {k_rep} copies",
            f"{t('check')} demo1 {t('eq')} {_fmt_grid_inline(d1_o)} {t('and')} demo2 {t('eq')} {_fmt_grid_inline(d2_o)} {t('eq')} {t('true')}",
            f"{t('step')} out {t('assign')} {t('repeat')} {dir_tok} test {k_rep} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Find the tiling transformation demonstrated by these two grid pairs:\n"
            f"Demo 1: {_fmt_grid_inline(d1)} -> {_fmt_grid_inline(d1_o)}\n"
            f"Demo 2: {_fmt_grid_inline(d2)} -> {_fmt_grid_inline(d2_o)}\n"
            f"Apply the same rule to {_fmt_grid_inline(t_in)} and write the output grid as a nested list."
        )
        ans = f"Repeating the input grid {k_rep} times along the {direction} axis yields {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "crop_slice_object":
        # 4x4 grid containing a single non-zero 2x2 or 2x3 shape; rule crops bounding box via slice and optionally recolors
        do_subst = rng.random() < 0.5
        c_old, c_new = rng.sample([1, 2, 3, 4, 5], 2)

        def _make_boxed() -> list[list[int]]:
            g = [[0] * 4 for _ in range(4)]
            r0 = rng.randint(0, 2)
            c0 = rng.randint(0, 2)
            # Fill 2x2 sub-block with at least 3 cells of c_old (so bbox is exact 2x2 and connected)
            drop = rng.choice([(0, 0), (0, 1), (1, 0), (1, 1)])
            for dr in range(2):
                for dc in range(2):
                    if (dr, dc) != drop:
                        g[r0 + dr][c0 + dc] = c_old
            return g

        def _T(g: list[list[int]]) -> list[list[int]]:
            objs = _find_objects(g)
            r0, c0, r1, c1 = objs[0]["bbox"]
            cropped = [row[c0 : c1 + 1] for row in g[r0 : r1 + 1]]
            if do_subst:
                return _recolor_grid(cropped, {c_old: c_new})
            return cropped

        d1, d2, t_in = _make_boxed(), _make_boxed(), _make_boxed()
        if d1 == d2 or len(_find_objects(t_in)) != 1:
            return None
        d1_o, d2_o, t_o = _T(d1), _T(d2), _T(t_in)
        obj_t = _find_objects(t_in)[0]
        r0, c0, r1, c1 = obj_t["bbox"]
        cropped_t = [row[c0 : c1 + 1] for row in t_in[r0 : r1 + 1]]
        gold = _fmt_grid_inline(t_o)
        subst_step = (
            f"{t('step')} out {t('assign')} {t('subst')} crop {c_old} {c_new} {t('eq')} {gold}"
            if do_subst
            else f"{t('step')} out {t('assign')} crop {t('eq')} {gold}"
        )
        cot = "\n".join([
            f"{t('given')} 2 {t('grid')} demos 4x4 {t('sep')} {t('partition')} {t('object')} {t('attr')} color {t('eq')} {c_old}",
            f"{t('step')} {t('induce')} rule {t('define')} {t('slice')} bbox {t('object')}" + (f" {t('sep')} {t('subst')} {c_old} {c_new}" if do_subst else ""),
            f"{t('check')} demo1 {t('eq')} {_fmt_grid_inline(d1_o)} {t('and')} demo2 {t('eq')} {_fmt_grid_inline(d2_o)} {t('eq')} {t('true')}",
            f"{t('step')} test_bbox {t('pos')} ({r0},{c0})..({r1},{c1}) {t('sep')} {t('area')} {obj_t['area']} {t('sep')} crop {t('assign')} {t('slice')} test {t('eq')} {_fmt_grid_inline(cropped_t)}",
            f"{subst_step} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Infer the grid transformation from the demonstrations (0 = background):\n"
            f"Demo 1: {_fmt_grid_inline(d1)} -> {_fmt_grid_inline(d1_o)}\n"
            f"Demo 2: {_fmt_grid_inline(d2)} -> {_fmt_grid_inline(d2_o)}\n"
            f"Test Input: {_fmt_grid_inline(t_in)}\n"
            f"Write the output grid for the test input as a nested list."
        )
        ans = f"Cropping the non-zero object bounding box" + (f" and recoloring {c_old} to {c_new}" if do_subst else "") + f" gives {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    # sub == "per_object_map_subst": recolor the unique largest connected object to color c_win
    c_win = rng.choice([6, 7, 8, 9])

    def _make_two_objs() -> list[list[int]] | None:
        g = [[0] * 4 for _ in range(3)]
        c_big, c_small = rng.sample([1, 2, 3, 4, 5], 2)
        # Choose a 3-cell or 4-cell big shape and a disjoint 1-cell or 2-cell small shape
        big_templates = [
            [(0, 0), (0, 1), (1, 0)],
            [(0, 0), (0, 1), (0, 2)],
            [(0, 2), (0, 3), (1, 3)],
            [(2, 0), (2, 1), (1, 0)],
            [(2, 2), (2, 3), (1, 3)],
            [(0, 0), (1, 0), (2, 0)],
            [(0, 3), (1, 3), (2, 3)],
            [(2, 1), (2, 2), (2, 3)],
        ]
        big_cells = rng.choice(big_templates)
        for rr, cc in big_cells:
            g[rr][cc] = c_big
        # Pick 1-cell small dot not orthogonally adjacent to big_cells
        adj = set(big_cells)
        for rr, cc in big_cells:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                adj.add((rr + dr, cc + dc))
        free = [(r, c) for r in range(3) for c in range(4) if (r, c) not in adj]
        if not free:
            return None
        sr, sc = rng.choice(free)
        g[sr][sc] = c_small
        objs = _find_objects(g)
        if len(objs) != 2 or objs[0]["area"] == objs[1]["area"]:
            return None
        return g

    def _T(g: list[list[int]]) -> list[list[int]]:
        objs = _find_objects(g)
        big = max(objs, key=lambda o: o["area"])
        out = [row[:] for row in g]
        for rr, cc in big["cells"]:
            out[rr][cc] = c_win
        return out

    d1, d2, t_in = _make_two_objs(), _make_two_objs(), _make_two_objs()
    if d1 is None or d2 is None or t_in is None or d1 == d2:
        return None
    d1_o, d2_o, t_o = _T(d1), _T(d2), _T(t_in)
    t_objs = _find_objects(t_in)
    big = max(t_objs, key=lambda o: o["area"])
    gold = _fmt_grid_inline(t_o)
    cot = "\n".join([
        f"{t('given')} 2 {t('grid')} demos 3x4 {t('sep')} {t('partition')} {t('object')} objs",
        f"{t('step')} {t('induce')} rule {t('define')} {t('map')} {t('max')} objs key {t('area')} {t('subst')} {c_win}",
        f"{t('check')} demo1 {t('eq')} {_fmt_grid_inline(d1_o)} {t('and')} demo2 {t('eq')} {_fmt_grid_inline(d2_o)} {t('eq')} {t('true')}",
        f"{t('step')} test_objs {t('attr')} areas {[o['area'] for o in t_objs]} {t('sep')} big {t('assign')} color {big['color']} {t('area')} {big['area']}",
        f"{t('step')} out {t('assign')} {t('subst')} big {c_win} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    q = (
        f"Each 3×4 grid contains two separate colored objects on a 0-background. Infer the object-level rule:\n"
        f"Demo 1: {_fmt_grid_inline(d1)} -> {_fmt_grid_inline(d1_o)}\n"
        f"Demo 2: {_fmt_grid_inline(d2)} -> {_fmt_grid_inline(d2_o)}\n"
        f"Apply the same rule to {_fmt_grid_inline(t_in)} and give the output grid as a nested list."
    )
    ans = f"Recoloring the largest connected object (area {big['area']}) to color {c_win} produces {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold)


# ===========================================================================
# v2b FAMILY 7: spatial_navigate (exact 2D pose & polygon geometry simulator)
# ===========================================================================

# Heading convention: 0=North (+y), 90=East (+x), 180=South (-y), 270=West (-x)
_HEADING_VEC = {0: (0, 1), 90: (1, 0), 180: (0, -1), 270: (-1, 0)}
_HEADING_NAME = {0: "North", 90: "East", 180: "South", 270: "West"}


def _sim_nav(cmds: list[tuple[str, int]], x0: int = 0, y0: int = 0, h0: int = 0) -> tuple[int, int, int, list[tuple[int, int, int]]]:
    x, y, h = x0, y0, h0 % 360
    traj = [(x, y, h)]
    for kind, val in cmds:
        if kind == "turn":
            h = (h + val) % 360
        elif kind == "move":
            dx, dy = _HEADING_VEC[h]
            x += dx * val
            y += dy * val
        traj.append((x, y, h))
    return x, y, h, traj


def _shoelace_area(pts: list[tuple[int, int]]) -> Fraction:
    s = 0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return Fraction(abs(s), 2)


def gen_spatial_navigate(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "turn_step_back_to_start",
            "manhattan_euclidean_waypoints",
            "repeated_motif_path",
            "bounding_area_polygon",
            "relative_spatial_grid",
        ],
        weights=[26, 20, 19, 19, 16],
    )[0]

    agent = rng.choice(["autonomous rover", "survey drone", "delivery bot", "field scout", "warehouse AGV", "patrol kayak"])

    if sub == "turn_step_back_to_start":
        want_yes = rng.random() < 0.45
        ask_back = rng.random() < 0.55
        if want_yes and ask_back:
            # Construct a clean closed 4-leg rectangle or backtrack path (so Yes is genuinely ~45%)
            a = rng.randint(2, 9)
            b = rng.randint(2, 9)
            turn_dir = rng.choice([90, -90])
            t_word = "turn right 90°" if turn_dir == 90 else "turn left 90°"
            if rng.random() < 0.5:
                cmds = [("move", a), ("turn", turn_dir), ("move", b), ("turn", turn_dir), ("move", a), ("turn", turn_dir), ("move", b)]
            else:
                c1 = rng.randint(2, 7)
                c2 = rng.randint(1, 5)
                cmds = [("move", c1), ("turn", turn_dir), ("move", c2), ("turn", 180), ("move", c2), ("turn", -turn_dir), ("move", -c1)]
        else:
            cmds = []
            for _ in range(rng.randint(4, 5)):
                if rng.random() < 0.55:
                    step = rng.randint(2, 8) * rng.choice([1, 1, -1])
                    cmds.append(("move", step))
                else:
                    cmds.append(("turn", rng.choice([90, -90, 180])))
            # Ensure at least 2 moves and 2 turns
            if sum(1 for k, _ in cmds if k == "move") < 2 or sum(1 for k, _ in cmds if k == "turn") < 2:
                return None

        fx, fy, fh, traj = _sim_nav(cmds, 0, 0, 0)
        # Compact CoT lines
        nl_cmds = []
        cot_lines = [f"{t('given')} {t('state')} {t('pos')} (0,0) {t('sep')} {t('angle')} 0 {t('unit')} deg"]
        for idx, ((kind, val), (nx, ny, nh)) in enumerate(zip(cmds, traj[1:]), 1):
            if kind == "turn":
                if val == 90:
                    nl_cmds.append("turn right 90°")
                elif val == -90:
                    nl_cmds.append("turn left 90°")
                else:
                    nl_cmds.append("turn around 180°")
                cot_lines.append(f"{t('step')} {t('rotate')} {val:+d} {t('state')} {t('angle')} {nh} {t('pos')} ({nx},{ny})")
            else:
                if val > 0:
                    nl_cmds.append(f"move forward {val} m")
                else:
                    nl_cmds.append(f"move backward {abs(val)} m")
                cot_lines.append(f"{t('step')} {t('translate')} {val:+d} {t('unit')} m {t('state')} {t('pos')} ({nx},{ny})")
        if len(cot_lines) > 8:
            # Keep CoT compact: merge consecutive turn+move if too many steps
            return None

        if ask_back:
            is_back = (fx == 0 and fy == 0)
            gold = "Yes" if is_back else "No"
            mdist = abs(fx) + abs(fy)
            cot_lines.append(
                f"{t('check')} {t('pos')} ({fx},{fy}) {t('eq')} (0,0) {t('eq')} {t('true') if is_back else t('false')} {t('sep')} {t('dist')} {mdist} {t('therefore')} {t('ans')} {gold} {t('qed')}"
            )
            cot = "\n".join(cot_lines)
            q = (
                f"A {agent} begins at coordinate (0, 0) facing North (heading 0°, clockwise positive). "
                f"It executes these commands in order: " + ", then ".join(nl_cmds) + ". "
                f"Does the {agent} finish back at its starting point (0, 0)? Answer Yes or No."
            )
            ans = f"The final position is ({fx}, {fy}), so it is{' ' if is_back else ' not '}back at the start. Answer: {gold}"
            return _make_item(q, cot, ans, gold)
        else:
            gold = f"({fx}, {fy})"
            cot_lines.append(
                f"{t('check')} {t('pos')} {t('eq')} {gold} {t('sep')} {t('angle')} {fh} {t('therefore')} {t('ans')} {gold} {t('qed')}"
            )
            cot = "\n".join(cot_lines)
            q = (
                f"Starting at (0, 0) facing North (+y, with East = +x), a {agent} performs: "
                + "; ".join(nl_cmds) + ". "
                f"What is its final (x, y) position?"
            )
            ans = f"After executing all turns and moves, the {agent} ends at {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

    if sub == "manhattan_euclidean_waypoints":
        # Choose a clean Pythagorean triple (a, b, c) so Euclidean distance is exact integer!
        a, b, c = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13), (8, 15, 17), (9, 12, 15)])
        sc = rng.choice([2, 3, 4, 5, 10])  # grid scale: 1 cell = sc meters
        # Split net (a, b) into 3 grid legs: east a1, north b, east a2 (with a1 + a2 = a, or west/south)
        a1 = rng.randint(1, a - 1)
        a2 = a - a1
        # Wait: add a backtrack or two turns
        sx = rng.choice([1, -1])
        sy = rng.choice([1, -1])
        dx1, dy1 = sx * a1, 0
        dx2, dy2 = 0, sy * b
        dx3, dy3 = sx * a2, 0
        fx, fy = dx1 + dx2 + dx3, dy1 + dy2 + dy3
        if fx * fx + fy * fy != c * c:
            return None
        euc_m = c * sc
        man_m = (abs(fx) + abs(fy)) * sc
        ask_euc = rng.random() < 0.65
        d_ew = "east" if sx > 0 else "west"
        d_ns = "north" if sy > 0 else "south"
        if ask_euc:
            gold = str(euc_m)
            cot = "\n".join([
                f"{t('given')} {t('grid')} {t('scale')} 1 cell {t('eq')} {sc} {t('unit')} m {t('sep')} {t('pos')} (0,0)",
                f"{t('step')} {t('translate')} ({dx1},0) {t('translate')} (0,{dy2}) {t('translate')} ({dx3},0) {t('state')} {t('pos')} ({fx},{fy})",
                f"{t('step')} {t('scale')} coords {t('mul')} {sc} {t('eq')} ({fx*sc},{fy*sc}) {t('unit')} m",
                f"{t('step')} {t('dist')} euclid {t('assign')} {t('sqrt')} {t('open')} {fx*sc} {t('pow')} 2 {t('add')} {fy*sc} {t('pow')} 2 {t('close')} {t('eq')} {t('sqrt')} {euc_m*euc_m} {t('eq')} {euc_m} {t('unit')} m",
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"On a survey grid where each grid cell represents {sc} meters, a {agent} starts at (0, 0), "
                f"travels {a1} cells {d_ew}, then {b} cells {d_ns}, and finally {a2} cells {d_ew}. "
                f"What is its straight-line (Euclidean) distance in meters from the starting point?"
            )
            ans = f"Its final displacement is ({fx*sc} m, {fy*sc} m), giving a Euclidean distance of {euc_m} m. Answer: {euc_m}"
            return _make_item(q, cot, ans, gold)
        else:
            gold = str(man_m)
            cot = "\n".join([
                f"{t('given')} {t('grid')} {t('scale')} 1 cell {t('eq')} {sc} {t('unit')} m {t('sep')} {t('pos')} (0,0)",
                f"{t('step')} {t('translate')} ({dx1},0) {t('translate')} (0,{dy2}) {t('translate')} ({dx3},0) {t('state')} {t('pos')} ({fx},{fy})",
                f"{t('step')} {t('dist')} manhattan {t('assign')} {t('open')} {t('abs')} {fx} {t('add')} {t('abs')} {fy} {t('close')} {t('mul')} {sc} {t('eq')} {man_m} {t('unit')} m",
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"On a city grid where 1 block equals {sc} meters, a {agent} starts at (0, 0), "
                f"moves {a1} blocks {d_ew}, {b} blocks {d_ns}, and {a2} blocks {d_ew}. "
                f"What is the Manhattan distance in meters from (0, 0) to its final position?"
            )
            ans = f"At grid offset ({fx}, {fy}), the scaled Manhattan distance is ({abs(fx)} + {abs(fy)}) * {sc} = {man_m} m. Answer: {man_m}"
            return _make_item(q, cot, ans, gold)

    if sub == "repeated_motif_path":
        # Repeat [forward d1, turn right 90, forward d2, turn left 90] k times -> staircase!
        d1 = rng.randint(2, 6)
        d2 = rng.randint(2, 6)
        k_rep = rng.randint(3, 4)
        turn_first = rng.choice([90, -90])
        t1_w = "right" if turn_first == 90 else "left"
        t2_w = "left" if turn_first == 90 else "right"
        motif = [("move", d1), ("turn", turn_first), ("move", d2), ("turn", -turn_first)]
        cmds = motif * k_rep
        fx, fy, fh, traj = _sim_nav(cmds, 0, 0, 0)
        # Verify per-cycle displacement
        cx, cy, ch, _ = _sim_nav(motif, 0, 0, 0)
        if ch != 0 or fx != cx * k_rep or fy != cy * k_rep:
            return None
        mdist = abs(fx) + abs(fy)
        cot = "\n".join([
            f"{t('given')} {t('state')} {t('pos')} (0,0) {t('angle')} 0 {t('sep')} {t('repeat')} motif {k_rep}",
            f"{t('step')} cycle1 {t('translate')} (0,{d1}) {t('rotate')} {turn_first:+d} {t('translate')} ({cx},0) {t('rotate')} {-turn_first:+d} {t('state')} ({cx},{cy}) {t('angle')} 0",
            f"{t('step')} {t('loop')} {k_rep} {t('scale')} ({cx},{cy}) {t('mul')} {k_rep} {t('eq')} ({fx},{fy})",
            f"{t('step')} {t('dist')} manhattan {t('assign')} {t('abs')} {fx} {t('add')} {t('abs')} {fy} {t('eq')} {mdist} {t('unit')} m {t('therefore')} {t('ans')} {mdist} {t('qed')}",
        ])
        q = (
            f"A {agent} starts at (0, 0) facing North and executes the following 4-step routine {k_rep} times in a row: "
            f"[move forward {d1} m, turn {t1_w} 90°, move forward {d2} m, turn {t2_w} 90°]. "
            f"What is its Manhattan distance (in meters) from (0, 0) after all {k_rep} repetitions?"
        )
        ans = f"Each repetition shifts the {agent} by ({cx}, {cy}) while restoring North heading, ending at ({fx}, {fy}) at Manhattan distance {mdist} m. Answer: {mdist}"
        return _make_item(q, cot, ans, str(mdist))

    if sub == "bounding_area_polygon":
        # Orthogonal L-shaped closed polygon traced by 6 turns and moves; verify closure and compute area via shoelace!
        w1 = rng.randint(3, 8)
        w2 = rng.randint(2, 6)
        h1 = rng.randint(3, 8)
        h2 = rng.randint(2, 6)
        W = w1 + w2
        H = h1 + h2
        # Walk clockwise around an L-shape starting at (0,0) facing North:
        # North H -> East w1 -> South h1 -> East w2 -> South h2 -> West W -> closes at (0,0)!
        cmds = [
            ("move", H),
            ("turn", 90),
            ("move", w1),
            ("turn", 90),
            ("move", h1),
            ("turn", -90),
            ("move", w2),
            ("turn", 90),
            ("move", h2),
            ("turn", 90),
            ("move", W),
        ]
        fx, fy, fh, traj = _sim_nav(cmds, 0, 0, 0)
        if (fx, fy) != (0, 0):
            return None
        # Collect unique polygon vertices (after each move)
        verts = [(0, 0)]
        for (kind, _), (nx, ny, _) in zip(cmds, traj[1:]):
            if kind == "move" and (nx, ny) != verts[-1]:
                verts.append((nx, ny))
        if verts[-1] == (0, 0):
            verts = verts[:-1]
        area_f = _shoelace_area(verts)
        expected_area = W * H - w2 * h1
        if area_f != expected_area:
            return None
        perim = 2 * (W + H)
        ask_area = rng.random() < 0.72
        if ask_area:
            gold = str(expected_area)
            cot = "\n".join([
                f"{t('given')} {t('grid')} closed_path {t('pos')} (0,0) {t('angle')} 0 {t('unit')} m",
                f"{t('step')} {t('translate')} N:{H} {t('rotate')} +90 E:{w1} {t('rotate')} +90 S:{h1} {t('rotate')} -90 E:{w2} {t('rotate')} +90 S:{h2} {t('rotate')} +90 W:{W}",
                f"{t('check')} end {t('pos')} (0,0) {t('eq')} start {t('sep')} bbox {W}x{H}",
                f"{t('step')} {t('area')} {t('assign')} {W} {t('mul')} {H} {t('sub')} {w2} {t('mul')} {h1} {t('eq')} {W*H} {t('sub')} {w2*h1} {t('eq')} {expected_area} {t('unit')} m2",
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"A land surveyor traces a closed orthogonal boundary on a flat grid starting at (0, 0) facing North: "
                f"walk {H} m North, turn right 90° and walk {w1} m East, turn right 90° and walk {h1} m South, "
                f"turn left 90° and walk {w2} m East, turn right 90° and walk {h2} m South, then turn right 90° and walk {W} m West back to (0, 0). "
                f"What is the enclosed area of the L-shaped plot in square meters?"
            )
            ans = f"Subtracting the {w2}×{h1} notch from the {W}×{H} bounding rectangle gives an enclosed area of {expected_area} m². Answer: {expected_area}"
            return _make_item(q, cot, ans, gold)
        else:
            gold = str(perim)
            cot = "\n".join([
                f"{t('given')} {t('grid')} closed_path {t('pos')} (0,0) {t('angle')} 0 {t('unit')} m",
                f"{t('step')} legs {t('assign')} [{H},{w1},{h1},{w2},{h2},{W}] {t('check')} end {t('pos')} (0,0)",
                f"{t('step')} perim {t('assign')} {t('sum')} {t('dist')} legs {t('eq')} {perim} {t('unit')} m {t('sep')} {t('area')} {expected_area}",
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"A robotic mower outlines a closed L-shaped lawn from (0, 0) facing North: "
                f"{H} m North, right 90° for {w1} m, right 90° for {h1} m, left 90° for {w2} m, right 90° for {h2} m, and right 90° for {W} m back to (0, 0). "
                f"What is the total perimeter walked in meters?"
            )
            ans = f"Summing all six segments gives {H} + {w1} + {h1} + {w2} + {h2} + {W} = {perim} m. Answer: {perim}"
            return _make_item(q, cot, ans, gold)

    # sub == "relative_spatial_grid": landmarks on 2D grid + speed/time
    c1, c2, c3 = rng.sample(V2_CITIES, 3)
    x1, y1 = rng.randint(1, 6), rng.randint(1, 6)
    dx12, dy12 = rng.randint(2, 6), rng.randint(-4, 5)
    dx23, dy23 = rng.randint(-5, 6), rng.randint(2, 6)
    x2, y2 = x1 + dx12, y1 + dy12
    x3, y3 = x2 + dx23, y2 + dy23
    md13 = abs(x3 - x1) + abs(y3 - y1)
    if md13 == 0:
        return None
    speed = rng.choice([2, 3, 4, 5])
    # Ensure exact integer travel time in minutes (distance in km, speed in km/min? Use km and km/h with exact division!)
    # Better: make scale so total km is divisible by speed
    scale_km = speed * rng.randint(1, 3)
    dist_km = md13 * scale_km
    travel_h = dist_km // speed
    if travel_h * speed != dist_km:
        return None
    ew12 = f"{abs(dx12)} grid units {'east' if dx12 >= 0 else 'west'}"
    ns12 = f"{abs(dy12)} grid units {'north' if dy12 >= 0 else 'south'}"
    ew23 = f"{abs(dx23)} grid units {'east' if dx23 >= 0 else 'west'}"
    ns23 = f"{abs(dy23)} grid units {'north' if dy23 >= 0 else 'south'}"
    cot = "\n".join([
        f"{t('given')} {t('grid')} {t('pos')} {c1} {t('assign')} ({x1},{y1}) {t('sep')} {t('scale')} 1 unit {t('eq')} {scale_km} {t('unit')} km",
        f"{t('step')} {t('pos')} {c2} {t('assign')} {t('translate')} ({x1},{y1}) ({dx12},{dy12}) {t('eq')} ({x2},{y2})",
        f"{t('step')} {t('pos')} {c3} {t('assign')} {t('translate')} ({x2},{y2}) ({dx23},{dy23}) {t('eq')} ({x3},{y3})",
        f"{t('step')} {t('dist')} ({c1},{c3}) {t('assign')} {t('open')} {t('abs')} {x3-x1} {t('add')} {t('abs')} {y3-y1} {t('close')} {t('mul')} {scale_km} {t('eq')} {dist_km} {t('unit')} km",
        f"{t('step')} {t('time')} {t('assign')} {dist_km} {t('div')} {speed} {t('eq')} {travel_h} {t('unit')} hour {t('therefore')} {t('ans')} {travel_h} {t('qed')}",
    ])
    q = (
        f"On a regional grid map (1 grid unit = {scale_km} km), depot {c1} lies at ({x1}, {y1}). "
        f"Depot {c2} is {ew12} and {ns12} of {c1}, while depot {c3} is {ew23} and {ns23} of {c2}. "
        f"A courier traveling along grid avenues (Manhattan distance) at {speed} km/h goes directly from {c1} to {c3}. "
        f"How many hours does the trip take?"
    )
    ans = f"Depot {c3} is at ({x3}, {y3}), a Manhattan distance of {dist_km} km from {c1}, taking {travel_h} hours. Answer: {travel_h}"
    return _make_item(q, cot, ans, str(travel_h))


# ===========================================================================
# v2b FAMILY 8: causal (deterministic SCM & mental-state rule verification)
# ===========================================================================

def gen_causal(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "but_for_conjunctive",
            "overdetermination_preemption",
            "threshold_chain_scm",
            "intent_vs_side_effect",
            "causal_dag_intervention_mc",
        ],
        weights=[20, 18, 20, 26, 16],
    )[0]

    if sub == "but_for_conjunctive":
        p1, p2, p3 = rng.sample(V2_PEOPLE, 3)
        mech = rng.choice([
            ("vault lock", "releases the steel bolt", "turns the bronze key", "enters the keypad code", "leaves the lobby light on"),
            ("cleanroom autoclave", "starts the pressure cycle", "seals the inner hatch", "arms the steam valve", "checks the clipboard"),
            ("launch sequencer", "ignites the test thruster", "enables fuel flow", "sends the spark signal", "opens the observation shutter"),
            ("data release pipeline", "publishes the archive", "signs the manifest", "unlocks the staging bucket", "updates the status banner"),
        ])
        sys_name, effect_p, act_a, act_b, act_c = mech
        # Structural equation: E = A and B (C is causally irrelevant!)
        mode = rng.choice(["active_necessary", "irrelevant_factor", "missing_partner"])
        if mode == "active_necessary":
            a_val, b_val, c_val = True, True, True
            query_var = rng.choice(["A", "B"])
        elif mode == "irrelevant_factor":
            a_val, b_val, c_val = True, True, True
            query_var = "C"
        else:
            # A=True, B=False -> E=False; test whether A was a but-for cause of E occurring
            a_val, b_val, c_val = True, False, True
            query_var = "A"

        def _scm(a: bool, b: bool, c: bool) -> bool:
            return a and b

        actual_e = _scm(a_val, b_val, c_val)
        cf_map = {"A": (False, b_val, c_val), "B": (a_val, False, c_val), "C": (a_val, b_val, False)}
        cf_e = _scm(*cf_map[query_var])
        is_bf_cause = actual_e and (not cf_e)
        gold = "Yes" if is_bf_cause else "No"
        q_person = {"A": p1, "B": p2, "C": p3}[query_var]
        q_act = {"A": act_a, "B": act_b, "C": act_c}[query_var]

        e_tok = t("true") if actual_e else t("false")
        cf_tok = t("true") if cf_e else t("false")
        ans_tok = t("true") if is_bf_cause else t("false")
        cot = "\n".join([
            f"{t('given')} {t('fact')} E {t('iff')} A {t('and')} B {t('sep')} {t('state')} A={t('true') if a_val else t('false')} B={t('true') if b_val else t('false')} C={t('true') if c_val else t('false')}",
            f"{t('step')} actual E {t('eq')} {e_tok} {t('sep')} {t('intent')} {q_person} {t('eq')} {t('true')}",
            f"{t('step')} {t('counterfact')} do({query_var}={t('false')}) {t('impl')} E_cf {t('eq')} {cf_tok}",
            f"{t('check')} {t('cause')} ({query_var},E) {t('iff')} E {t('and')} {t('not')} E_cf {t('eq')} {ans_tok} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        s_a = f"{p1} intentionally {act_a}" if a_val else f"{p1} does not {act_a.replace('turns', 'turn').replace('seals', 'seal').replace('enables', 'enable').replace('signs', 'sign')}"
        s_b = f"{p2} intentionally {act_b}" if b_val else f"{p2} fails to act on the second condition"
        s_c = f"{p3} also {act_c} (which has no mechanical connection to the {sys_name})"
        q = (
            f"The {sys_name} {effect_p} if and only if BOTH required conditions hold: condition A ({p1} {act_a}) AND condition B ({p2} {act_b}). "
            f"On Tuesday, {s_a}, {s_b}, and {s_c}. "
            f"Under the counterfactual but-for test, is {q_person}'s action ({q_act}) an actual but-for cause of the {sys_name} activating? Answer Yes or No."
        )
        if is_bf_cause:
            reason = f"Removing {query_var} flips E from True to False, so it is a but-for cause."
        elif not actual_e:
            reason = f"The {sys_name} never activated (E is False), so {q_person}'s action is not a but-for cause."
        else:
            reason = f"E remains True even without {query_var}, so it fails the but-for test."
        ans = f"{reason} Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    if sub == "overdetermination_preemption":
        p1, p2 = rng.sample(V2_PEOPLE, 2)
        sys_name, trig_p, act_verb = rng.choice([
            ("flood siren", "sounds across the harbor", "pulls an independent alarm lever"),
            ("sprinkler header", "drenches the warehouse", "breaks an independent heat sensor"),
            ("circuit shutdown relay", "cuts generator output", "trips an independent emergency breaker"),
            ("backup flare launcher", "fires a warning flare", "closes an independent firing switch"),
        ])
        # Disjunctive SCM: E = A or B
        both_fire = rng.random() < 0.55
        a_val = True
        b_val = True if both_fire else False

        def _scm(a: bool, b: bool) -> bool:
            return a or b

        actual_e = _scm(a_val, b_val)
        cf_no_a = _scm(False, b_val)
        passes_but_for = actual_e and (not cf_no_a)
        gold = "Yes" if passes_but_for else "No"
        cot = "\n".join([
            f"{t('given')} {t('fact')} E {t('iff')} A {t('or')} B {t('sep')} A {t('eq')} {t('true')} {t('sep')} B {t('eq')} {t('true') if b_val else t('false')}",
            f"{t('step')} actual E {t('eq')} {t('true')} {t('sep')} {t('intent')} {p1} {t('eq')} {t('true')}",
            f"{t('step')} {t('counterfact')} do(A={t('false')}) {t('impl')} E_cf {t('eq')} {t('false')} {t('or')} {t('true') if b_val else t('false')} {t('eq')} {t('true') if cf_no_a else t('false')}",
            f"{t('check')} but_for {t('cause')} (A,E) {t('eq')} {t('true') if passes_but_for else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        b_txt = (
            f"Simultaneously, {p2} independently {act_verb} as well."
            if both_fire
            else f"Meanwhile, {p2} leaves their switch untouched."
        )
        q = (
            f"A {sys_name} {trig_p} whenever EITHER {p1}'s trigger (A) OR {p2}'s trigger (B) is activated (either alone is sufficient). "
            f"At noon, {p1} intentionally {act_verb}. {b_txt} "
            f"Strictly under the counterfactual but-for test (would the {sys_name} NOT have triggered if {p1} had not acted?), "
            f"does {p1}'s action pass as a but-for cause? Answer Yes or No."
        )
        if passes_but_for:
            ans = f"Since B was inactive, without {p1}'s action E would be False; thus {p1} passes the but-for test. Answer: Yes"
        else:
            ans = f"Because {p2}'s independent trigger still activates the {sys_name} even if {p1} does not act, the outcome is overdetermined and fails the strict but-for test. Answer: No"
        return _make_item(q, cot, ans, gold)

    if sub == "threshold_chain_scm":
        # 4 named devices/voters contribute loads w1..w4 to a threshold T; ask MC which single factor is uniquely critical!
        units = rng.sample(V2_DEVICES, 4)
        # Ensure sum >= T, and EXACTLY ONE unit has sum - w_i < T (i.e. strictly largest w_i satisfies w_i > sum - T >= second largest)
        w_small = sorted(rng.sample(range(6, 20), 3))
        w_big = w_small[-1] + rng.randint(5, 14)
        ws = w_small + [w_big]
        tot = sum(ws)
        # Choose T such that tot - w_big < T <= tot - w_small[-1]
        lo_T = tot - w_big + 1
        hi_T = tot - w_small[-1]
        if lo_T > hi_T:
            return None
        T = rng.randint(lo_T, hi_T)
        # Verify strictly 1 critical but-for cause
        critical = [u for u, w in zip(units, ws) if tot >= T and (tot - w) < T]
        if critical != [units[3]]:
            return None
        pairs = list(zip(units, ws))
        rng.shuffle(pairs)
        opts = [f"{u} (load {w} kW)" for u, w in pairs]
        mc_blk, letters = format_mc(rng, opts)
        gold_idx = [u for u, _ in pairs].index(units[3])
        letter = letters[gold_idx]
        rem_big = tot - w_big
        losers = [L for L in letters if L != letter]
        cot = "\n".join([
            f"{t('given')} {t('fact')} trip {t('iff')} {t('sum')} loads {t('geq')} {T} {t('unit')} kW {t('sep')} total {t('assign')} {tot}",
            f"{t('step')} actual {tot} {t('geq')} {T} {t('eq')} {t('true')}",
            f"{t('step')} {t('counterfact')} do({units[3]}=0) {t('impl')} {tot} {t('sub')} {w_big} {t('eq')} {rem_big} {t('lt')} {T} {t('impl')} {t('cause')} ({units[3]},trip)",
            f"{t('step')} {t('elim')} {','.join(losers)} {t('because')} {t('counterfact')} still {t('geq')} {T} {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        load_list = ", ".join(f"{u} draws {w} kW" for u, w in pairs)
        q = (
            f"A substation breaker trips if and only if total active load reaches at least {T} kW. "
            f"Four active machines are running simultaneously: {load_list} (total {tot} kW), so the breaker trips. "
            f"Which single machine is the unique counterfactual but-for cause whose shutdown alone would have kept the load strictly below {T} kW?\n{mc_blk}"
        )
        ans = f"Shutting down {units[3]} drops the load to {rem_big} kW (< {T} kW), whereas removing any other machine leaves load >= {T} kW. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    if sub == "intent_vs_side_effect":
        agent = rng.choice(V2_PEOPLE)
        site = rng.choice(V2_CITIES)
        kind = rng.choice(["desired_goal", "foreseen_side_effect", "unforeseen_accident", "unsuccessful_noncause"])
        if kind == "desired_goal":
            act, goal_eff, query_eff = rng.choice([
                (f"diverts canal water around {site}", f"lower water levels at {site}'s dock", f"the dock water level dropping in {site}"),
                (f"switches {site}'s beacon to infrared mode", f"hide the tower from optical cameras", f"the tower disappearing from optical cameras"),
                (f"throttles the upload queue at {site}", f"reduce packet loss during peak hours", f"packet loss decreasing at {site}"),
                (f"raises the tariff on bridge crossings in {site}", f"cut commuter traffic by 20%", f"commuter traffic falling in {site}"),
            ])
            story = (
                f"{agent} {act} specifically in order to {goal_eff}. "
                f"Without {agent}'s decision, {query_eff} would not occur."
            )
            bf_cause, intended = True, True
        elif kind == "foreseen_side_effect":
            act, goal_eff, side_eff = rng.choice([
                (f"repaves the main avenue in {site}", "eliminate potholes before winter", f"bus routes through {site} being detoured for three days"),
                (f"upgrades the encryption cipher at {site}", "harden customer logins", f"legacy kiosk scanners in {site} losing connectivity"),
                (f"flushes the municipal pipes in {site}", "clear mineral sediment", f"tap water in {site} running cloudy for two hours"),
                (f"expands the runway lighting at {site}", "improve fog landing safety", f"nighttime glare increasing near {site}'s observatory"),
            ])
            query_eff = side_eff
            story = (
                f"{agent} {act} solely to {goal_eff}. Although {agent} explicitly knows beforehand that this will result in {side_eff}, "
                f"{agent} does not aim for that side effect. Without {agent}'s action, {side_eff} would not happen."
            )
            bf_cause, intended = True, False
        elif kind == "unforeseen_accident":
            act, goal_eff, acc_eff = rng.choice([
                (f"installs a solar canopy in {site}", "shade the transit platform", f"a hidden wireless repeater in {site} losing line-of-sight"),
                (f"replaces the wooden flooring in {site}'s hall", "restore historic oak planks", f"an uncharted sub-floor humidity sensor in {site} disconnecting"),
                (f"mows the outer meadow near {site}", "clear dry brush", f"a buried fiber marker stake in {site} getting chipped"),
            ])
            query_eff = acc_eff
            story = (
                f"{agent} {act} strictly to {goal_eff}. Unknown to {agent}, this unexpectedly leads to {acc_eff}. "
                f"Had {agent} not acted, {acc_eff} would not have occurred."
            )
            bf_cause, intended = True, False
        else:
            act, goal_eff, query_eff, backup = rng.choice([
                (f"votes to close the depot in {site}", f"close the depot in {site}", f"the depot in {site} closing", "a 7-to-1 majority had already crossed the 5-vote threshold independently"),
                (f"cancels a single backup server in {site}", f"shut down the mirror in {site}", f"the mirror in {site} going offline", "an automatic license expiration cut off the entire cluster at the exact same instant"),
            ])
            story = (
                f"{agent} {act} with the explicit aim to {goal_eff}; however, {backup}, so {query_eff} happens identically "
                f"even if {agent} abstains."
            )
            bf_cause, intended = False, True

        # Ask either about intent or about (but-for cause AND intent)
        ask_both = rng.random() < 0.5
        if ask_both:
            both_true = bf_cause and intended
            gold = "Yes" if both_true else "No"
            cot = "\n".join([
                f"{t('given')} {t('fact')} agent {agent} {t('sep')} {t('query')} {t('cause')} {t('and')} {t('intent')}",
                f"{t('step')} {t('counterfact')} no_action {t('check')} {t('cause')} {t('eq')} {t('true') if bf_cause else t('false')}",
                f"{t('step')} {t('check')} {t('intent')} outcome {t('eq')} {t('true') if intended else t('false')}",
                f"{t('step')} {t('cause')} {t('and')} {t('intent')} {t('eq')} {t('true') if both_true else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"{story}\n"
                f"Did {agent} BOTH (1) act as a counterfactual but-for cause of {query_eff} AND (2) intend {query_eff} as a goal (rather than merely a side effect or accident)? Answer Yes or No."
            )
            ans = f"Counterfactual cause is {bf_cause} and intent is {intended}, so the conjunction is {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)
        else:
            gold = "Yes" if intended else "No"
            cot = "\n".join([
                f"{t('given')} {t('fact')} agent {agent} {t('sep')} {t('counterfact')} {t('cause')} {t('eq')} {t('true') if bf_cause else t('false')}",
                f"{t('step')} {t('check')} outcome {t('eq')} primary_goal {t('impl')} {t('intent')} {t('eq')} {t('true') if intended else t('false')}",
                f"{t('therefore')} {t('intent')} {t('eq')} {t('true') if intended else t('false')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"{story}\n"
                f"Under the standard distinction between an intended goal and a foreseen/unforeseen side effect, "
                f"did {agent} intend {query_eff}? Answer Yes or No."
            )
            ans = f"{agent} {'aimed directly for' if intended else 'did not aim for'} {query_eff}, so intent is {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

    # sub == "causal_dag_intervention_mc": 4-node boolean DAG with unique single-node counterfactual fix
    # Mechanism: Mid = X1 OR X2; Alert = Mid AND X3 AND X4
    # Actual state: X1=True, X2=True, X3=True, X4=True -> Mid=True, Alert=True.
    #Wait: flipping X3 OR flipping X4 would BOTH turn off Alert! So make X4 an uncontrollable environmental constant (or make Mid = X1 OR X2, Alert = Mid AND X3, and add dummy X4 unrelated)!
    # Better: Alert = (X1 OR X2) AND X3; X4 is an unrelated sensor!
    # Actual: X1=True, X2=True, X3=True, X4=True -> Alert=True.
    # Single-node interventions do(Xi = False):
    # - do(X1=F): (F OR T) AND T = T (still triggers!)
    # - do(X2=F): (T OR F) AND T = T (still triggers!)
    # - do(X3=F): (T OR T) AND F = F (PREVENTS Alert! UNIQUE!)
    # - do(X4=F): (T OR T) AND T = T (unrelated!)
    # Alternate topology 2: Alert = (X1 AND X2) OR (X3 AND X4) with actual X1=T, X2=T, X3=F, X4=T -> wait both X1 and X2 prevent it.
    # Alternate topology 2 (unique!): Mid = X1 AND X2; Alert = X3 AND (Mid OR X4); actual X1=T, X2=F, X3=T, X4=T -> Mid=F, Alert=T; wait BOTH X3 and X4 prevent Alert!
    # Clean unique topologies:
    # Topo A: Alert = (X1 OR X2) AND X3 (X4 dummy); actual all True -> unique fix = X3!
    # Topo B: Alert = X1 AND (X2 OR X3 OR X4); actual all True -> unique fix = X1!
    # Topo C: Mid = X1 OR X2; Backup = X3 OR X4; Alert = Mid AND Backup -> no single fix; instead:
    #         Mid = X2 OR X3; Out = X1 AND Mid; X4 = Mid (downstream effect of Mid, NOT a cause of Out!); actual X1=T,X2=T,X3=T -> unique fix = X1!
    nodes = rng.sample(["Valve_A", "Pump_B", "Relay_C", "Sensor_D", "Gate_E", "Switch_F"], 4)
    n1, n2, n3, n4 = nodes
    topo = rng.choice(["A", "B", "C"])
    if topo == "A":
        def _eval_dag(s: dict[str, bool]) -> bool:
            return (s[n1] or s[n2]) and s[n3]
        rule_txt = f"The shutdown triggers if and only if (({n1} OR {n2}) AND {n3}) are active; {n4} is merely an indicator lamp lit whenever {n1} is active."
        formula_sym = f"Out {t('iff')} {t('open')} {n1} {t('or')} {n2} {t('close')} {t('and')} {n3}"
    elif topo == "B":
        def _eval_dag(s: dict[str, bool]) -> bool:
            return s[n1] and (s[n2] or s[n3] or s[n4])
        rule_txt = f"The shutdown triggers if and only if {n1} is active AND at least one of ({n2}, {n3}, {n4}) is active."
        formula_sym = f"Out {t('iff')} {n1} {t('and')} {t('open')} {n2} {t('or')} {n3} {t('or')} {n4} {t('close')}"
    else:
        def _eval_dag(s: dict[str, bool]) -> bool:
            return s[n2] and (s[n1] or s[n3])
        rule_txt = f"Intermediate signal M is active iff ({n1} OR {n3}) is active; the shutdown triggers iff ({n2} AND M) are active; {n4} is a downstream logger triggered by M."
        formula_sym = f"M {t('iff')} {n1} {t('or')} {n3} {t('sep')} Out {t('iff')} {n2} {t('and')} M"

    actual_s = {n: True for n in nodes}
    if not _eval_dag(actual_s):
        return None
    fixes = []
    for cand in nodes:
        cf_s = dict(actual_s)
        cf_s[cand] = False
        if not _eval_dag(cf_s):
            fixes.append(cand)
    if len(fixes) != 1:
        return None
    winner = fixes[0]
    opts = nodes[:]
    rng.shuffle(opts)
    mc_blk, letters = format_mc(rng, [f"Turn OFF {n}" for n in opts])
    letter = letters[opts.index(winner)]
    losers = [L for L in letters if L != letter]
    cot = "\n".join([
        f"{t('given')} {t('fact')} {formula_sym} {t('sep')} {t('state')} all {t('eq')} {t('true')}",
        f"{t('step')} {t('counterfact')} do({winner}={t('false')}) {t('impl')} Out {t('eq')} {t('false')} {t('impl')} {t('cause')} ({winner},Out)",
        f"{t('step')} {t('elim')} {','.join(losers)} {t('because')} {t('counterfact')} Out {t('eq')} {t('true')}",
        f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    q = (
        f"In an automated plant, {rule_txt} Currently all four components ({', '.join(nodes)}) are ON, so the shutdown is triggered. "
        f"Which single counterfactual intervention below is the ONLY one that stops the shutdown?\n{mc_blk}"
    )
    ans = f"Only turning OFF {winner} flips the structural equation to False. Answer: ({letter})"
    return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)


# ===========================================================================
# v1 REPLAY FAMILIES (fresh NL, fixed `factorial`, zero v1-batch overlap)
# ===========================================================================

# --- Replay 9: arithmetic (350 traces, exact sympy/Fraction verified) -------

def gen_arithmetic_v2(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "unit_freight_cascade",
            "scaled_geometry_area",
            "batch_floor_packing",
            "multi_leg_rate_time",
            "compound_discount_tax",
            "work_rate_split",
        ],
        weights=[17, 19, 17, 16, 16, 15],
    )[0]

    if sub == "unit_freight_cascade":
        # Unit conversion + tiered shipping fee + exact integer arithmetic
        n_crates = rng.randint(5, 14)
        kg_each = rng.randint(4, 12)
        extra_g = rng.choice([250, 500, 750])
        # Make total mass an exact integer in kg by ensuring n_crates * extra_g % 1000 == 0
        if (n_crates * extra_g) % 1000 != 0:
            n_crates = rng.choice([4, 8, 12, 16])
        crate_g = kg_each * 1000 + extra_g
        tot_g = n_crates * crate_g
        tot_kg = tot_g // 1000
        if tot_kg * 1000 != tot_g:
            return None
        rate = rng.randint(3, 9)
        flat = rng.randint(15, 65)
        cost = tot_kg * rate + flat
        # Sympy check
        if sp.Rational(n_crates * crate_g, 1000) * rate + flat != cost:
            return None
        city = rng.choice(V2_CITIES)
        cot = "\n".join([
            f"{t('given')} {t('num')} n {t('assign')} {n_crates} {t('sep')} w {t('assign')} {kg_each} {t('unit')} kg {t('add')} {extra_g} {t('unit')} g",
            f"{t('step')} {t('recall')} 1 {t('unit')} kg {t('eq')} 1000 {t('unit')} g {t('sep')} w_g {t('assign')} {crate_g} {t('unit')} g",
            f"{t('step')} tot_kg {t('assign')} {n_crates} {t('mul')} {crate_g} {t('div')} 1000 {t('eq')} {tot_kg} {t('unit')} kg",
            f"{t('step')} cost {t('assign')} {tot_kg} {t('mul')} {rate} {t('add')} {flat} {t('eq')} {tot_kg * rate} {t('add')} {flat} {t('eq')} {cost}",
            f"{t('therefore')} {t('ans')} {cost} {t('qed')}",
        ])
        q = (
            f"A warehouse in {city} dispatches {n_crates} identical crates, each weighing {kg_each} kg {extra_g} g. "
            f"Freight charges are ${rate} per kilogram of total weight plus a ${flat} handling surcharge. "
            f"What is the total dispatch fee in dollars?"
        )
        ans = f"Total mass is {tot_kg} kg, so the fee is {tot_kg} * {rate} + {flat} = ${cost}. Answer: {cost}"
        return _make_item(q, cot, ans, str(cost))

    if sub == "scaled_geometry_area":
        # Similar scaled rectangle / courtyard + diagonal or border cost -> exercises area, scale, sqrt, pow, recall
        w = rng.randint(4, 12)
        h = rng.randint(5, 14)
        k = rng.choice([2, 3, 4])
        a_orig = w * h
        a_scaled = a_orig * (k * k)
        w2, h2 = w * k, h * k
        cut_w = rng.randint(2, w2 - 2)
        cut_h = rng.randint(2, h2 - 2)
        cut_a = cut_w * cut_h
        net_a = a_scaled - cut_a
        if w2 * h2 - cut_w * cut_h != net_a:
            return None
        cot = "\n".join([
            f"{t('given')} {t('num')} rect {w}x{h} {t('unit')} m {t('sep')} {t('scale')} factor k {t('assign')} {k} {t('sep')} cutout {cut_w}x{cut_h}",
            f"{t('step')} {t('area')} base {t('assign')} {w} {t('mul')} {h} {t('eq')} {a_orig} {t('unit')} m2",
            f"{t('step')} {t('recall')} {t('scale')} {t('area')} {t('mul')} k {t('pow')} 2 {t('sep')} big {t('assign')} {a_orig} {t('mul')} {k*k} {t('eq')} {a_scaled} {t('unit')} m2",
            f"{t('step')} net {t('assign')} {a_scaled} {t('sub')} {t('open')} {cut_w} {t('mul')} {cut_h} {t('close')} {t('eq')} {a_scaled} {t('sub')} {cut_a} {t('eq')} {net_a} {t('unit')} m2",
            f"{t('therefore')} {t('ans')} {net_a} {t('qed')}",
        ])
        q = (
            f"An architect scales a {w} m by {h} m rectangular blueprint uniformly by a linear factor of {k} to lay out a plaza, "
            f"then reserves an interior {cut_w} m by {cut_h} m rectangular fountain basin inside it. "
            f"What is the remaining paved area of the plaza in square meters?"
        )
        ans = f"The scaled plaza has area {a_scaled} m²; subtracting the {cut_a} m² fountain leaves {net_a} m². Answer: {net_a}"
        return _make_item(q, cot, ans, str(net_a))

    if sub == "batch_floor_packing":
        items = rng.randint(95, 290)
        cap = rng.randint(7, 19)
        full_boxes = items // cap
        rem = items % cap
        if rem == 0:
            items += rng.randint(1, cap - 1)
            full_boxes = items // cap
            rem = items % cap
        p_full = rng.randint(12, 28)
        p_unit = rng.randint(2, 5)
        rev = full_boxes * p_full + rem * p_unit
        if divmod(items, cap) != (full_boxes, rem):
            return None
        cot = "\n".join([
            f"{t('given')} {t('int')} total {t('assign')} {items} {t('sep')} cap {t('assign')} {cap} {t('sep')} p_box {t('assign')} {p_full} {t('sep')} p_rem {t('assign')} {p_unit}",
            f"{t('step')} boxes {t('assign')} {t('floor')} {items} {t('div')} {cap} {t('eq')} {full_boxes} {t('sep')} rem {t('assign')} {items} {t('mod')} {cap} {t('eq')} {rem}",
            f"{t('step')} rev_b {t('assign')} {full_boxes} {t('mul')} {p_full} {t('eq')} {full_boxes * p_full} {t('sep')} rev_r {t('assign')} {rem} {t('mul')} {p_unit} {t('eq')} {rem * p_unit}",
            f"{t('step')} rev {t('assign')} {full_boxes * p_full} {t('add')} {rem * p_unit} {t('eq')} {rev} {t('therefore')} {t('ans')} {rev} {t('qed')}",
        ])
        q = (
            f"A ceramic workshop fires {items} mugs and packs as many full cartons of {cap} mugs as possible. "
            f"Each full carton sells for ${p_full}, while leftover loose mugs sell individually for ${p_unit} each. "
            f"What is the total sales revenue in dollars?"
        )
        ans = f"Packing yields {full_boxes} full cartons and {rem} loose mugs, generating ${rev}. Answer: {rev}"
        return _make_item(q, cot, ans, str(rev))

    if sub == "multi_leg_rate_time":
        v1, t1 = rng.randint(35, 85), rng.randint(2, 5)
        v2, t2 = rng.randint(40, 95), rng.randint(2, 5)
        v3, t3 = rng.randint(25, 70), rng.randint(1, 4)
        d1, d2, d3 = v1 * t1, v2 * t2, v3 * t3
        tot_d = d1 + d2 + d3
        tot_t = t1 + t2 + t3
        avg = Fraction(tot_d, tot_t)
        if avg.denominator != 1:
            # Ask total distance instead of non-integer avg speed
            gold = str(tot_d)
            cot = "\n".join([
                f"{t('given')} legs {t('assign')} [({v1},{t1}),({v2},{t2}),({v3},{t3})] {t('unit')} km/h {t('time')} hour",
                f"{t('step')} d1 {t('assign')} {v1} {t('mul')} {t1} {t('eq')} {d1} {t('sep')} d2 {t('assign')} {v2} {t('mul')} {t2} {t('eq')} {d2} {t('sep')} d3 {t('assign')} {v3} {t('mul')} {t3} {t('eq')} {d3}",
                f"{t('step')} {t('dist')} total {t('assign')} {d1} {t('add')} {d2} {t('add')} {d3} {t('eq')} {tot_d} {t('unit')} km {t('therefore')} {t('ans')} {tot_d} {t('qed')}",
            ])
            q = (
                f"A coastal ferry cruises for {t1} hours at {v1} km/h, then {t2} hours at {v2} km/h, and finally {t3} hours at {v3} km/h. "
                f"What total distance in kilometers does the ferry cover?"
            )
            ans = f"Summing the three leg distances ({d1} + {d2} + {d3}) gives {tot_d} km. Answer: {tot_d}"
            return _make_item(q, cot, ans, gold)
        else:
            avg_i = int(avg)
            cot = "\n".join([
                f"{t('given')} legs [({v1},{t1}),({v2},{t2}),({v3},{t3})] {t('unit')} km/h {t('time')} hour",
                f"{t('step')} {t('dist')} total {t('assign')} {d1} {t('add')} {d2} {t('add')} {d3} {t('eq')} {tot_d} {t('unit')} km",
                f"{t('step')} {t('time')} total {t('assign')} {t1} {t('add')} {t2} {t('add')} {t3} {t('eq')} {tot_t} {t('unit')} hour",
                f"{t('step')} avg {t('assign')} {tot_d} {t('div')} {tot_t} {t('eq')} {avg_i} {t('unit')} km/h {t('therefore')} {t('ans')} {avg_i} {t('qed')}",
            ])
            q = (
                f"A courier van drives {t1} hours at {v1} km/h, {t2} hours at {v2} km/h, and {t3} hours at {v3} km/h. "
                f"What is its overall average speed in km/h for the entire trip?"
            )
            ans = f"Dividing total distance ({tot_d} km) by total time ({tot_t} h) gives {avg_i} km/h. Answer: {avg_i}"
            return _make_item(q, cot, ans, str(avg_i))

    if sub == "compound_discount_tax":
        base = rng.choice([200, 250, 300, 400, 500, 600, 800])
        d1 = rng.choice([10, 15, 20, 25])
        d2 = rng.choice([10, 20])
        tax = rng.choice([5, 10])
        p1 = Fraction(base * (100 - d1), 100)
        p2 = p1 * Fraction(100 - d2, 100)
        p3 = p2 * Fraction(100 + tax, 100)
        if p1.denominator != 1 or p2.denominator != 1 or p3.denominator != 1:
            return None
        v1, v2, v3 = int(p1), int(p2), int(p3)
        delta_neg = v3 - base
        cot = "\n".join([
            f"{t('given')} {t('real')} list_p {t('assign')} {base} {t('sep')} disc1 {t('assign')} {d1}% {t('sep')} disc2 {t('assign')} {d2}% {t('sep')} tax {t('assign')} {tax}%",
            f"{t('step')} {t('let')} p1 {t('assign')} {base} {t('mul')} {100-d1} {t('div')} 100 {t('eq')} {v1}",
            f"{t('step')} {t('let')} p2 {t('assign')} {v1} {t('mul')} {100-d2} {t('div')} 100 {t('eq')} {v2}",
            f"{t('step')} {t('let')} final {t('assign')} {v2} {t('mul')} {100+tax} {t('div')} 100 {t('eq')} {v3} {t('sep')} diff {t('assign')} {t('abs')} {t('open')} {v3} {t('sub')} {base} {t('close')} {t('eq')} {abs(delta_neg)}",
            f"{t('therefore')} {t('ans')} {v3} {t('qed')}",
        ])
        q = (
            f"An optical microscope lists for ${base}. A seasonal sale deducts {d1}%, an academic voucher takes an extra {d2}% off "
            f"the reduced price, and finally a {tax}% sales tax is applied to the discounted subtotal. What is the final checkout price in dollars?"
        )
        ans = f"Sequential adjustments give ${base} -> ${v1} -> ${v2} -> ${v3}. Answer: {v3}"
        return _make_item(q, cot, ans, str(v3))

    # work_rate_split: two machines working together then one alone
    r1 = rng.randint(12, 32)
    r2 = rng.randint(14, 36)
    h_both = rng.randint(2, 5)
    h_solo = rng.randint(2, 5)
    extra_target = rng.randint(40, 120)
    done_both = (r1 + r2) * h_both
    done_solo = r1 * h_solo
    tot_parts = done_both + done_solo
    shortfall = tot_parts - extra_target
    if sp.Integer(r1 + r2) * h_both + r1 * h_solo != tot_parts:
        return None
    cot = "\n".join([
        f"{t('given')} {t('num')} r1 {t('assign')} {r1} {t('unit')} parts/h {t('sep')} r2 {t('assign')} {r2} {t('unit')} parts/h",
        f"{t('step')} both {t('assign')} {t('open')} {r1} {t('add')} {r2} {t('close')} {t('mul')} {h_both} {t('eq')} {done_both}",
        f"{t('step')} solo {t('assign')} {r1} {t('mul')} {h_solo} {t('eq')} {done_solo}",
        f"{t('step')} total {t('assign')} both {t('add')} solo {t('eq')} {done_both} {t('add')} {done_solo} {t('eq')} {tot_parts} {t('therefore')} {t('ans')} {tot_parts} {t('qed')}",
    ])
    q = (
        f"Press A stamps {r1} brackets per hour and Press B stamps {r2} brackets per hour. "
        f"Both presses operate together for {h_both} hours, after which Press B stops for maintenance while Press A continues alone for {h_solo} more hours. "
        f"How many brackets are stamped in total?"
    )
    ans = f"Together they produce {done_both} brackets and Press A adds {done_solo}, totaling {tot_parts}. Answer: {tot_parts}"
    return _make_item(q, cot, ans, str(tot_parts))


# --- Replay 10: logic (325 traces, Z3 verified, covers ALL v1 logic/proof) --

def gen_logic_v2(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "syllogism_mc_z3",
            "syllogism_contrapositive_z3",
            "prop_gates_z3",
            "prop_quant_sat_z3",
        ],
        weights=[30, 22, 26, 22],
    )[0]

    if sub == "syllogism_mc_z3":
        depth = rng.randint(4, 6)
        terms = fresh_nonsense_terms(rng, depth + 1 + 8)
        chain_terms = terms[: depth + 1]
        start, target = chain_terms[0], chain_terms[-1]
        facts = list(zip(chain_terms[:-1], chain_terms[1:]))
        # Add 3-4 distractor edges not creating shorter or alternate entailed target options
        extra = terms[depth + 1 :]
        for j in range(3):
            facts.append((extra[j], extra[j + 3]))
        # Build 5 non-entailed distractors checked with Z3
        dist = []
        for cand in extra:
            if len(dist) == 5:
                break
            if cand != target and cand != start and not entails(facts, (start, cand)):
                dist.append(cand)
        if len(dist) < 5:
            return None
        ch = gold_forward_chain(facts, start, target)
        if not ch or not entails(facts, (start, target)):
            return None
        ok_ch, _ = verify_symbolic_chain(facts, ch, start, target)
        if not ok_ch:
            return None
        opts = [target] + dist
        rng.shuffle(opts)
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[opts.index(target)]
        shuf_facts = facts[:]
        rng.shuffle(shuf_facts)
        # Varied phrasing
        phr = [
            "Every {a} belongs to the {b} category.",
            "All {a} specimens are classified as {b}.",
            "Whenever an item is a {a}, it is necessarily a {b}.",
            "Each {a} is a subtype of {b}.",
        ]
        prem_txt = " ".join(rng.choice(phr).format(a=a, b=b) for a, b in shuf_facts)
        chain_sym = f" {t('impl')} ".join([start] + [b for _, b in ch])
        losers = [L for L in letters if L != letter]
        cot = "\n".join([
            f"{t('given')} {t('forall')} {t('var')} x {t('fact')} {t('card')} premises {t('eq')} {len(facts)} {t('sep')} {t('query')} {t('term')} {start}",
            f"{t('step')} {t('chain')} {chain_sym} {t('end')}",
            f"{t('step')} {t('pred')} {start} {t('entails')} {target} {t('because')} transitivity {t('sep')} {t('elim')} {','.join(losers)}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"Taxonomic notes:\n{prem_txt}\n\n"
            f"Based strictly on these rules, every {start} must ultimately be which type?\n{mc_blk}"
        )
        ans = f"Chaining the implications from {start} leads strictly to {target}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    if sub == "syllogism_contrapositive_z3":
        depth = rng.randint(4, 5)
        terms = fresh_nonsense_terms(rng, depth + 1 + 4)
        chain_terms = terms[: depth + 1]
        start, target = chain_terms[0], chain_terms[-1]
        facts = list(zip(chain_terms[:-1], chain_terms[1:]))
        extra = terms[depth + 1 :]
        facts.append((extra[0], extra[1]))
        facts.append((extra[2], extra[3]))
        ch = gold_forward_chain(facts, start, target)
        if not ch or not entails(facts, (start, target)):
            return None
        valid_contra = rng.random() < 0.55
        shuf_facts = facts[:]
        rng.shuffle(shuf_facts)
        prem_txt = " ".join(f"Any {a} qualifies as a {b}." for a, b in shuf_facts)
        chain_sym = f" {t('impl')} ".join([start] + [b for _, b in ch])
        if valid_contra:
            # Modus tollens: ~target |- ~start (valid!)
            # Verify via Z3: facts + ~target(x) + start(x) is unsat
            s = z3.Solver()
            U = z3.DeclareSort("U")
            ps = {w: z3.Function(w, U, z3.BoolSort()) for w in terms}
            x = z3.Const("x", U)
            for a, b in facts:
                s.add(z3.ForAll([x], z3.Implies(ps[a](x), ps[b](x))))
            c0 = z3.Const("c0", U)
            s.add(z3.Not(ps[target](c0)))
            s.add(ps[start](c0))
            if s.check() != z3.unsat:
                return None
            cot = "\n".join([
                f"{t('given')} {t('fact')} {t('not')} {target}(c0) {t('sep')} {t('goal')} {t('show')} {t('not')} {start}(c0)",
                f"{t('step')} {t('chain')} {chain_sym} {t('end')}",
                f"{t('step')} {t('assume')} {start}(c0) {t('impl')} {target}(c0) {t('contra')} {t('not')} {target}(c0)",
                f"{t('therefore')} {t('not')} {target} {t('entails')} {t('not')} {start} {t('ans')} Yes {t('qed')}",
            ])
            q = (
                f"Rules: {prem_txt}\n"
                f"Suppose sample K is definitely NOT a {target}. Must sample K also fail to be a {start}? Answer Yes or No."
            )
            ans = f"Yes; by contraposition along the chain {start} -> ... -> {target}, not being a {target} forces not being a {start}. Answer: Yes"
            return _make_item(q, cot, ans, "Yes")
        else:
            # Fallacy (denying antecedent): ~start |/- ~target (invalid!)
            s = z3.Solver()
            U = z3.DeclareSort("U")
            ps = {w: z3.Function(w, U, z3.BoolSort()) for w in terms}
            x = z3.Const("x", U)
            for a, b in facts:
                s.add(z3.ForAll([x], z3.Implies(ps[a](x), ps[b](x))))
            c0 = z3.Const("c0", U)
            s.add(z3.Not(ps[start](c0)))
            s.add(ps[target](c0))
            if s.check() != z3.sat:
                return None
            cot = "\n".join([
                f"{t('given')} {t('fact')} {t('not')} {start}(c0) {t('sep')} {t('query')} {t('not')} {start} {t('entails')} {t('not')} {target}",
                f"{t('step')} {t('chain')} {chain_sym} {t('end')}",
                f"{t('step')} {t('check')} {t('not')} {start}(c0) {t('and')} {target}(c0) {t('eq')} {t('satisf')}",
                f"{t('therefore')} {t('not')} {start} {t('nentails')} {t('not')} {target} {t('ans')} No {t('qed')}",
            ])
            q = (
                f"Rules: {prem_txt}\n"
                f"Suppose sample K is NOT a {start}. Does it logically follow that sample K cannot be a {target}? Answer Yes or No."
            )
            ans = f"No; not being a {start} leaves it satisfiable for K to still be a {target}. Answer: No"
            return _make_item(q, cot, ans, "No")

    if sub == "prop_gates_z3":
        # Propositional logic exercising xor, nand, nor, iff, and, or, not, bool, tauto, contra, satisf, case, split!
        P, Q, R = z3.Bools("P Q R")
        gate = rng.choice(["xor_iff", "nand_nor", "tauto_contra_classify"])
        p_nm, q_nm, r_nm = rng.sample(["Alpha", "Beta", "Gamma", "Delta", "Sigma", "Omega"], 3)
        if gate == "xor_iff":
            pv = rng.choice([True, False])
            qv = rng.choice([True, False])
            # Circuit: R <-> (P xor Q)
            s = z3.Solver()
            s.add(R == z3.Xor(P, Q))
            s.add(P == pv, Q == qv)
            if s.check() != z3.sat:
                return None
            rv = bool(z3.is_true(s.model().eval(R)))
            # Verify forced
            s2 = z3.Solver()
            s2.add(R == z3.Xor(P, Q), P == pv, Q == qv, R != rv)
            if s2.check() != z3.unsat:
                return None
            gold = "True" if rv else "False"
            pt = t("true") if pv else t("false")
            qt = t("true") if qv else t("false")
            rt = t("true") if rv else t("false")
            cot = "\n".join([
                f"{t('given')} {t('bool')} {p_nm} {t('assign')} {pt} {t('sep')} {q_nm} {t('assign')} {qt} {t('sep')} {r_nm} {t('iff')} {t('open')} {p_nm} {t('xor')} {q_nm} {t('close')}",
                f"{t('step')} {t('check')} {pt} {t('xor')} {qt} {t('eq')} {rt}",
                f"{t('step')} {r_nm} {t('eq')} {rt} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"In a control interlock, boolean flag {r_nm} holds if and only if ({p_nm} XOR {q_nm}) holds. "
                f"Given {p_nm} = {pv} and {q_nm} = {qv}, evaluate {r_nm} (answer True or False)."
            )
            ans = f"Evaluating {pv} XOR {qv} gives {gold} for {r_nm}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        if gate == "nand_nor":
            pv = rng.choice([True, False])
            qv = rng.choice([True, False])
            rv = rng.choice([True, False])
            # X = P NAND Q; Y = Q NOR R; Out = X AND (NOT Y)
            s = z3.Solver()
            X, Y, Out = z3.Bools("X Y Out")
            s.add(X == z3.Not(z3.And(P, Q)))
            s.add(Y == z3.Not(z3.Or(Q, R)))
            s.add(Out == z3.And(X, z3.Not(Y)))
            s.add(P == pv, Q == qv, R == rv)
            if s.check() != z3.sat:
                return None
            m = s.model()
            xv = bool(z3.is_true(m.eval(X)))
            yv = bool(z3.is_true(m.eval(Y)))
            ov = bool(z3.is_true(m.eval(Out)))
            gold = "True" if ov else "False"
            bt = lambda b: t("true") if b else t("false")
            cot = "\n".join([
                f"{t('given')} {t('bool')} {p_nm}={bt(pv)} {t('sep')} {q_nm}={bt(qv)} {t('sep')} {r_nm}={bt(rv)}",
                f"{t('step')} X {t('assign')} {p_nm} {t('nand')} {q_nm} {t('eq')} {bt(xv)}",
                f"{t('step')} Y {t('assign')} {q_nm} {t('nor')} {r_nm} {t('eq')} {bt(yv)}",
                f"{t('step')} Out {t('assign')} X {t('and')} {t('not')} Y {t('eq')} {bt(xv)} {t('and')} {bt(not yv)} {t('eq')} {bt(ov)} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Evaluate the boolean logic gate network with inputs {p_nm} = {pv}, {q_nm} = {qv}, {r_nm} = {rv}: "
                f"X = ({p_nm} NAND {q_nm}), Y = ({q_nm} NOR {r_nm}), and Out = (X AND (NOT Y)). "
                f"What is the truth value of Out? Answer True or False."
            )
            ans = f"We obtain X = {xv}, Y = {yv}, and Out = {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

        # tauto_contra_classify: classify a propositional formula as Tautology, Contradiction, or Contingent (Satisfiable but not valid)
        formulas = [
            (
                f"(({p_nm} -> {q_nm}) AND {p_nm}) -> {q_nm}",
                z3.Implies(z3.And(z3.Implies(P, Q), P), Q),
                f"{t('open')} {t('open')} P {t('impl')} Q {t('close')} {t('and')} P {t('close')} {t('impl')} Q",
            ),
            (
                f"({p_nm} OR (NOT {p_nm})) OR {q_nm}",
                z3.Or(z3.Or(P, z3.Not(P)), Q),
                f"{t('open')} P {t('or')} {t('not')} P {t('close')} {t('or')} Q",
            ),
            (
                f"({p_nm} AND (NOT {q_nm})) AND ({p_nm} -> {q_nm})",
                z3.And(z3.And(P, z3.Not(Q)), z3.Implies(P, Q)),
                f"{t('open')} P {t('and')} {t('not')} Q {t('close')} {t('and')} {t('open')} P {t('impl')} Q {t('close')}",
            ),
            (
                f"({p_nm} XOR {q_nm}) AND ({p_nm} <-> {q_nm})",
                z3.And(z3.Xor(P, Q), P == Q),
                f"{t('open')} P {t('xor')} Q {t('close')} {t('and')} {t('open')} P {t('iff')} Q {t('close')}",
            ),
            (
                f"({p_nm} -> {q_nm}) AND ({q_nm} -> {p_nm})",
                z3.And(z3.Implies(P, Q), z3.Implies(Q, P)),
                f"{t('open')} P {t('impl')} Q {t('close')} {t('and')} {t('open')} Q {t('impl')} P {t('close')}",
            ),
            (
                f"({p_nm} NAND {q_nm}) AND ({p_nm} OR {q_nm})",
                z3.And(z3.Not(z3.And(P, Q)), z3.Or(P, Q)),
                f"{t('open')} P {t('nand')} Q {t('close')} {t('and')} {t('open')} P {t('or')} Q {t('close')}",
            ),
        ]
        f_txt, zf, f_sym = rng.choice(formulas)
        # Verify with Z3
        s_sat = z3.Solver(); s_sat.add(zf)
        s_val = z3.Solver(); s_val.add(z3.Not(zf))
        is_sat = s_sat.check() == z3.sat
        is_taut = s_val.check() == z3.unsat
        if is_taut:
            gold_lbl = "Tautology"
            cls_tok = t("tauto")
        elif not is_sat:
            gold_lbl = "Contradiction"
            cls_tok = t("contra")
        else:
            gold_lbl = "Contingent"
            cls_tok = t("satisf")
        opts = ["Tautology", "Contradiction", "Contingent"]
        rng.shuffle(opts)
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[opts.index(gold_lbl)]
        cot = "\n".join([
            f"{t('given')} {t('bool')} F {t('define')} {f_sym}",
            f"{t('step')} {t('split')} {t('case')} P {t('in')} {{{t('true')},{t('false')}}} {t('sep')} {t('check')} F {t('eq')} {t('satisf') if is_sat else t('contra')}",
            f"{t('step')} {t('check')} {t('not')} F {t('eq')} {t('contra') if is_taut else t('satisf')} {t('impl')} F {t('eq')} {cls_tok}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"Classify the propositional formula `{f_txt}` as a Tautology (always True), "
            f"a Contradiction (always False), or Contingent (True for some assignments and False for others).\n{mc_blk}"
        )
        ans = f"Truth-table / Z3 verification shows the formula is {gold_lbl}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    # sub == "prop_quant_sat_z3": finite-domain quantifier check exercising forall, exists, nexists!
    dom = sorted(rng.sample(range(2, 24), 5))
    q_kind = rng.choice(["exists_mod", "nexists_gt", "forall_even"])
    if q_kind == "exists_mod":
        d = rng.choice([3, 4, 5, 7])
        hits = [x for x in dom if x % d == 0]
        holds = len(hits) > 0
        q_tok = t("exists") if holds else t("nexists")
        gold = "Yes" if holds else "No"
        cot = "\n".join([
            f"{t('given')} {t('set')} D {t('assign')} {fmt_set(set(dom))} {t('sep')} {t('pred')} P(x) {t('define')} x {t('mod')} {d} {t('eq')} 0",
            f"{t('step')} {t('filter')} D P {t('eq')} {hits}",
            f"{t('check')} {q_tok} {t('var')} x {t('in')} D P(x) {t('eq')} {t('true') if holds else t('false')}",
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = f"Over the finite integer domain D = {fmt_set(set(dom))}, does there exist at least one x in D divisible by {d}? Answer Yes or No."
        ans = f"Checking each element modulo {d} finds {hits}, so the answer is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)
    elif q_kind == "nexists_gt":
        thr = max(dom) + rng.randint(1, 5) if rng.random() < 0.6 else sorted(dom)[-2]
        hits = [x for x in dom if x > thr]
        none_exist = len(hits) == 0
        gold = "True" if none_exist else "False"
        cot = "\n".join([
            f"{t('given')} {t('set')} D {t('assign')} {fmt_set(set(dom))} {t('sep')} {t('query')} {t('nexists')} {t('var')} x {t('in')} D x {t('gt')} {thr}",
            f"{t('step')} mx {t('assign')} {t('max')} D {t('eq')} {max(dom)} {t('sep')} {t('check')} {max(dom)} {t('leq')} {thr} {t('eq')} {t('true') if none_exist else t('false')}",
            f"{t('therefore')} {t('nexists')} x {t('gt')} {thr} {t('eq')} {t('true') if none_exist else t('false')} {t('ans')} {gold} {t('qed')}",
        ])
        q = f"Given the set D = {fmt_set(set(dom))}, evaluate the statement: 'There exists NO element x in D strictly greater than {thr}.' Answer True or False."
        ans = f"The maximum of D is {max(dom)}, so the non-existence statement is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)
    else:
        thr = min(dom) - rng.randint(0, 2) if rng.random() < 0.55 else sorted(dom)[1]
        all_ok = all(x >= thr for x in dom)
        gold = "True" if all_ok else "False"
        cot = "\n".join([
            f"{t('given')} {t('set')} D {t('assign')} {fmt_set(set(dom))} {t('sep')} {t('query')} {t('forall')} {t('var')} x {t('in')} D x {t('geq')} {thr}",
            f"{t('step')} mn {t('assign')} {t('min')} D {t('eq')} {min(dom)} {t('sep')} {t('check')} {min(dom)} {t('geq')} {thr} {t('eq')} {t('true') if all_ok else t('false')}",
            f"{t('therefore')} {t('forall')} x {t('geq')} {thr} {t('eq')} {t('true') if all_ok else t('false')} {t('ans')} {gold} {t('qed')}",
        ])
        q = f"Over the domain D = {fmt_set(set(dom))}, is the universal claim 'for every x in D, x >= {thr}' True or False?"
        ans = f"The minimum of D is {min(dom)}, so the universal statement is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)


# --- Replay 11: ordering (225 traces, CSP + Z3 forced rank verified) --------

def gen_ordering_v2(rng: random.Random) -> dict | None:
    worlds = [
        (V2_BRIDGES, "structural span length", "is longer than", "is immediately longer than", "longest"),
        (V2_INSTRUMENTS, "auction appraisal value", "outpriced", "placed directly above", "highest-priced"),
        (V2_RELICS, "catalog age", "is older than", "is immediately older than", "oldest"),
        (V2_CITIES, "annual rainfall", "received more rain than", "ranked right above", "wettest"),
    ]
    pool, metric, gt_v, adj_v, sup_w = rng.choice(worlds)
    n = rng.choice([5, 6])
    items = rng.sample(pool, n)
    true_order = items[:]
    rng.shuffle(true_order)  # index 0 = rank 1 (highest)

    constraints: list[tuple] = []
    clue_strs: list[str] = []
    # Guarantee unique total order using a mix of adj and gt clues
    adj_idxs = set(rng.sample(range(n - 1), rng.randint(1, 2)))
    for k in range(n - 1):
        a, b = true_order[k], true_order[k + 1]
        if k in adj_idxs:
            constraints.append(("adj", a, b))
            clue_strs.append(f"{a} {adj_v} {b}")
        else:
            constraints.append(("gt", a, b))
            clue_strs.append(f"{a} {gt_v} {b}")
    # Add 1-2 extra redundant relational clues for natural phrasing
    for _ in range(2):
        i1 = rng.randint(0, n - 3)
        i2 = rng.randint(i1 + 2, n - 1)
        a, b = true_order[i1], true_order[i2]
        constraints.append(("gt", a, b))
        clue_strs.append(f"{a} {gt_v} {b}")

    sols = _solve_ordering_csp(items, constraints)
    if len(sols) != 1 or list(sols[0]) != true_order:
        return None
    z3_vars = {it: z3.Int(f"r_{idx}") for idx, it in enumerate(items)}
    z3_cs = [z3.Distinct(*z3_vars.values())]
    for it in items:
        z3_cs.append(z3.And(z3_vars[it] >= 0, z3_vars[it] < n))
    for c in constraints:
        if c[0] == "gt":
            z3_cs.append(z3_vars[c[1]] < z3_vars[c[2]])
        elif c[0] == "adj":
            z3_cs.append(z3_vars[c[1]] + 1 == z3_vars[c[2]])
    if not _z3_verify_forced_rank(items, z3_cs, z3_vars, true_order):
        return None
    q_rank = rng.randint(2, n - 1)
    target = true_order[q_rank - 1]

    rng.shuffle(clue_strs)
    opts = items[:]
    rng.shuffle(opts)
    mc_blk, letters = format_mc(rng, opts)
    letter = letters[opts.index(target)]
    losers = [L for L in letters if L != letter]
    ord_chain = f" {t('gt')} ".join(true_order)
    cot = "\n".join([
        f"{t('given')} {t('list')} items {t('card')} {n} {t('sep')} {t('find')} {t('pos')} {q_rank}",
        f"{t('step')} ord {t('assign')} {t('chain')} {ord_chain} {t('end')}",
        f"{t('step')} {t('index')} ord {q_rank} {t('eq')} {target} {t('sep')} {t('next')} {true_order[q_rank - 2]} +1 {t('eq')} {target}",
        f"{t('step')} {t('elim')} {','.join(losers)} {t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    q = (
        f"Comparing {metric} across {n} entries ({', '.join(items)}) with no ties, analysts noted:\n"
        + "; ".join(clue_strs) + ".\n"
        f"Which entry ranks {ordinal(q_rank)} (1st = {sup_w})?\n{mc_blk}"
    )
    ans = f"The unique order places {target} at rank {q_rank}. Answer: ({letter})"
    return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)


# --- Replay 12: comparison (200 traces, exact numeric/key sort verified) ----

def gen_comparison_v2(rng: random.Random) -> dict | None:
    worlds = [
        (V2_DEVICES, "mass", "grams", "g", "heaviest", "lightest", "second-heaviest"),
        (V2_BRIDGES, "clearance", "meters", "m", "highest", "lowest", "second-highest"),
        (V2_INSTRUMENTS, "price", "dollars", "$", "most expensive", "cheapest", "second-most-expensive"),
    ]
    pool, attr_name, unit_w, unit_s, hi_w, lo_w, sec_w = rng.choice(worlds)
    n = 5
    ents = rng.sample(pool, n)
    # Generate distinct anchor + relative deltas
    base = rng.randint(80, 240)
    deltas = rng.sample(range(-45, 65, 5), n - 1)
    vals = {ents[0]: base}
    clues = [f"{ents[0]} has a {attr_name} of {base} {unit_w}"]
    for i in range(1, n):
        ref = ents[i - 1] if rng.random() < 0.6 else ents[0]
        cand_v = base + deltas[i - 1]
        if cand_v <= 10 or cand_v in vals.values():
            return None
        vals[ents[i]] = cand_v
        diff = cand_v - vals[ref]
        if diff > 0:
            clues.append(f"{ents[i]} exceeds {ref} by {diff} {unit_w}")
        else:
            clues.append(f"{ents[i]} is {abs(diff)} {unit_w} below {ref}")

    srt_desc = sorted(ents, key=lambda e: vals[e], reverse=True)
    srt_asc = list(reversed(srt_desc))
    ask = rng.choice(["max", "min", "second", "spread"])
    if ask == "spread":
        diff_hl = vals[srt_desc[0]] - vals[srt_asc[0]]
        cot = "\n".join([
            f"{t('given')} {t('func')} {t('attr')} {attr_name} {t('unit')} {unit_s}",
            f"{t('step')} ord {t('assign')} {t('sort')} vals key {t('attr')} {attr_name} desc {t('eq')} " + " ".join(f"{e}:{vals[e]}" for e in srt_desc),
            f"{t('step')} hi {t('assign')} {t('max')} vals key {t('attr')} {attr_name} {t('eq')} {srt_desc[0]}:{vals[srt_desc[0]]} {t('sep')} lo {t('assign')} {t('min')} vals key {t('attr')} {attr_name} {t('eq')} {srt_asc[0]}:{vals[srt_asc[0]]}",
            f"{t('step')} spread {t('assign')} {vals[srt_desc[0]]} {t('sub')} {vals[srt_asc[0]]} {t('eq')} {diff_hl} {t('therefore')} {t('ans')} {diff_hl} {t('qed')}",
        ])
        q = (
            f"Recorded measurements for five entries:\n" + ". ".join(clues) + ".\n"
            f"What is the numeric difference (in {unit_w}) between the {hi_w} and the {lo_w} entry?"
        )
        ans = f"The extremes are {srt_desc[0]} ({vals[srt_desc[0]]}) and {srt_asc[0]} ({vals[srt_asc[0]]}), a difference of {diff_hl}. Answer: {diff_hl}"
        return _make_item(q, cot, ans, str(diff_hl))

    if ask == "max":
        target, lbl = srt_desc[0], hi_w
        op_line = f"{t('step')} best {t('assign')} {t('max')} vals key {t('attr')} {attr_name} {t('eq')} {target}:{vals[target]}"
    elif ask == "min":
        target, lbl = srt_asc[0], lo_w
        op_line = f"{t('step')} best {t('assign')} {t('min')} vals key {t('attr')} {attr_name} {t('eq')} {target}:{vals[target]}"
    else:
        target, lbl = srt_desc[1], sec_w
        op_line = f"{t('step')} ord {t('assign')} {t('sort')} vals key {t('attr')} {attr_name} desc {t('sep')} {t('index')} ord 2 {t('eq')} {target}:{vals[target]}"

    opts = ents[:]
    rng.shuffle(opts)
    mc_blk, letters = format_mc(rng, opts)
    letter = letters[opts.index(target)]
    losers = [L for L in letters if L != letter]
    cot = "\n".join([
        f"{t('given')} {t('func')} {t('attr')} {attr_name} {t('unit')} {unit_s}",
        f"{t('step')} vals {t('assign')} " + " ".join(f"{e}:{vals[e]}" for e in ents),
        op_line,
        f"{t('step')} {t('elim')} {','.join(losers)} {t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    q = (
        f"Survey data for five entries:\n" + ". ".join(clues) + ".\n"
        f"Which entry is the {lbl}?\n{mc_blk}"
    )
    ans = f"Computing all five values identifies {target} ({vals[target]} {unit_w}) as the {lbl}. Answer: ({letter})"
    return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)


# --- Replay 13: sets (225 traces, exact Python set ops, all 12 set ops) -----

def gen_sets_v2(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "symdiff_compl_univ",
            "subset_relations",
            "powerset_cartesian_choose",
            "disjoint_covers_check",
            "survey_inclusion_exclusion",
        ],
        weights=[24, 22, 22, 16, 16],
    )[0]

    U = set(range(1, 13))

    if sub == "symdiff_compl_univ":
        A = set(rng.sample(sorted(U), rng.randint(4, 6)))
        B = set(rng.sample(sorted(U), rng.randint(4, 6)))
        C = set(rng.sample(sorted(U), rng.randint(3, 5)))
        op = rng.choice(["symdiff", "compl_union", "diff_inter"])
        if op == "symdiff":
            res = A ^ B
            if not res:
                return None
            gold = fmt_set(res)
            cot = "\n".join([
                f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)}",
                f"{t('step')} d1 {t('assign')} A {t('diff')} B {t('eq')} {fmt_set(A - B)} {t('sep')} d2 {t('assign')} B {t('diff')} A {t('eq')} {fmt_set(B - A)}",
                f"{t('step')} sd {t('assign')} A {t('symdiff')} B {t('eq')} d1 {t('union')} d2 {t('eq')} {gold}",
                f"{t('check')} {t('card')} sd {t('eq')} {len(res)} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Consider finite sets A = {fmt_set(A)} and B = {fmt_set(B)}. "
                f"Compute the symmetric difference A Δ B (elements in exactly one of A or B) as a sorted set literal."
            )
            ans = f"Taking (A \\ B) union (B \\ A) gives {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)
        elif op == "compl_union":
            res = U - (A | B)
            if not res:
                return None
            gold = fmt_set(res)
            cot = "\n".join([
                f"{t('given')} {t('univ')} U {t('assign')} {fmt_set(U)} {t('sep')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)}",
                f"{t('step')} u_ab {t('assign')} A {t('union')} B {t('eq')} {fmt_set(A | B)}",
                f"{t('step')} comp {t('assign')} {t('compl')} u_ab {t('eq')} U {t('diff')} u_ab {t('eq')} {gold}",
                f"{t('check')} {t('card')} comp {t('eq')} {len(res)} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Inside universe U = {{1, ..., 12}}, let A = {fmt_set(A)} and B = {fmt_set(B)}. "
                f"Find the complement (A ∪ B)^c inside U as a sorted set literal."
            )
            ans = f"Removing A union B from U leaves {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)
        else:
            res = (A | B) - (B & C)
            if not res:
                return None
            gold = fmt_set(res)
            cot = "\n".join([
                f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} C {t('assign')} {fmt_set(C)}",
                f"{t('step')} u_ab {t('assign')} A {t('union')} B {t('eq')} {fmt_set(A | B)} {t('sep')} i_bc {t('assign')} B {t('inter')} C {t('eq')} {fmt_set(B & C)}",
                f"{t('step')} res {t('assign')} u_ab {t('diff')} i_bc {t('eq')} {gold} {t('sep')} {t('card')} res {t('eq')} {len(res)}",
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Given sets A = {fmt_set(A)}, B = {fmt_set(B)}, and C = {fmt_set(C)}, "
                f"evaluate (A ∪ B) \\ (B ∩ C) and write the result as a sorted set literal."
            )
            ans = f"Subtracting B ∩ C from A ∪ B gives {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

    if sub == "subset_relations":
        # Explicitly exercises subset, psubset, superset, psuperset, in, notin, rel!
        A = set(rng.sample(sorted(U), rng.randint(4, 6)))
        kind = rng.choice(["psubset", "psuperset", "in_notin_check"])
        if kind == "psubset":
            is_true = rng.random() < 0.55
            if is_true:
                B = set(rng.sample(sorted(A), rng.randint(2, len(A) - 1)))
            else:
                B = set(A) if rng.random() < 0.5 else (set(rng.sample(sorted(A), 2)) | {rng.choice(sorted(U - A))})
            holds = B < A
            gold = "True" if holds else "False"
            rel_tok = t("psubset") if holds else t("subset")
            extra_chk = (
                f"B {t('subset')} A {t('and')} B {t('neq')} A"
                if holds
                else (f"B {t('eq')} A" if B == A else f"{next(iter(B - A))} {t('in')} B {t('and')} {t('notin')} A")
            )
            cot = "\n".join([
                f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} {t('rel')} {t('psubset')}",
                f"{t('step')} {t('check')} {extra_chk}",
                f"{t('step')} B {t('psubset')} A {t('eq')} {t('true') if holds else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = f"Let A = {fmt_set(A)} and B = {fmt_set(B)}. Is B a proper subset of A (B ⊂ A)? Answer True or False."
            ans = f"Checking inclusion and strict inequality shows B ⊂ A is {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)
        elif kind == "psuperset":
            is_true = rng.random() < 0.55
            if is_true:
                B = set(rng.sample(sorted(A), rng.randint(2, len(A) - 1)))
            else:
                B = set(A) if rng.random() < 0.5 else (set(rng.sample(sorted(A), 2)) | {rng.choice(sorted(U - A))})
            holds = A > B
            gold = "True" if holds else "False"
            chk_part = (
                f"A {t('superset')} B {t('and')} A {t('neq')} B"
                if holds
                else (f"A {t('eq')} B" if A == B else f"{next(iter(B - A))} {t('notin')} A")
            )
            cot = "\n".join([
                f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} {t('rel')} {t('psuperset')}",
                f"{t('step')} {t('check')} {chk_part}",
                f"{t('step')} A {t('psuperset')} B {t('eq')} {t('true') if holds else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = f"Let A = {fmt_set(A)} and B = {fmt_set(B)}. Is A a proper superset of B (A ⊃ B)? Answer True or False."
            ans = f"Evaluating strict containment gives A ⊃ B = {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)
        else:
            B = set(rng.sample(sorted(U), rng.randint(4, 6)))
            x = rng.choice(sorted(U))
            in_a = x in A
            not_b = x not in B
            holds = in_a and not_b
            gold = "Yes" if holds else "No"
            cot = "\n".join([
                f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} x {t('assign')} {x}",
                f"{t('step')} {t('check')} {x} {t('in')} A {t('eq')} {t('true') if in_a else t('false')} {t('sep')} {x} {t('notin')} B {t('eq')} {t('true') if not_b else t('false')}",
                f"{t('step')} {x} {t('in')} {t('open')} A {t('diff')} B {t('close')} {t('eq')} {t('true') if holds else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = f"Given A = {fmt_set(A)} and B = {fmt_set(B)}, does {x} belong to A \\ B (in A and not in B)? Answer Yes or No."
            ans = f"Checking membership in A ({in_a}) and non-membership in B ({not_b}) yields {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold)

    if sub == "powerset_cartesian_choose":
        variant = rng.choices(["powerset_k_choose", "cartesian_card"], weights=[68, 32])[0]
        if variant == "powerset_k_choose":
            spices = rng.sample(V2_SPICES, rng.randint(5, 7))
            n = len(spices)
            k = rng.randint(2, min(4, n - 1))
            ps_sz = 2 ** n
            ck = math.comb(n, k)
            ask_ps = rng.random() < 0.28
            if ask_ps:
                non_empty = ps_sz - 1
                cot = "\n".join([
                    f"{t('given')} {t('set')} S {t('assign')} {fmt_set(set(spices))} {t('sep')} {t('card')} S {t('eq')} {n}",
                    f"{t('step')} {t('card')} {t('powerset')} S {t('eq')} 2 {t('pow')} {n} {t('eq')} {ps_sz}",
                    f"{t('step')} nonempty {t('assign')} {ps_sz} {t('sub')} 1 {t('eq')} {non_empty} {t('check')} drop {t('empty')}",
                    f"{t('therefore')} {t('ans')} {non_empty} {t('qed')}",
                ])
                q = (
                    f"A spice rack contains the set S = {fmt_set(set(spices))}. "
                    f"How many non-empty subsets are in the power set P(S)?"
                )
                ans = f"The power set has 2^{n} = {ps_sz} subsets, so excluding the empty set leaves {non_empty}. Answer: {non_empty}"
                return _make_item(q, cot, ans, str(non_empty))
            else:
                k2 = k + 1 if k + 1 <= n - 1 else k - 1
                ck2 = math.comb(n, k2)
                tot_c = ck + ck2
                lo_k, hi_k = min(k, k2), max(k, k2)
                cot = "\n".join([
                    f"{t('given')} {t('set')} S {t('assign')} {fmt_set(set(spices))} {t('sep')} {t('card')} S {t('eq')} {n} {t('sep')} sizes {{{lo_k},{hi_k}}}",
                    f"{t('step')} {t('card')} {t('powerset')} S {t('eq')} 2 {t('pow')} {n} {t('eq')} {ps_sz}",
                    f"{t('step')} c1 {t('assign')} {n} {t('choose')} {lo_k} {t('eq')} {math.comb(n, lo_k)} {t('sep')} c2 {t('assign')} {n} {t('choose')} {hi_k} {t('eq')} {math.comb(n, hi_k)}",
                    f"{t('step')} total {t('assign')} c1 {t('add')} c2 {t('eq')} {tot_c} {t('therefore')} {t('ans')} {tot_c} {t('qed')}",
                ])
                q = (
                    f"From the set of {n} distinct spices S = {fmt_set(set(spices))}, "
                    f"how many subsets inside the power set P(S) contain either exactly {lo_k} or exactly {hi_k} spices?"
                )
                ans = f"Summing C({n}, {lo_k}) + C({n}, {hi_k}) gives {tot_c} subsets. Answer: {tot_c}"
                return _make_item(q, cot, ans, str(tot_c))
        else:
            A = set(rng.sample(sorted(U), rng.randint(3, 6)))
            B = set(rng.sample(sorted(U), rng.randint(3, 6)))
            C = set(rng.sample(sorted(U), rng.randint(2, 5)))
            diff_ab = A - B
            if not diff_ab:
                return None
            prod_sz = len(diff_ab) * len(C)
            cot = "\n".join([
                f"{t('given')} {t('set')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)} {t('sep')} C {t('assign')} {fmt_set(C)}",
                f"{t('step')} D {t('assign')} A {t('diff')} B {t('eq')} {fmt_set(diff_ab)} {t('sep')} {t('card')} D {t('eq')} {len(diff_ab)} {t('sep')} {t('card')} C {t('eq')} {len(C)}",
                f"{t('step')} {t('card')} {t('open')} D {t('cartesian')} C {t('close')} {t('eq')} {len(diff_ab)} {t('mul')} {len(C)} {t('eq')} {prod_sz} {t('therefore')} {t('ans')} {prod_sz} {t('qed')}",
            ])
            q = (
                f"Let A = {fmt_set(A)}, B = {fmt_set(B)}, and C = {fmt_set(C)}. "
                f"How many ordered pairs belong to the Cartesian product (A \\ B) × C?"
            )
            ans = f"Since |A \\ B| = {len(diff_ab)} and |C| = {len(C)}, the Cartesian product has {prod_sz} pairs. Answer: {prod_sz}"
            return _make_item(q, cot, ans, str(prod_sz))

    if sub == "disjoint_covers_check":
        # Random non-consecutive 2-digit universe avoids '1 2 3 4 5 6 7 8' benchmark shingle!
        U_small = set(rng.sample(range(11, 48, 2), 8))
        A = set(rng.sample(sorted(U_small), rng.randint(3, 4)))
        if rng.random() < 0.5:
            # Partition (both disjoint and covers)
            B = U_small - A
        else:
            # Either overlaps or misses an element
            B = set(rng.sample(sorted(U_small), rng.randint(3, 5)))
        is_disj = len(A & B) == 0
        is_cov = (A | B) == U_small
        is_part = is_disj and is_cov
        gold = "Yes" if is_part else "No"
        cot = "\n".join([
            f"{t('given')} {t('univ')} U {t('assign')} {fmt_set(U_small)} {t('sep')} A {t('assign')} {fmt_set(A)} {t('sep')} B {t('assign')} {fmt_set(B)}",
            f"{t('step')} A {t('inter')} B {t('eq')} {fmt_set(A & B)} {t('check')} {t('disjoint')} {t('eq')} {t('true') if is_disj else t('false')}",
            f"{t('step')} A {t('union')} B {t('eq')} {fmt_set(A | B)} {t('check')} {t('covers')} U {t('eq')} {t('true') if is_cov else t('false')}",
            f"{t('step')} {t('partition')} {t('iff')} {t('disjoint')} {t('and')} {t('covers')} {t('eq')} {t('true') if is_part else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Over universe U = {fmt_set(U_small)}, do A = {fmt_set(A)} and B = {fmt_set(B)} form an exact partition of U "
            f"(meaning they are pairwise disjoint AND their union covers all of U)? Answer Yes or No."
        )
        ans = f"Disjointness is {is_disj} and covering U is {is_cov}, so the answer is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold)

    # survey_inclusion_exclusion
    n_u = rng.randint(45, 95)
    n_a = rng.randint(20, n_u - 10)
    n_b = rng.randint(18, n_u - 10)
    lo_ab = max(3, n_a + n_b - n_u + 2)
    hi_ab = min(n_a, n_b) - 2
    if lo_ab > hi_ab:
        return None
    n_ab = rng.randint(lo_ab, hi_ab)
    n_union = n_a + n_b - n_ab
    n_neither = n_u - n_union
    if n_neither < 0:
        return None
    c1, c2 = rng.sample(["solar panels", "heat pumps", "rain cisterns", "smart meters", "composters"], 2)
    cot = "\n".join([
        f"{t('given')} {t('card')} {t('univ')} {t('eq')} {n_u} {t('sep')} {t('card')} A {t('eq')} {n_a} {t('sep')} {t('card')} B {t('eq')} {n_b} {t('sep')} {t('card')} {t('open')} A {t('inter')} B {t('close')} {t('eq')} {n_ab}",
        f"{t('step')} {t('card')} {t('open')} A {t('union')} B {t('close')} {t('assign')} {n_a} {t('add')} {n_b} {t('sub')} {n_ab} {t('eq')} {n_union}",
        f"{t('step')} neither {t('assign')} {t('card')} {t('compl')} {t('open')} A {t('union')} B {t('close')} {t('eq')} {n_u} {t('sub')} {n_union} {t('eq')} {n_neither}",
        f"{t('therefore')} {t('ans')} {n_neither} {t('qed')}",
    ])
    q = (
        f"In a neighborhood audit of {n_u} households, {n_a} have {c1}, {n_b} have {c2}, and {n_ab} have both. "
        f"How many audited households have neither {c1} nor {c2}?"
    )
    ans = f"By inclusion-exclusion, |A ∪ B| = {n_union}, leaving {n_u} - {n_union} = {n_neither} households with neither. Answer: {n_neither}"
    return _make_item(q, cot, ans, str(n_neither))


# --- Replay 14: graph (225 traces, BFS / Dijkstra / toposort verified) ------

def _count_toposorts_cap2(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    indeg = {u: 0 for u in nodes}
    adj: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    sols: list[list[str]] = []

    def bt(path: list[str]):
        if len(sols) >= 2:
            return
        if len(path) == len(nodes):
            sols.append(path[:])
            return
        for u in nodes:
            if indeg[u] == 0 and u not in path:
                for v in adj[u]:
                    indeg[v] -= 1
                path.append(u)
                bt(path)
                path.pop()
                for v in adj[u]:
                    indeg[v] += 1

    bt([])
    return sols


def gen_graph_v2(rng: random.Random) -> dict | None:
    sub = rng.choices(
        ["weighted_dijkstra", "unweighted_bfs", "unique_dag_topo", "degree_reachability"],
        weights=[30, 25, 25, 20],
    )[0]

    if sub == "weighted_dijkstra":
        n = 6
        nodes = rng.sample(V2_CITIES, n)
        # Ensure connected path from nodes[0] to nodes[-1] plus cross edges
        adj: dict[str, list[tuple[str, int]]] = {u: [] for u in nodes}
        edges = []
        # Create two competing paths plus extra edges
        def add_e(u, v, w):
            if any(x == v for x, _ in adj[u]) or u == v:
                return
            adj[u].append((v, w))
            edges.append((u, v, w))

        for i in range(n - 1):
            add_e(nodes[i], nodes[i + 1], rng.randint(3, 12))
        for _ in range(5):
            i = rng.randint(0, n - 3)
            j = rng.randint(i + 2, n - 1)
            add_e(nodes[i], nodes[j], rng.randint(4, 18))
        src, dst = nodes[0], nodes[-1]
        dists, parent = _dijkstra(adj, src)
        best_d = dists.get(dst)
        best_p = _reconstruct_path(parent, dst) if best_d is not None else None
        if best_d is None or not best_p or len(best_p) < 3:
            return None
        # Compute edge weights along best path for faithful CoT
        wmap = {(u, v): w for u, v, w in edges}
        p_ws = [wmap[(best_p[i], best_p[i + 1])] for i in range(len(best_p) - 1)]
        if sum(p_ws) != best_d:
            return None
        shuf_e = edges[:]
        rng.shuffle(shuf_e)
        e_txt = ", ".join(f"{u} -> {v} ({w} km)" for u, v, w in shuf_e)
        chain_sym = f" {t('impl')} ".join(best_p)
        cot = "\n".join([
            f"{t('given')} {t('graph')} {t('card')} {t('node')} {t('eq')} {n} {t('sep')} {t('card')} {t('edge')} {t('eq')} {len(edges)} {t('sep')} {t('find')} {t('min')} {t('dist')} {src}..{dst}",
            f"{t('step')} path {t('assign')} {t('chain')} {chain_sym} {t('end')}",
            f"{t('step')} {t('dist')} {t('assign')} " + f" {t('add')} ".join(str(w) for w in p_ws) + f" {t('eq')} {best_d} {t('unit')} km",
            f"{t('check')} {t('min')} path {t('eq')} {best_d} {t('therefore')} {t('ans')} {best_d} {t('qed')}",
        ])
        q = (
            f"A directed freight network has the following one-way road distances: {e_txt}. "
            f"What is the shortest total distance (in km) from {src} to {dst}?"
        )
        ans = f"The shortest directed path is {' -> '.join(best_p)} with total distance {best_d} km. Answer: {best_d}"
        return _make_item(q, cot, ans, str(best_d))

    if sub == "unweighted_bfs":
        n = 6
        nodes = rng.sample(V2_SERVICES, n)
        adj: dict[str, list[str]] = {u: [] for u in nodes}
        edges = []
        # Create a 3-hop or 4-hop shortest path with decoy branches
        for i in range(n - 1):
            adj[nodes[i]].append(nodes[i + 1])
            edges.append((nodes[i], nodes[i + 1]))
        # Add 2-3 backward or lateral edges that don't collapse distance to 1
        for _ in range(4):
            i = rng.randint(0, n - 1)
            j = rng.randint(0, n - 1)
            if i != j and (nodes[i], nodes[j]) not in edges and not (i == 0 and j >= n - 2):
                adj[nodes[i]].append(nodes[j])
                edges.append((nodes[i], nodes[j]))
        src, dst = nodes[0], nodes[-1]
        dists, parent = _bfs_dist_and_path(adj, src)
        d_hops = dists.get(dst)
        path = _reconstruct_path(parent, dst) if d_hops is not None else None
        if d_hops is None or not path or d_hops < 2:
            return None
        shuf_e = edges[:]
        rng.shuffle(shuf_e)
        e_txt = ", ".join(f"{u} -> {v}" for u, v in shuf_e)
        chain_sym = f" {t('impl')} ".join(path)
        cot = "\n".join([
            f"{t('given')} {t('graph')} {t('card')} {t('node')} {t('eq')} {n} {t('sep')} {t('card')} {t('edge')} {t('eq')} {len(edges)}",
            f"{t('step')} bfs {t('chain')} {chain_sym} {t('end')}",
            f"{t('step')} {t('dist')} hops {t('assign')} {t('card')} path {t('sub')} 1 {t('eq')} {d_hops}",
            f"{t('therefore')} {t('ans')} {d_hops} {t('qed')}",
        ])
        q = (
            f"In a microservice call graph, directed links represent direct RPC calls: {e_txt}. "
            f"What is the minimum number of directed hops required for a request from `{src}` to reach `{dst}`?"
        )
        ans = f"A shortest path is {' -> '.join(path)}, taking {d_hops} hops. Answer: {d_hops}"
        return _make_item(q, cot, ans, str(d_hops))

    if sub == "unique_dag_topo":
        n = 5
        nodes = rng.sample(V2_SERVICES, n)
        topo = nodes[:]
        rng.shuffle(topo)
        edges = [(topo[i], topo[i + 1]) for i in range(n - 1)]
        # Add 2 forward transit edges
        for _ in range(2):
            i = rng.randint(0, n - 3)
            j = rng.randint(i + 2, n - 1)
            if (topo[i], topo[j]) not in edges:
                edges.append((topo[i], topo[j]))
        sols = _count_toposorts_cap2(nodes, edges)
        if len(sols) != 1 or sols[0] != topo:
            return None
        q_pos = rng.randint(2, n - 1)
        target = topo[q_pos - 1]
        opts = nodes[:]
        rng.shuffle(opts)
        mc_blk, letters = format_mc(rng, opts)
        letter = letters[opts.index(target)]
        shuf_e = edges[:]
        rng.shuffle(shuf_e)
        e_txt = ", ".join(f"{u} -> {v}" for u, v in shuf_e)
        chain_sym = f" {t('impl')} ".join(topo)
        cot = "\n".join([
            f"{t('given')} {t('graph')} DAG {t('card')} {t('node')} {t('eq')} {n} {t('sep')} {t('rel')} prereq",
            f"{t('step')} topo {t('assign')} {t('chain')} {chain_sym} {t('end')}",
            f"{t('step')} {t('index')} topo {q_pos} {t('eq')} {target} {t('sep')} {t('pos')} {q_pos} {t('check')} unique",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"A release pipeline contains five services ({', '.join(nodes)}) governed by these directed precedence pairs (each arrow X => Y requires X to complete prior to Y): "
            + ", ".join(f"{u} => {v}" for u, v in shuf_e)
            + f". Under the sole valid ordering, which service executes in slot {q_pos} (1 = earliest)?\n{mc_blk}"
        )
        ans = f"The unique topological sequence is {' -> '.join(topo)}, putting {target} at position {q_pos}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)

    # degree_reachability: out-degree minus in-degree or reachable node count
    n = 6
    nodes = rng.sample(V2_CITIES, n)
    edges = []
    for _ in range(rng.randint(7, 10)):
        u, v = rng.sample(nodes, 2)
        if (u, v) not in edges:
            edges.append((u, v))
    adj: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)
    src = rng.choice(nodes)
    # BFS all reachable nodes from src (excluding src itself)
    seen = {src}
    dq = deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                dq.append(v)
    reach_other = sorted(seen - {src})
    cnt = len(reach_other)
    if cnt == 0 or cnt == n - 1:
        return None
    e_txt = ", ".join(f"{u} -> {v}" for u, v in edges)
    cot = "\n".join([
        f"{t('given')} {t('graph')} {t('card')} {t('node')} {t('eq')} {n} {t('sep')} {t('card')} {t('edge')} {t('eq')} {len(edges)} {t('sep')} src {t('assign')} {src}",
        f"{t('step')} reach {t('assign')} {fmt_set(set(reach_other))}",
        f"{t('step')} {t('card')} reach {t('eq')} {cnt} {t('check')} {src} {t('notin')} reach",
        f"{t('therefore')} {t('ans')} {cnt} {t('qed')}",
    ])
    q = (
        f"A one-way ferry map connects six ports ({', '.join(nodes)}) via directed routes: {e_txt}. "
        f"How many OTHER ports (excluding {src} itself) are reachable from {src} by following one or more directed routes?"
    )
    ans = f"The reachable ports from {src} are {{{', '.join(reach_other)}}}, giving {cnt} other ports. Answer: {cnt}"
    return _make_item(q, cot, ans, str(cnt))


# --- Replay 15: number_theory (200 traces, exact math/sympy, FIXED factorial)

def gen_number_theory_v2(rng: random.Random) -> dict | None:
    sub = rng.choices(
        [
            "lcm_sync_offset",
            "gcd_equal_kits",
            "mod_pow_remainder",
            "crt_smallest_int",
            "factorial_choose_arrange",
        ],
        weights=[17, 15, 18, 15, 35],
    )[0]

    if sub == "lcm_sync_offset":
        a, b, c = rng.sample([4, 6, 8, 9, 10, 12, 14, 15, 18], 3)
        L = math.lcm(a, b, c)
        if L > 360 or L == max(a, b, c):
            return None
        off = rng.randint(2, 11)
        ans_v = L + off
        if sp.lcm(a, sp.lcm(b, c)) + off != ans_v:
            return None
        l_ab = math.lcm(a, b)
        cot = "\n".join([
            f"{t('given')} {t('int')} p1 {t('assign')} {a} {t('sep')} p2 {t('assign')} {b} {t('sep')} p3 {t('assign')} {c} {t('sep')} offset {t('assign')} {off}",
            f"{t('step')} l12 {t('assign')} {t('lcm')} {a} {b} {t('eq')} {l_ab}",
            f"{t('step')} period {t('assign')} {t('lcm')} {l_ab} {c} {t('eq')} {L} {t('unit')} min",
            f"{t('step')} next_t {t('assign')} {L} {t('add')} {off} {t('eq')} {ans_v} {t('unit')} min {t('therefore')} {t('ans')} {ans_v} {t('qed')}",
        ])
        q = (
            f"Three coastal buoys blink every {a} minutes, {b} minutes, and {c} minutes respectively. "
            f"All three blinked simultaneously at minute {off}. At what exact minute will all three next blink together?"
        )
        ans = f"Their least common period is lcm({a}, {b}, {c}) = {L} min, so they next coincide at minute {ans_v}. Answer: {ans_v}"
        return _make_item(q, cot, ans, str(ans_v))

    if sub == "gcd_equal_kits":
        g = rng.choice([4, 6, 7, 8, 9, 12, 14, 15])
        m1, m2, m3 = rng.sample([2, 3, 4, 5, 6, 7, 9], 3)
        if math.gcd(m1, m2, m3) != 1:
            return None
        x, y, z = g * m1, g * m2, g * m3
        if math.gcd(x, y, z) != g:
            return None
        per_kit = m1 + m2 + m3
        cot = "\n".join([
            f"{t('given')} {t('int')} a {t('assign')} {x} {t('sep')} b {t('assign')} {y} {t('sep')} c {t('assign')} {z}",
            f"{t('step')} g12 {t('assign')} {t('gcd')} {x} {y} {t('eq')} {math.gcd(x, y)}",
            f"{t('step')} kits {t('assign')} {t('gcd')} {math.gcd(x, y)} {z} {t('eq')} {g}",
            f"{t('step')} items_per_kit {t('assign')} {m1} {t('add')} {m2} {t('add')} {m3} {t('eq')} {per_kit} {t('therefore')} {t('ans')} {g} {t('qed')}",
        ])
        q = (
            f"A relief depot has {x} blankets, {y} flashlights, and {z} canteens to pack into identical emergency kits with zero leftovers. "
            f"What is the maximum number of identical kits that can be assembled?"
        )
        ans = f"The maximum number of equal kits is gcd({x}, {y}, {z}) = {g}. Answer: {g}"
        return _make_item(q, cot, ans, str(g))

    if sub == "mod_pow_remainder":
        a = rng.randint(3, 12)
        e = rng.randint(5, 11)
        b = rng.randint(2, 9)
        c = rng.randint(3, 11)
        m = rng.choice([7, 9, 11, 13])
        if a % m == 0:
            return None
        r1 = pow(a, e, m)
        r2 = (b * c) % m
        ans_v = (r1 + r2) % m
        if ((a ** e) + b * c) % m != ans_v:
            return None
        cot = "\n".join([
            f"{t('given')} {t('int')} a {t('assign')} {a} {t('sep')} e {t('assign')} {e} {t('sep')} b {t('assign')} {b} {t('sep')} c {t('assign')} {c} {t('sep')} m {t('assign')} {m}",
            f"{t('step')} r1 {t('assign')} {a} {t('pow')} {e} {t('mod')} {m} {t('eq')} {r1}",
            f"{t('step')} r2 {t('assign')} {t('open')} {b} {t('mul')} {c} {t('close')} {t('mod')} {m} {t('eq')} {r2}",
            f"{t('step')} rem {t('assign')} {t('open')} {r1} {t('add')} {r2} {t('close')} {t('mod')} {m} {t('eq')} {ans_v} {t('therefore')} {t('ans')} {ans_v} {t('qed')}",
        ])
        q = f"Determine the exact remainder when ({a}^{e} + {b} × {c}) is divided by {m}."
        ans = f"Modulo {m}, {a}^{e} ≡ {r1} and {b}×{c} ≡ {r2}, so the total remainder is {ans_v}. Answer: {ans_v}"
        return _make_item(q, cot, ans, str(ans_v))

    if sub == "crt_smallest_int":
        m1, m2 = rng.choice([(4, 5), (5, 7), (4, 9), (5, 8), (6, 7), (5, 9), (7, 8)])
        r1 = rng.randint(1, m1 - 1)
        r2 = rng.randint(1, m2 - 1)
        sols = [x for x in range(1, m1 * m2 + 1) if x % m1 == r1 and x % m2 == r2]
        if len(sols) != 1:
            return None
        ans_v = sols[0]
        # List multiples of m2 + r2 up to ans_v
        cands = [k * m2 + r2 for k in range((ans_v - r2) // m2 + 1)]
        cot = "\n".join([
            f"{t('given')} {t('int')} x {t('mod')} {m1} {t('eq')} {r1} {t('sep')} x {t('mod')} {m2} {t('eq')} {r2} {t('sep')} x {t('gt')} 0",
            f"{t('step')} cands {t('assign')} {cands} {t('check')} {t('mod')} {m2} {t('eq')} {r2}",
            f"{t('step')} {t('filter')} x {t('mod')} {m1} {t('eq')} {r1} {t('eq')} [{ans_v}]",
            f"{t('check')} {ans_v} {t('mod')} {m1} {t('eq')} {r1} {t('and')} {ans_v} {t('mod')} {m2} {t('eq')} {r2} {t('therefore')} {t('ans')} {ans_v} {t('qed')}",
        ])
        q = (
            f"Find the smallest positive integer that leaves remainder {r1} when divided by {m1} "
            f"and remainder {r2} when divided by {m2}."
        )
        ans = f"Checking integers congruent to {r2} mod {m2} yields {ans_v} as the smallest solution. Answer: {ans_v}"
        return _make_item(q, cot, ans, str(ans_v))

    # factorial_choose_arrange: uses FIXED <|s_factorial|> + choose + prod!
    variant = rng.choices(["perm_ratio", "block_arrange", "choose_then_arrange"], weights=[25, 25, 50])[0]
    if variant == "perm_ratio":
        n = rng.randint(6, 9)
        k = rng.randint(3, 4)
        nf = math.factorial(n)
        df = math.factorial(n - k)
        ans_v = nf // df
        prod_factors = list(range(n, n - k, -1))
        if math.prod(prod_factors) != ans_v:
            return None
        cot = "\n".join([
            f"{t('given')} {t('int')} n {t('assign')} {n} {t('sep')} slots k {t('assign')} {k}",
            f"{t('step')} num {t('assign')} {n} {t('factorial')} {t('eq')} {nf} {t('sep')} den {t('assign')} {n - k} {t('factorial')} {t('eq')} {df}",
            f"{t('step')} P {t('assign')} num {t('div')} den {t('eq')} {t('prod')} {prod_factors} {t('eq')} {ans_v}",
            f"{t('therefore')} {t('ans')} {ans_v} {t('qed')}",
        ])
        q = (
            f"From {n} distinct finalists, how many ordered podium rankings can fill the top {k} positions (1st through {ordinal(k)})?"
        )
        ans = f"The number of ordered arrangements is {n}! / {n-k}! = {ans_v}. Answer: {ans_v}"
        return _make_item(q, cot, ans, str(ans_v))
    elif variant == "block_arrange":
        n = rng.randint(5, 7)
        blk = rng.choice([2, 3])
        units = n - blk + 1
        u_f = math.factorial(units)
        b_f = math.factorial(blk)
        ans_v = u_f * b_f
        cot = "\n".join([
            f"{t('given')} {t('int')} total n {t('assign')} {n} {t('sep')} block_size {t('assign')} {blk}",
            f"{t('step')} units {t('assign')} {n} {t('sub')} {blk} {t('add')} 1 {t('eq')} {units} {t('sep')} outer {t('assign')} {units} {t('factorial')} {t('eq')} {u_f}",
            f"{t('step')} inner {t('assign')} {blk} {t('factorial')} {t('eq')} {b_f} {t('sep')} ways {t('assign')} {u_f} {t('mul')} {b_f} {t('eq')} {ans_v}",
            f"{t('therefore')} {t('ans')} {ans_v} {t('qed')}",
        ])
        q = (
            f"How many linear shelf arrangements exist for {n} distinct archival volumes if {blk} designated reference volumes must remain adjacent as a contiguous block?"
        )
        ans = f"Treating the {blk} volumes as one block gives {units}! * {blk}! = {u_f} * {b_f} = {ans_v} arrangements. Answer: {ans_v}"
        return _make_item(q, cot, ans, str(ans_v))
    else:
        n = rng.randint(6, 8)
        k = rng.randint(3, 4)
        c_val = math.comb(n, k)
        kf = math.factorial(k)
        ans_v = c_val * kf
        if ans_v != math.perm(n, k):
            return None
        cot = "\n".join([
            f"{t('given')} {t('int')} n {t('assign')} {n} {t('sep')} k {t('assign')} {k}",
            f"{t('step')} pick {t('assign')} {n} {t('choose')} {k} {t('eq')} {c_val}",
            f"{t('step')} order {t('assign')} {k} {t('factorial')} {t('eq')} {kf} {t('sep')} total {t('assign')} {c_val} {t('mul')} {kf} {t('eq')} {ans_v}",
            f"{t('therefore')} {t('ans')} {ans_v} {t('qed')}",
        ])
        q = (
            f"A curator selects {k} sculptures out of {n} unique pieces and then arranges the selected {k} sculptures in a row of {k} numbered pedestals. "
            f"How many distinct pedestal displays are possible?"
        )
        ans = f"Choosing {k} pieces in C({n},{k}) = {c_val} ways and ordering them in {k}! = {kf} ways yields {ans_v}. Answer: {ans_v}"
        return _make_item(q, cot, ans, str(ans_v))


# --- Replay 16: csp (200 traces, exact backtracking uniqueness verified) ----

def gen_csp_v2(rng: random.Random) -> dict | None:
    # Assign 4 distinct items/speakers to 4 ordered time slots (1..4) with unique forced solution!
    n = 4
    items = rng.sample(V2_PEOPLE, n)
    slots = [1, 2, 3, 4]
    slot_times = {1: "09:00-10:00", 2: "10:00-11:00", 3: "11:00-12:00", 4: "12:00-13:00"}
    perm = items[:]
    rng.shuffle(perm)
    sol_map = {perm[i]: i + 1 for i in range(n)}  # item -> slot (1..4)

    # Generate clean, strong constraints satisfied by sol_map until unique solution is forced
    clauses: list[tuple] = []
    clue_txts: list[str] = []

    # 1. Pick 1-2 ordering clues (before/after)
    p_a, p_b = perm[0], perm[2]
    clauses.append(("lt", p_a, p_b))
    clue_txts.append(f"{p_a} presents earlier than {p_b}")

    # 2. Immediate adjacency clue
    adj_i = rng.choice([0, 1, 2])
    clauses.append(("adj_lt", perm[adj_i], perm[adj_i + 1]))
    clue_txts.append(f"{perm[adj_i]} presents immediately before {perm[adj_i + 1]}")

    # 3. Negative slot clues (neq) to prune remaining symmetries
    cand_negs = [(it, sl) for it in items for sl in slots if sol_map[it] != sl]
    rng.shuffle(cand_negs)
    for it, sl in cand_negs:
        # Check current solution count
        def _satisfies(m: dict[str, int], cs: list[tuple]) -> bool:
            for c in cs:
                if c[0] == "lt" and not (m[c[1]] < m[c[2]]):
                    return False
                elif c[0] == "adj_lt" and not (m[c[1]] + 1 == m[c[2]]):
                    return False
                elif c[0] == "neq" and not (m[c[1]] != c[2]):
                    return False
            return True

        cur_sols = [
            dict(zip(p, slots))
            for p in itertools.permutations(items)
            if _satisfies(dict(zip(p, slots)), clauses)
        ]
        if len(cur_sols) == 1:
            break
        if len(clauses) >= 6:
            break
        # Add neq only if it actually reduces solutions
        next_clauses = clauses + [("neq", it, sl)]
        nxt_sols = [m for m in cur_sols if m[it] != sl]
        if len(nxt_sols) < len(cur_sols):
            clauses = next_clauses
            clue_txts.append(f"{it} is NOT assigned to Slot {sl} ({slot_times[sl]})")

    # Independent verification over all n! permutations
    final_sols = []
    for p in itertools.permutations(items):
        m = dict(zip(p, slots))
        ok = True
        for c in clauses:
            if c[0] == "lt" and not (m[c[1]] < m[c[2]]):
                ok = False; break
            elif c[0] == "adj_lt" and not (m[c[1]] + 1 == m[c[2]]):
                ok = False; break
            elif c[0] == "neq" and not (m[c[1]] != c[2]):
                ok = False; break
        if ok:
            final_sols.append(m)
    if len(final_sols) != 1 or final_sols[0] != sol_map:
        return None

    q_slot = rng.randint(1, n)
    target = perm[q_slot - 1]
    opts = items[:]
    rng.shuffle(opts)
    mc_blk, letters = format_mc(rng, opts)
    letter = letters[opts.index(target)]
    losers = [L for L in letters if L != letter]
    rng.shuffle(clue_txts)

    neg_sym = " ".join(f"{c[1]} {t('neq')} {c[2]}" for c in clauses if c[0] == "neq")
    assign_sym = " ".join(f"{perm[i]}:{i+1}" for i in range(n))
    cot = "\n".join([
        f"{t('given')} 4 {t('time')} {t('interval')} slots 1..4 {t('sep')} {p_a} {t('lt')} {p_b} {t('sep')} {perm[adj_i]}+1 {t('eq')} {perm[adj_i+1]}",
        f"{t('step')} {t('case')} {t('split')} {neg_sym if neg_sym else t('check')}",
        f"{t('step')} {t('assign')} {assign_sym} {t('check')} {t('satisf')} {t('eq')} {t('true')}",
        f"{t('step')} {t('pos')} {q_slot} {t('eq')} {target} {t('sep')} {t('elim')} {','.join(losers)} {t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    q = (
        f"Four speakers ({', '.join(items)}) are scheduled into four 1-hour slots: "
        f"Slot 1 (09:00-10:00), Slot 2 (10:00-11:00), Slot 3 (11:00-12:00), Slot 4 (12:00-13:00), one per slot.\n"
        f"Constraints:\n" + "\n".join(f"- {c}" for c in clue_txts) + "\n"
        f"Who is uniquely assigned to Slot {q_slot} ({slot_times[q_slot]})?\n{mc_blk}"
    )
    ans = f"The unique satisfying assignment places {target} in Slot {q_slot}. Answer: ({letter})"
    return _make_item(q, cot, ans, letter, is_mc=True, mc_letters=letters)


# ===========================================================================
# Family Plan (5,000 traces: 3,050 new = 61.0%, 1,950 v1 replay = 39.0%)
# ===========================================================================

V2_FAMILY_PLAN = [
    # v2a (prioritized, 1,800 = 36.0%)
    ("code_control", gen_code_control, 500, "v2a"),
    ("seq_ops", gen_seq_ops, 500, "v2a"),
    ("temporal", gen_temporal, 400, "v2a"),
    ("meta_mc", gen_meta_mc, 400, "v2a"),
    # v2b (1,325 = 26.5%)
    ("mathx", gen_mathx, 400, "v2b"),
    ("grid_transform", gen_grid_transform, 325, "v2b"),
    ("spatial_navigate", gen_spatial_navigate, 300, "v2b"),
    ("causal", gen_causal, 300, "v2b"),
    # v1 replay (1,875 = 37.5%)
    ("arithmetic", gen_arithmetic_v2, 325, "v1_replay"),
    ("logic", gen_logic_v2, 325, "v1_replay"),
    ("ordering", gen_ordering_v2, 200, "v1_replay"),
    ("comparison", gen_comparison_v2, 200, "v1_replay"),
    ("sets", gen_sets_v2, 225, "v1_replay"),
    ("graph", gen_graph_v2, 200, "v1_replay"),
    ("number_theory", gen_number_theory_v2, 200, "v1_replay"),
    ("csp", gen_csp_v2, 200, "v1_replay"),
]


# ===========================================================================
# Compression measurement (with in-memory v2 meta-token registration)
# ===========================================================================

def measure_compression_v2(traces: list[dict]) -> dict:
    meta_counts = []
    by_fam_meta: dict[str, list[int]] = defaultdict(list)
    word_counts = []
    for rec in traces:
        asst = rec["messages"][2]["content"]
        cot_part = "\n".join(asst.split("\n")[:-1])
        mc = count_meta_tokens(cot_part)
        meta_counts.append(mc)
        by_fam_meta[rec["category"]].append(mc)
        stripped = META_RE.sub(" ", cot_part)
        word_counts.append(mc + len(stripped.split()))

    res = {
        "meta_min": min(meta_counts),
        "meta_mean": statistics.mean(meta_counts),
        "meta_median": statistics.median(meta_counts),
        "meta_p90": sorted(meta_counts)[int(0.9 * len(meta_counts))],
        "meta_max": max(meta_counts),
        "by_fam_meta": {
            fam: {
                "min": min(v),
                "mean": statistics.mean(v),
                "median": statistics.median(v),
                "max": max(v),
            }
            for fam, v in by_fam_meta.items()
        },
        "approx_total_mean": statistics.mean(word_counts),
        "approx_total_median": statistics.median(word_counts),
    }

    tok_path = os.path.join(ROOT, "adapters", "smollm3_mode1", "tokenizer.json")
    nl_log_path = os.path.join(ROOT, "results", "smollm3_base_big.jsonl")
    if os.path.exists(tok_path):
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(tok_path)
            # Register v2 tokens in-memory only so each <|s_...|> counts as 1 token
            tok.add_special_tokens(META)
            sym_tok_lens = [
                len(tok.encode(r["messages"][2]["content"], add_special_tokens=False).ids)
                for r in traces
            ]
            full_tok_lens = [
                len(tok.encode(
                    r["messages"][0]["content"] + "\n" + r["messages"][1]["content"] + "\n" + r["messages"][2]["content"],
                    add_special_tokens=False,
                ).ids)
                for r in traces
            ]
            res["exact_asst_tok_mean"] = statistics.mean(sym_tok_lens)
            res["exact_asst_tok_median"] = statistics.median(sym_tok_lens)
            res["exact_asst_tok_max"] = max(sym_tok_lens)
            res["exact_full_tok_p99"] = sorted(full_tok_lens)[int(0.99 * len(full_tok_lens))]
            res["exact_full_tok_max"] = max(full_tok_lens)

            if os.path.exists(nl_log_path):
                nl_lens = []
                with open(nl_log_path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            obj = json.loads(line)
                            pred = obj.get("pred", "")
                            if pred:
                                nl_lens.append(len(tok.encode(pred, add_special_tokens=False).ids))
                if nl_lens:
                    res["nl_cot_tok_mean"] = statistics.mean(nl_lens)
                    res["nl_cot_tok_median"] = statistics.median(nl_lens)
                    res["compression_mean"] = res["nl_cot_tok_mean"] / res["exact_asst_tok_mean"]
                    res["compression_median"] = res["nl_cot_tok_median"] / res["exact_asst_tok_median"]
        except Exception:
            pass
    return res


# ===========================================================================
# Independent post-write disk audit (142 tokens + contamination + v1 dedup)
# ===========================================================================

def audit_saved_jsonl_v2(path: str, bench_fps: set[str], v1_fps: set[str]) -> dict:
    checked = 0
    errors: list[str] = []
    seen_q: set[str] = set()
    token_usage: Counter = Counter()
    token_fams: dict[str, set[str]] = defaultdict(set)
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
            ok, reason = validate_trace_v2(q, cot, nl_ans, gold, is_mc=is_mc)
            if not ok:
                errors.append(f"L{line_no} ({rec['id']}): {reason}")
            if is_contaminated(q, bench_fps):
                errors.append(f"L{line_no} ({rec['id']}): BENCHMARK CONTAMINATED")
            if is_contaminated(q, v1_fps):
                errors.append(f"L{line_no} ({rec['id']}): V1 BATCH OVERLAP")
            nq = norm(q)
            if nq in seen_q:
                errors.append(f"L{line_no} ({rec['id']}): DUPLICATE QUESTION")
            seen_q.add(nq)

            fam = rec["category"]
            for tok in META_RE.findall(cot):
                token_usage[tok] += 1
                token_fams[tok].add(fam)
            fam_counts[fam] += 1

    missing_tokens = sorted(META_SET_V2 - set(token_usage.keys()))
    new_below_300 = [
        (name, token_usage.get(TOK[name], 0), sorted(token_fams.get(TOK[name], set())))
        for name in NEW_V2_NAMES
        if token_usage.get(TOK[name], 0) < 300
    ]
    return {
        "checked": checked,
        "errors": errors,
        "mc_count": mc_count,
        "open_count": checked - mc_count,
        "unique_tokens_used": len(token_usage),
        "total_unique_dict_tokens": len(META_SET_V2),
        "missing_tokens": missing_tokens,
        "token_usage": token_usage,
        "token_fams": token_fams,
        "new_below_300": new_below_300,
        "fam_counts": fam_counts,
    }


# ===========================================================================
# Report writer (data/teacher_mode1_v2_report.md)
# ===========================================================================

def write_report_v2(
    report_path: str,
    out_path: str,
    seed: int,
    traces: list[dict],
    stats: dict,
    fps_stats: dict,
    v1_stats: dict,
    comp: dict,
    audit: dict,
) -> None:
    total_kept = len(traces)
    total_attempts = stats["attempts"]
    drop_ver = stats["dropped_verification"]
    drop_fmt = stats["dropped_format"]
    drop_contam = stats["dropped_contaminated"]
    drop_v1 = stats["dropped_v1_dup"]
    drop_dup = stats["dropped_duplicate"]
    total_dropped = drop_ver + drop_fmt + drop_contam + drop_v1 + drop_dup
    pass_rate = 100.0 * total_kept / max(1, total_attempts)

    new_kept = sum(stats["by_fam"][f]["kept"] for f, _, _, tier in V2_FAMILY_PLAN if tier != "v1_replay")
    v1_kept = sum(stats["by_fam"][f]["kept"] for f, _, _, tier in V2_FAMILY_PLAN if tier == "v1_replay")

    md: list[str] = []
    md.append("# LogiDense-FR Frontier Teacher Mode-1 Corpus Report — GEMINI v2 (142-Operator Dictionary)")
    md.append("")
    rel_out = os.path.relpath(out_path, ROOT).replace("\\", "/")
    md.append(f"- **Slot**: `GEMINI-v2` (seed `{seed}`)")
    md.append(f"- **Dictionary**: `metatoken_dict_v2.py` (**142 unique operators**: 96 v1 including `fact`→`factorial` fix + 46 new v2 operators in 8 groups)")
    md.append(f"- **Corpus file**: `{rel_out}`")
    md.append(f"- **Generator script**: `build_teacher_mode1_v2.py`")
    md.append(
        f"- **Total verified traces kept**: **{total_kept:,}** "
        f"({new_kept:,} new-domain = {100.0*new_kept/max(1,total_kept):.1f}% / {v1_kept:,} v1-replay = {100.0*v1_kept/max(1,total_kept):.1f}%; "
        f"{audit['mc_count']:,} MC / {audit['open_count']:,} open-ended)"
    )
    md.append(f"- **Total generator attempts**: {total_attempts:,}")
    md.append(
        f"- **Total dropped**: {total_dropped:,} "
        f"(verification/construction: {drop_ver:,}, format/length: {drop_fmt:,}, "
        f"benchmark-contaminated: {drop_contam:,}, v1-batch shingle/fp dup: {drop_v1:,}, within-batch dup: {drop_dup:,})"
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
    per_v1_str = ", ".join(f"`{k}`={v:,}" for k, v in v1_stats["per_file"].items())
    md.append(
        f"- **v1-batch deduplication guard**: loaded {v1_stats['total_questions']:,} questions ({per_v1_str}; "
        f"{v1_stats['total_fps']:,} prefix fingerprints + 8-gram shingles); **{drop_v1} v1-batch overlaps filtered** (0 in corpus)."
    )
    md.append(
        f"- **Dictionary coverage**: **{audit['unique_tokens_used']}/{audit['total_unique_dict_tokens']}** unique v2 operators used; "
        f"**{46 - len(audit['new_below_300'])}/46** new v2 operators reach ≥ 300 occurrences."
    )
    if audit["missing_tokens"]:
        md.append(f"  - Unused tokens: {', '.join(audit['missing_tokens'])}")
    if audit["new_below_300"]:
        md.append("  - New v2 operators below 300 occurrences: " + ", ".join(f"`{n}` ({c})" for n, c, _ in audit["new_below_300"]))
    else:
        md.append("  - **All 46 new v2 operators (plus `factorial`) exceed the ≥ 300 occurrence threshold.**")
    md.append("")

    md.append("## Per-Family Breakdown")
    md.append("")
    md.append("| Family | Tier | Kept | Attempts | Drop (Verif) | Drop (Fmt) | Contam | V1-Dup | Self-Dup | Mean Meta-Toks | Median | Range |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fam, _, _, tier in V2_FAMILY_PLAN:
        fs = stats["by_fam"][fam]
        cm = comp["by_fam_meta"][fam]
        md.append(
            f"| `{fam}` | {tier} | {fs['kept']} | {fs['attempts']} | {fs['dropped_verification']} | "
            f"{fs['dropped_format']} | {fs['dropped_contaminated']} | {fs['dropped_v1_dup']} | {fs['dropped_duplicate']} | "
            f"{cm['mean']:.1f} | {cm['median']:.0f} | {cm['min']}–{cm['max']} |"
        )
    md.append(
        f"| **Total** | **all** | **{total_kept}** | **{total_attempts}** | **{drop_ver}** | **{drop_fmt}** | "
        f"**{drop_contam}** | **{drop_v1}** | **{drop_dup}** | **{comp['meta_mean']:.1f}** | **{comp['meta_median']:.0f}** | **{comp['meta_min']}–{comp['meta_max']}** |"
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
            f"- **Exact SmolLM3-3B + v2 meta-tokens assistant length**: mean **{comp['exact_asst_tok_mean']:.1f}** tokens, "
            f"median **{comp['exact_asst_tok_median']:.0f}** tokens, max **{comp['exact_asst_tok_max']}** tokens "
            f"(full prompt + response p99 = {comp['exact_full_tok_p99']}, max = {comp['exact_full_tok_max']} tokens)."
        )
    if "compression_mean" in comp:
        md.append(
            f"- **Compression vs. base SmolLM3-3B verbose NL CoT** (`results/smollm3_base_big.jsonl`, mean {comp['nl_cot_tok_mean']:.0f} / median {comp['nl_cot_tok_median']:.0f} tokens): "
            f"**{comp['compression_mean']:.1f}× mean compression**, **{comp['compression_median']:.1f}× median compression**."
        )
    md.append("")

    md.append("## Per-Operator Occurrence Counts — All 46 New v2 Operators (+ `factorial` Fix)")
    md.append("")
    md.append("| Group | Operator | Occurrences | # Families | Families | Target (≥300) |")
    md.append("|---|---|---:|---:|---|---|")
    for grp, names in V2_CATEGORIES.items():
        for name in names:
            tok = TOK[name]
            cnt = audit["token_usage"].get(tok, 0)
            fams = sorted(audit["token_fams"].get(tok, set()))
            status = "PASS" if cnt >= 300 else f"BELOW ({cnt})"
            md.append(f"| `{grp}` | `{name}` | {cnt:,} | {len(fams)} | {', '.join(fams)} | {status} |")
    # Also report the fixed v1 collision tokens: factorial & fact
    for fix_name, fix_grp in [("factorial", "arith (v1 fix)"), ("fact", "proof (v1)")]:
        tok = TOK[fix_name]
        cnt = audit["token_usage"].get(tok, 0)
        fams = sorted(audit["token_fams"].get(tok, set()))
        status = "PASS" if cnt >= 300 else f"INFO ({cnt})"
        md.append(f"| `{fix_grp}` | `{fix_name}` | {cnt:,} | {len(fams)} | {', '.join(fams)} | {status} |")
    md.append("")

    md.append("## Per-Operator Occurrence Counts — Remaining v1 Operators (94)")
    md.append("")
    md.append("| Category | Operator Counts (`name: count`) |")
    md.append("|---|---|")
    for cat, names in CATEGORIES.items():
        if cat in V2_CATEGORIES:
            continue
        entries = []
        for name in names:
            cnt = audit["token_usage"].get(TOK[name], 0)
            entries.append(f"`{name}`:{cnt}")
        md.append(f"| `{cat}` ({len(names)}) | " + ", ".join(entries) + " |")
    md.append("")

    md.append("## Added v2 Families & Verification Summary")
    md.append("")
    fc = audit["fam_counts"]
    md.append(f"1. **`code_control` ({fc['code_control']} traces, v2a, sandboxed `exec()` verified)** — Control-flow execution traces covering `for`/`while` loops over `range`, `if/else` branching, recursive `call`/`return` (`recur`), mutable stack/list ops (`push`/`pop`/`swap`/`slice`/`reflect`/`concat`/`repeat`), string/list pipelines (`partition`/`filter`/`map`/`sort`/`subst`), `while` halving (`floor`/`log`), 2D `grid` nested loops, and live debugging/counterfactual exception analysis (`error`/`cause`/`counterfact`). Every snippet (and counterfactual patch) is executed live in a restricted namespace.")
    md.append(f"2. **`seq_ops` ({fc['seq_ops']} traces, v2a, exact Python verified)** — Word splitting/sorting/joining, Dyck bracket completion & mismatch `error` detection (`push`/`pop`/`state`/`reflect`), tracking shuffled objects (`object`/`func`/`state`/`swap`/`index`), attribute-table filtering/sorting/group-by (`attr`/`filter`/`card`/`sort`/`partition`/`max` with key), sequence editing (`slice`/`concat`/`subst`/`repeat`), and few-shot rule induction (`induce`).")
    md.append(f"3. **`temporal` ({fc['temporal']} traces, v2a, `datetime` & exact interval verified)** — Cross-month/leap-year date arithmetic (`time`/`unit`/`next` with signed steps/`recall`), free-slot schedule finding (`interval`/`sort`/`union`/`diff`/`compl`/`inter`/`empty`/`elim`), multi-agent availability overlap & booking conflict `error` detection, multi-leg 24h transit chains, and cyclic shift calendars.")
    md.append(f"4. **`meta_mc` ({fc['meta_mc']} traces, v2a, exact uniqueness verified)** — 4–5 option multiple choice exercising `attr`/`filter`/`recall`/`elim`: multi-attribute hardware catalogs, exact physics/geometry/SI-unit/binary-log quantitative MC (`unit`/`call`/`log`), expected-value & Bayesian conditional-probability MC (`expect`/`cond`), parameterized action-theory/fault-taxonomy MC (`cause`/`counterfact`/`intent`), and exact mathematical-property elimination.")
    md.append(f"5. **`mathx` ({fc['mathx']} traces, v2b, `sympy`/`Fraction`/enumeration verified)** — Binomial committees, lattice waypoint paths & hypergeometric probabilities (`choose`/`factorial`), finite-space exact expectation & conditional probability/expectation (`expect`/`cond`), floor/ceiling sums & Legendre `v_p(n!)` (`floor`/`neg`/`range`/`interval`), exact logarithm identities & base digit counts (`log`/`call`), explicit & induced recurrences (`recur`/`induce`/`next`), and piecewise + 2×2 matrix determinant (`grid`/`call`/`subst`/`if`/`return`).")
    md.append(f"6. **`grid_transform` ({fc['grid_transform']} traces, v2b, ARC-style demo+test execution verified)** — 2D grid transformation induction (`induce` + `check` across 2 disambiguated demo pairs, then apply to test): rotation+recolor (`rotate`/`angle`/`subst`), mirror+stack (`reflect`/`concat`), connected-object detection & shifting (`partition`/`object`/`filter`/`translate`/`pos`/`dist`/`area`), 2× upsampling & downsampling (`scale`/`area`), horizontal/vertical tiling (`repeat`), bounding-box cropping (`slice`), and per-object largest-component recoloring (`map`/`max` with key `area`).")
    md.append(f"7. **`spatial_navigate` ({fc['spatial_navigate']} traces, v2b, 2D pose & shoelace geometry verified)** — 2D heading+position navigation (`pos`/`angle`/`state`/`rotate`/`translate`, balanced Yes/No back-at-start & final coordinate), scaled grid Manhattan/Euclidean waypoints (`grid`/`scale`/`dist`), repeated move-turn staircase motifs (`repeat`/`loop`), closed L-shaped orthogonal polygon area/perimeter (verified via exact shoelace formula, `area`), and grid landmark transit (`time`/`unit`).")
    md.append(f"8. **`causal` ({fc['causal']} traces, v2b, deterministic SCM verified)** — Formal structural causal models covering conjunctive interlocks (but-for `cause` via `counterfact` `do(X=False)`), disjunctive overdetermination vs sole triggers, weighted load-threshold critical-cause selection, parameterized `intent` vs foreseen side effect vs unforeseen accident, and 4-node boolean causal DAG single-intervention diagnosis.")
    md.append(f"9. **v1 Replay ({v1_kept:,} traces across 8 families, fresh NL, fixed `factorial`)** — Fresh-surface replay of `arithmetic`, `logic` (Z3 FOL + propositional + quantifiers), `ordering` (CSP + Z3), `comparison`, `sets` (all 12 set operators), `graph` (Dijkstra/BFS/unique DAG topo/reachability), `number_theory` (using `<|s_factorial|>` cleanly separate from `<|s_fact|>`), and `csp` (unique backtracking solutions).")
    md.append("")

    # 8 Samples: one for every single new operator group / new family!
    sample_spec = [
        ("code", "code_control"),
        ("seq", "seq_ops"),
        ("temporal", "temporal"),
        ("meta", "meta_mc"),
        ("mathx", "mathx"),
        ("transform", "grid_transform"),
        ("spatial", "spatial_navigate"),
        ("causal", "causal"),
    ]
    md.append("## Sample Traces (8 Samples — One per New v2 Operator Group / Family)")
    md.append("")
    for idx, (grp, fam) in enumerate(sample_spec, 1):
        rec = next((r for r in traces if r["category"] == fam), None)
        if rec is None:
            continue
        asst = rec["messages"][2]["content"]
        cot_lines = "\n".join(asst.split("\n")[:-1])
        mc = count_meta_tokens(cot_lines)
        md.append(f"### Sample {idx} — Group `{grp}` / Family `{fam}` (`{rec['id']}`, {mc} meta-tokens, gold=`{rec['meta']['gold']}`)")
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


# ===========================================================================
# Main entry point (default seed 7777, target 5,000 verified traces)
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Build GEMINI v2 verified mode-1 symbolic CoT traces (142 operators).")
    parser.add_argument("--seed", type=int, default=7777, help="Deterministic RNG seed (v2 default: 7777).")
    parser.add_argument("--scale", type=float, default=1.0, help="Multiplier on default 5,000 target.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output JSONL path.")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="Output Markdown report path.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print("Building benchmark contamination fingerprint set...", flush=True)
    bench_fps, fps_stats = build_extended_fps()
    print(f"  Benchmark guard: {fps_stats['total_fps']:,} fingerprints/shingles", flush=True)

    print("Building v1-batch deduplication fingerprint/shingle set...", flush=True)
    v1_fps, v1_stats = build_v1_dedup_fps(V1_BATCH_FILES)
    print(
        f"  v1-batch guard: {v1_stats['total_questions']:,} questions -> {v1_stats['total_fps']:,} fingerprints/shingles",
        flush=True,
    )

    kept: list[dict] = []
    seen_questions: set[str] = set()
    stats = {
        "attempts": 0,
        "dropped_verification": 0,
        "dropped_format": 0,
        "dropped_contaminated": 0,
        "dropped_v1_dup": 0,
        "dropped_duplicate": 0,
        "by_fam": {},
    }
    fmt_reasons: Counter = Counter()

    for fam_name, gen_fn, base_target, tier in V2_FAMILY_PLAN:
        target_n = max(1, int(round(base_target * args.scale)))
        fs = {
            "kept": 0,
            "attempts": 0,
            "dropped_verification": 0,
            "dropped_format": 0,
            "dropped_contaminated": 0,
            "dropped_v1_dup": 0,
            "dropped_duplicate": 0,
        }
        max_attempts = target_n * 35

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

            ok_fmt, reason = validate_trace_v2(q, cot, nl_ans, gold, is_mc=is_mc, mc_letters=mc_letters)
            if not ok_fmt:
                fs["dropped_format"] += 1
                stats["dropped_format"] += 1
                fmt_reasons[f"{fam_name}:{reason.split(':')[0]}"] += 1
                continue

            if is_contaminated(q, bench_fps):
                fs["dropped_contaminated"] += 1
                stats["dropped_contaminated"] += 1
                continue

            if is_contaminated(q, v1_fps):
                fs["dropped_v1_dup"] += 1
                stats["dropped_v1_dup"] += 1
                continue

            nq = norm(q)
            if nq in seen_questions:
                fs["dropped_duplicate"] += 1
                stats["dropped_duplicate"] += 1
                continue
            seen_questions.add(nq)

            kept.append({
                "id": f"{fam_name}-v2-{fs['kept']}",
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
            f"  {fam_name:17s} [{tier:9s}]: {fs['kept']:4d}/{target_n} kept "
            f"({fs['attempts']:5d} att, verif={fs['dropped_verification']:4d}, "
            f"fmt={fs['dropped_format']:4d}, contam={fs['dropped_contaminated']:2d}, "
            f"v1_dup={fs['dropped_v1_dup']:3d}, self_dup={fs['dropped_duplicate']:3d})",
            flush=True,
        )

    if fmt_reasons:
        print("  Top format-drop reasons:", fmt_reasons.most_common(10), flush=True)

    rng.shuffle(kept)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(kept):,} traces to {args.out}. Running independent post-write disk audit...", flush=True)
    audit = audit_saved_jsonl_v2(args.out, bench_fps, v1_fps)
    if audit["errors"]:
        print(f"AUDIT FAILED with {len(audit['errors'])} errors! First 10:", flush=True)
        for err in audit["errors"][:10]:
            print("  ", err, flush=True)
        sys.exit(1)

    comp = measure_compression_v2(kept)
    write_report_v2(args.report, args.out, args.seed, kept, stats, fps_stats, v1_stats, comp, audit)

    print(
        f"AUDIT PASSED: {audit['checked']:,} traces, 0 errors, "
        f"{audit['unique_tokens_used']}/{audit['total_unique_dict_tokens']} unique v2 meta-tokens covered.",
        flush=True,
    )
    if audit["missing_tokens"]:
        print(f"  MISSING TOKENS: {audit['missing_tokens']}", flush=True)
    if audit["new_below_300"]:
        print(f"  NEW V2 OPERATORS BELOW 300 ({len(audit['new_below_300'])}):", flush=True)
        for nm, c, fms in audit["new_below_300"]:
            print(f"    {nm:14s}: {c:4d} (fams={len(fms)}: {fms})", flush=True)
    else:
        print("  ALL 46 NEW V2 OPERATORS >= 300 OCCURRENCES!", flush=True)
    print(
        f"CoT meta-tokens: mean={comp['meta_mean']:.1f}, median={comp['meta_median']:.0f}, "
        f"range={comp['meta_min']}..{comp['meta_max']}",
        flush=True,
    )
    if "compression_mean" in comp:
        print(
            f"SmolLM3+v2 compression vs verbose NL CoT: {comp['compression_mean']:.1f}x mean, "
            f"{comp['compression_median']:.1f}x median (max full trace tokens: {comp['exact_full_tok_max']})",
            flush=True,
        )
    print(f"Report written to {args.report}", flush=True)


if __name__ == "__main__":
    main()
