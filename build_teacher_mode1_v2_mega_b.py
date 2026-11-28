"""GEMINI v2 MEGA-B corpus generator — Model B independent diverse reasoning batch.

Generates 15,000 verified, contamination-free, cross-batch-deduplicated mode-1
symbolic CoT traces using the 142-token v2 dictionary (`metatoken_dict_v2.py`):

    NL question -> compact symbolic internal CoT (<|s_...|>) -> NL answer

Overrides vs MEGA-A (`TASK_gemini_v2_mega_b.md`):
  - Seed: 7780 (deterministic per-(type, slot, attempt) seeding)
  - Corpus: data/teacher_mode1_v2_mega_b.jsonl
  - Report: data/teacher_mode1_v2_mega_b_report.md
  - Script: build_teacher_mode1_v2_mega_b.py
  - Cross-batch dedup against ALL existing v1 + v2 + mega-A batches (never writes
    or modifies teacher_mode1_v2_mega.jsonl or any existing corpus file).

Design highlights:
  - 43 distinct reasoning task types: ALL 40 types from TASK_gemini_v2_mega.md
    (350 traces each = 14,000) + 3 core bridge types (`date_understanding` 350,
    `set_operations` 350, `graph_reasoning` 300) = 15,000 verified traces.
  - Brand-new Model-B entity pools, problem structures, and varied NL phrasings.
  - 11 distinct question formats (4-5 MC, 6-10 MC, open numeric, how many,
    true/false/yes/no, does-it-follow, which position/rank, set/list/grid,
    ranking output, fill-in-the-blank, next-item prediction).
  - Independent verification per type (Z3 FOL/SAT, exact rational/SymPy,
    sandboxed Python execution, 2D spatial simulation, datetime, structural
    causal models, unique-option MC checks).
  - Chunked flushing (1,000 traces/chunk + fsync) and resumable by record ID.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import datetime
from fractions import Fraction
import glob
import hashlib
import heapq
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import time as _time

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
    _reconstruct_path,
    _solve_csp_all,
    _solve_ordering_csp,
    build_extended_fps,
    count_meta_tokens,
    fmt_rat,
    fmt_set,
    format_mc,
    fresh_nonsense_terms,
    ordinal,
)
from build_teacher_mode1_v2 import (
    META_SET_V2,
    NEW_V2_NAMES,
    NEW_V2_SET,
    _distinct_int_distractors,
    _exec_program,
    _fmt_grid_inline,
    _fmt_time_hm,
    validate_trace_v2,
)

DATA_DIR = os.path.join(ROOT, "data")
DEFAULT_OUT = os.path.join(DATA_DIR, "teacher_mode1_v2_mega_b.jsonl")
DEFAULT_REPORT = os.path.join(DATA_DIR, "teacher_mode1_v2_mega_b_report.md")
ID_TAG = "v2mb"

# ===========================================================================
# Fresh Model-B Vocabularies (disjoint from v1, v2, and mega-A pools)
# ===========================================================================

B_PEOPLE = [
    "Aarav", "Beatrice", "Caleb", "Desiree", "Eamon", "Fiora", "Gareth", "Harriet",
    "Ignacio", "Jemima", "Keiran", "Liesel", "Malcolm", "Nadine", "Octavia", "Phineas",
    "Quinlan", "Rosalind", "Sebastian", "Tabitha", "Ulysses", "Vivienne", "Wesley", "Xenia",
    "Yusuf", "Zahara", "Alaric", "Bernadette", "Corbin", "Dorothea", "Esteban", "Florentina",
    "Godfrey", "Hannelore", "Isidore", "Jacinta", "Konrad", "Leocadia", "Magnus", "Noemi",
    "Oswin", "Priscilla", "Roderick", "Seraphina", "Thaddeus", "Undine", "Valentin", "Wilhelmina",
    "Ximeno", "Yvette", "Zachariah", "Aurelia", "Balthazar", "Cordelia", "Dominic", "Evangeline",
    "Ferdinand", "Genevieve", "Horatio", "Imogen", "Jerome", "Katrina", "Lazarus", "Miriam",
]

B_PLACES = [
    "Alderbrook", "Briarcrest", "Copperfield", "Driftwood", "Eastmere", "Fernhollow",
    "Greystone", "Hawthorn", "Ironbridge", "Jasperfield", "Kingsford", "Larkspur",
    "Meadowvale", "Northridge", "Oakhaven", "Pinehurst", "Quarryville", "Redcliff",
    "Stonehaven", "Thornbury", "Upland", "Valebrook", "Westmoor", "Yewbridge",
]

B_WORDS = [
    "abacus", "anchor", "apron", "astrolabe", "bangle", "barometer", "bellows", "brocade",
    "caliper", "carafe", "chalice", "cradle", "dagger", "decoy", "diadem", "easel",
    "epaulet", "eyeglass", "faucet", "ferrule", "flagon", "furlong", "garland", "gimbal",
    "goblet", "gondola", "halberd", "hammock", "haversack", "hydrometer", "incense", "ingot",
    "inkwell", "intercom", "jerkin", "jigsaw", "jukebox", "kaleidoscope", "kerchief", "kiosk",
    "knapsack", "lanyard", "locket", "logbook", "mandolin", "medallion", "mitten", "napkin",
    "necktie", "nozzle", "oarlock", "obelisk", "organza", "palanquin", "parasol", "podium",
    "quill", "quilt", "quiver", "ratchet", "reliquary", "rosette", "satchel", "scabbard",
    "scepter", "sundial", "tapestry", "tassel", "theodolite", "tunic", "umbrella", "urn",
    "vanguard", "vestment", "visor", "wainscot", "wicker", "windlass", "yardstick", "yoke",
    "zephyr", "zipper", "zither", "burlap", "canteen", "dovetail", "flannel", "grommet",
]

B_COLORS = [
    "amber", "burgundy", "chartreuse", "cobalt", "copper", "crimson", "lilac",
    "maroon", "navy", "olive", "pewter", "plum", "sage", "vermilion",
]

B_PROFESSIONS = [
    "actuary", "agronomist", "apiarist", "arborist", "audiologist", "ballistician",
    "cartographer", "ceramist", "clockmaker", "cryptographer", "demographer", "ecologist",
    "entomologist", "ergonomist", "ethnographer", "gemologist", "glaciologist", "herbalist",
    "hydrologist", "ichthyologist", "lapidary", "lexicographer", "limnologist", "metallurgist",
    "meteorologist", "mineralogist", "mycologist", "numismatist", "optometrist", "ornithologist",
    "paleontologist", "pharmacist", "philatelist", "radiologist", "seismologist", "sommelier",
    "speleologist", "toxicologist", "typographer", "watchmaker",
]

B_CAT_ITEMS = {
    "textile": ["brocade", "burlap", "cashmere", "chiffon", "corduroy", "damask", "felt", "linen", "muslin", "organza"],
    "spice": ["allspice", "anise", "caraway", "cardamom", "cayenne", "clove", "coriander", "cumin", "fennel", "paprika"],
    "footwear": ["boot", "clog", "espadrille", "loafer", "moccasin", "mule", "oxford", "sandal", "slipper", "sneaker"],
    "mineral": ["amethyst", "azurite", "chalcedony", "cinnabar", "fluorite", "garnet", "hematite", "jasper", "onyx", "pyrite"],
    "vessel": ["amphora", "carafe", "chalice", "decanter", "ewer", "flagon", "goblet", "pitcher", "tankard", "tureen"],
    "fastener": ["buckle", "button", "clasp", "grommet", "hasp", "hook", "latch", "pin", "snap", "toggle"],
    "instrument": ["accordion", "bagpipe", "bassoon", "celesta", "clarinet", "dulcimer", "lute", "mandolin", "viola", "zither"],
    "fruit": ["apricot", "blackberry", "cantaloupe", "date", "fig", "guava", "kumquat", "lychee", "nectarine", "persimmon"],
}

B_TOKENS_OBJ = [
    "astrolabe", "carafe", "chalice", "decoy", "flagon", "goblet", "ingot", "inkwell",
    "locket", "medallion", "obelisk", "quill", "rosette", "satchel", "scepter", "sundial",
    "tassel", "theodolite", "urn", "zither",
]

B_TABLE_DOMAINS = [
    {
        "title": "mountain observatories",
        "entity": "observatory",
        "names": ["Aethel", "Boreas", "Cassiopeia", "Draconis", "Eridanus", "Fornax", "Gemini", "Hydra", "Indus", "Lyra"],
        "cat_col": "Telescope",
        "cats": ["refractor", "reflector", "radio"],
        "num1_col": "Altitude(m)",
        "num1_key": "altitude",
        "num1_range": (1200, 4600),
        "num2_col": "Aperture(cm)",
        "num2_key": "aperture",
        "num2_range": (40, 320),
    },
    {
        "title": "regional rail locomotives",
        "entity": "locomotive",
        "names": ["Arrow-1", "Bison-2", "Condor-3", "Dart-4", "Eagle-5", "Falcon-6", "Gryphon-7", "Hawk-8", "Impala-9", "Jaguar-10"],
        "cat_col": "Drive",
        "cats": ["electric", "diesel", "hybrid"],
        "num1_col": "Power(kW)",
        "num1_key": "power",
        "num1_range": (900, 5400),
        "num2_col": "Mass(t)",
        "num2_key": "mass",
        "num2_range": (55, 145),
    },
    {
        "title": "suspension bridges",
        "entity": "bridge",
        "names": ["Alder Span", "Briar Arch", "Cinder Crossing", "Drift Viaduct", "Easton Gate", "Fern Causeway", "Granite Way", "Harbor Link", "Iron Reach", "Juniper Pass"],
        "cat_col": "Deck",
        "cats": ["truss", "box-girder", "cable"],
        "num1_col": "Span(m)",
        "num1_key": "span",
        "num1_range": (180, 1450),
        "num2_col": "Lanes",
        "num2_key": "lanes",
        "num2_range": (2, 10),
    },
    {
        "title": "botanical greenhouse specimens",
        "entity": "specimen",
        "names": ["Acacia-A", "Banyan-B", "Cypress-C", "Dracaena-D", "Eucalyptus-E", "Ficus-F", "Ginkgo-G", "Hornbeam-H", "Ilex-I", "Jacaranda-J"],
        "cat_col": "Biome",
        "cats": ["arid", "temperate", "tropical"],
        "num1_col": "Height(cm)",
        "num1_key": "height",
        "num1_range": (65, 420),
        "num2_col": "Age(yr)",
        "num2_key": "age",
        "num2_range": (3, 68),
    },
    {
        "title": "cube-satellite missions",
        "entity": "satellite",
        "names": ["Aegis-1", "Beacon-2", "Cinder-3", "Delphinus-4", "Echo-5", "Flux-6", "Gale-7", "Halo-8", "Ion-9", "Jolt-10"],
        "cat_col": "Orbit",
        "cats": ["polar", "equatorial", "sun-sync"],
        "num1_col": "Period(min)",
        "num1_key": "period",
        "num1_range": (88, 132),
        "num2_col": "Payload(g)",
        "num2_key": "payload",
        "num2_range": (350, 2800),
    },
    {
        "title": "alpine weather stations",
        "entity": "station",
        "names": ["Crest-N", "Col-E", "Glacier-S", "Ledge-W", "Moraine-A", "Notch-B", "Pass-C", "Ridge-D", "Saddle-E", "Tarn-F"],
        "cat_col": "Sensor",
        "cats": ["ultrasonic", "barometric", "optical"],
        "num1_col": "Elevation(m)",
        "num1_key": "elevation",
        "num1_range": (1400, 3900),
        "num2_col": "Wind(km/h)",
        "num2_key": "wind",
        "num2_range": (14, 118),
    },
]

B_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
B_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# ===========================================================================
# Shared Deterministic Utilities & Cross-Batch Dedup Guard
# ===========================================================================

def _slot_rng(seed: int, task_type: str, local_idx: int, attempt: int) -> random.Random:
    h = hashlib.sha256(f"{seed}|{ID_TAG}|{task_type}|{local_idx}|{attempt}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def build_existing_dedup_fps(exclude_out_path: str) -> tuple[set[str], dict]:
    """Load prefix fingerprints + 8-gram shingles from ALL existing mode1 batches
    (v1, v2, v2_b2 if present, mega-A, merged) while excluding our own output file.
    """
    excl_abs = os.path.abspath(exclude_out_path)
    candidates = sorted(set(glob.glob(os.path.join(DATA_DIR, "*mode1*.jsonl"))))
    fps: set[str] = set()
    per_file: dict[str, int] = {}
    total_q = 0
    for path in candidates:
        if os.path.abspath(path) == excl_abs:
            continue
        cnt = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    q = rec["messages"][1]["content"]
                except Exception:
                    continue
                cnt += 1
                nq = norm(q)
                fps.add(nq[:160])
                w = nq.split()
                for i in range(len(w) - 7):
                    fps.add(" ".join(w[i : i + 8]))
        per_file[os.path.basename(path)] = cnt
        total_q += cnt
    return fps, {"per_file": per_file, "total_questions": total_q, "total_fps": len(fps)}


def _mc_pack(rng: random.Random, correct: str, distractors: list[str], letters_pool: str = "ABCDEFGHIJ") -> tuple[str, str, list[str]]:
    """Build an MC options block, returning (options_text, gold_letter, letters_used)."""
    uniq_d = []
    for d in distractors:
        ds = str(d)
        if ds != str(correct) and ds not in uniq_d:
            uniq_d.append(ds)
    opts = [str(correct)] + uniq_d
    rng.shuffle(opts)
    letters = list(letters_pool[: len(opts)])
    gold_letter = letters[opts.index(str(correct))]
    if all(len(o) <= 22 for o in opts) and len(opts) <= 6:
        sep = "  " if rng.random() < 0.6 else "\n"
        text = sep.join(f"{L}. {o}" for L, o in zip(letters, opts))
    else:
        text = "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
    return text, gold_letter, letters


def _distinct_frac_distractors(rng: random.Random, gold: Fraction, k: int = 3) -> list[str]:
    gold_s = fmt_rat(gold)
    cands: list[str] = []
    offsets = [
        Fraction(1, 1), Fraction(-1, 1), Fraction(2, 1), Fraction(-2, 1),
        Fraction(1, 2), Fraction(-1, 2), Fraction(1, 3), Fraction(1, 4),
        Fraction(1, 5), Fraction(1, 6), Fraction(2, 3), Fraction(3, 4),
    ]
    rng.shuffle(offsets)
    for off in offsets:
        v = gold + off
        if v > 0:
            vs = fmt_rat(v)
            if vs != gold_s and vs not in cands:
                cands.append(vs)
        if len(cands) >= k:
            break
    if gold.denominator > 1 and len(cands) < k:
        for dn in (1, -1, 2, -2):
            num = gold.numerator + dn
            if num > 0:
                vs = fmt_rat(Fraction(num, gold.denominator))
                if vs != gold_s and vs not in cands:
                    cands.append(vs)
    step = 3
    while len(cands) < k:
        vs = fmt_rat(gold + Fraction(step, max(1, gold.denominator)))
        if vs != gold_s and vs not in cands:
            cands.append(vs)
        step += 1
    return cands[:k]


def _make_item(
    question: str,
    cot: str,
    nl_answer: str,
    gold: str,
    is_mc: bool,
    mc_letters: list[str] | None = None,
) -> dict:
    return {
        "question": question,
        "cot": cot,
        "nl_answer": nl_answer,
        "gold": str(gold),
        "is_mc": bool(is_mc),
        "mc_letters": mc_letters,
    }


def _grid_rot90_cw(g: list[list[int]]) -> list[list[int]]:
    R, C = len(g), len(g[0])
    return [[g[R - 1 - r][c] for r in range(R)] for c in range(C)]


def _grid_rot180(g: list[list[int]]) -> list[list[int]]:
    return [row[::-1] for row in g[::-1]]


def _grid_rot270_cw(g: list[list[int]]) -> list[list[int]]:
    R, C = len(g), len(g[0])
    return [[g[r][C - 1 - c] for r in range(R)] for c in range(C)]


def _grid_flip_h(g: list[list[int]]) -> list[list[int]]:
    return [row[::-1] for row in g]


def _grid_flip_v(g: list[list[int]]) -> list[list[int]]:
    return [row[:] for row in g[::-1]]


def _grid_transpose(g: list[list[int]]) -> list[list[int]]:
    R, C = len(g), len(g[0])
    return [[g[r][c] for r in range(R)] for c in range(C)]


def _grid_recolor(g: list[list[int]], mapping: dict[int, int]) -> list[list[int]]:
    return [[mapping.get(v, v) for v in row] for row in g]


def _grid_scale2(g: list[list[int]]) -> list[list[int]]:
    out = []
    for row in g:
        er = []
        for v in row:
            er.extend([v, v])
        out.append(er[:])
        out.append(er[:])
    return out


def _grid_tile_h(g: list[list[int]], k: int = 2) -> list[list[int]]:
    return [row * k for row in g]


def _grid_tile_v(g: list[list[int]], k: int = 2) -> list[list[int]]:
    out = []
    for _ in range(k):
        out.extend([row[:] for row in g])
    return out


def _grid_shift_right(g: list[list[int]], s: int = 1) -> list[list[int]]:
    C = len(g[0])
    s %= C
    return [row[-s:] + row[:-s] if s else row[:] for row in g]


def _grid_shift_down(g: list[list[int]], s: int = 1) -> list[list[int]]:
    R = len(g)
    s %= R
    return [row[:] for row in (g[-s:] + g[:-s] if s else g)]


def _z3_eval_bool_expr(expr_tuple, env: dict[str, bool]) -> tuple[bool, z3.BoolRef]:
    """Evaluate a structured boolean AST both in Python and in Z3 to guarantee exact agreement."""
    op = expr_tuple[0]
    if op == "var":
        nm = expr_tuple[1]
        val = env[nm]
        return val, z3.BoolVal(val)
    if op == "lit":
        val = bool(expr_tuple[1])
        return val, z3.BoolVal(val)
    if op == "not":
        pv, zv = _z3_eval_bool_expr(expr_tuple[1], env)
        return (not pv), z3.Not(zv)
    p1, z1 = _z3_eval_bool_expr(expr_tuple[1], env)
    p2, z2 = _z3_eval_bool_expr(expr_tuple[2], env)
    if op == "and":
        return (p1 and p2), z3.And(z1, z2)
    if op == "or":
        return (p1 or p2), z3.Or(z1, z2)
    if op == "xor":
        return (p1 ^ p2), z3.Xor(z1, z2)
    if op == "nand":
        return (not (p1 and p2)), z3.Not(z3.And(z1, z2))
    if op == "nor":
        return (not (p1 or p2)), z3.Not(z3.Or(z1, z2))
    if op == "impl":
        return ((not p1) or p2), z3.Implies(z1, z2)
    if op == "iff":
        return (p1 == p2), (z1 == z2)
    raise ValueError(f"unknown op {op}")


def _z3_is_forced_bool(z3_expr: z3.BoolRef, expected: bool) -> bool:
    s = z3.Solver()
    s.add(z3_expr != z3.BoolVal(expected))
    return s.check() == z3.unsat


def _int_floor_log(n: int, base: int) -> int:
    """Exact integer floor(log_base(n)) for n >= 1, base >= 2 (zero floating-point error)."""
    assert n >= 1 and base >= 2
    p = 0
    val = 1
    while val * base <= n:
        val *= base
        p += 1
    return p


def _art(word: str) -> str:
    """Indefinite article 'an'/'a' before a noun or adjective."""
    w = str(word)
    return f"an {w}" if w and w[0].lower() in "aeiou" else f"a {w}"


def _paces(n: int) -> str:
    return "1 pace" if n == 1 else f"{n} paces"

# ===========================================================================
# GROUP 1: DEDUCTIVE / PROPOSITIONAL LOGIC (Types 1-6)
# ===========================================================================

def gen_syllogism_chains(rng: random.Random) -> dict | None:
    """Type 1: Implication chains with branching distractors, verified by Z3 FOL + BFS chain."""
    variant = rng.choice(["mc6_endpoint", "does_follow_yesno", "existential_chain"])
    if variant == "mc6_endpoint":
        hops = rng.randint(4, 6)
        n_dist = rng.randint(3, 5)
        terms = fresh_nonsense_terms(rng, hops + 1 + n_dist)
        chain_nodes = terms[: hops + 1]
        distractors = terms[hops + 1 :]
        facts = [(chain_nodes[i], chain_nodes[i + 1]) for i in range(hops)]
        # Add branching distractor premises that do not reach chain_nodes[-1]
        for j, d in enumerate(distractors):
            anchor = chain_nodes[rng.randint(1, hops - 1)] if j % 2 == 0 else distractors[max(0, j - 1)]
            if anchor != d and (anchor, d) not in facts:
                facts.append((anchor, d))
        rng.shuffle(facts)
        start, target = chain_nodes[0], chain_nodes[-1]
        # Independent Z3 + BFS verification
        path = gold_forward_chain(facts, start, target)
        if not path:
            return None
        ok, _ = verify_symbolic_chain(facts, path, start, target)
        if not ok:
            return None
        # Build 6 MC options where ONLY target is entailed (among non-trivial terminal candidates)
        # Wait: intermediate nodes ARE entailed, so distractors must be unreachable from start!
        unreachable = [x for x in distractors if not entails(facts, (start, x))]
        extra_pool = fresh_nonsense_terms(rng, 10)
        for x in extra_pool:
            if x not in terms and len(unreachable) < 6:
                unreachable.append(x)
        if len(unreachable) < 5:
            return None
        chosen_d = rng.sample(unreachable, 5)
        # Verify uniqueness: target entailed, none of distractors entailed
        if not entails(facts, (start, target)):
            return None
        if any(entails(facts, (start, d)) for d in chosen_d):
            return None

        opts_txt, gold_L, letters = _mc_pack(rng, target, chosen_d, "ABCDEF")
        phr = rng.choice([
            lambda u, v: f"Every {u} belongs to {v}.",
            lambda u, v: f"All {u} entities qualify as {v}.",
            lambda u, v: f"Each {u} is classified as a {v}.",
            lambda u, v: f"Any {u} falls under {v}.",
        ])
        prem_str = " ".join(phr(u, v) for u, v in facts)
        q_stem = rng.choice([
            f"From the taxonomy rules below, which category must every {start} ultimately belong to?",
            f"Using these classification rules, every {start} necessarily falls under which term?",
            f"Trace the hierarchy carefully: every {start} is guaranteed to be which type?",
        ])
        q = f"{q_stem}\n{prem_str}\n{opts_txt}"

        chain_sym = f" {t('impl')} ".join([path[0][0]] + [v for _, v in path])
        elim_ls = ",".join([L for L in letters if L != gold_L][:3])
        cot = (
            f"{t('given')} {t('fact')} {len(facts)} rules {t('sep')} {t('query')} {start} {t('impl')} ?\n"
            f"{t('step')} {t('chain')} {chain_sym} {t('end')}\n"
            f"{t('check')} {t('forall')} x ({start}(x) {t('impl')} {target}(x)) {t('entails')} {t('true')} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Chaining the taxonomy rules from {start} leads to {target}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if variant == "does_follow_yesno":
        hops = rng.randint(4, 6)
        terms = fresh_nonsense_terms(rng, hops + 5)
        main_nodes = terms[: hops + 1]
        side_nodes = terms[hops + 1 :]
        facts = [(main_nodes[i], main_nodes[i + 1]) for i in range(hops)]
        # Add side branch from an intermediate node
        facts.append((main_nodes[1], side_nodes[0]))
        facts.append((side_nodes[0], side_nodes[1]))
        facts.append((side_nodes[2], main_nodes[2]))
        facts.append((side_nodes[3], side_nodes[1]))
        rng.shuffle(facts)

        want_yes = rng.random() < 0.5
        start = main_nodes[0]
        if want_yes:
            target = main_nodes[-1]
        else:
            target = rng.choice([side_nodes[2], side_nodes[3], main_nodes[0]])
            if target == start:
                target = side_nodes[2]
        is_ent = entails(facts, (start, target))
        if is_ent != want_yes:
            return None

        phr = rng.choice([
            lambda u, v: f"Every {u} is {_art(v)}.",
            lambda u, v: f"All {u}s are {v}s.",
            lambda u, v: f"Whenever something is {_art(u)}, it is also {_art(v)}.",
        ])
        prem_str = " ".join(phr(u, v) for u, v in facts)
        q_tail = rng.choice([
            f"Does it logically follow that every {start} is {_art(target)}? Respond Yes or No.",
            f"Must every {start} necessarily be {_art(target)}? Answer Yes or No.",
        ])
        q = f"Premises: {prem_str}\n{q_tail}"
        gold = "Yes" if is_ent else "No"
        if is_ent:
            path = gold_forward_chain(facts, start, target)
            if not path or not verify_symbolic_chain(facts, path, start, target)[0]:
                return None
            chain_sym = f" {t('impl')} ".join([path[0][0]] + [v for _, v in path])
            cot = (
                f"{t('given')} {t('fact')} {len(facts)} {t('sep')} {t('goal')} {start} {t('entails')} {target}\n"
                f"{t('step')} {t('chain')} {chain_sym} {t('end')}\n"
                f"{t('check')} {start} {t('entails')} {target} {t('eq')} {t('true')}\n"
                f"{t('therefore')} {t('ans')} Yes {t('qed')}"
            )
            nl = f"Yes, the implication chain establishes that every {start} is {_art(target)}. Answer: Yes"
        else:
            reach = [main_nodes[i] for i in range(1, hops + 1)]
            chain_sym = f" {t('impl')} ".join(main_nodes[:4])
            cot = (
                f"{t('given')} {t('fact')} {len(facts)} {t('sep')} {t('goal')} {start} {t('entails')} {target}\n"
                f"{t('step')} {t('chain')} {chain_sym} {t('end')} {t('sep')} {target} {t('notin')} reach({start})\n"
                f"{t('check')} {start} {t('nentails')} {target} {t('eq')} {t('false')}\n"
                f"{t('therefore')} {t('ans')} No {t('qed')}"
            )
            nl = f"No, no directed implication path connects {start} to {target}. Answer: No"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # existential_chain: Some X is A, All A->B->C->D, does it follow Some X is D? (or non-entailed)
    hops = rng.randint(3, 5)
    terms = fresh_nonsense_terms(rng, hops + 4)
    subj = terms[0]
    chain_t = terms[1 : hops + 2]
    extra = terms[hops + 2 :]
    facts = [(chain_t[i], chain_t[i + 1]) for i in range(hops)]
    facts.append((extra[0], chain_t[1]))
    facts.append((chain_t[-1], extra[1]))
    want_valid = rng.random() < 0.55
    target = chain_t[-1] if want_valid else extra[0]

    # Z3 FOL check
    U = z3.DeclareSort("U")
    P = {nm: z3.Function(nm, U, z3.BoolSort()) for nm in set([subj] + chain_t + extra)}
    s = z3.Solver()
    w = z3.Const("w", U)
    s.add(P[subj](w), P[chain_t[0]](w))
    for u, v in facts:
        x = z3.Const(f"x_{u}_{v}", U)
        s.add(z3.ForAll([x], z3.Implies(P[u](x), P[v](x))))
    xq = z3.Const("xq", U)
    s.add(z3.ForAll([xq], z3.Not(z3.And(P[subj](xq), P[target](xq)))))
    z3_valid = s.check() == z3.unsat
    if z3_valid != want_valid:
        return None

    rng.shuffle(facts)
    sents = [f"At least one {subj} is {_art(chain_t[0])}."] + [f"Every {u} is {_art(v)}." for u, v in facts]
    q = (
        f"Consider the statements: {' '.join(sents)} "
        f"Does it follow that at least one {subj} is {_art(target)}? Reply Yes or No."
    )
    gold = "Yes" if z3_valid else "No"
    chain_sym = f" {t('impl')} ".join(chain_t)
    if z3_valid:
        cot = (
            f"{t('given')} {t('fact')} {t('exists')} x ({subj}(x) {t('and')} {chain_t[0]}(x)) {t('sep')} {t('forall')} rules\n"
            f"{t('step')} {t('chain')} {chain_sym} {t('end')}\n"
            f"{t('check')} {t('exists')} x ({subj}(x) {t('and')} {target}(x)) {t('entails')} {t('true')}\n"
            f"{t('therefore')} {t('ans')} Yes {t('qed')}"
        )
        nl = f"Yes, any {subj} that is {_art(chain_t[0])} must also be {_art(target)}. Answer: Yes"
    else:
        cot = (
            f"{t('given')} {t('fact')} {t('exists')} x ({subj}(x) {t('and')} {chain_t[0]}(x)) {t('sep')} {t('goal')} {target}\n"
            f"{t('step')} {t('chain')} {chain_sym} {t('end')} {t('sep')} {target} {t('notin')} chain\n"
            f"{t('check')} {t('exists')} x ({subj}(x) {t('and')} {target}(x)) {t('nentails')} {t('false')}\n"
            f"{t('therefore')} {t('ans')} No {t('qed')}"
        )
        nl = f"No, the premises do not force any {subj} to be {_art(target)}. Answer: No"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_formal_fallacies(rng: random.Random) -> dict | None:
    """Type 2: Valid vs invalid categorical/quantified arguments, Z3 FOL verified."""
    person = rng.choice(B_PEOPLE)
    profs = rng.sample(B_PROFESSIONS, 4)
    A, B, C, D = profs
    pattern = rng.choice([
        "modus_ponens", "modus_tollens", "barbara_neg",
        "affirm_consequent", "deny_antecedent", "undist_middle",
        "celarent_valid", "exist_fallacy",
    ])
    U = z3.DeclareSort("U")
    PA = z3.Function(A, U, z3.BoolSort())
    PB = z3.Function(B, U, z3.BoolSort())
    PC = z3.Function(C, U, z3.BoolSort())
    PD = z3.Function(D, U, z3.BoolSort())
    p = z3.Const(person, U)
    x = z3.Const("x", U)

    s = z3.Solver()
    # Distractor premise about D
    s.add(z3.ForAll([x], z3.Implies(PD(x), PB(x))))

    if pattern == "modus_ponens":
        prems_nl = [f"Every {A} is {_art(B)}.", f"Every {D} is {_art(B)}.", f"{person} is {_art(A)}."]
        concl_nl = f"{person} is {_art(B)}."
        s.add(z3.ForAll([x], z3.Implies(PA(x), PB(x))), PA(p))
        concl_z3 = PB(p)
        cot_mid = (
            f"{t('given')} {t('pred')} {t('var')} x {t('sep')} {t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {A}({person})\n"
            f"{t('step')} {t('because')} {A}({person}) {t('impl')} {B}({person}) {t('sep')} {t('check')} {t('entails')} {t('true')}\n"
        )
    elif pattern == "modus_tollens":
        prems_nl = [f"All {A}s are {B}s.", f"All {D}s are {B}s.", f"{person} is not {_art(B)}."]
        concl_nl = f"{person} is not {_art(A)}."
        s.add(z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.Not(PB(p)))
        concl_z3 = z3.Not(PA(p))
        cot_mid = (
            f"{t('given')} {t('pred')} {t('var')} x {t('sep')} {t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {t('not')} {B}({person})\n"
            f"{t('step')} {t('assume')} {A}({person}) {t('impl')} {B}({person}) {t('contra')} {t('not')} {B}({person}) {t('sep')} {t('entails')} {t('not')} {A}({person})\n"
        )
    elif pattern == "barbara_neg":
        prems_nl = [f"Every {A} is {_art(B)}.", f"No {B} is {_art(C)}.", f"Every {D} is {_art(B)}.", f"{person} is {_art(A)}."]
        concl_nl = f"{person} is not {_art(C)}."
        s.add(z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.ForAll([x], z3.Implies(PB(x), z3.Not(PC(x)))), PA(p))
        concl_z3 = z3.Not(PC(p))
        cot_mid = (
            f"{t('given')} {t('pred')} {t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {t('nexists')} x ({B}(x) {t('and')} {C}(x))\n"
            f"{t('step')} {A}({person}) {t('impl')} {B}({person}) {t('impl')} {t('not')} {C}({person}) {t('sep')} {t('entails')} {t('true')}\n"
        )
    elif pattern == "celarent_valid":
        prems_nl = [f"No {B} is {_art(C)}.", f"Some {A} is {_art(B)}.", f"Every {D} is {_art(B)}."]
        concl_nl = f"Some {A} is not {_art(C)}."
        w = z3.Const("w", U)
        s.add(z3.ForAll([x], z3.Implies(PB(x), z3.Not(PC(x)))), PA(w), PB(w))
        concl_z3 = z3.Exists([x], z3.And(PA(x), z3.Not(PC(x))))
        cot_mid = (
            f"{t('given')} {t('pred')} {t('nexists')} x ({B}(x) {t('and')} {C}(x)) {t('and')} {t('exists')} w ({A}(w) {t('and')} {B}(w))\n"
            f"{t('step')} {B}(w) {t('impl')} {t('not')} {C}(w) {t('sep')} {t('exists')} w ({A}(w) {t('and')} {t('not')} {C}(w)) {t('entails')} {t('true')}\n"
        )
    elif pattern == "affirm_consequent":
        prems_nl = [f"Every {A} is {_art(B)}.", f"Every {D} is {_art(B)}.", f"{person} is {_art(B)}."]
        concl_nl = f"{person} is {_art(A)}."
        s.add(z3.ForAll([x], z3.Implies(PA(x), PB(x))), PB(p))
        concl_z3 = PA(p)
        cot_mid = (
            f"{t('given')} {t('pred')} {t('var')} x {t('sep')} {t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {B}({person})\n"
            f"{t('step')} {t('assume')} {A}({person}) {t('eq')} {t('false')} {t('and')} {B}({person}) {t('eq')} {t('true')} {t('sep')} {t('nentails')} {A}({person})\n"
        )
    elif pattern == "deny_antecedent":
        prems_nl = [f"Every {A} is {_art(B)}.", f"Every {D} is {_art(B)}.", f"{person} is not {_art(A)}."]
        concl_nl = f"{person} is not {_art(B)}."
        s.add(z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.Not(PA(p)))
        concl_z3 = z3.Not(PB(p))
        cot_mid = (
            f"{t('given')} {t('pred')} {t('var')} x {t('sep')} {t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {t('not')} {A}({person})\n"
            f"{t('step')} {t('assume')} {A}({person}) {t('eq')} {t('false')} {t('and')} {B}({person}) {t('eq')} {t('true')} {t('sep')} {t('nentails')} {t('not')} {B}({person})\n"
        )
    elif pattern == "undist_middle":
        prems_nl = [f"Every {A} is {_art(B)}.", f"Every {C} is {_art(B)}.", f"Every {D} is {_art(B)}."]
        concl_nl = f"Every {A} is {_art(C)}."
        s.add(z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.ForAll([x], z3.Implies(PC(x), PB(x))))
        concl_z3 = z3.ForAll([x], z3.Implies(PA(x), PC(x)))
        cot_mid = (
            f"{t('given')} {t('pred')} {t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {t('forall')} x ({C}(x) {t('impl')} {B}(x))\n"
            f"{t('step')} {t('assume')} {A}(u) {t('and')} {B}(u) {t('and')} {t('not')} {C}(u) {t('sep')} {t('nentails')} ({A} {t('impl')} {C})\n"
        )
    else:  # exist_fallacy
        prems_nl = [f"Some {A} is {_art(B)}.", f"Every {B} is {_art(C)}.", f"Every {D} is {_art(B)}."]
        concl_nl = f"Every {A} is {_art(C)}."
        w = z3.Const("w", U)
        s.add(PA(w), PB(w), z3.ForAll([x], z3.Implies(PB(x), PC(x))))
        concl_z3 = z3.ForAll([x], z3.Implies(PA(x), PC(x)))
        cot_mid = (
            f"{t('given')} {t('pred')} {t('exists')} w ({A}(w) {t('and')} {B}(w)) {t('and')} {t('forall')} x ({B}(x) {t('impl')} {C}(x))\n"
            f"{t('step')} {t('assume')} {A}(v) {t('and')} {t('not')} {B}(v) {t('and')} {t('not')} {C}(v) {t('sep')} {t('nentails')} {t('forall')} ({A} {t('impl')} {C})\n"
        )

    s.add(z3.Not(concl_z3))
    is_valid = s.check() == z3.unsat
    expected_valid = pattern in {"modus_ponens", "modus_tollens", "barbara_neg", "celarent_valid"}
    if is_valid != expected_valid:
        return None

    rng.shuffle(prems_nl)
    fmt = rng.choice(["valid_invalid", "mc4", "does_follow"])
    body = " ".join(prems_nl) + f" Conclusion: {concl_nl}"
    if fmt == "valid_invalid":
        intro = rng.choice([
            "Assess whether this deductive argument is logically valid:",
            "Check the formal soundness of the inference below:",
            "Determine if the conclusion follows deductively from the premises:",
        ])
        q = f"{intro} {body} Reply Valid or Invalid."
        gold = "Valid" if is_valid else "Invalid"
        cot = (
            cot_mid
            + f"{t('check')} {t('show')} valid {t('eq')} {t('true') if is_valid else t('false')}\n"
            + f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = (
            f"No countermodel exists, so the argument is valid. Answer: Valid"
            if is_valid
            else f"A countermodel satisfies the premises while falsifying the conclusion. Answer: Invalid"
        )
        return _make_item(q, cot, nl, gold, is_mc=False)

    if fmt == "does_follow":
        q = f"Given: {' '.join(prems_nl)} Does it follow deductively that {concl_nl[0].lower() + concl_nl[1:-1]}? Answer Yes or No."
        gold = "Yes" if is_valid else "No"
        cot = (
            cot_mid
            + f"{t('check')} {t('show')} entails {t('eq')} {t('true') if is_valid else t('false')}\n"
            + f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"{gold}, the conclusion {'follows necessarily' if is_valid else 'is not forced'} from the premises. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # mc4 classification
    label_map = {
        "modus_ponens": "Valid deduction (Modus Ponens)",
        "modus_tollens": "Valid deduction (Modus Tollens)",
        "barbara_neg": "Valid deduction (Universal exclusion)",
        "celarent_valid": "Valid deduction (Existential exclusion)",
        "affirm_consequent": "Invalid fallacy (Affirming the consequent)",
        "deny_antecedent": "Invalid fallacy (Denying the antecedent)",
        "undist_middle": "Invalid fallacy (Undistributed middle)",
        "exist_fallacy": "Invalid fallacy (Overgeneralizing from 'some')",
    }
    gold_label = label_map[pattern]
    other_labels = [v for k, v in label_map.items() if k != pattern and (v.startswith("Valid") != gold_label.startswith("Valid") or rng.random() < 0.5)]
    distractors = rng.sample([v for v in label_map.values() if v != gold_label], 3)
    opts_txt, gold_L, letters = _mc_pack(rng, gold_label, distractors, "ABCD")
    elim_ls = ",".join([L for L in letters if L != gold_L][:2])
    q = f"Classify the argument below.\n{body}\n{opts_txt}"
    cot = (
        cot_mid
        + f"{t('check')} {t('elim')} {elim_ls} {t('sep')} {t('show')} class {t('eq')} {gold_L}\n"
        + f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
    )
    nl = f"The argument matches {gold_label}. Answer: ({gold_L})"
    return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)


def gen_boolean_expressions(rng: random.Random) -> dict | None:
    """Type 3: Nested boolean gates + tautology/contradiction checks, Z3 verified."""
    sub = rng.choice(["nested_eval", "circuit_vars", "tauto_contra"])
    if sub == "tauto_contra":
        v1, v2 = rng.sample(["p", "q", "r", "s"], 2)
        p, qv = z3.Bools(f"{v1} {v2}")
        templates = [
            # tautologies
            (f"({v1} OR (NOT {v1})) OR {v2}", z3.Or(z3.Or(p, z3.Not(p)), qv), "Tautology",
             f"{t('open')} {v1} {t('or')} {t('not')} {v1} {t('close')} {t('or')} {v2}"),
            (f"({v1} AND {v2}) IMPLIES ({v1} OR {v2})", z3.Implies(z3.And(p, qv), z3.Or(p, qv)), "Tautology",
             f"{t('open')} {v1} {t('and')} {v2} {t('close')} {t('impl')} {t('open')} {v1} {t('or')} {v2} {t('close')}"),
            (f"({v1} IMPLIES {v2}) IFF ((NOT {v2}) IMPLIES (NOT {v1}))", z3.Implies(p, qv) == z3.Implies(z3.Not(qv), z3.Not(p)), "Tautology",
             f"{t('open')} {v1} {t('impl')} {v2} {t('close')} {t('iff')} {t('open')} {t('not')} {v2} {t('impl')} {t('not')} {v1} {t('close')}"),
            (f"NOT ({v1} XOR {v1})", z3.Not(z3.Xor(p, p)), "Tautology",
             f"{t('not')} {t('open')} {v1} {t('xor')} {v1} {t('close')}"),
            # contradictions
            (f"({v1} AND (NOT {v1})) AND {v2}", z3.And(z3.And(p, z3.Not(p)), qv), "Contradiction",
             f"{t('open')} {v1} {t('and')} {t('not')} {v1} {t('close')} {t('and')} {v2}"),
            (f"({v1} IFF (NOT {v1})) AND ({v2} OR TRUE)", z3.And(p == z3.Not(p), z3.Or(qv, True)), "Contradiction",
             f"{t('open')} {v1} {t('iff')} {t('not')} {v1} {t('close')} {t('and')} {t('open')} {v2} {t('or')} {t('true')} {t('close')}"),
            (f"({v1} XOR {v2}) AND ({v1} IFF {v2})", z3.And(z3.Xor(p, qv), p == qv), "Contradiction",
             f"{t('open')} {v1} {t('xor')} {v2} {t('close')} {t('and')} {t('open')} {v1} {t('iff')} {v2} {t('close')}"),
            # contingent
            (f"({v1} NAND {v2}) XOR {v1}", z3.Xor(z3.Not(z3.And(p, qv)), p), "Contingent",
             f"{t('open')} {v1} {t('nand')} {v2} {t('close')} {t('xor')} {v1}"),
            (f"({v1} NOR {v2}) IMPLIES {v1}", z3.Implies(z3.Not(z3.Or(p, qv)), p), "Contingent",
             f"{t('open')} {v1} {t('nor')} {v2} {t('close')} {t('impl')} {v1}"),
        ]
        expr_nl, zexpr, label, expr_sym = rng.choice(templates)
        s_t = z3.Solver()
        s_t.add(z3.Not(zexpr))
        is_tauto = s_t.check() == z3.unsat
        s_c = z3.Solver()
        s_c.add(zexpr)
        is_contra = s_c.check() == z3.unsat
        verified_label = "Tautology" if is_tauto else ("Contradiction" if is_contra else "Contingent")
        if verified_label != label:
            return None

        opts_txt, gold_L, letters = _mc_pack(rng, label, [x for x in ["Tautology", "Contradiction", "Contingent", "Undefined"] if x != label], "ABCD")
        q = f"For arbitrary boolean variables {v1} and {v2}, classify the formula:\n{expr_nl}\n{opts_txt}"
        verdict_tok = t("tauto") if is_tauto else (t("contra") if is_contra else t("satisf"))
        cot = (
            f"{t('given')} {t('bool')} {t('var')} {v1},{v2} {t('sep')} F {t('assign')} {expr_sym}\n"
            f"{t('step')} {t('check')} {t('forall')} ({v1},{v2}) {t('sep')} F {t('eq')} {verdict_tok}\n"
            f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Truth-table verification shows the formula is a {label}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    # nested_eval or circuit_vars with 4 variables and 4-5 gates (including xor, nand, nor)
    vnames = rng.sample(["a", "b", "c", "d", "m", "n", "p", "q", "x", "y"], 4)
    env = {v: rng.choice([True, False]) for v in vnames}
    ops_pool = ["and", "or", "xor", "nand", "nor", "impl", "iff"]
    op1, op2, op3 = rng.sample(ops_pool, 3)
    neg1 = rng.random() < 0.5
    neg2 = rng.random() < 0.5
    neg_top = rng.random() < 0.4

    e1 = (op1, ("var", vnames[0]), ("not", ("var", vnames[1])) if neg1 else ("var", vnames[1]))
    e2 = (op2, ("not", ("var", vnames[2])) if neg2 else ("var", vnames[2]), ("var", vnames[3]))
    e3 = (op3, e1, e2)
    root = ("not", e3) if neg_top else e3

    p1, z1 = _z3_eval_bool_expr(e1, env)
    p2, z2 = _z3_eval_bool_expr(e2, env)
    p3, z3v = _z3_eval_bool_expr(e3, env)
    pf, zf = _z3_eval_bool_expr(root, env)
    if not _z3_is_forced_bool(zf, pf):
        return None

    op_nl = {"and": "AND", "or": "OR", "xor": "XOR", "nand": "NAND", "nor": "NOR", "impl": "IMPLIES", "iff": "IFF"}

    def _fmt_nl(node):
        if node[0] == "var":
            return node[1] if sub == "circuit_vars" else ("True" if env[node[1]] else "False")
        if node[0] == "not":
            return f"(NOT {_fmt_nl(node[1])})"
        return f"({_fmt_nl(node[1])} {op_nl[node[0]]} {_fmt_nl(node[2])})"

    def _fmt_sym(node):
        if node[0] == "var":
            return node[1] if sub == "circuit_vars" else (t("true") if env[node[1]] else t("false"))
        if node[0] == "not":
            return f"{t('not')} {_fmt_sym(node[1])}"
        return f"{t('open')} {_fmt_sym(node[1])} {t(node[0])} {_fmt_sym(node[2])} {t('close')}"

    b_tok = lambda b: t("true") if b else t("false")
    gold = "True" if pf else "False"
    expr_str = _fmt_nl(root)

    if sub == "circuit_vars":
        assign_nl = ", ".join(f"{v} = {'True' if env[v] else 'False'}" for v in vnames)
        if rng.random() < 0.5:
            q = f"In a logic gate network, set {assign_nl}. Evaluate the output of {expr_str}. Answer True or False."
        else:
            q = f"Given boolean assignments {assign_nl}, the compound expression {expr_str} evaluates to ____ (True or False)."
        bind_sym = f" {t('sep')} ".join(f"{v}{t('assign')}{b_tok(env[v])}" for v in vnames)
        cot = (
            f"{t('given')} {t('bool')} {t('let')} {bind_sym}\n"
            f"{t('step')} g1 {t('assign')} {_fmt_sym(e1)} {t('eq')} {b_tok(p1)}\n"
            f"{t('step')} g2 {t('assign')} {_fmt_sym(e2)} {t('eq')} {b_tok(p2)}\n"
            f"{t('step')} out {t('assign')} {t('not') + ' ' if neg_top else ''}{t('open')} g1 {t(op3)} g2 {t('close')} {t('eq')} {b_tok(pf)}\n"
            f"{t('check')} out {t('eq')} {b_tok(pf)} {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
    else:
        q = rng.choice([
            f"Compute the truth value of the boolean formula {expr_str}. Respond True or False.",
            f"Evaluate this nested logical expression step by step: {expr_str}. Is the result True or False?",
        ])
        cot = (
            f"{t('given')} {t('bool')} expr {t('sep')} {t('find')} value\n"
            f"{t('step')} L {t('assign')} {_fmt_sym(e1)} {t('eq')} {b_tok(p1)}\n"
            f"{t('step')} R {t('assign')} {_fmt_sym(e2)} {t('eq')} {b_tok(p2)}\n"
            f"{t('step')} val {t('assign')} {t('not') + ' ' if neg_top else ''}{t('open')} {b_tok(p1)} {t(op3)} {b_tok(p2)} {t('close')} {t('eq')} {b_tok(pf)}\n"
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
    nl = f"Evaluating the inner gates and outer operator yields {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_web_of_lies(rng: random.Random) -> dict | None:
    """Type 4: Truth/lie speaker chains & cross-claims, Z3 verified."""
    n = rng.randint(4, 6)
    speakers = rng.sample(B_PEOPLE, n)
    ask_count = rng.random() < 0.30

    zvars = [z3.Bool(f"T_{i}") for i in range(n)]
    s = z3.Solver()
    first_truth = rng.choice([True, False])
    s.add(zvars[0] == first_truth)

    truths = [first_truth]
    claim_specs = []
    sentences = []
    intro_phr = (
        f"{speakers[0]} always tells the truth." if first_truth else f"{speakers[0]} always lies."
    )
    sentences.append(intro_phr)

    for i in range(1, n):
        mode = rng.choice(["single", "single", "pair_same"]) if i >= 2 else "single"
        if mode == "single":
            ref = i - 1 if rng.random() < 0.7 else rng.randint(0, i - 1)
            claims_truth = rng.choice([True, False])
            # Speaker i says speaker[ref] is truthful (claims_truth=True) or lying (False)
            # So T_i <-> (T_ref if claims_truth else ~T_ref)
            if claims_truth:
                s.add(zvars[i] == zvars[ref])
                ti = truths[ref]
                phr = rng.choice([
                    f"{speakers[i]} insists that {speakers[ref]} speaks the truth.",
                    f"{speakers[i]} vouches that {speakers[ref]} is truthful.",
                    f"{speakers[i]} claims {speakers[ref]} never lies.",
                ])
            else:
                s.add(zvars[i] == z3.Not(zvars[ref]))
                ti = not truths[ref]
                phr = rng.choice([
                    f"{speakers[i]} accuses {speakers[ref]} of lying.",
                    f"{speakers[i]} declares that {speakers[ref]} is a liar.",
                    f"{speakers[i]} says {speakers[ref]} tells falsehoods.",
                ])
            truths.append(ti)
            claim_specs.append(("single", i, ref, claims_truth, ti))
            sentences.append(phr)
        else:
            r1, r2 = rng.sample(range(i), 2)
            claims_same = rng.choice([True, False])
            if claims_same:
                s.add(zvars[i] == (zvars[r1] == zvars[r2]))
                ti = truths[r1] == truths[r2]
                phr = f"{speakers[i]} states that {speakers[r1]} and {speakers[r2]} have the same honesty."
            else:
                s.add(zvars[i] == z3.Xor(zvars[r1], zvars[r2]))
                ti = truths[r1] != truths[r2]
                phr = f"{speakers[i]} claims that exactly one of {speakers[r1]} and {speakers[r2]} tells the truth."
            truths.append(ti)
            claim_specs.append(("pair", i, (r1, r2), claims_same, ti))
            sentences.append(phr)

    # Verify unique Z3 solution matching `truths`
    if s.check() != z3.sat:
        return None
    m = s.model()
    for i in range(n):
        if z3.is_true(m.evaluate(zvars[i])) != truths[i]:
            return None
    # Confirm uniqueness
    s.add(z3.Or([zvars[i] != truths[i] for i in range(n)]))
    if s.check() != z3.unsat:
        return None

    b_tok = lambda b: t("true") if b else t("false")
    step_parts = []
    for spk in claim_specs:
        if spk[0] == "single":
            _, i, ref, ct, ti = spk
            rhs = speakers[ref] if ct else f"{t('not')} {speakers[ref]}"
            step_parts.append(f"{speakers[i]} {t('iff')} {rhs} {t('eq')} {b_tok(ti)}")
        else:
            _, i, (r1, r2), cs, ti = spk
            op = t("iff") if cs else t("xor")
            step_parts.append(f"{speakers[i]} {t('iff')} ({speakers[r1]} {op} {speakers[r2]}) {t('eq')} {b_tok(ti)}")

    story = " ".join(sentences)
    sep_s = f" {t('sep')} "
    if ask_count:
        cnt_true = sum(1 for v in truths if v)
        q = f"Every person below is either a permanent truth-teller or a permanent liar. {story} How many of these {n} people tell the truth?"
        gold = str(cnt_true)
        cot = (
            f"{t('given')} {t('fact')} {speakers[0]} {t('assign')} {b_tok(first_truth)} {t('sep')} {t('bool')} {n} speakers\n"
            f"{t('step')} {t('chain')} {sep_s.join(step_parts)} {t('end')}\n"
            f"{t('step')} T {t('assign')} {t('filter')} ({t('eq')} {t('true')}) {t('sep')} {t('card')} T {t('eq')} {cnt_true}\n"
            f"{t('therefore')} {t('ans')} {cnt_true} {t('qed')}"
        )
        nl = f"Tracing the honesty chain identifies {cnt_true} truth-teller(s). Answer: {cnt_true}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    target_idx = n - 1
    target = speakers[target_idx]
    ans_bool = truths[target_idx]
    gold = "Yes" if ans_bool else "No"
    q = f"In a club of pure truth-tellers and pure liars: {story} Does {target} tell the truth? Answer Yes or No."
    cot = (
        f"{t('given')} {t('fact')} {speakers[0]} {t('assign')} {b_tok(first_truth)} {t('sep')} {t('query')} {target}\n"
        f"{t('step')} {t('chain')} {sep_s.join(step_parts)} {t('end')}\n"
        f"{t('check')} {target} {t('eq')} {b_tok(ans_bool)}\n"
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"{gold}, {target} {'tells the truth' if ans_bool else 'lies'}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_propositional_satisfiability(rng: random.Random) -> dict | None:
    """Type 5: 3-4 variable propositional constraint satisfaction, Z3 + truth-table verified."""
    sub = rng.choice(["sat_or_contra", "count_models", "unique_model_mc"])
    nvars = 3 if sub != "sat_or_contra" else rng.choice([3, 4])
    vnames = rng.sample(["A", "B", "C", "D", "K", "M", "R", "S"], nvars)
    zv = [z3.Bool(v) for v in vnames]

    # Generate random constraints from clean readable clause types
    clauses_nl = []
    clauses_sym = []
    clauses_z3 = []
    clauses_py = []

    def add_clause(nl_s, sym_s, z3_c, py_fn):
        clauses_nl.append(nl_s)
        clauses_sym.append(sym_s)
        clauses_z3.append(z3_c)
        clauses_py.append(py_fn)

    if sub == "sat_or_contra" and rng.random() < 0.48:
        # Construct genuine contradiction
        i0, i1, i2 = 0, 1, 2
        add_clause(f"If {vnames[i0]} is on, then {vnames[i1]} must be on.",
                   f"({vnames[i0]} {t('impl')} {vnames[i1]})", z3.Implies(zv[i0], zv[i1]), lambda e: (not e[i0]) or e[i1])
        add_clause(f"If {vnames[i1]} is on, then {vnames[i2]} must be off.",
                   f"({vnames[i1]} {t('impl')} {t('not')} {vnames[i2]})", z3.Implies(zv[i1], z3.Not(zv[i2])), lambda e: (not e[i1]) or (not e[i2]))
        add_clause(f"Either {vnames[i0]} is on or {vnames[i2]} is on, and {vnames[i2]} is on.",
                   f"({vnames[i2]} {t('and')} ({vnames[i0]} {t('or')} {vnames[i2]}))", z3.And(zv[i2], z3.Or(zv[i0], zv[i2])), lambda e: e[i2] and (e[i0] or e[i2]))
        add_clause(f"Whenever {vnames[i2]} is on, {vnames[i0]} must be on.",
                   f"({vnames[i2]} {t('impl')} {vnames[i0]})", z3.Implies(zv[i2], zv[i0]), lambda e: (not e[i2]) or e[i0])
    else:
        n_cl = 3 if sub == "count_models" else rng.randint(3, 5)
        used_pairs = set()
        for _ in range(n_cl):
            i, j = rng.sample(range(nvars), 2)
            if (i, j) in used_pairs:
                continue
            used_pairs.add((i, j))
            kind = rng.choice(["impl", "or", "nand", "iff", "xor"])
            if kind == "impl":
                add_clause(f"If {vnames[i]} is active, {vnames[j]} must be active.",
                           f"({vnames[i]} {t('impl')} {vnames[j]})", z3.Implies(zv[i], zv[j]),
                           lambda e, i=i, j=j: (not e[i]) or e[j])
            elif kind == "or":
                add_clause(f"Either {vnames[i]} or {vnames[j]} (or both) stays enabled.",
                           f"({vnames[i]} {t('or')} {vnames[j]})", z3.Or(zv[i], zv[j]),
                           lambda e, i=i, j=j: e[i] or e[j])
            elif kind == "nand":
                add_clause(f"{vnames[i]} and {vnames[j]} cannot both be active.",
                           f"({vnames[i]} {t('nand')} {vnames[j]})", z3.Not(z3.And(zv[i], zv[j])),
                           lambda e, i=i, j=j: not (e[i] and e[j]))
            elif kind == "iff":
                add_clause(f"{vnames[i]} is active if and only if {vnames[j]} is active.",
                           f"({vnames[i]} {t('iff')} {vnames[j]})", zv[i] == zv[j],
                           lambda e, i=i, j=j: e[i] == e[j])
            else:
                add_clause(f"Exactly one of {vnames[i]} and {vnames[j]} is active.",
                           f"({vnames[i]} {t('xor')} {vnames[j]})", z3.Xor(zv[i], zv[j]),
                           lambda e, i=i, j=j: e[i] != e[j])
        if sub == "unique_model_mc":
            # Force a target pin if needed, or just accept if >=1 and <=4 models
            k_pin = rng.randrange(nvars)
            pin_val = rng.choice([True, False])
            if pin_val:
                add_clause(f"{vnames[k_pin]} must be active.", f"{vnames[k_pin]}", zv[k_pin], lambda e, k=k_pin: e[k])
            else:
                add_clause(f"{vnames[k_pin]} must be inactive.", f"{t('not')} {vnames[k_pin]}", z3.Not(zv[k_pin]), lambda e, k=k_pin: not e[k])

    # Enumerate truth table + Z3 cross-verify
    models = []
    for bits in itertools.product([False, True], repeat=nvars):
        if all(fn(bits) for fn in clauses_py):
            models.append(bits)
    s = z3.Solver()
    s.add(*clauses_z3)
    z3_sat = s.check() == z3.sat
    if z3_sat != (len(models) > 0):
        return None

    rules_txt = " ".join(f"({idx+1}) {c}" for idx, c in enumerate(clauses_nl))
    conj_sym = f" {t('and')} ".join(clauses_sym)

    if sub == "sat_or_contra":
        gold = "Satisfiable" if z3_sat else "Contradiction"
        q = f"A switchboard with switches {', '.join(vnames)} obeys these rules: {rules_txt} Is this rule set Satisfiable or a Contradiction?"
        if z3_sat:
            w = models[0]
            w_str = ",".join(f"{vnames[i]}={'T' if w[i] else 'F'}" for i in range(nvars))
            cot = (
                f"{t('given')} {t('var')} {','.join(vnames)} {t('sep')} C {t('assign')} {conj_sym}\n"
                f"{t('step')} {t('case')} ({w_str}) {t('check')} C {t('eq')} {t('true')}\n"
                f"{t('step')} {t('exists')} model {t('impl')} {t('satisf')}\n"
                f"{t('therefore')} {t('ans')} Satisfiable {t('qed')}"
            )
            nl = f"The assignment ({w_str}) satisfies all constraints, so it is Satisfiable. Answer: Satisfiable"
        else:
            cot = (
                f"{t('given')} {t('var')} {','.join(vnames)} {t('sep')} C {t('assign')} {conj_sym}\n"
                f"{t('step')} {t('split')} {vnames[0]} {t('eq')} {t('true')}/{t('false')} {t('impl')} {t('contra')}\n"
                f"{t('step')} {t('nexists')} model {t('check')} {t('card')} S {t('eq')} 0\n"
                f"{t('therefore')} {t('ans')} Contradiction {t('qed')}"
            )
            nl = f"No truth assignment satisfies all rules simultaneously, yielding a Contradiction. Answer: Contradiction"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "count_models":
        if len(models) == 0 or len(models) == 2 ** nvars:
            return None
        q = f"Three Boolean flags {', '.join(vnames)} must satisfy: {rules_txt} How many distinct truth assignments satisfy all rules?"
        gold = str(len(models))
        cot = (
            f"{t('given')} {t('var')} {','.join(vnames)} {t('sep')} C {t('assign')} {conj_sym}\n"
            f"{t('step')} U {t('assign')} 2 {t('pow')} {nvars} {t('eq')} {2**nvars} {t('sep')} S {t('assign')} {t('filter')} C\n"
            f"{t('check')} {t('card')} S {t('eq')} {len(models)} {t('sep')} {t('satisf')} {t('true')}\n"
            f"{t('therefore')} {t('ans')} {len(models)} {t('qed')}"
        )
        nl = f"Out of {2**nvars} total assignments, exactly {len(models)} satisfy every constraint. Answer: {len(models)}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # unique_model_mc: require exact 1 satisfying model, 4 MC options
    if len(models) != 1:
        return None
    good = models[0]
    bad_pool = [b for b in itertools.product([False, True], repeat=nvars) if b != good]
    distrs = rng.sample(bad_pool, 3)
    fmt_m = lambda bits: ", ".join(f"{vnames[i]}={'On' if bits[i] else 'Off'}" for i in range(nvars))
    opts_txt, gold_L, letters = _mc_pack(rng, fmt_m(good), [fmt_m(b) for b in distrs], "ABCD")
    elim_ls = ",".join([L for L in letters if L != gold_L][:2])
    q = f"A security panel ({', '.join(vnames)}) enforces: {rules_txt}\nWhich single configuration satisfies every constraint?\n{opts_txt}"
    cot = (
        f"{t('given')} {t('var')} {','.join(vnames)} {t('sep')} C {t('assign')} {conj_sym}\n"
        f"{t('step')} {t('filter')} C {t('eq')} [{fmt_m(good)}] {t('sep')} {t('satisf')} {t('true')}\n"
        f"{t('check')} {t('card')} S {t('eq')} 1 {t('sep')} {t('elim')} {elim_ls}\n"
        f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
    )
    nl = f"Only ({fmt_m(good)}) satisfies all constraints. Answer: ({gold_L})"
    return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)


def gen_contrapositive(rng: random.Random) -> dict | None:
    """Type 6: Contrapositive equivalence & chained contrapositive inference, Z3 verified."""
    sub = rng.choice(["equiv_mc4", "equiv_mc6", "chain_contrapos"])
    props = rng.sample([
        ("the alarm rings", "A"), ("the valve seals", "V"), ("the pump halts", "P"),
        ("the beacon flashes", "B"), ("the relay trips", "R"), ("the gate locks", "G"),
        ("the sensor resets", "S"), ("the coolant flows", "C"), ("the turbine slows", "T"),
        ("the hatch opens", "H"), ("the backup engages", "K"), ("the fuse blows", "F"),
    ], 4)
    (p_nl, P), (q_nl, Q), (r_nl, R), (s_nl, S) = props
    zp, zq, zr = z3.Bools(f"{P} {Q} {R}")

    if sub in ("equiv_mc4", "equiv_mc6"):
        compound = rng.choice(["simple", "and_lhs", "or_rhs"])
        if compound == "simple":
            orig_nl = f"If {p_nl}, then {q_nl}."
            orig_z3 = z3.Implies(zp, zq)
            orig_sym = f"({P} {t('impl')} {Q})"
            gold_nl = f"If not ({q_nl}), then not ({p_nl})."
            gold_z3 = z3.Implies(z3.Not(zq), z3.Not(zp))
            gold_sym = f"({t('not')} {Q} {t('impl')} {t('not')} {P})"
            distrs = [
                (f"If {q_nl}, then {p_nl}.", z3.Implies(zq, zp)),
                (f"If not ({p_nl}), then not ({q_nl}).", z3.Implies(z3.Not(zp), z3.Not(zq))),
                (f"If {p_nl}, then not ({q_nl}).", z3.Implies(zp, z3.Not(zq))),
                (f"If not ({q_nl}), then {p_nl}.", z3.Implies(z3.Not(zq), zp)),
                (f"Both {p_nl} and {q_nl}.", z3.And(zp, zq)),
            ]
        elif compound == "and_lhs":
            orig_nl = f"If {p_nl} and {q_nl}, then {r_nl}."
            orig_z3 = z3.Implies(z3.And(zp, zq), zr)
            orig_sym = f"(({P} {t('and')} {Q}) {t('impl')} {R})"
            gold_nl = f"If not ({r_nl}), then either not ({p_nl}) or not ({q_nl})."
            gold_z3 = z3.Implies(z3.Not(zr), z3.Or(z3.Not(zp), z3.Not(zq)))
            gold_sym = f"({t('not')} {R} {t('impl')} ({t('not')} {P} {t('or')} {t('not')} {Q}))"
            distrs = [
                (f"If {r_nl}, then {p_nl} and {q_nl}.", z3.Implies(zr, z3.And(zp, zq))),
                (f"If not ({r_nl}), then not ({p_nl}) and not ({q_nl}).", z3.Implies(z3.Not(zr), z3.And(z3.Not(zp), z3.Not(zq)))),
                (f"If not ({p_nl}) or not ({q_nl}), then not ({r_nl}).", z3.Implies(z3.Or(z3.Not(zp), z3.Not(zq)), z3.Not(zr))),
                (f"If {p_nl} or {q_nl}, then {r_nl}.", z3.Implies(z3.Or(zp, zq), zr)),
                (f"If not ({r_nl}), then {p_nl} and {q_nl}.", z3.Implies(z3.Not(zr), z3.And(zp, zq))),
            ]
        else:
            orig_nl = f"If {p_nl}, then either {q_nl} or {r_nl}."
            orig_z3 = z3.Implies(zp, z3.Or(zq, zr))
            orig_sym = f"({P} {t('impl')} ({Q} {t('or')} {R}))"
            gold_nl = f"If neither {q_nl} nor {r_nl}, then not ({p_nl})."
            gold_z3 = z3.Implies(z3.And(z3.Not(zq), z3.Not(zr)), z3.Not(zp))
            gold_sym = f"(({t('not')} {Q} {t('and')} {t('not')} {R}) {t('impl')} {t('not')} {P})"
            distrs = [
                (f"If {q_nl} or {r_nl}, then {p_nl}.", z3.Implies(z3.Or(zq, zr), zp)),
                (f"If not ({q_nl}) or not ({r_nl}), then not ({p_nl}).", z3.Implies(z3.Or(z3.Not(zq), z3.Not(zr)), z3.Not(zp))),
                (f"If not ({p_nl}), then neither {q_nl} nor {r_nl}.", z3.Implies(z3.Not(zp), z3.And(z3.Not(zq), z3.Not(zr)))),
                (f"If {p_nl}, then both {q_nl} and {r_nl}.", z3.Implies(zp, z3.And(zq, zr))),
                (f"If neither {q_nl} nor {r_nl}, then {p_nl}.", z3.Implies(z3.And(z3.Not(zq), z3.Not(zr)), zp)),
            ]

        # Z3 verify equivalence of gold AND non-equivalence of every distractor
        def _z3_equiv(a, b):
            sv = z3.Solver()
            sv.add(a != b)
            return sv.check() == z3.unsat

        if not _z3_equiv(orig_z3, gold_z3):
            return None
        valid_d = [txt for txt, dz in distrs if not _z3_equiv(orig_z3, dz)]
        k_d = 3 if sub == "equiv_mc4" else 5
        if len(valid_d) < k_d:
            return None
        chosen_d = rng.sample(valid_d, k_d)
        opts_txt, gold_L, letters = _mc_pack(rng, gold_nl, chosen_d, "ABCDEF")
        elim_ls = ",".join([L for L in letters if L != gold_L][:3])
        q = f"Rule: \"{orig_nl}\"\nWhich option below is logically equivalent (its contrapositive)?\n{opts_txt}"
        cot = (
            f"{t('given')} rule {orig_sym} {t('sep')} {t('find')} contrapositive\n"
            f"{t('step')} {orig_sym} {t('iff')} {gold_sym} {t('eq')} {t('tauto')}\n"
            f"{t('check')} {t('entails')} {gold_L} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"By contraposition and De Morgan's law, option ({gold_L}) is logically equivalent. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    # chain_contrapos: P->Q, Q->R, and either ~R (ask ~P -> Yes) or ~P (ask ~R -> No)
    want_valid = rng.random() < 0.55
    sv = z3.Solver()
    sv.add(z3.Implies(zp, zq), z3.Implies(zq, zr))
    if want_valid:
        sv.add(z3.Not(zr))
        query_z3 = z3.Not(zp)
        q = (
            f"Safety rules: (1) If {p_nl}, then {q_nl}. (2) If {q_nl}, then {r_nl}. "
            f"Observed: it is false that {r_nl}. Does it follow that it is false that {p_nl}? Answer Yes or No."
        )
        cot = (
            f"{t('given')} ({P} {t('impl')} {Q}) {t('and')} ({Q} {t('impl')} {R}) {t('and')} {t('not')} {R}\n"
            f"{t('step')} contrapos: ({t('not')} {R} {t('impl')} {t('not')} {Q}) {t('and')} ({t('not')} {Q} {t('impl')} {t('not')} {P})\n"
            f"{t('check')} {t('not')} {R} {t('entails')} {t('not')} {P} {t('eq')} {t('true')}\n"
            f"{t('therefore')} {t('ans')} Yes {t('qed')}"
        )
        nl = f"Yes, chaining contrapositives from not-{R} yields not-{P}. Answer: Yes"
    else:
        sv.add(z3.Not(zp))
        query_z3 = z3.Not(zr)
        q = (
            f"Safety rules: (1) If {p_nl}, then {q_nl}. (2) If {q_nl}, then {r_nl}. "
            f"Observed: it is false that {p_nl}. Does it follow that it is false that {r_nl}? Answer Yes or No."
        )
        cot = (
            f"{t('given')} ({P} {t('impl')} {Q}) {t('and')} ({Q} {t('impl')} {R}) {t('and')} {t('not')} {P}\n"
            f"{t('step')} {t('assume')} {P}{t('eq')}{t('false')} {t('and')} {R}{t('eq')}{t('true')} {t('sep')} valid model\n"
            f"{t('check')} {t('not')} {P} {t('nentails')} {t('not')} {R} {t('eq')} {t('false')}\n"
            f"{t('therefore')} {t('ans')} No {t('qed')}"
        )
        nl = f"No, denying the antecedent does not force not-{R}. Answer: No"

    sv.add(z3.Not(query_z3))
    z3_ok = sv.check() == z3.unsat
    if z3_ok != want_valid:
        return None
    gold = "Yes" if want_valid else "No"
    return _make_item(q, cot, nl, gold, is_mc=False)

# ===========================================================================
# GROUP 2: ORDERING / RANKING / SCHEDULING (Types 7-9)
# ===========================================================================

def gen_logical_deduction(rng: random.Random) -> dict | None:
    """Type 7: 5-7 item linear slot ordering with relative, adjacent, anchor, and negative clues."""
    n = rng.choice([5, 6, 7])
    setting = rng.choice([
        ("gallery wall", "paintings", "leftmost", "rightmost", "to the left of", "immediately left of"),
        ("harbor pier", "boats", "westmost", "eastmost", "west of", "immediately west of"),
        ("museum vitrine", "artifacts", "first", "last", "before", "immediately before"),
        ("rail siding", "carriages", "front", "rear", "ahead of", "immediately ahead of"),
    ])
    place, noun, end_lo, end_hi, rel_phr, adj_phr = setting
    items = rng.sample(B_WORDS, n)
    order = items[:]
    rng.shuffle(order)  # order[0] = pos 1 .. order[n-1] = pos n

    # Build rich clues that uniquely determine `order`
    constraints = []  # tuples for _solve_ordering_csp
    clues_nl = []
    clues_sym = []

    # Anchor one item
    anc_i = rng.choice([0, n - 1, 1, n - 2])
    anc_pos = anc_i + 1
    constraints.append(("eq_pos", order[anc_i], anc_i))
    clues_nl.append(f"{order[anc_i]} stands in slot {anc_pos}.")
    clues_sym.append(f"{t('pos')} {order[anc_i]} {t('eq')} {anc_pos}")

    # Add 2-3 adjacency constraints and remaining ordering chain constraints
    adj_indices = sorted(rng.sample(range(n - 1), min(3, n - 2)))
    for k in range(n - 1):
        u, v = order[k], order[k + 1]
        if k in adj_indices:
            constraints.append(("adj_lt", u, v))
            clues_nl.append(f"{u} sits {adj_phr} {v}.")
            clues_sym.append(f"{t('next')} {t('pos')} {u} {t('eq')} {t('pos')} {v}")
        else:
            constraints.append(("lt", u, v))
            clues_nl.append(f"{u} is positioned {rel_phr} {v}.")
            clues_sym.append(f"{t('pos')} {u} {t('lt')} {t('pos')} {v}")

    # Add 1-2 negative clues (not at ends / not in specific slot)
    inner = [order[i] for i in range(1, n - 1) if i != anc_i]
    if inner:
        neg_item = rng.choice(inner)
        constraints.append(("neq_pos", neg_item, 0))
        constraints.append(("neq_pos", neg_item, n - 1))
        clues_nl.append(f"{neg_item} occupies neither extreme end (slot 1 nor slot {n}).")
        clues_sym.append(f"{t('pos')} {neg_item} {t('neq')} 1,{n}")

    # Independent backtracking solver verifying UNIQUE total order
    sols = []
    for perm in itertools.permutations(items):
        pos_of = {it: idx for idx, it in enumerate(perm)}
        ok = True
        for c in constraints:
            kind = c[0]
            if kind == "eq_pos" and pos_of[c[1]] != c[2]:
                ok = False
                break
            elif kind == "neq_pos" and pos_of[c[1]] == c[2]:
                ok = False
                break
            elif kind == "lt" and not (pos_of[c[1]] < pos_of[c[2]]):
                ok = False
                break
            elif kind == "adj_lt" and pos_of[c[1]] + 1 != pos_of[c[2]]:
                ok = False
                break
        if ok:
            sols.append(list(perm))
            if len(sols) > 1:
                break
    if len(sols) != 1 or sols[0] != order:
        return None

    rng.shuffle(clues_nl)
    q_mode = rng.choice(["mc_pos", "which_slot", "ranking_all"])
    intro = f"Along a {place}, {n} {noun} ({', '.join(items)}) occupy slots 1 ({end_lo}) through {n} ({end_hi}). {' '.join(clues_nl)}"
    sep_s = f" {t('sep')} "
    ord_sym = f" {t('lt')} ".join(order)

    if q_mode == "mc_pos":
        k_slot = rng.randint(1, n)
        target = order[k_slot - 1]
        distrs = [x for x in items if x != target]
        opts_txt, gold_L, letters = _mc_pack(rng, target, distrs, "ABCDEFG")
        elim_ls = ",".join([L for L in letters if L != gold_L][:3])
        q = f"{intro}\nWhich item occupies slot {k_slot} ({ordinal(k_slot)} from the {end_lo} end)?\n{opts_txt}"
        cot = (
            f"{t('given')} {n} slots {t('rel')} {sep_s.join(clues_sym[:4])}\n"
            f"{t('step')} order {t('satisf')} {ord_sym}\n"
            f"{t('step')} {t('index')} order {k_slot} {t('eq')} {target} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('check')} {t('pos')} {target} {t('eq')} {k_slot} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"The unique ordering places {target} in slot {k_slot}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if q_mode == "which_slot":
        k_slot = rng.randint(1, n)
        target = order[k_slot - 1]
        q = f"{intro}\nWhich slot number (1 to {n}) does {target} occupy?"
        gold = str(k_slot)
        cot = (
            f"{t('given')} {n} slots {t('rel')} {sep_s.join(clues_sym[:4])}\n"
            f"{t('step')} order {t('satisf')} {ord_sym}\n"
            f"{t('check')} {t('pos')} {target} {t('eq')} {k_slot} {t('sep')} {t('index')} order {k_slot} {t('eq')} {target}\n"
            f"{t('therefore')} {t('ans')} {k_slot} {t('qed')}"
        )
        nl = f"In the unique arrangement, {target} is in slot {k_slot}. Answer: {k_slot}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # ranking_all
    gold = ", ".join(order)
    q = f"{intro}\nList all {n} {noun} in order from slot 1 to slot {n}, separated by commas."
    cot = (
        f"{t('given')} {n} slots {t('rel')} {sep_s.join(clues_sym[:4])}\n"
        f"{t('step')} order {t('satisf')} {ord_sym}\n"
        f"{t('check')} {t('card')} order {t('eq')} {n} {t('sep')} {t('index')} order 1 {t('eq')} {order[0]}\n"
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"From slot 1 to slot {n}, the order is {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_comparison_ranking(rng: random.Random) -> dict | None:
    """Type 8: Mixed qualitative + quantitative ranking (second-X, median, gap, full rank)."""
    n = 5
    domain = rng.choice([
        ("crate", "mass", "kg", "heavier", "lighter", 12, 95),
        ("drone", "range", "km", "longer-range", "shorter-range", 15, 140),
        ("battery", "capacity", "Wh", "higher-capacity", "lower-capacity", 20, 180),
        ("tower", "height", "m", "taller", "shorter", 30, 260),
        ("gem", "value", "USD", "pricier", "cheaper", 40, 450),
    ])
    noun, attr_nm, unit_nm, hi_adj, lo_adj, lo_v, hi_v = domain
    names = rng.sample(B_PEOPLE, n)
    vals = sorted(rng.sample(range(lo_v, hi_v, 3), n))  # strictly increasing
    ranked = names[:]
    rng.shuffle(ranked)  # ranked[0] = smallest, ranked[-1] = largest
    val_map = {ranked[i]: vals[i] for i in range(n)}

    # Anchor ranked[0] numerically and give exact differences along chain so ALL values are unique
    clues_nl = [f"{ranked[0]}'s {noun} has {attr_nm} {vals[0]} {unit_nm}."]
    clues_sym = [f"{t('attr')} {ranked[0]} {t('eq')} {vals[0]} {t('unit')} {unit_nm}"]
    for k in range(n - 1):
        diff = vals[k + 1] - vals[k]
        if rng.random() < 0.55:
            clues_nl.append(f"{ranked[k+1]}'s {noun} is {diff} {unit_nm} {hi_adj} than {ranked[k]}'s.")
            clues_sym.append(f"{ranked[k+1]} {t('assign')} {ranked[k]} {t('add')} {diff} {t('eq')} {vals[k+1]}")
        else:
            clues_nl.append(f"{ranked[k]}'s {noun} is {diff} {unit_nm} {lo_adj} than {ranked[k+1]}'s.")
            clues_sym.append(f"{ranked[k+1]} {t('assign')} {ranked[k]} {t('add')} {diff} {t('eq')} {vals[k+1]}")
    rng.shuffle(clues_nl)

    # Verify strict ordering
    srt = sorted(names, key=lambda x: val_map[x])
    if srt != ranked or len(set(val_map.values())) != n:
        return None

    q_kind = rng.choice(["mc_second", "which_median", "open_gap", "ranking_desc"])
    intro = f"Five people ({', '.join(names)}) each bring one {noun}. {' '.join(clues_nl)}"
    sep_s = f" {t('sep')} "
    srt_sym = f" {t('lt')} ".join(f"{nm}({val_map[nm]})" for nm in srt)

    if q_kind == "mc_second":
        pick_hi = rng.random() < 0.5
        label = f"second-{hi_adj}" if pick_hi else f"second-{lo_adj}"
        target = srt[-2] if pick_hi else srt[1]
        idx_1 = n - 1 if pick_hi else 2
        opts_txt, gold_L, letters = _mc_pack(rng, target, [x for x in names if x != target], "ABCDE")
        elim_ls = ",".join([L for L in letters if L != gold_L][:2])
        q = f"{intro}\nWhose {noun} is the {label}?\n{opts_txt}"
        cot = (
            f"{t('given')} {t('attr')} {attr_nm} {t('unit')} {unit_nm} {t('sep')} {clues_sym[0]}\n"
            f"{t('step')} {sep_s.join(clues_sym[1:])}\n"
            f"{t('step')} S {t('assign')} {t('sort')} {attr_nm} {t('eq')} {srt_sym}\n"
            f"{t('step')} {t('index')} S {idx_1} {t('eq')} {target} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('check')} {t('min')} {srt[0]} {t('lt')} {target} {t('lt')} {t('max')} {srt[-1]} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Sorting by {attr_nm} shows {target} has the {label} {noun} ({val_map[target]} {unit_nm}). Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if q_kind == "which_median":
        target = srt[n // 2]
        q = f"{intro}\nWho owns the {noun} with the median {attr_nm}?"
        cot = (
            f"{t('given')} {t('attr')} {attr_nm} {t('unit')} {unit_nm} {t('sep')} {clues_sym[0]}\n"
            f"{t('step')} {sep_s.join(clues_sym[1:])}\n"
            f"{t('step')} S {t('assign')} {t('sort')} {attr_nm} {t('eq')} {srt_sym}\n"
            f"{t('check')} median {t('eq')} {t('index')} S 3 {t('eq')} {target} {t('sep')} {val_map[target]} {t('unit')} {unit_nm}\n"
            f"{t('therefore')} {t('ans')} {target} {t('qed')}"
        )
        nl = f"The middle (3rd of 5) value belongs to {target} ({val_map[target]} {unit_nm}). Answer: {target}"
        return _make_item(q, cot, nl, target, is_mc=False)

    if q_kind == "open_gap":
        gap = val_map[srt[-1]] - val_map[srt[0]]
        q = f"{intro}\nCompute the spread ({unit_nm}) separating the largest and smallest {attr_nm}."
        cot = (
            f"{t('given')} {t('attr')} {attr_nm} {t('unit')} {unit_nm} {t('sep')} {clues_sym[0]}\n"
            f"{t('step')} {sep_s.join(clues_sym[1:])}\n"
            f"{t('step')} hi {t('assign')} {t('max')} {attr_nm} {t('eq')} {val_map[srt[-1]]} {t('sep')} lo {t('assign')} {t('min')} {attr_nm} {t('eq')} {val_map[srt[0]]}\n"
            f"{t('step')} gap {t('assign')} hi {t('sub')} lo {t('eq')} {gap} {t('unit')} {unit_nm}\n"
            f"{t('check')} {val_map[srt[-1]]} {t('gt')} {val_map[srt[0]]} {t('therefore')} {t('ans')} {gap} {t('qed')}"
        )
        nl = f"The maximum ({val_map[srt[-1]]}) minus the minimum ({val_map[srt[0]]}) is {gap} {unit_nm}. Answer: {gap}"
        return _make_item(q, cot, nl, str(gap), is_mc=False)

    # ranking_desc
    desc = srt[::-1]
    gold = ", ".join(desc)
    q = f"{intro}\nRank the owners from highest to lowest {attr_nm}, separated by commas."
    desc_sym = f" {t('gt')} ".join(f"{nm}({val_map[nm]})" for nm in desc)
    cot = (
        f"{t('given')} {t('attr')} {attr_nm} {t('unit')} {unit_nm} {t('sep')} {clues_sym[0]}\n"
        f"{t('step')} {sep_s.join(clues_sym[1:])}\n"
        f"{t('step')} R {t('assign')} {t('sort')} desc {attr_nm} {t('eq')} {desc_sym}\n"
        f"{t('check')} {t('max')} {desc[0]} {t('geq')} {t('min')} {desc[-1]} {t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"Ranked from highest to lowest {attr_nm}, the owners are {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_scheduling(rng: random.Random) -> dict | None:
    """Type 9: Free-slot interval finding, schedule conflict check, and task-slot CSP."""
    sub = rng.choice(["free_slot_mc", "conflict_check", "slot_csp"])

    if sub == "free_slot_mc":
        person = rng.choice(B_PEOPLE)
        venue = rng.choice(["observatory", "printshop", "greenhouse", "kiln studio", "archive room", "boathouse"])
        day_start = 8 * 60
        day_end = 19 * 60
        # Partition [8:00, 19:00] with 4-5 busy blocks leaving exactly ONE free gap of 60-90 min
        gap_dur = rng.choice([60, 75, 90])
        need_dur = rng.choice([45, 60]) if gap_dur >= 60 else 45
        if need_dur > gap_dur:
            need_dur = gap_dur
        n_busy = rng.choice([4, 5])
        gap_pos = rng.randint(1, n_busy - 1)  # gap between busy blocks
        # Build consecutive durations totaling (day_end - day_start) - gap_dur
        rem = (day_end - day_start) - gap_dur
        durs = []
        for i in range(n_busy):
            left_cnt = n_busy - i
            if left_cnt == 1:
                durs.append(rem)
            else:
                lo_d = max(60, rem - 180 * (left_cnt - 1))
                hi_d = min(180, rem - 60 * (left_cnt - 1))
                lo_q = (lo_d + 14) // 15 * 15
                hi_q = hi_d // 15 * 15
                if lo_q > hi_q:
                    return None
                d = rng.randrange(lo_q, hi_q + 1, 15)
                durs.append(d)
                rem -= d
        if any(d < 45 for d in durs):
            return None

        busy = []
        cur = day_start
        free_gap = None
        for i, d in enumerate(durs):
            if i == gap_pos:
                free_gap = (cur, cur + gap_dur)
                cur += gap_dur
            busy.append((cur, cur + d))
            cur += d
        if cur != day_end or free_gap is None:
            return None

        # Independent minute-by-minute complement check
        free_mins = set(range(day_start, day_end))
        for a, b in busy:
            free_mins -= set(range(a, b))
        expected_free = set(range(free_gap[0], free_gap[1]))
        if free_mins != expected_free:
            return None

        acts = rng.sample(["attending seminar", "editing proofs", "calibrating sensors", "meeting vendors", "auditing ledgers", "teaching workshop"], n_busy)
        busy_items = list(zip(busy, acts))
        rng.shuffle(busy_items)
        busy_nl = "; ".join(f"{act} from {_fmt_time_hm(a)} to {_fmt_time_hm(b)}" for (a, b), act in busy_items)
        gold_str = f"{_fmt_time_hm(free_gap[0])} to {_fmt_time_hm(free_gap[1])}"

        # Build 3 clearly conflicting distractor intervals
        distrs = []
        for a, b in busy:
            cand = f"{_fmt_time_hm(a)} to {_fmt_time_hm(min(b, a + gap_dur))}"
            if cand != gold_str and cand not in distrs:
                distrs.append(cand)
        if len(distrs) < 3:
            return None
        opts_txt, gold_L, letters = _mc_pack(rng, gold_str, rng.sample(distrs, 3), "ABCD")
        elim_ls = ",".join([L for L in letters if L != gold_L][:2])
        q = (
            f"The {venue} is open from 08:00 to 19:00. {person}'s booked schedule is: {busy_nl}. "
            f"Which open window allows {person} to visit the {venue} for {need_dur} minutes?\n{opts_txt}"
        )
        srt_busy = sorted(busy)
        b_sym = f" {t('sep')} ".join(f"{_fmt_time_hm(a)}-{_fmt_time_hm(b)}" for a, b in srt_busy)
        cot = (
            f"{t('given')} {t('time')} open {t('interval')} 08:00..19:00 {t('sep')} need {need_dur} {t('unit')} min\n"
            f"{t('step')} B {t('assign')} {t('sort')} [{b_sym}]\n"
            f"{t('step')} F {t('assign')} open {t('diff')} B {t('eq')} {t('interval')} {_fmt_time_hm(free_gap[0])}..{_fmt_time_hm(free_gap[1])}\n"
            f"{t('check')} {gap_dur} {t('geq')} {need_dur} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Sorting the booked blocks reveals the sole open interval {gold_str}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if sub == "conflict_check":
        # Check if any two of 4 booked intervals overlap (`inter` != `empty` -> `error`)
        room = rng.choice(["Studio A", "Lab 4", "Dock 2", "Hall C", "Vault 7"])
        want_conflict = rng.random() < 0.52
        starts = sorted(rng.sample(range(8 * 60, 17 * 60, 30), 4))
        intervals = []
        for idx, st in enumerate(starts):
            if idx < 3:
                max_len = starts[idx + 1] - st
                if max_len < 30:
                    return None
                dur = rng.randrange(30, min(120, max_len) + 1, 15)
            else:
                dur = rng.choice([45, 60, 75, 90])
            intervals.append((st, st + dur))
        if want_conflict:
            ci = rng.randint(0, 2)
            # Extend interval ci so it strictly overlaps interval ci+1
            overlap_end = intervals[ci + 1][0] + rng.choice([15, 30, 45])
            intervals[ci] = (intervals[ci][0], overlap_end)
        # Verify exact overlap detection
        srt = sorted(intervals)
        pair_ov = None
        for i in range(len(srt) - 1):
            if srt[i][1] > srt[i + 1][0]:
                pair_ov = (srt[i], srt[i + 1])
                break
        has_conflict = pair_ov is not None
        if has_conflict != want_conflict:
            return None

        ev_names = rng.sample(["Briefing", "Audit", "Repair", "Demo", "Review", "Intake"], 4)
        ev_pairs = list(zip(ev_names, intervals))
        rng.shuffle(ev_pairs)
        sched_nl = "; ".join(f"{nm} ({_fmt_time_hm(a)}-{_fmt_time_hm(b)})" for nm, (a, b) in ev_pairs)
        q = f"{room} has four bookings: {sched_nl}. Is there a scheduling conflict (strictly overlapping intervals)? Answer Yes or No."
        gold = "Yes" if has_conflict else "No"
        srt_sym = f" {t('sep')} ".join(f"{_fmt_time_hm(a)}-{_fmt_time_hm(b)}" for a, b in srt)
        if has_conflict:
            (a1, b1), (a2, b2) = pair_ov
            cot = (
                f"{t('given')} {t('time')} {t('interval')} bookings {t('sep')} {t('sort')} [{srt_sym}]\n"
                f"{t('step')} {_fmt_time_hm(a1)}-{_fmt_time_hm(b1)} {t('inter')} {_fmt_time_hm(a2)}-{_fmt_time_hm(b2)} {t('neq')} {t('empty')}\n"
                f"{t('check')} {_fmt_time_hm(b1)} {t('gt')} {_fmt_time_hm(a2)} {t('impl')} {t('error')} conflict {t('eq')} {t('true')}\n"
                f"{t('therefore')} {t('ans')} Yes {t('qed')}"
            )
            nl = f"Yes, intervals {_fmt_time_hm(a1)}-{_fmt_time_hm(b1)} and {_fmt_time_hm(a2)}-{_fmt_time_hm(b2)} overlap. Answer: Yes"
        else:
            cot = (
                f"{t('given')} {t('time')} {t('interval')} bookings {t('sep')} {t('sort')} [{srt_sym}]\n"
                f"{t('step')} {t('forall')} adj pairs: {t('inter')} {t('eq')} {t('empty')} {t('and')} {t('disjoint')}\n"
                f"{t('check')} {t('error')} conflict {t('eq')} {t('false')} {t('sep')} {t('satisf')} {t('true')}\n"
                f"{t('therefore')} {t('ans')} No {t('qed')}"
            )
            nl = f"No, all four booked intervals are pairwise disjoint. Answer: No"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # slot_csp: assign 4 tasks to slots 1..4 (9am, 11am, 1pm, 3pm) uniquely
    tasks = rng.sample(["Calibration", "Telemetry", "Inspection", "Packaging", "Dispatch", "Testing"], 4)
    order = tasks[:]
    rng.shuffle(order)
    slots = ["09:00", "11:00", "13:00", "15:00"]
    # Constraints: order[0] before order[1], order[1] immediately before order[2], order[3] != 09:00, order[0] != 11:00, order[2] before order[3]
    # Check uniqueness via exhaustive permutation check
    cons_nl = [
        f"{order[0]} runs earlier than {order[1]}.",
        f"{order[2]} runs in the slot immediately following {order[1]}.",
        f"{order[2]} runs earlier than {order[3]}.",
        f"{order[0]} cannot take the 11:00 slot.",
    ]
    sols = []
    for p in itertools.permutations(tasks):
        idx = {nm: i for i, nm in enumerate(p)}
        if idx[order[0]] < idx[order[1]] and idx[order[1]] + 1 == idx[order[2]] and idx[order[2]] < idx[order[3]] and idx[order[0]] != 1:
            sols.append(list(p))
    if len(sols) != 1 or sols[0] != order:
        return None
    rng.shuffle(cons_nl)
    ask_i = rng.randint(0, 3)
    target_task = order[ask_i]
    gold_slot = slots[ask_i]
    q = (
        f"Four lab tasks ({', '.join(tasks)}) must fill the four distinct time slots 09:00, 11:00, 13:00, and 15:00. "
        f"{' '.join(cons_nl)} At what time is {target_task} scheduled?"
    )
    asgn_sym = f" {t('sep')} ".join(f"{order[i]}{t('assign')}{slots[i]}" for i in range(4))
    cot = (
        f"{t('given')} {t('time')} slots [09:00..15:00] {t('sep')} {order[0]} {t('lt')} {order[1]} {t('and')} {t('next')} {order[1]} {t('eq')} {order[2]} {t('lt')} {order[3]}\n"
        f"{t('step')} {t('satisf')} {asgn_sym}\n"
        f"{t('check')} {target_task} {t('in')} {gold_slot} {t('sep')} {t('error')} {t('eq')} {t('false')}\n"
        f"{t('therefore')} {t('ans')} {gold_slot} {t('qed')}"
    )
    nl = f"The unique valid schedule assigns {target_task} to {gold_slot}. Answer: {gold_slot}"
    return _make_item(q, cot, nl, gold_slot, is_mc=False)


# ===========================================================================
# GROUP 3: QUANTITATIVE ARITHMETIC (Types 10-14)
# ===========================================================================

def gen_multistep_arithmetic(rng: random.Random) -> dict | None:
    """Type 10: 4-6 step nested integer arithmetic & ledger/elevation word problems, SymPy verified."""
    sub = rng.choice(["nested_expr", "abs_neg_expr", "ledger_story"])

    if sub == "nested_expr":
        a = rng.randint(-12, 15)
        b = rng.randint(-10, 12)
        c = rng.randint(2, 9)
        d = rng.randint(2, 7)
        q_div = rng.randint(-8, 12)
        # Ensure exact integer division ((a + b) * c) or second term divisible by d
        t1 = (a + b) * c
        e = q_div * d
        f = rng.randint(-15, 15)
        val = t1 - (e // d) + f
        expr_str = f"(({a} + {b}) * {c}) - ({e} / {d}) + ({f})"
        sp_val = sp.sympify(expr_str)
        if not sp_val.is_integer or int(sp_val) != val:
            return None
        s1 = a + b
        s2 = s1 * c
        s3 = e // d
        s4 = s2 - s3
        gold = str(val)
        if rng.random() < 0.35:
            q = f"Fill in the blank with the exact integer: {expr_str} = ____."
        else:
            q = f"Evaluate the nested arithmetic expression {expr_str}."
        cot = (
            f"{t('given')} {t('int')} expr {t('open')} {a} {t('add')} {b} {t('close')} {t('mul')} {c} {t('sub')} {e} {t('div')} {d} {t('add')} {f}\n"
            f"{t('step')} t1 {t('assign')} {a} {t('add')} {b} {t('eq')} {s1} {t('sep')} t2 {t('assign')} {s1} {t('mul')} {c} {t('eq')} {s2}\n"
            f"{t('step')} t3 {t('assign')} {e} {t('div')} {d} {t('eq')} {s3} {t('sep')} t4 {t('assign')} {s2} {t('sub')} {s3} {t('eq')} {s4}\n"
            f"{t('step')} out {t('assign')} {s4} {t('add')} {f} {t('eq')} {val} {t('check')} {t('eq')} {val}\n"
            f"{t('therefore')} {t('ans')} {val} {t('qed')}"
        )
        nl = f"Computing inner terms gives {s2} - {s3} + {f} = {val}. Answer: {val}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "abs_neg_expr":
        a = rng.randint(2, 9)
        b = rng.randint(10, 26)
        c = rng.randint(2, 5)
        d = rng.randint(3, 14)
        e = rng.randint(2, 6)
        diff1 = a - b  # negative
        abs1 = abs(diff1)
        p1 = c ** 2
        neg_d = -d
        val = abs1 * e + p1 + neg_d
        sp_val = sp.Abs(a - b) * e + c**2 - d
        if int(sp_val) != val:
            return None
        q = f"Compute the exact integer value of |{a} - {b}| * {e} + {c}^2 + (-{d})."
        cot = (
            f"{t('given')} {t('int')} {t('abs')} ({a} {t('sub')} {b}) {t('mul')} {e} {t('add')} {c} {t('pow')} 2 {t('add')} {t('neg')} {d}\n"
            f"{t('step')} u {t('assign')} {a} {t('sub')} {b} {t('eq')} {diff1} {t('sep')} v {t('assign')} {t('abs')} {diff1} {t('eq')} {abs1}\n"
            f"{t('step')} w {t('assign')} {abs1} {t('mul')} {e} {t('eq')} {abs1*e} {t('sep')} p {t('assign')} {c} {t('pow')} 2 {t('eq')} {p1}\n"
            f"{t('step')} out {t('assign')} {abs1*e} {t('add')} {p1} {t('add')} {t('neg')} {d} {t('eq')} {val}\n"
            f"{t('therefore')} {t('ans')} {val} {t('qed')}"
        )
        nl = f"|{a} - {b}| = {abs1}, so {abs1}*{e} + {p1} - {d} = {val}. Answer: {val}"
        return _make_item(q, cot, nl, str(val), is_mc=False)

    # ledger_story: multi-step inventory/elevator/account with signed deltas & abs
    person = rng.choice(B_PEOPLE)
    start = rng.randint(40, 120)
    crates = rng.randint(4, 11)
    per_crate = rng.randint(6, 15)
    damaged = rng.randint(5, 25)
    divisor = rng.choice([2, 3, 4, 5])
    total_after = start + crates * per_crate - damaged
    # Adjust damaged so total_after is cleanly divisible by divisor
    rem = total_after % divisor
    damaged += rem
    total_after -= rem
    if total_after <= 0:
        return None
    per_bin = total_after // divisor
    bonus = rng.randint(3, 18)
    final_val = per_bin + bonus
    # Independent verify
    if (start + crates * per_crate - damaged) // divisor + bonus != final_val:
        return None

    item = rng.choice(["glass lenses", "ceramic tiles", "brass bolts", "copper coils", "oak spindles"])
    q = (
        f"{person}'s workshop begins with {start} {item}. A shipment delivers {crates} crates holding {per_crate} {item} each, "
        f"then {damaged} defective pieces are discarded. The remaining stock is split evenly among {divisor} storage bins, "
        f"and {bonus} reserve pieces are added to the first bin. How many {item} end up in the first bin?"
    )
    if rng.random() < 0.3:
        distrs = [str(x) for x in _distinct_int_distractors(rng, final_val, 3)]
        opts_txt, gold_L, letters = _mc_pack(rng, str(final_val), distrs, "ABCD")
        q = f"{q}\n{opts_txt}"
        cot = (
            f"{t('given')} init {start} {t('sep')} ship {crates} {t('mul')} {per_crate} {t('sep')} drop {damaged}\n"
            f"{t('step')} add {t('assign')} {crates} {t('mul')} {per_crate} {t('eq')} {crates*per_crate} {t('sep')} sub_tot {t('assign')} {start} {t('add')} {crates*per_crate} {t('sub')} {damaged} {t('eq')} {total_after}\n"
            f"{t('step')} bin {t('assign')} {total_after} {t('div')} {divisor} {t('eq')} {per_bin} {t('sep')} fin {t('assign')} {per_bin} {t('add')} {bonus} {t('eq')} {final_val}\n"
            f"{t('check')} fin {t('eq')} {final_val} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Each bin receives {per_bin} pieces, plus {bonus} reserves gives {final_val}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    cot = (
        f"{t('given')} init {start} {t('sep')} ship {crates} {t('mul')} {per_crate} {t('sep')} drop {damaged}\n"
        f"{t('step')} added {t('assign')} {crates} {t('mul')} {per_crate} {t('eq')} {crates*per_crate}\n"
        f"{t('step')} net {t('assign')} {start} {t('add')} {crates*per_crate} {t('sub')} {damaged} {t('eq')} {total_after}\n"
        f"{t('step')} bin1 {t('assign')} {total_after} {t('div')} {divisor} {t('add')} {bonus} {t('eq')} {final_val}\n"
        f"{t('therefore')} {t('ans')} {final_val} {t('qed')}"
    )
    nl = f"After adding {crates*per_crate}, discarding {damaged}, dividing by {divisor}, and adding {bonus}, the first bin holds {final_val}. Answer: {final_val}"
    return _make_item(q, cot, nl, str(final_val), is_mc=False)


def gen_work_rate(rng: random.Random) -> dict | None:
    """Type 11: Combined work rates, two-phase jobs, and fill-and-drain tanks, Fraction verified."""
    sub = rng.choice(["combined_pair", "two_phase", "fill_drain"])
    p1, p2 = rng.sample(B_PEOPLE, 2)

    if sub == "combined_pair":
        tA = rng.randint(3, 18)
        tB = rng.randint(4, 24)
        if tA == tB:
            tB += 2
        rate = Fraction(1, tA) + Fraction(1, tB)
        ans = Fraction(1, 1) / rate
        if ans.denominator > 20:
            return None
        gold = fmt_rat(ans)
        job = rng.choice(["milling a timber batch", "cataloging a manuscript archive", "engraving copper plates", "assembling sensor arrays"])
        q = (
            f"Working alone at steady rates, {p1} finishes {job} in {tA} hours and {p2} finishes the same task in {tB} hours. "
            f"How many hours does it take when both work together? Give an integer or reduced fraction."
        )
        cot = (
            f"{t('given')} {t('time')} tA {t('assign')} {tA} {t('unit')} hr {t('sep')} tB {t('assign')} {tB} {t('unit')} hr\n"
            f"{t('step')} rA {t('assign')} 1 {t('div')} {tA} {t('sep')} rB {t('assign')} 1 {t('div')} {tB}\n"
            f"{t('step')} rTot {t('assign')} rA {t('add')} rB {t('eq')} {fmt_rat(rate)}\n"
            f"{t('step')} T {t('assign')} 1 {t('div')} rTot {t('eq')} {gold} {t('unit')} hr\n"
            f"{t('check')} rTot {t('mul')} T {t('eq')} 1 {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Their combined rate is {fmt_rat(rate)} job/hr, so together they finish in {gold} hours. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "two_phase":
        tA = rng.randint(6, 18)
        tB = rng.randint(5, 16)
        h1 = rng.randint(2, tA - 2)
        done1 = Fraction(h1, tA)
        rem = Fraction(1, 1) - done1
        rate_both = Fraction(1, tA) + Fraction(1, tB)
        h2 = rem / rate_both
        if h2 <= 0 or h2.denominator > 15:
            return None
        ask_total = rng.random() < 0.5
        ans = Fraction(h1, 1) + h2 if ask_total else h2
        gold = fmt_rat(ans)
        q = (
            f"Press A alone prints a monograph run in {tA} hours; Press B alone needs {tB} hours. "
            f"Press A operates alone for {h1} hours, after which Press B joins until completion. "
            f"{'What is the total elapsed time in hours' if ask_total else 'How many additional hours do both presses run together'} "
            f"(integer or reduced fraction)?"
        )
        cot = (
            f"{t('given')} {t('time')} tA {t('eq')} {tA} {t('unit')} hr {t('sep')} tB {t('eq')} {tB} {t('unit')} hr {t('sep')} solo {h1}\n"
            f"{t('step')} done1 {t('assign')} {h1} {t('div')} {tA} {t('eq')} {fmt_rat(done1)} {t('sep')} rem {t('assign')} 1 {t('sub')} done1 {t('eq')} {fmt_rat(rem)}\n"
            f"{t('step')} rAB {t('assign')} 1 {t('div')} {tA} {t('add')} 1 {t('div')} {tB} {t('eq')} {fmt_rat(rate_both)}\n"
            f"{t('step')} t2 {t('assign')} rem {t('div')} rAB {t('eq')} {fmt_rat(h2)}"
            + (f" {t('sep')} tot {t('assign')} {h1} {t('add')} {fmt_rat(h2)} {t('eq')} {gold}" if ask_total else "")
            + f"\n{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"After {h1} hours, {fmt_rat(rem)} of the job remains; together they need {fmt_rat(h2)} hours" + (f", for {gold} hours total" if ask_total else "") + f". Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # fill_drain
    t_fill = rng.randint(4, 12)
    t_drain = rng.randint(t_fill + 2, 24)
    net_rate = Fraction(1, t_fill) - Fraction(1, t_drain)
    if net_rate <= 0:
        return None
    ans = Fraction(1, 1) / net_rate
    if ans.denominator > 12:
        return None
    gold = fmt_rat(ans)
    vessel = rng.choice(["cistern", "reservoir", "storage vat", "holding basin", "water tank", "cooling silo"])
    q = (
        f"An intake valve fills a {vessel} in {t_fill} hours while a relief pipe drains a full {vessel} in {t_drain} hours. "
        f"If both remain open starting from an empty {vessel}, how many hours until it fills?"
    )
    if rng.random() < 0.35:
        distrs = _distinct_frac_distractors(rng, ans, 3)
        opts_txt, gold_L, letters = _mc_pack(rng, gold, distrs, "ABCD")
        q = f"{q}\n{opts_txt}"
        cot = (
            f"{t('given')} {t('time')} fill {t_fill} {t('unit')} hr {t('sep')} drain {t_drain} {t('unit')} hr\n"
            f"{t('step')} rNet {t('assign')} 1 {t('div')} {t_fill} {t('sub')} 1 {t('div')} {t_drain} {t('eq')} {fmt_rat(net_rate)}\n"
            f"{t('step')} T {t('assign')} 1 {t('div')} rNet {t('eq')} {gold} {t('unit')} hr\n"
            f"{t('check')} rNet {t('mul')} T {t('eq')} 1 {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"The net filling rate is {fmt_rat(net_rate)} cistern/hr, requiring {gold} hours. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    cot = (
        f"{t('given')} {t('time')} fill {t_fill} {t('unit')} hr {t('sep')} drain {t_drain} {t('unit')} hr\n"
        f"{t('step')} rNet {t('assign')} 1 {t('div')} {t_fill} {t('sub')} 1 {t('div')} {t_drain} {t('eq')} {fmt_rat(net_rate)}\n"
        f"{t('step')} T {t('assign')} 1 {t('div')} rNet {t('eq')} {gold} {t('unit')} hr\n"
        f"{t('check')} rNet {t('mul')} T {t('eq')} 1 {t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"The net rate is {fmt_rat(net_rate)} per hour, so the cistern fills in {gold} hours. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_mixing_blend(rng: random.Random) -> dict | None:
    """Type 12: Weighted solution concentrations, dilution, and 3-part blend pricing, Fraction verified."""
    sub = rng.choice(["two_solutions", "dilution", "three_blend"])

    if sub == "two_solutions":
        v1 = rng.choice([2, 3, 4, 5, 6, 8, 10])
        v2 = rng.choice([2, 3, 4, 5, 6, 8, 10])
        c1 = rng.choice([10, 15, 20, 25, 30, 35, 40])
        c2 = rng.choice([45, 50, 55, 60, 70, 75, 80])
        solute = Fraction(v1 * c1 + v2 * c2, 100)
        tot_v = v1 + v2
        pct = Fraction(v1 * c1 + v2 * c2, tot_v)
        if pct.denominator > 10:
            return None
        gold = fmt_rat(pct)
        substance = rng.choice(["saline solution", "citric acid solution", "sugar syrup", "antifreeze coolant"])
        q = (
            f"A chemist blends {v1} L of {c1}% {substance} with {v2} L of {c2}% {substance}. "
            f"What percentage concentration (number only, integer or reduced fraction) is the resulting mixture?"
        )
        cot = (
            f"{t('given')} {t('real')} {v1} {t('unit')} L @ {c1}% {t('sep')} {v2} {t('unit')} L @ {c2}%\n"
            f"{t('step')} s1 {t('assign')} {v1} {t('scale')} {c1} {t('eq')} {v1*c1} {t('sep')} s2 {t('assign')} {v2} {t('scale')} {c2} {t('eq')} {v2*c2}\n"
            f"{t('step')} V {t('assign')} {v1} {t('add')} {v2} {t('eq')} {tot_v} {t('unit')} L {t('sep')} S {t('assign')} {v1*c1} {t('add')} {v2*c2} {t('eq')} {v1*c1+v2*c2}\n"
            f"{t('step')} conc {t('assign')} S {t('div')} V {t('eq')} {gold}%\n"
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Total solute-percent weight is {v1*c1+v2*c2} across {tot_v} L, yielding {gold}%. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "dilution":
        v1 = rng.choice([4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20])
        c_hi = rng.choice([40, 45, 50, 60, 75, 80, 90])
        c_lo = rng.choice([10, 15, 20, 25, 30])
        if c_lo >= c_hi:
            return None
        w = Fraction(v1 * (c_hi - c_lo), c_lo)
        if w.denominator != 1 or w <= 0:
            return None
        wi = int(w)
        if Fraction(v1 * c_hi, v1 + wi) != Fraction(c_lo, 1):
            return None
        liq = rng.choice(["vinegar concentrate", "brine stock", "citric solution", "glycerol extract", "detergent base", "saline concentrate"])
        q = (
            f"How many liters of pure water must be added to {v1} L of a {c_hi}% {liq} "
            f"to dilute it to a {c_lo}% solution?"
        )
        cot = (
            f"{t('given')} V0 {t('assign')} {v1} {t('unit')} L {t('sep')} c0 {t('eq')} {c_hi}% {t('sep')} target {c_lo}%\n"
            f"{t('step')} solute {t('assign')} {v1} {t('mul')} {c_hi} {t('div')} 100 {t('eq')} {fmt_rat(Fraction(v1*c_hi,100))} {t('unit')} L\n"
            f"{t('step')} Vfin {t('assign')} {v1} {t('scale')} {c_hi} {t('div')} {c_lo} {t('eq')} {v1+wi} {t('unit')} L\n"
            f"{t('step')} water {t('assign')} {v1+wi} {t('sub')} {v1} {t('eq')} {wi} {t('unit')} L {t('check')} {t('eq')} {wi}\n"
            f"{t('therefore')} {t('ans')} {wi} {t('qed')}"
        )
        nl = f"The final volume must be {v1+wi} L, so {wi} L of pure water must be added. Answer: {wi}"
        return _make_item(q, cot, nl, str(wi), is_mc=False)

    # three_blend weighted average price per kg
    w1, w2, w3 = rng.randint(2, 6), rng.randint(2, 6), rng.randint(2, 6)
    p1, p2, p3 = rng.randint(8, 22), rng.randint(12, 30), rng.randint(15, 36)
    tot_w = w1 + w2 + w3
    tot_cost = w1 * p1 + w2 * p2 + w3 * p3
    avg = Fraction(tot_cost, tot_w)
    if avg.denominator > 8:
        return None
    gold = fmt_rat(avg)
    goods = rng.choice([("Darjeeling", "Assam", "Oolong", "tea"), ("Arabica", "Robusta", "Geisha", "coffee"), ("Almonds", "Walnuts", "Pecans", "nut mix")])
    g1, g2, g3, kind = goods
    q = (
        f"A roaster mixes {w1} kg of {g1} at ${p1}/kg, {w2} kg of {g2} at ${p2}/kg, and {w3} kg of {g3} at ${p3}/kg. "
        f"What is the exact blended cost per kilogram in dollars (integer or reduced fraction)?"
    )
    cot = (
        f"{t('given')} {t('unit')} kg {t('sep')} {w1}@{p1} {t('sep')} {w2}@{p2} {t('sep')} {w3}@{p3}\n"
        f"{t('step')} cost {t('assign')} {w1}{t('mul')}{p1} {t('add')} {w2}{t('mul')}{p2} {t('add')} {w3}{t('mul')}{p3} {t('eq')} {tot_cost}\n"
        f"{t('step')} mass {t('assign')} {w1} {t('add')} {w2} {t('add')} {w3} {t('eq')} {tot_w} {t('unit')} kg\n"
        f"{t('step')} avg {t('assign')} {tot_cost} {t('div')} {tot_w} {t('scale')} 1 {t('eq')} {gold} {t('unit')} $/kg\n"
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"Total cost is ${tot_cost} for {tot_w} kg, giving ${gold}/kg. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_percent_discount(rng: random.Random) -> dict | None:
    """Type 13: Compound discounts, tax + fees, markup-then-discount, and reverse list price."""
    sub = rng.choice(["compound_fee", "markup_discount", "reverse_price"])

    if sub == "compound_fee":
        base = rng.choice([100, 120, 150, 160, 200, 240, 250, 300, 400, 500])
        d1 = rng.choice([10, 15, 20, 25])
        tax = rng.choice([5, 8, 10])
        fee = rng.randint(4, 25)
        after_d = Fraction(base * (100 - d1), 100)
        after_t = after_d * Fraction(100 + tax, 100)
        tot = after_t + fee
        if tot.denominator != 1:
            return None
        ans = int(tot)
        item = rng.choice(["drafting table", "brass barometer", "field microscope", "espresso grinder", "leather satchel"])
        q = (
            f"A {item} lists for ${base}. A store applies a {d1}% discount, then adds {tax}% sales tax to the discounted price, "
            f"plus a flat ${fee} shipping charge. What is the final total in dollars?"
        )
        cot = (
            f"{t('given')} list {base} {t('unit')} USD {t('sep')} disc {d1}% {t('sep')} tax {tax}% {t('sep')} fee {fee}\n"
            f"{t('step')} p1 {t('assign')} {base} {t('scale')} (100 {t('sub')} {d1}) {t('div')} 100 {t('eq')} {fmt_rat(after_d)}\n"
            f"{t('step')} p2 {t('assign')} p1 {t('mul')} (100 {t('add')} {tax}) {t('div')} 100 {t('eq')} {fmt_rat(after_t)}\n"
            f"{t('step')} tot {t('assign')} p2 {t('add')} {fee} {t('eq')} {ans} {t('unit')} USD\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"After the {d1}% discount (${fmt_rat(after_d)}), {tax}% tax (${fmt_rat(after_t)}), and ${fee} shipping, the total is ${ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "markup_discount":
        cost = rng.choice([80, 100, 120, 140, 150, 160, 180, 200, 240, 250, 300, 360, 400, 500])
        mk = rng.choice([20, 25, 30, 40, 50, 60])
        dc = rng.choice([10, 15, 20, 25, 30])
        marked = Fraction(cost * (100 + mk), 100)
        sold = marked * Fraction(100 - dc, 100)
        profit = sold - cost
        if profit.denominator != 1:
            return None
        ans = int(profit)
        good = rng.choice(["woven rug", "bronze lamp", "walnut desk", "porcelain vase", "leather armchair", "brass clock"])
        q = (
            f"A dealer buys a {good} for ${cost}, marks the price up by {mk}%, and later sells it at a {dc}% seasonal discount off the marked price. "
            f"What is the net profit (or negative for loss) in dollars?"
        )
        cot = (
            f"{t('given')} cost {cost} {t('unit')} USD {t('sep')} markup +{mk}% {t('sep')} disc -{dc}%\n"
            f"{t('step')} marked {t('assign')} {cost} {t('scale')} (100 {t('add')} {mk}) {t('div')} 100 {t('eq')} {fmt_rat(marked)}\n"
            f"{t('step')} sold {t('assign')} marked {t('mul')} (100 {t('sub')} {dc}) {t('div')} 100 {t('eq')} {fmt_rat(sold)}\n"
            f"{t('step')} net {t('assign')} sold {t('sub')} {cost} {t('eq')} {ans} {t('unit')} USD\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"The marked price is ${fmt_rat(marked)}, the sale price is ${fmt_rat(sold)}, so net profit is ${ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    # reverse_price
    orig = rng.choice([80, 100, 120, 160, 200, 240, 280, 300, 320, 360, 400, 480, 500, 600])
    d1 = rng.choice([10, 20, 25])
    d2 = rng.choice([10, 20, 25])
    factor = Fraction(100 - d1, 100) * Fraction(100 - d2, 100)
    final_p = orig * factor
    if final_p.denominator != 1:
        return None
    fp = int(final_p)
    if Fraction(fp, 1) / factor != orig:
        return None
    item_rp = rng.choice(["telescope", "sextant", "chronometer", "camera lens", "espresso machine", "violin bow"])
    q = (
        f"After a {d1}% clearance markdown followed by an extra {d2}% coupon, a {item_rp} costs ${fp}. "
        f"What was its original list price in dollars?"
    )
    if rng.random() < 0.35:
        distrs = [str(x) for x in _distinct_int_distractors(rng, orig, 3)]
        opts_txt, gold_L, letters = _mc_pack(rng, str(orig), distrs, "ABCD")
        q = f"{q}\n{opts_txt}"
        cot = (
            f"{t('given')} final {fp} {t('unit')} USD {t('sep')} {t('scale')} (1-{d1}%){t('mul')}(1-{d2}%)\n"
            f"{t('step')} f {t('assign')} {100-d1} {t('mul')} {100-d2} {t('div')} 10000 {t('eq')} {fmt_rat(factor)}\n"
            f"{t('step')} orig {t('assign')} {fp} {t('div')} f {t('eq')} {orig} {t('unit')} USD\n"
            f"{t('check')} {orig} {t('mul')} f {t('eq')} {fp} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Dividing ${fp} by the combined factor {fmt_rat(factor)} recovers ${orig}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    cot = (
        f"{t('given')} final {fp} {t('unit')} USD {t('sep')} {t('scale')} (1-{d1}%){t('mul')}(1-{d2}%)\n"
        f"{t('step')} f {t('assign')} {100-d1} {t('mul')} {100-d2} {t('div')} 10000 {t('eq')} {fmt_rat(factor)}\n"
        f"{t('step')} orig {t('assign')} {fp} {t('div')} f {t('eq')} {orig} {t('unit')} USD\n"
        f"{t('check')} {orig} {t('mul')} f {t('eq')} {fp} {t('therefore')} {t('ans')} {orig} {t('qed')}"
    )
    nl = f"The combined retention factor is {fmt_rat(factor)}, so the original price was ${orig}. Answer: {orig}"
    return _make_item(q, cot, nl, str(orig), is_mc=False)


def gen_unit_conversion(rng: random.Random) -> dict | None:
    """Type 14: Multi-hop dimensional analysis (speed/rate, area/volume, travel time)."""
    sub = rng.choice(["speed_conv", "area_conv", "flow_conv", "travel_time"])

    if sub == "speed_conv":
        k = rng.randint(2, 48)
        kmh = k * 18  # clean multiple of 3.6 -> exact m/s = 5*k
        ms = 5 * k
        if Fraction(kmh * 1000, 3600) != Fraction(ms, 1):
            return None
        veh = rng.choice([
            "express ferry", "maglev shuttle", "weather balloon", "delivery drone", "glider",
            "railcar", "catamaran", "cargo airship", "test sled", "hydrofoil", "monoplane", "racing kayak",
        ])
        place = rng.choice(B_PLACES)
        q = f"Near {place}, a {veh} travels steadily at {kmh} km/h. Convert this speed into meters per second (m/s)."
        cot = (
            f"{t('given')} v {t('assign')} {kmh} {t('unit')} km/h {t('sep')} {t('recall')} 1km{t('eq')}1000m {t('and')} 1h{t('eq')}3600s\n"
            f"{t('step')} {t('dist')} m_hr {t('assign')} {kmh} {t('mul')} 1000 {t('eq')} {kmh*1000} {t('unit')} m/h\n"
            f"{t('step')} v_ms {t('assign')} {kmh*1000} {t('div')} 3600 {t('scale')} 1 {t('eq')} {ms} {t('unit')} m/s\n"
            f"{t('check')} {ms} {t('mul')} 3600 {t('div')} 1000 {t('eq')} {kmh} {t('therefore')} {t('ans')} {ms} {t('qed')}"
        )
        nl = f"Multiplying {kmh} km/h by 1000/3600 gives {ms} m/s. Answer: {ms}"
        return _make_item(q, cot, nl, str(ms), is_mc=False)

    if sub == "area_conv":
        L = rng.randint(2, 9)
        W = rng.randint(2, 8)
        area_m2 = L * W
        area_cm2 = area_m2 * 10000
        tile_cm2 = rng.choice([100, 200, 250, 400, 500])
        if area_cm2 % tile_cm2 != 0:
            return None
        n_tiles = area_cm2 // tile_cm2
        q = (
            f"A rectangular courtyard measures {L} m by {W} m. How many square-centimeter tiles of area {tile_cm2} cm^2 each "
            f"are required to cover the entire courtyard with no waste?"
        )
        cot = (
            f"{t('given')} {t('area')} {L}{t('mul')}{W} {t('unit')} m^2 {t('sep')} {t('recall')} 1m{t('eq')}100cm\n"
            f"{t('step')} A_m2 {t('assign')} {L} {t('mul')} {W} {t('eq')} {area_m2} {t('unit')} m^2\n"
            f"{t('step')} A_cm2 {t('assign')} A_m2 {t('scale')} 10000 {t('eq')} {area_cm2} {t('unit')} cm^2\n"
            f"{t('step')} tiles {t('assign')} {area_cm2} {t('div')} {tile_cm2} {t('eq')} {n_tiles}\n"
            f"{t('therefore')} {t('ans')} {n_tiles} {t('qed')}"
        )
        nl = f"The area is {area_m2} m^2 = {area_cm2} cm^2, requiring {n_tiles} tiles. Answer: {n_tiles}"
        return _make_item(q, cot, nl, str(n_tiles), is_mc=False)

    if sub == "flow_conv":
        # L/min -> mL/s: 1 L/min = 1000/60 = 50/3 mL/s; choose L/min multiple of 3
        lpm = rng.randint(2, 85) * 3
        mls = (lpm * 1000) // 60
        if Fraction(lpm * 1000, 60) != Fraction(mls, 1):
            return None
        pump = rng.choice(["hydro-pump", "cooling manifold", "siphon line", "irrigation valve", "filtration rig", "ballast pump"])
        fluid = rng.choice(["brine", "coolant", "mineral water", "solvent", "distillate", "nutrient mix"])
        q = f"A {pump} moves {fluid} at {lpm} liters per minute. Express this flow rate in milliliters per second (mL/s)."
        cot = (
            f"{t('given')} Q {t('assign')} {lpm} {t('unit')} L/min {t('sep')} {t('recall')} 1L{t('eq')}1000mL {t('and')} 1min{t('eq')}60s\n"
            f"{t('step')} ml_min {t('assign')} {lpm} {t('mul')} 1000 {t('eq')} {lpm*1000} {t('unit')} mL/min\n"
            f"{t('step')} ml_s {t('assign')} {lpm*1000} {t('div')} 60 {t('scale')} 1 {t('eq')} {mls} {t('unit')} mL/s\n"
            f"{t('check')} {mls} {t('mul')} 60 {t('div')} 1000 {t('eq')} {lpm} {t('therefore')} {t('ans')} {mls} {t('qed')}"
        )
        nl = f"Converting liters to mL and minutes to seconds yields {mls} mL/s. Answer: {mls}"
        return _make_item(q, cot, nl, str(mls), is_mc=False)

    # travel_time: dist in km, speed in m/s -> time in minutes
    speed_ms = rng.choice([10, 12, 15, 20, 25, 30])
    mins = rng.choice([10, 15, 20, 25, 30, 40, 45, 50])
    dist_m = speed_ms * mins * 60
    if dist_m % 1000 != 0:
        return None
    dist_km = dist_m // 1000
    if Fraction(dist_km * 1000, speed_ms * 60) != Fraction(mins, 1):
        return None
    q = f"A commuter train covers {dist_km} km at a constant speed of {speed_ms} m/s. How many minutes does the journey take?"
    cot = (
        f"{t('given')} {t('dist')} {dist_km} {t('unit')} km {t('sep')} v {t('assign')} {speed_ms} {t('unit')} m/s {t('sep')} {t('recall')} 1km{t('eq')}1000m\n"
        f"{t('step')} d_m {t('assign')} {dist_km} {t('scale')} 1000 {t('eq')} {dist_m} {t('unit')} m\n"
        f"{t('step')} t_s {t('assign')} {dist_m} {t('div')} {speed_ms} {t('eq')} {mins*60} {t('unit')} s\n"
        f"{t('step')} {t('time')} t_min {t('assign')} {mins*60} {t('div')} 60 {t('eq')} {mins} {t('unit')} min\n"
        f"{t('therefore')} {t('ans')} {mins} {t('qed')}"
    )
    nl = f"{dist_km} km = {dist_m} m takes {mins*60} seconds, which is {mins} minutes. Answer: {mins}"
    return _make_item(q, cot, nl, str(mins), is_mc=False)

# ===========================================================================
# GROUP 4: NUMBER THEORY / COMBINATORICS / PROBABILITY (Types 15-18)
# ===========================================================================

def gen_number_theory(rng: random.Random) -> dict | None:
    """Type 15: Modular power cycles, GCD/LCM, 2-modulus CRT, and Legendre n! trailing zeros."""
    sub = rng.choice(["mod_pow", "gcd_lcm", "crt_pair", "fact_zeros"])

    if sub == "mod_pow":
        m = rng.choice([7, 9, 10, 11, 12, 13])
        base = rng.randint(2, m - 1)
        if math.gcd(base, m) != 1:
            return None
        # Compute cycle period of base^k mod m
        period = 1
        cur = base % m
        while cur != 1 and period < 20:
            cur = (cur * base) % m
            period += 1
        if cur != 1:
            return None
        exp = rng.randint(25, 195)
        r = exp % period
        ans = pow(base, exp, m)
        if pow(base, r, m) != ans:
            return None
        q = rng.choice([
            f"Find the remainder when {base}^{exp} is divided by {m}.",
            f"Compute {base}^{exp} mod {m} using modular cycles.",
        ])
        cot = (
            f"{t('given')} {t('int')} {base} {t('pow')} {exp} {t('mod')} {m}\n"
            f"{t('step')} period {t('assign')} {period} {t('because')} {base} {t('pow')} {period} {t('mod')} {m} {t('eq')} 1\n"
            f"{t('step')} q {t('assign')} {t('floor')} ({exp} {t('div')} {period}) {t('eq')} {exp // period} {t('sep')} r {t('assign')} {exp} {t('mod')} {period} {t('eq')} {r}\n"
            f"{t('step')} res {t('assign')} {base} {t('pow')} {r} {t('mod')} {m} {t('eq')} {ans} {t('check')} {t('eq')} {ans}\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"Since {base}^{period} = 1 (mod {m}) and {exp} mod {period} = {r}, the remainder is {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "gcd_lcm":
        g = rng.randint(3, 14)
        u, v = rng.sample([2, 3, 4, 5, 7, 8, 9, 11], 2)
        if math.gcd(u, v) != 1:
            return None
        a, b = g * u, g * v
        g_chk = math.gcd(a, b)
        l_chk = math.lcm(a, b)
        if g_chk != g or g_chk * l_chk != a * b:
            return None
        ask_sum = rng.random() < 0.5
        if ask_sum:
            ans = g_chk + l_chk
            q = f"For the integers {a} and {b}, compute gcd({a}, {b}) + lcm({a}, {b})."
            cot = (
                f"{t('given')} {t('int')} a {t('assign')} {a} {t('sep')} b {t('assign')} {b}\n"
                f"{t('step')} g {t('assign')} {t('gcd')} ({a}, {b}) {t('eq')} {g_chk}\n"
                f"{t('step')} L {t('assign')} {t('lcm')} ({a}, {b}) {t('eq')} ({a} {t('mul')} {b}) {t('div')} {g_chk} {t('eq')} {l_chk}\n"
                f"{t('step')} tot {t('assign')} g {t('add')} L {t('eq')} {ans} {t('check')} g{t('mul')}L {t('eq')} {a*b}\n"
                f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
            )
            nl = f"gcd({a}, {b}) = {g_chk} and lcm({a}, {b}) = {l_chk}, summing to {ans}. Answer: {ans}"
        else:
            ans = l_chk
            q = (
                f"Two coastal lighthouses flash every {a} seconds and every {b} seconds respectively. "
                f"If they flash together now, how many seconds until their next simultaneous flash?"
            )
            cot = (
                f"{t('given')} {t('int')} T1 {t('assign')} {a} {t('sep')} T2 {t('assign')} {b}\n"
                f"{t('step')} g {t('assign')} {t('gcd')} ({a}, {b}) {t('eq')} {g_chk}\n"
                f"{t('step')} L {t('assign')} {t('lcm')} ({a}, {b}) {t('eq')} ({a} {t('mul')} {b}) {t('div')} {g_chk} {t('eq')} {l_chk}\n"
                f"{t('check')} {l_chk} {t('mod')} {a} {t('eq')} 0 {t('and')} {l_chk} {t('mod')} {b} {t('eq')} 0\n"
                f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
            )
            nl = f"They next coincide after lcm({a}, {b}) = {ans} seconds. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "crt_pair":
        m1, m2 = rng.choice([(5, 7), (5, 8), (6, 7), (7, 9), (7, 11), (8, 9), (8, 11), (9, 10)])
        r1 = rng.randint(1, m1 - 1)
        r2 = rng.randint(1, m2 - 1)
        sols = [x for x in range(1, m1 * m2 + 1) if x % m1 == r1 and x % m2 == r2]
        if len(sols) != 1:
            return None
        ans = sols[0]
        k = (ans - r1) // m1
        q = (
            f"Find the smallest integer x > 0 with x ≡ {r1} (mod {m1}) "
            f"and x ≡ {r2} (mod {m2})."
        )
        cot = (
            f"{t('given')} {t('int')} n {t('mod')} {m1} {t('eq')} {r1} {t('and')} n {t('mod')} {m2} {t('eq')} {r2}\n"
            f"{t('step')} {t('let')} n {t('assign')} {m1} {t('mul')} k {t('add')} {r1} {t('sep')} {t('gcd')} ({m1},{m2}) {t('eq')} 1\n"
            f"{t('step')} k {t('assign')} {k} {t('impl')} n {t('assign')} {m1} {t('mul')} {k} {t('add')} {r1} {t('eq')} {ans}\n"
            f"{t('check')} {ans} {t('mod')} {m2} {t('eq')} {r2} {t('and')} {t('satisf')} {t('true')}\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"Testing n = {m1}k + {r1} gives k = {k}, so the smallest solution is {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    # fact_zeros: Legendre formula for trailing zeros of n! (exercises factorial + floor!)
    n = rng.randint(25, 495)
    z1 = n // 5
    z2 = n // 25
    z3 = n // 125
    ans = z1 + z2 + z3
    # Independent verification via exact factorial string
    f_val = math.factorial(n)
    exact_z = len(str(f_val)) - len(str(f_val).rstrip("0"))
    if exact_z != ans:
        return None
    q = rng.choice([
        f"How many trailing zeros terminate the base-10 decimal expansion of {n}!?",
        f"Determine the exact number of ending zeros in {n}! (written in base 10).",
        f"Count the trailing zero digits at the end of {n}!.",
    ])
    cot = (
        f"{t('given')} {t('int')} N {t('assign')} {n} {t('factorial')} {t('sep')} {t('find')} v5(N)\n"
        f"{t('step')} c1 {t('assign')} {t('floor')} ({n} {t('div')} 5) {t('eq')} {z1} {t('sep')} c2 {t('assign')} {t('floor')} ({n} {t('div')} 25) {t('eq')} {z2}\n"
        f"{t('step')} c3 {t('assign')} {t('floor')} ({n} {t('div')} 125) {t('eq')} {z3} {t('sep')} tot {t('assign')} c1 {t('add')} c2 {t('add')} c3 {t('eq')} {ans}\n"
        f"{t('check')} {t('sum')} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}"
    )
    nl = f"By Legendre's formula, floor({n}/5) + floor({n}/25) + floor({n}/125) = {z1} + {z2} + {z3} = {ans}. Answer: {ans}"
    return _make_item(q, cot, nl, str(ans), is_mc=False)


def gen_counting_combinatorics(rng: random.Random) -> dict | None:
    """Type 16: Committees, multinomial/anagram arrangements, stars-and-bars partitions."""
    sub = rng.choice(["committee_choose", "anagram_fact", "stars_bars_part", "perm_product"])

    if sub == "committee_choose":
        nA = rng.randint(4, 8)
        nB = rng.randint(4, 8)
        kA = rng.randint(2, min(4, nA - 1))
        kB = rng.randint(2, min(4, nB - 1))
        cA = math.comb(nA, kA)
        cB = math.comb(nB, kB)
        ans = cA * cB
        roles = rng.choice([("chemists", "biologists"), ("engineers", "architects"), ("violinists", "cellists"), ("pilots", "navigators")])
        r1, r2 = roles
        q = (
            f"A selection board chooses {kA} {r1} out of {nA} applicants alongside {kB} {r2} out of {nB} applicants. "
            f"Count the total number of distinct boards possible."
        )
        cot = (
            f"{t('given')} {nA} {r1} {t('sep')} {nB} {r2} {t('sep')} pick ({kA},{kB})\n"
            f"{t('step')} w1 {t('assign')} {nA} {t('choose')} {kA} {t('eq')} {cA} {t('sep')} w2 {t('assign')} {nB} {t('choose')} {kB} {t('eq')} {cB}\n"
            f"{t('step')} tot {t('assign')} w1 {t('mul')} w2 {t('eq')} {ans} {t('check')} {t('prod')} {t('eq')} {ans}\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"There are C({nA},{kA}) * C({nB},{kB}) = {cA} * {cB} = {ans} distinct panels. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "anagram_fact":
        # Distinct multiset arrangements: n! / (a! * b! * c!)
        a = rng.randint(2, 5)
        b = rng.randint(2, 4)
        c = rng.randint(1, 3)
        n = a + b + c
        if n > 10:
            return None
        num = math.factorial(n)
        den = math.factorial(a) * math.factorial(b) * math.factorial(c)
        ans = num // den
        if math.comb(n, a) * math.comb(n - a, b) != ans:
            return None
        c_names = rng.sample(B_COLORS, 3)
        obj_nm = rng.choice(["pennants", "tiles", "beads", "lanterns", "marbles", "blocks", "chips"])
        q = (
            f"How many distinct linear sequences can be formed from {a} identical {c_names[0]} {obj_nm}, "
            f"{b} identical {c_names[1]} {obj_nm}, and {c} identical {c_names[2]} {obj_nm} ({n} total)?"
        )
        cot = (
            f"{t('given')} {t('partition')} {n} flags: ({a},{b},{c})\n"
            f"{t('step')} num {t('assign')} {n} {t('factorial')} {t('eq')} {num}\n"
            f"{t('step')} den {t('assign')} {a} {t('factorial')} {t('mul')} {b} {t('factorial')} {t('mul')} {c} {t('factorial')} {t('eq')} {den}\n"
            f"{t('step')} ways {t('assign')} num {t('div')} den {t('eq')} {ans} {t('check')} {t('eq')} {ans}\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"The number of multinomial arrangements is {n}! / ({a}!{b}!{c}!) = {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "stars_bars_part":
        K = rng.randint(3, 6)
        N = rng.randint(K + 3, K + 11)
        ans = math.comb(N - 1, K - 1)
        if math.comb(N - 1, K - 1) != ans:
            return None
        tok_nm = rng.choice(["bronze coins", "glass tokens", "wax seals", "gold beads", "ivory counters", "copper washers"])
        bin_nm = rng.choice(["chests", "drawers", "envelopes", "pouches", "trays", "jars"])
        q = (
            f"How many ways can {N} identical {tok_nm} be distributed among {K} labeled {bin_nm} "
            f"so that every container gets at least 1?"
        )
        cot = (
            f"{t('given')} {t('partition')} {N} coins into {K} bins ({t('geq')} 1)\n"
            f"{t('step')} n_eff {t('assign')} {N} {t('sub')} 1 {t('eq')} {N-1} {t('sep')} k_eff {t('assign')} {K} {t('sub')} 1 {t('eq')} {K-1}\n"
            f"{t('step')} ways {t('assign')} {N-1} {t('choose')} {K-1} {t('eq')} {ans} {t('check')} {t('eq')} {ans}\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"By stars-and-bars with positive parts, there are C({N-1}, {K-1}) = {ans} partitions. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    # perm_product: P(n, k) = n! / (n-k)! for podium / password without repetition
    n = rng.randint(6, 10)
    k = rng.randint(3, 4)
    ans = math.perm(n, k)
    f_n = math.factorial(n)
    f_nk = math.factorial(n - k)
    if f_n // f_nk != ans:
        return None
    factors = [n - i for i in range(k)]
    prod_sym = f" {t('mul')} ".join(str(x) for x in factors)
    q = (
        f"From {n} distinct gemstones, {k} are selected in order to fill {k} numbered display pedestals (no repeats). "
        f"How many ordered arrangements are possible?"
    )
    if rng.random() < 0.3:
        distrs = [str(x) for x in _distinct_int_distractors(rng, ans, 3)]
        opts_txt, gold_L, letters = _mc_pack(rng, str(ans), distrs, "ABCD")
        q = f"{q}\n{opts_txt}"
        cot = (
            f"{t('given')} {n} items {t('sep')} {k} ordered slots\n"
            f"{t('step')} P {t('assign')} {n} {t('factorial')} {t('div')} ({n} {t('sub')} {k}) {t('factorial')}\n"
            f"{t('step')} {t('prod')} {prod_sym} {t('eq')} {ans} {t('check')} {f_n} {t('div')} {f_nk} {t('eq')} {ans}\n"
            f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"There are P({n},{k}) = {n}!/{n-k}! = {ans} ordered arrangements. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    cot = (
        f"{t('given')} {n} items {t('sep')} {k} ordered slots\n"
        f"{t('step')} P {t('assign')} {n} {t('factorial')} {t('div')} ({n} {t('sub')} {k}) {t('factorial')}\n"
        f"{t('step')} {t('prod')} {prod_sym} {t('eq')} {ans} {t('check')} {f_n} {t('div')} {f_nk} {t('eq')} {ans}\n"
        f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
    )
    nl = f"The number of permutations is {n}! / {n-k}! = {ans}. Answer: {ans}"
    return _make_item(q, cot, nl, str(ans), is_mc=False)


def gen_probability(rng: random.Random) -> dict | None:
    """Type 17: Finite sample space (urns, dice, binomial, expected matches), Fraction verified."""
    sub = rng.choice(["urn_hypergeom", "dice_filter", "urn_expect_draw", "ordered_perm_prob"])

    if sub == "urn_hypergeom":
        r = rng.randint(3, 7)
        b = rng.randint(3, 7)
        tot = r + b
        k = rng.choice([2, 3])
        if k > r or k > b:
            return None
        mode = rng.choice(["all_red", "at_least_one_red"])
        denom = math.comb(tot, k)
        if mode == "all_red":
            num = math.comb(r, k)
            p = Fraction(num, denom)
            gold = fmt_rat(p)
            q = (
                f"A velvet bag contains {r} crimson marbles and {b} cobalt marbles. "
                f"If {k} marbles are drawn without replacement, what is the probability that all {k} are crimson? "
                f"Give a reduced fraction."
            )
            cot = (
                f"{t('given')} urn {r} red {t('add')} {b} blue {t('eq')} {tot} {t('sep')} draw {k}\n"
                f"{t('step')} fav {t('assign')} {r} {t('choose')} {k} {t('eq')} {num} {t('sep')} all {t('assign')} {tot} {t('choose')} {k} {t('eq')} {denom}\n"
                f"{t('step')} {t('prob')} E {t('assign')} fav {t('div')} all {t('eq')} {gold} {t('check')} {t('eq')} {gold}\n"
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
            )
            nl = f"The probability is C({r},{k}) / C({tot},{k}) = {num}/{denom} = {gold}. Answer: {gold}"
            return _make_item(q, cot, nl, gold, is_mc=False)
        else:
            none_r = math.comb(b, k)
            p_none = Fraction(none_r, denom)
            p = Fraction(1, 1) - p_none
            gold = fmt_rat(p)
            q = (
                f"An urn holds {r} amber tokens and {b} pewter tokens. "
                f"Drawing {k} tokens without replacement, what is the probability of getting at least one amber token? "
                f"Respond as a reduced fraction."
            )
            cot = (
                f"{t('given')} urn {r} amber {t('add')} {b} pewter {t('eq')} {tot} {t('sep')} draw {k}\n"
                f"{t('step')} all {t('assign')} {tot} {t('choose')} {k} {t('eq')} {denom} {t('sep')} none {t('assign')} {b} {t('choose')} {k} {t('eq')} {none_r}\n"
                f"{t('step')} {t('prob')} E {t('assign')} 1 {t('sub')} (none {t('div')} all) {t('eq')} {gold} {t('check')} {t('eq')} {gold}\n"
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
            )
            nl = f"Using the complement, 1 - C({b},{k})/C({tot},{k}) = 1 - {fmt_rat(p_none)} = {gold}. Answer: {gold}"
            return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "dice_filter":
        s1 = rng.choice([6, 8])
        s2 = rng.choice([6, 8])
        outcomes = [(a, b) for a in range(1, s1 + 1) for b in range(1, s2 + 1)]
        target_sum = rng.randint(5, s1 + s2 - 3)
        cmp_kind = rng.choice(["eq", "geq"])
        if cmp_kind == "eq":
            fav = [o for o in outcomes if o[0] + o[1] == target_sum]
            cond_nl = f"equals {target_sum}"
            cond_sym = f"a {t('add')} b {t('eq')} {target_sum}"
        else:
            fav = [o for o in outcomes if o[0] + o[1] >= target_sum]
            cond_nl = f"is at least {target_sum}"
            cond_sym = f"a {t('add')} b {t('geq')} {target_sum}"
        if not fav or len(fav) == len(outcomes):
            return None
        p = Fraction(len(fav), len(outcomes))
        gold = fmt_rat(p)
        q = (
            f"An unbiased {s1}-face die and an unbiased {s2}-face die (faces 1..{s1} and 1..{s2}) are cast simultaneously. "
            f"Find the reduced-fraction probability that their combined roll {cond_nl}."
        )
        cot = (
            f"{t('given')} {t('prob')} space S {t('assign')} {s1} {t('mul')} {s2} {t('eq')} {len(outcomes)}\n"
            f"{t('step')} F {t('assign')} {t('filter')} ({cond_sym}) {t('sep')} {t('card')} F {t('eq')} {len(fav)}\n"
            f"{t('step')} {t('prob')} F {t('assign')} {len(fav)} {t('div')} {len(outcomes)} {t('eq')} {gold} {t('check')} {t('eq')} {gold}\n"
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Exactly {len(fav)} of {len(outcomes)} equally likely pairs qualify, giving probability {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "urn_expect_draw":
        # Expected number of red marbles when drawing k from r red + b blue: E = k * r / (r+b)
        # Also exercises `expect` in `probability` so `expect` spans >= 2 families!
        r = rng.randint(3, 8)
        b = rng.randint(3, 8)
        tot = r + b
        k = rng.randint(2, min(5, tot - 1))
        # Independent exact hypergeometric expectation sum over j = 0..k
        denom = math.comb(tot, k)
        exp_exact = Fraction(0, 1)
        for j in range(0, k + 1):
            if j <= r and (k - j) <= b:
                exp_exact += Fraction(j * math.comb(r, j) * math.comb(b, k - j), denom)
        if exp_exact != Fraction(k * r, tot):
            return None
        gold = fmt_rat(exp_exact)
        q = (
            f"A box holds {r} gold coins and {b} silver coins. If {k} coins are sampled uniformly without replacement, "
            f"what is the expected number of gold coins drawn? Answer as an integer or reduced fraction."
        )
        cot = (
            f"{t('given')} urn {r} gold {t('add')} {b} silver {t('eq')} {tot} {t('sep')} sample k {t('assign')} {k}\n"
            f"{t('step')} {t('prob')} each_gold {t('assign')} {r} {t('div')} {tot} {t('sep')} {t('choose')} total {denom}\n"
            f"{t('step')} {t('expect')} X {t('assign')} {t('sum')} {k} {t('mul')} ({r} {t('div')} {tot}) {t('eq')} {gold}\n"
            f"{t('check')} {t('expect')} X {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"By linearity of expectation, E[gold] = {k} * {r}/{tot} = {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # ordered_perm_prob: probability specific 2 people sit adjacent in random lineup of n (exercises factorial + prob)
    n = rng.randint(4, 8)
    tot_p = math.factorial(n)
    fav_p = 2 * math.factorial(n - 1)
    p = Fraction(fav_p, tot_p)
    if p != Fraction(2, n):
        return None
    gold = fmt_rat(p)
    p1, p2 = rng.sample(B_PEOPLE, 2)
    q = (
        f"{n} delegates including {p1} and {p2} are seated uniformly at random in a single row of {n} chairs. "
        f"What is the probability that {p1} and {p2} sit immediately next to each other? Give a reduced fraction."
    )
    cot = (
        f"{t('given')} {n} seats {t('sep')} {t('prob')} adj({p1},{p2})\n"
        f"{t('step')} all {t('assign')} {n} {t('factorial')} {t('eq')} {tot_p}\n"
        f"{t('step')} fav {t('assign')} 2 {t('mul')} ({n} {t('sub')} 1) {t('factorial')} {t('eq')} {fav_p}\n"
        f"{t('step')} {t('prob')} E {t('assign')} fav {t('div')} all {t('eq')} {gold} {t('check')} 2 {t('div')} {n} {t('eq')} {gold}\n"
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"Treating {p1} and {p2} as a paired block yields 2*({n}-1)! / {n}! = {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_conditional_expectation(rng: random.Random) -> dict | None:
    """Type 18: Conditional probability P(A|B), conditional expectation E[X|B], and payoff E[X]."""
    sub = rng.choice(["cond_dice_expect", "bayes_table_cond", "cond_urn_expect", "game_expect_mc"])

    if sub == "cond_dice_expect":
        person = rng.choice(B_PEOPLE)
        sides = rng.choice([6, 8])
        lo = rng.randint(2, sides - 2)
        cond_type = rng.choice(["min_geq", "max_leq", "sum_geq"])
        all_o = [(a, b) for a in range(1, sides + 1) for b in range(1, sides + 1)]
        if cond_type == "min_geq":
            B = [o for o in all_o if min(o) >= lo]
            b_nl = f"both dice show at least {lo}"
            b_sym = f"{t('min')}(d1,d2) {t('geq')} {lo}"
        elif cond_type == "max_leq":
            hi = rng.randint(3, sides - 1)
            B = [o for o in all_o if max(o) <= hi]
            b_nl = f"neither die exceeds {hi}"
            b_sym = f"{t('max')}(d1,d2) {t('leq')} {hi}"
        else:
            thr = rng.randint(sides + 1, 2 * sides - 2)
            B = [o for o in all_o if o[0] + o[1] >= thr]
            b_nl = f"the sum is at least {thr}"
            b_sym = f"(d1{t('add')}d2) {t('geq')} {thr}"
        if len(B) < 3:
            return None
        tot_sum = sum(a + b for a, b in B)
        ans = Fraction(tot_sum, len(B))
        gold = fmt_rat(ans)
        q = (
            f"{person} tosses a pair of unbiased {sides}-face polyhedra labeled 1 through {sides}. "
            f"Conditioned on knowing {b_nl}, compute the expected value of their face total (integer or reduced fraction)."
        )
        cot = (
            f"{t('given')} 2 {sides}-dice {t('sep')} {t('cond')} B:({b_sym})\n"
            f"{t('step')} B {t('assign')} {t('filter')} ({b_sym}) {t('sep')} {t('card')} B {t('eq')} {len(B)}\n"
            f"{t('step')} S {t('assign')} {t('sum')} (d1{t('add')}d2) {t('in')} B {t('eq')} {tot_sum}\n"
            f"{t('step')} {t('expect')} [d1{t('add')}d2 {t('cond')} B] {t('assign')} {tot_sum} {t('div')} {len(B)} {t('eq')} {gold}\n"
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Across the {len(B)} qualifying pairs, the sums total {tot_sum}, so the conditional expectation is {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "bayes_table_cond":
        # Two machines / suppliers with exact integer counts -> P(A | Defective)
        n1 = rng.choice([40, 50, 60, 80, 100])
        n2 = rng.choice([40, 50, 60, 80, 100])
        d1 = rng.randint(3, 15)
        d2 = rng.randint(3, 15)
        if d1 >= n1 or d2 >= n2:
            return None
        tot_d = d1 + d2
        ans = Fraction(d1, tot_d)
        gold = fmt_rat(ans)
        q = (
            f"Quality control tests {n1} units built on Line Alpha ({d1} faulty) and {n2} units built on Line Beta ({d2} faulty). "
            f"Given that one randomly selected unit tests faulty, compute the posterior probability it originated on Line Alpha (reduced fraction)."
        )
        cot = (
            f"{t('given')} Alpha:{d1}/{n1} {t('sep')} Beta:{d2}/{n2} {t('sep')} {t('query')} {t('prob')}(A {t('cond')} D)\n"
            f"{t('step')} {t('card')} D {t('assign')} {d1} {t('add')} {d2} {t('eq')} {tot_d} {t('sep')} {t('card')} (A {t('inter')} D) {t('eq')} {d1}\n"
            f"{t('step')} {t('prob')} (A {t('cond')} D) {t('assign')} {d1} {t('div')} {tot_d} {t('eq')} {gold}\n"
            f"{t('check')} {t('prob')} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Of {tot_d} total defective sensors, {d1} are from Line Alpha, giving {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "cond_urn_expect":
        # Draw 2 distinct numbered items from {lo..hi}; conditioned on sum even/odd or diff>=2, find E[max or min or sum]
        person = rng.choice(B_PEOPLE)
        lo_n = rng.randint(1, 5)
        span_n = rng.randint(5, 10)
        hi_n = lo_n + span_n - 1
        pairs = list(itertools.combinations(range(lo_n, hi_n + 1), 2))
        c_mode = rng.choice(["even", "odd", "diff2"])
        if c_mode == "even":
            B = [p for p in pairs if (p[0] + p[1]) % 2 == 0]
            c_nl = "their sum is even"
            c_sym = "sum even"
        elif c_mode == "odd":
            B = [p for p in pairs if (p[0] + p[1]) % 2 == 1]
            c_nl = "their sum is odd"
            c_sym = "sum odd"
        else:
            B = [p for p in pairs if abs(p[1] - p[0]) >= 2]
            c_nl = "their difference is at least 2"
            c_sym = "diff >= 2"
        if not B:
            return None
        pick_max = rng.random() < 0.5
        s_val = sum((max(p) if pick_max else min(p)) for p in B)
        ans = Fraction(s_val, len(B))
        gold = fmt_rat(ans)
        stat_nl = "larger" if pick_max else "smaller"
        stat_tok = t("max") if pick_max else t("min")
        item_nm = rng.choice(["cards", "numbered tiles", "raffle tickets", "stamped tokens"])
        q = (
            f"{person} draws 2 distinct {item_nm} uniformly from {{{lo_n}, {lo_n+1}, ..., {hi_n}}}. "
            f"Conditioned on knowing {c_nl}, compute the expected value of the {stat_nl} number drawn "
            f"(integer or reduced fraction)."
        )
        cot = (
            f"{t('given')} {span_n} {t('choose')} 2 {t('eq')} {len(pairs)} pairs {t('sep')} {t('cond')} B:({c_sym})\n"
            f"{t('step')} B {t('assign')} {t('filter')} ({c_sym}) {t('sep')} {t('card')} B {t('eq')} {len(B)}\n"
            f"{t('step')} S {t('assign')} {t('sum')} {stat_tok}(x,y) {t('in')} B {t('eq')} {s_val}\n"
            f"{t('step')} {t('expect')} [{stat_tok} {t('cond')} B] {t('assign')} {s_val} {t('div')} {len(B)} {t('eq')} {gold}\n"
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Over the {len(B)} qualifying pairs, the {stat_nl} values sum to {s_val}, giving expectation {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # game_expect_mc: 6-option MC discrete random variable expected payoff
    d = rng.choice([6, 8, 10, 12])
    c1 = rng.randint(1, d // 3)
    c2 = rng.randint(1, d // 3)
    c3 = d - c1 - c2
    if c3 <= 0:
        return None
    v1, v2, v3 = rng.sample([2, 4, 6, 8, 10, 12, 15, 18, 20], 3)
    num = c1 * v1 + c2 * v2 + c3 * v3
    ans = Fraction(num, d)
    gold = fmt_rat(ans)
    distrs = _distinct_frac_distractors(rng, ans, 5)
    opts_txt, gold_L, letters = _mc_pack(rng, gold, distrs, "ABCDEF")
    elim_ls = ",".join([L for L in letters if L != gold_L][:3])
    q = (
        f"A fair {d}-sector wheel awards ${v1} on {c1} sector(s), ${v2} on {c2} sector(s), and ${v3} on the remaining {c3} sector(s). "
        f"What is the expected payout per spin (in dollars)?\n{opts_txt}"
    )
    cot = (
        f"{t('given')} {t('prob')} {c1}/{d}->{v1} {t('sep')} {c2}/{d}->{v2} {t('sep')} {c3}/{d}->{v3}\n"
        f"{t('step')} num {t('assign')} {c1}{t('mul')}{v1} {t('add')} {c2}{t('mul')}{v2} {t('add')} {c3}{t('mul')}{v3} {t('eq')} {num}\n"
        f"{t('step')} {t('expect')} X {t('assign')} {t('sum')} p{t('mul')}v {t('eq')} {num} {t('div')} {d} {t('eq')} {gold} {t('sep')} {t('elim')} {elim_ls}\n"
        f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
    )
    nl = f"The expected payout is ({c1}*{v1} + {c2}*{v2} + {c3}*{v3})/{d} = {gold}. Answer: ({gold_L})"
    return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)


# ===========================================================================
# GROUP 5: ALGEBRA / SEQUENCES (Types 19-22)
# ===========================================================================

def gen_equations_functions(rng: random.Random) -> dict | None:
    """Type 19: Linear 2x2 substitution, nested f(g(x)), piecewise if/return, and log equations."""
    sub = rng.choice(["sys2x2_subst", "func_comp", "piecewise_if", "log_eq"])

    if sub == "sys2x2_subst":
        x0 = rng.randint(-6, 9)
        y0 = rng.randint(-6, 9)
        if x0 == 0 or y0 == 0:
            return None
        m = rng.randint(2, 5)
        b = y0 - m * x0  # y = m*x + b
        a = rng.randint(2, 6)
        c = rng.randint(2, 5)
        rhs = a * x0 + c * y0  # a*x + c*y = rhs
        # SymPy independent verification
        sx, sy = sp.symbols("x y")
        sol = sp.solve([sy - (m * sx + b), a * sx + c * sy - rhs], (sx, sy))
        if sol.get(sx) != x0 or sol.get(sy) != y0:
            return None
        ask_x = rng.random() < 0.5
        ans = x0 if ask_x else y0
        target_v = "x" if ask_x else "y"
        b_str = f"+ {b}" if b >= 0 else f"- {-b}"
        q = f"Solve the real system y = {m}x {b_str} and {a}x + {c}y = {rhs}. What is the value of {target_v}?"
        coef_x = a + c * m
        rhs_x = rhs - c * b
        cot = (
            f"{t('given')} {t('real')} {t('var')} x,y {t('sep')} y {t('eq')} {m}x{b_str} {t('and')} {a}x{t('add')}{c}y {t('eq')} {rhs}\n"
            f"{t('step')} {t('subst')} y: {coef_x}x {t('eq')} {rhs} {t('sub')} {c*b} {t('eq')} {rhs_x}\n"
            f"{t('step')} x {t('assign')} {rhs_x} {t('div')} {coef_x} {t('eq')} {x0} {t('sep')} y {t('assign')} {m}{t('mul')}{x0}{b_str} {t('eq')} {y0}\n"
            f"{t('check')} {a}{t('mul')}{x0}{t('add')}{c}{t('mul')}{y0} {t('eq')} {rhs} {t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"Substituting y gives x = {x0} and y = {y0}, so {target_v} = {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "func_comp":
        a, b = rng.randint(2, 5), rng.randint(-7, 7)
        c, d = rng.randint(2, 4), rng.randint(-6, 6)
        x0 = rng.randint(-4, 6)
        gx = c * x0 + d
        fgx = a * gx + b
        fx = a * x0 + b
        gfx = c * fx + d
        ask_diff = rng.random() < 0.5
        ans = fgx - gfx if ask_diff else fgx
        # SymPy verify
        sx = sp.Symbol("x")
        f_sp = a * sx + b
        g_sp = c * sx + d
        v_chk = int((f_sp.subs(sx, g_sp) - g_sp.subs(sx, f_sp)).subs(sx, x0)) if ask_diff else int(f_sp.subs(sx, g_sp).subs(sx, x0))
        if v_chk != ans:
            return None
        fb = f"+ {b}" if b >= 0 else f"- {-b}"
        gd = f"+ {d}" if d >= 0 else f"- {-d}"
        fn1, fn2 = rng.choice([("p", "q"), ("u", "v"), ("F", "G"), ("M", "N")])
        var_nm = rng.choice(["t", "z", "w"])
        if ask_diff:
            q = f"Given linear maps {fn1}({var_nm}) = {a}{var_nm} {fb} and {fn2}({var_nm}) = {c}{var_nm} {gd}, evaluate {fn1}({fn2}({x0})) - {fn2}({fn1}({x0}))."
            cot = (
                f"{t('given')} {t('define')} {t('func')} {fn1}({var_nm}){t('assign')}{a}{var_nm}{fb} {t('sep')} {fn2}({var_nm}){t('assign')}{c}{var_nm}{gd}\n"
                f"{t('step')} {t('call')} {fn2}({x0}) {t('subst')} {x0} {t('return')} {gx} {t('sep')} {t('call')} {fn1}({gx}) {t('return')} {fgx}\n"
                f"{t('step')} {t('call')} {fn1}({x0}) {t('return')} {fx} {t('sep')} {t('call')} {fn2}({fx}) {t('return')} {gfx}\n"
                f"{t('step')} diff {t('assign')} {fgx} {t('sub')} {gfx} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}"
            )
            nl = f"{fn1}({fn2}({x0})) = {fgx} and {fn2}({fn1}({x0})) = {gfx}, so their difference is {ans}. Answer: {ans}"
        else:
            q = f"For linear functions {fn1}({var_nm}) = {a}{var_nm} {fb} and {fn2}({var_nm}) = {c}{var_nm} {gd}, fill in the blank: {fn1}({fn2}({x0})) = ____."
            cot = (
                f"{t('given')} {t('define')} {t('func')} {fn1}({var_nm}){t('assign')}{a}{var_nm}{fb} {t('sep')} {fn2}({var_nm}){t('assign')}{c}{var_nm}{gd}\n"
                f"{t('step')} u {t('assign')} {t('call')} {fn2}({x0}) {t('subst')} {c}{t('mul')}{x0}{gd} {t('return')} {gx}\n"
                f"{t('step')} out {t('assign')} {t('call')} {fn1}({gx}) {t('subst')} {a}{t('mul')}{gx}{fb} {t('return')} {fgx}\n"
                f"{t('check')} out {t('eq')} {fgx} {t('therefore')} {t('ans')} {fgx} {t('qed')}"
            )
            nl = f"First {fn2}({x0}) = {gx}, then {fn1}({gx}) = {fgx}. Answer: {fgx}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "piecewise_if":
        thr = rng.randint(2, 7)
        a1, b1 = rng.randint(2, 5), rng.randint(1, 9)
        a2, b2 = rng.randint(2, 5), rng.randint(1, 9)
        x1 = rng.randint(thr - 5, thr - 1)
        x2 = rng.randint(thr, thr + 5)
        v1 = a1 * x1 + b1
        v2 = a2 * x2 - b2
        ans = v1 + v2
        q = (
            f"A piecewise function h(x) is given by h(x) = {a1}x + {b1} if x < {thr}, "
            f"and h(x) = {a2}x - {b2} if x >= {thr}. Evaluate h({x1}) + h({x2})."
        )
        cot = (
            f"{t('given')} {t('func')} h({t('var')} x): {t('if')} x {t('lt')} {thr} {t('return')} {a1}x+{b1} else {t('return')} {a2}x-{b2}\n"
            f"{t('step')} {t('call')} h({x1}): {t('subst')} {x1} {t('lt')} {thr} {t('return')} {a1}{t('mul')}{x1}{t('add')}{b1} {t('eq')} {v1}\n"
            f"{t('step')} {t('call')} h({x2}): {t('subst')} {x2} {t('geq')} {thr} {t('return')} {a2}{t('mul')}{x2}{t('sub')}{b2} {t('eq')} {v2}\n"
            f"{t('step')} tot {t('assign')} {v1} {t('add')} {v2} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"h({x1}) = {v1} and h({x2}) = {v2}, giving a sum of {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    # log_eq: log_b(a*x + c) = k -> x = (b^k - c) / a (exact integer)
    b = rng.choice([2, 3, 4, 5])
    k = rng.randint(2, 4) if b <= 3 else rng.randint(2, 3)
    bk = b ** k
    a = rng.randint(2, 6)
    x0 = rng.randint(2, 12)
    c = bk - a * x0
    # Verify exact
    if a * x0 + c != bk or _int_floor_log(a * x0 + c, b) != k:
        return None
    c_str = f"+ {c}" if c >= 0 else f"- {-c}"
    q = f"Solve for the real number x: log_{b}({a}x {c_str}) = {k}."
    cot = (
        f"{t('given')} {t('num')} {t('var')} x {t('sep')} {t('log')} _{b}({a}x{c_str}) {t('eq')} {k}\n"
        f"{t('step')} {a}x{c_str} {t('assign')} {b} {t('pow')} {k} {t('eq')} {bk}\n"
        f"{t('step')} {a}x {t('assign')} {bk} {t('sub')} ({c}) {t('eq')} {a*x0} {t('sep')} x {t('assign')} {a*x0} {t('div')} {a} {t('eq')} {x0}\n"
        f"{t('check')} {t('subst')} x{t('eq')}{x0}: {t('log')} _{b}({bk}) {t('eq')} {k} {t('therefore')} {t('ans')} {x0} {t('qed')}"
    )
    nl = f"Exponentiating base {b} gives {a}x {c_str} = {bk}, so x = {x0}. Answer: {x0}"
    return _make_item(q, cot, nl, str(x0), is_mc=False)


def gen_sequences_series(rng: random.Random) -> dict | None:
    """Type 20: Arithmetic slices, geometric finite sums/products, and quadratic range sums."""
    sub = rng.choice(["arith_slice_sum", "geom_sum", "quad_range_sum"])

    if sub == "arith_slice_sum":
        a1 = rng.randint(2, 15)
        d = rng.randint(2, 9)
        p = rng.randint(3, 8)
        q_idx = rng.randint(p + 4, p + 12)
        terms = [a1 + (k - 1) * d for k in range(p, q_idx + 1)]
        tot = sum(terms)
        cnt = q_idx - p + 1
        # Closed form check
        if cnt * (terms[0] + terms[-1]) // 2 != tot:
            return None
        q = (
            f"An arithmetic sequence starts at a_1 = {a1} with common difference {d}. "
            f"Compute the sum of the slice from a_{p} through a_{q_idx} inclusive."
        )
        cot = (
            f"{t('given')} {t('recur')} a_k {t('assign')} {a1} {t('add')} (k-1){t('mul')}{d} {t('sep')} {t('range')} {p}..{q_idx}\n"
            f"{t('step')} {t('slice')} [{p}..{q_idx}]: {t('index')} a_{p} {t('eq')} {terms[0]} {t('sep')} {t('index')} a_{q_idx} {t('eq')} {terms[-1]}\n"
            f"{t('step')} n {t('assign')} {q_idx} {t('sub')} {p} {t('add')} 1 {t('eq')} {cnt} {t('sep')} {t('sum')} {t('assign')} n{t('mul')}({terms[0]}{t('add')}{terms[-1]}){t('div')}2 {t('eq')} {tot}\n"
            f"{t('check')} {t('sum')} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}"
        )
        nl = f"There are {cnt} terms from {terms[0]} to {terms[-1]}, summing to {tot}. Answer: {tot}"
        return _make_item(q, cot, nl, str(tot), is_mc=False)

    if sub == "geom_sum":
        a1 = rng.randint(1, 18)
        r = rng.choice([2, 3, 4])
        n = rng.randint(4, 7) if r == 2 else (rng.randint(4, 6) if r == 3 else rng.randint(4, 5))
        seq = [a1 * (r ** i) for i in range(n)]
        tot = sum(seq)
        closed = a1 * (r ** n - 1) // (r - 1)
        if tot != closed:
            return None
        sym_g = rng.choice(["g", "b", "r", "v"])
        q = rng.choice([
            f"A geometric series starts at {sym_g}_1 = {a1} with multiplier {r}. Compute the sum of its first {n} terms.",
            f"Given geometric progression {sym_g}_k = {a1} * {r}^(k-1), find sum_{{k=1}}^{{{n}}} {sym_g}_k.",
        ])
        cot = (
            f"{t('given')} {t('recur')} g_k {t('assign')} {a1} {t('mul')} {r} {t('pow')} (k-1) {t('sep')} {t('range')} 1..{n}\n"
            f"{t('step')} r_n {t('assign')} {r} {t('pow')} {n} {t('eq')} {r**n} {t('sep')} {t('index')} g_{n} {t('eq')} {seq[-1]}\n"
            f"{t('step')} {t('sum')} S {t('assign')} {a1} {t('mul')} ({r**n} {t('sub')} 1) {t('div')} ({r} {t('sub')} 1) {t('eq')} {tot}\n"
            f"{t('check')} {t('sum')} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}"
        )
        nl = f"Using S = {a1}*({r}^{n} - 1)/({r} - 1), the sum of the first {n} terms is {tot}. Answer: {tot}"
        return _make_item(q, cot, nl, str(tot), is_mc=False)

    # quad_range_sum: sum_{k=a}^b (c*k^2 + d*k)
    lo = rng.randint(1, 4)
    hi = rng.randint(lo + 3, lo + 6)
    c = rng.randint(1, 3)
    d = rng.randint(1, 5)
    vals = [c * k * k + d * k for k in range(lo, hi + 1)]
    tot = sum(vals)
    # Closed-form check via SymPy
    sk = sp.Symbol("k")
    sp_tot = int(sp.summation(c * sk**2 + d * sk, (sk, lo, hi)))
    if sp_tot != tot:
        return None
    q = f"Evaluate the finite series sum_{{k={lo}}}^{{{hi}}} ({c}k^2 + {d}k)."
    cot = (
        f"{t('given')} {t('range')} k {t('in')} {lo}..{hi} {t('sep')} {t('map')} f(k){t('assign')}{c}k{t('pow')}2{t('add')}{d}k\n"
        f"{t('step')} vals {t('assign')} {vals} {t('sep')} {t('index')} first {t('eq')} {vals[0]}\n"
        f"{t('step')} {t('sum')} S {t('assign')} {' + '.join(str(v) for v in vals)} {t('eq')} {tot}\n"
        f"{t('check')} S {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}"
    )
    nl = f"Summing the {len(vals)} terms {vals} yields {tot}. Answer: {tot}"
    return _make_item(q, cot, nl, str(tot), is_mc=False)


def gen_recurrences(rng: random.Random) -> dict | None:
    """Type 21: Linear/2nd-order recurrences, quadratic recurrences, and divide-and-conquer T(n)."""
    sub = rng.choice(["lin_order2", "quad_rec", "div_conq_rec"])

    if sub == "lin_order2":
        a0 = rng.randint(1, 5)
        a1 = rng.randint(2, 7)
        p = rng.randint(1, 3)
        q_c = rng.randint(-2, 3)
        if q_c == 0:
            q_c = 2
        c = rng.randint(-3, 4)
        n = rng.randint(5, 7)
        seq = [a0, a1]
        for k in range(2, n + 1):
            seq.append(p * seq[-1] + q_c * seq[-2] + c)
        ans = seq[n]
        if abs(ans) > 5000:
            return None
        q_sign = f"+ {q_c}" if q_c >= 0 else f"- {-q_c}"
        c_sign = f" + {c}" if c > 0 else (f" - {-c}" if c < 0 else "")
        seq_sym = rng.choice(["u", "s", "w", "v"])
        q = (
            f"Starting from initial terms {seq_sym}(0) = {a0} and {seq_sym}(1) = {a1}, define the recurrence "
            f"{seq_sym}(n) = {p}*{seq_sym}(n-1) {q_sign}*{seq_sym}(n-2){c_sign} for n >= 2. Calculate {seq_sym}({n})."
        )
        steps_s = f" {t('sep')} ".join(f"a_{k}{t('eq')}{seq[k]}" for k in range(2, n + 1))
        cot = (
            f"{t('given')} {t('recur')} a_0{t('assign')}{a0} {t('sep')} a_1{t('assign')}{a1} {t('sep')} a_n{t('assign')}{p}a_{{n-1}}{q_sign}a_{{n-2}}{c_sign}\n"
            f"{t('step')} {t('call')} expand: {steps_s}\n"
            f"{t('check')} {t('index')} a_{n} {t('return')} {ans} {t('sep')} {t('next')} a_{n-1} {t('eq')} {ans}\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"Iterating the recurrence yields a_{n} = {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "quad_rec":
        # Induce & extend recurrence from first 4 terms: a_n = a_{n-1} + d*n + c (second differences constant = d)
        a1 = rng.randint(1, 8)
        d = rng.randint(2, 5)
        c = rng.randint(-2, 4)
        seq = [a1]
        for k in range(2, 7):
            seq.append(seq[-1] + d * k + c)
        ans = seq[5]  # a_6
        diffs = [seq[i + 1] - seq[i] for i in range(4)]
        d2 = diffs[1] - diffs[0]
        if any(diffs[i + 1] - diffs[i] != d2 for i in range(len(diffs) - 1)):
            return None
        next_diff = diffs[-1] + d2
        if seq[4] + next_diff != ans:
            return None
        shown = ", ".join(str(x) for x in seq[:5])
        q = f"Observe the sequence {shown}, ____. Induce the recurrence governing consecutive differences and predict the 6th term."
        cot = (
            f"{t('given')} seq [{shown}] {t('sep')} {t('find')} {t('next')} a_6\n"
            f"{t('step')} diffs {t('assign')} {diffs} {t('sep')} {t('induce')} {t('recur')} d_k {t('assign')} d_{{k-1}} {t('add')} {d2}\n"
            f"{t('step')} d5 {t('assign')} {diffs[-1]} {t('add')} {d2} {t('eq')} {next_diff} {t('sep')} {t('index')} a_6 {t('assign')} {seq[4]} {t('add')} {next_diff} {t('eq')} {ans}\n"
            f"{t('check')} a_6 {t('return')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"First differences {diffs} increase by {d2} each step, so the next difference is {next_diff} and a_6 = {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    # div_conq_rec: T(1) = base, T(n) = mult * T(n//2) + add_c for n = 2^k
    k = rng.randint(3, 5)
    n = 2 ** k
    base = rng.randint(1, 5)
    mult = rng.choice([2, 3])
    add_c = rng.randint(1, 6)

    def T(m):
        return base if m == 1 else mult * T(m // 2) + add_c

    vals = [(2 ** i, T(2 ** i)) for i in range(k + 1)]
    ans = vals[-1][1]
    q = f"A recursive cost function satisfies T(1) = {base} and T(n) = {mult}*T(n/2) + {add_c} for powers of 2. Evaluate T({n})."
    trace_s = f" {t('sep')} ".join(f"T({m}){t('eq')}{v}" for m, v in vals[1:])
    cot = (
        f"{t('given')} {t('define')} {t('recur')} T(1){t('assign')}{base} {t('sep')} T(n){t('assign')}{mult}{t('mul')}{t('call')} T(n/2){t('add')}{add_c}\n"
        f"{t('step')} {trace_s}\n"
        f"{t('check')} {t('call')} T({n}) {t('return')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}"
    )
    nl = f"Expanding upward from T(1) = {base} gives T({n}) = {ans}. Answer: {ans}"
    return _make_item(q, cot, nl, str(ans), is_mc=False)


def gen_floor_log_sums(rng: random.Random) -> dict | None:
    """Type 22: Floor sums, integer log_b floor sums, and ceil=neg floor neg sums."""
    sub = rng.choice(["floor_lin_sum", "log_floor_sum", "ceil_identity_sum"])

    if sub == "floor_lin_sum":
        lo = rng.randint(1, 4)
        hi = rng.randint(lo + 5, lo + 9)
        p = rng.randint(2, 5)
        q_off = rng.randint(1, 4)
        d = rng.randint(3, 6)
        vals = [(p * k + q_off) // d for k in range(lo, hi + 1)]
        tot = sum(vals)
        # Verify with math.floor
        if sum(math.floor((p * k + q_off) / d) for k in range(lo, hi + 1)) != tot:
            return None
        q = f"Compute the floor summation sum_{{k={lo}}}^{{{hi}}} floor(({p}k + {q_off}) / {d})."
        cot = (
            f"{t('given')} {t('range')} k {t('in')} {lo}..{hi} {t('sep')} {t('map')} {t('floor')}(({p}k{t('add')}{q_off}){t('div')}{d})\n"
            f"{t('step')} vals {t('assign')} {vals}\n"
            f"{t('step')} {t('sum')} S {t('assign')} {t('sum')} vals {t('eq')} {tot}\n"
            f"{t('check')} S {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}"
        )
        nl = f"Evaluating each floor term over k = {lo}..{hi} gives {vals}, summing to {tot}. Answer: {tot}"
        return _make_item(q, cot, nl, str(tot), is_mc=False)

    if sub == "log_floor_sum":
        b = rng.choice([2, 3, 4])
        lo = rng.randint(1, 14)
        hi = rng.randint(lo + 8, lo + 38)
        vals = [_int_floor_log(k, b) for k in range(lo, hi + 1)]
        tot = sum(vals)
        groups = []
        e = 0
        while b ** e <= hi:
            iv_lo = max(lo, b ** e)
            iv_hi = min(hi, b ** (e + 1) - 1)
            if iv_lo <= iv_hi:
                groups.append((e, iv_lo, iv_hi, iv_hi - iv_lo + 1))
            e += 1
        if sum(ev * cnt for ev, _, _, cnt in groups) != tot:
            return None
        grp_sym = f" {t('sep')} ".join(f"{t('interval')}[{a}..{c}]:{cnt}{t('mul')}{ev}" for ev, a, c, cnt in groups)
        idx_v = rng.choice(["k", "m", "n"])
        q = f"Evaluate sum_{{{idx_v}={lo}}}^{{{hi}}} floor(log_{b}({idx_v}))."
        cot = (
            f"{t('given')} {t('range')} k {t('in')} {lo}..{hi} {t('sep')} {t('map')} {t('floor')}({t('log')}_{b}(k))\n"
            f"{t('step')} blocks: {grp_sym}\n"
            f"{t('step')} {t('sum')} S {t('assign')} {' + '.join(str(ev*cnt) for ev,_,_,cnt in groups)} {t('eq')} {tot}\n"
            f"{t('check')} S {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}"
        )
        nl = f"Partitioning [{lo}, {hi}] by powers of {b} yields a total sum of {tot}. Answer: {tot}"
        return _make_item(q, cot, nl, str(tot), is_mc=False)

    # ceil_identity_sum: uses §4.3 convention ceil(x) = neg floor neg x!
    lo = rng.randint(1, 18)
    hi = rng.randint(lo + 4, lo + 9)
    d = rng.choice([3, 4, 5, 6, 7])
    c_off = rng.randint(0, 5)
    vals = [math.ceil((k + c_off) / d) for k in range(lo, hi + 1)]
    if any(-((-(k + c_off)) // d) != math.ceil((k + c_off) / d) for k in range(lo, hi + 1)):
        return None
    tot = sum(vals)
    num_s = f"k + {c_off}" if c_off > 0 else "k"
    q = f"Using integer ceiling, compute sum_{{k={lo}}}^{{{hi}}} ceil(({num_s}) / {d})."
    cot = (
        f"{t('given')} {t('range')} k {t('in')} {lo}..{hi} {t('sep')} ceil(x) {t('eq')} {t('neg')} {t('floor')} ({t('neg')} x)\n"
        f"{t('step')} {t('map')} vals {t('assign')} {vals}\n"
        f"{t('step')} {t('sum')} S {t('assign')} {t('sum')} vals {t('eq')} {tot} {t('check')} {t('eq')} {tot}\n"
        f"{t('therefore')} {t('ans')} {tot} {t('qed')}"
    )
    nl = f"The ceiling values for k = {lo}..{hi} are {vals}, whose sum is {tot}. Answer: {tot}"
    return _make_item(q, cot, nl, str(tot), is_mc=False)

# ===========================================================================
# GROUP 6: GEOMETRY / SPATIAL (Types 23-26)
# ===========================================================================

def gen_geometric_shapes(rng: random.Random) -> dict | None:
    """Type 23: SVG/polygon paths (closure, vertex count, shoelace area), scaled figures, polygon angles."""
    sub = rng.choice(["path_area_classify", "scaled_polygon", "interior_angle_missing"])

    if sub == "path_area_classify":
        shape = rng.choice(["rectangle", "right_triangle", "trapezoid", "L_hexagon"])
        x0, y0 = rng.randint(-24, 24), rng.randint(-24, 24)
        if shape == "rectangle":
            w, h = rng.randint(3, 12), rng.randint(3, 12)
            if w == h:
                w += 2
            pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
            area = Fraction(w * h, 1)
            perim = 2 * (w + h)
            sides = 4
            cls_name = "rectangle"
        elif shape == "right_triangle":
            # Pythagorean triple legs for exact integer perimeter & area
            a, b, c = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13), (8, 15, 17), (9, 12, 15)])
            pts = [(x0, y0), (x0 + a, y0), (x0, y0 + b)]
            area = Fraction(a * b, 2)
            perim = a + b + c
            sides = 3
            cls_name = "right triangle"
        elif shape == "trapezoid":
            b1 = rng.randint(6, 14)
            b2 = rng.randint(2, b1 - 2)
            if (b1 - b2) % 2 != 0:
                b2 += 1
            dx = (b1 - b2) // 2
            h = rng.randint(3, 9)
            pts = [(x0, y0), (x0 + b1, y0), (x0 + b1 - dx, y0 + h), (x0 + dx, y0 + h)]
            area = Fraction((b1 + b2) * h, 2)
            perim = None
            sides = 4
            cls_name = "trapezoid"
        else:
            # L-shaped orthogonal hexagon
            W = rng.randint(6, 12)
            H = rng.randint(6, 12)
            cw = rng.randint(2, W - 2)
            ch = rng.randint(2, H - 2)
            pts = [(x0, y0), (x0 + W, y0), (x0 + W, y0 + H - ch), (x0 + W - cw, y0 + H - ch), (x0 + W - cw, y0 + H), (x0, y0 + H)]
            area = Fraction(W * H - cw * ch, 1)
            perim = 2 * (W + H)
            sides = 6
            cls_name = "hexagon"

        # Independent Shoelace verification
        shoelace = 0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            shoelace += x1 * y2 - x2 * y1
        if Fraction(abs(shoelace), 2) != area:
            return None

        closed_path = pts + [pts[0]]
        path_str = " -> ".join(f"({x}, {y})" for x, y in closed_path)
        ask = rng.choice(["area", "classify"] if perim is None else ["area", "perimeter", "classify"])
        pts_sym = f" {t('sep')} ".join(f"{t('pos')}({x},{y})" for x, y in pts)

        if ask == "area":
            gold = fmt_rat(area)
            q = f"A plotter traces the closed vertex path {path_str}. Compute the enclosed polygon area."
            cot = (
                f"{t('given')} path {pts_sym} {t('sep')} closed {t('pos')} start {t('eq')} end\n"
                f"{t('step')} {t('card')} vertices {t('eq')} {sides} {t('sep')} shape {t('eq')} {cls_name}\n"
                f"{t('step')} {t('area')} A {t('assign')} {t('abs')}(shoelace) {t('div')} 2 {t('eq')} {abs(shoelace)} {t('div')} 2 {t('eq')} {gold}\n"
                f"{t('check')} {t('area')} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
            )
            nl = f"The closed {sides}-vertex path encloses an area of {gold}. Answer: {gold}"
            return _make_item(q, cot, nl, gold, is_mc=False)

        if ask == "perimeter":
            q = f"A laser cutter traces the closed loop {path_str}. What is the total perimeter of this polygon?"
            cot = (
                f"{t('given')} path {pts_sym} {t('sep')} closed {t('pos')} start {t('eq')} end\n"
                f"{t('step')} {t('card')} sides {t('eq')} {sides} {t('sep')} {t('angle')} corners {t('eq')} 90deg\n"
                f"{t('step')} perim {t('assign')} {t('sum')} {t('dist')} edges {t('eq')} {perim}\n"
                f"{t('check')} perim {t('eq')} {perim} {t('therefore')} {t('ans')} {perim} {t('qed')}"
            )
            nl = f"Summing all {sides} edge lengths around the closed loop gives perimeter {perim}. Answer: {perim}"
            return _make_item(q, cot, nl, str(perim), is_mc=False)

        # classify MC
        all_cls = ["rectangle", "right triangle", "trapezoid", "hexagon", "pentagon", "rhombus"]
        distrs = rng.sample([c for c in all_cls if c != cls_name], 3)
        opts_txt, gold_L, letters = _mc_pack(rng, cls_name, distrs, "ABCD")
        elim_ls = ",".join([L for L in letters if L != gold_L][:2])
        q = f"An SVG polyline moves through {path_str}. Which geometric shape does this closed path define?\n{opts_txt}"
        cot = (
            f"{t('given')} path {pts_sym} {t('sep')} {t('pos')} start {t('eq')} end\n"
            f"{t('step')} {t('card')} vertices {t('eq')} {sides} {t('sep')} {t('dist')} & {t('angle')} match {cls_name}\n"
            f"{t('check')} {t('area')} {t('eq')} {fmt_rat(area)} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Counting the {sides} distinct vertices and checking edge geometry identifies a {cls_name}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if sub == "scaled_polygon":
        area0 = rng.randint(6, 185)
        k = rng.randint(2, 9)
        new_area = area0 * (k ** 2)
        poly_obj = rng.choice(["blueprint polygon", "mosaic tile", "courtyard plan", "stencil cutout", "panel outline", "park parcel"])
        q = (
            f"A {poly_obj} has area {area0} cm^2. Every edge undergoes uniform similarity dilation by multiplier {k}. "
            f"Calculate the enlarged region's area in cm^2."
        )
        cot = (
            f"{t('given')} {t('area')} A0 {t('assign')} {area0} {t('sep')} {t('scale')} factor k {t('assign')} {k}\n"
            f"{t('step')} {t('recall')} 2D {t('area')} scales by k {t('pow')} 2 {t('eq')} {k} {t('pow')} 2 {t('eq')} {k*k}\n"
            f"{t('step')} A1 {t('assign')} {area0} {t('mul')} {k*k} {t('eq')} {new_area}\n"
            f"{t('check')} A1 {t('div')} A0 {t('eq')} {k*k} {t('therefore')} {t('ans')} {new_area} {t('qed')}"
        )
        nl = f"Scaling linear dimensions by {k} multiplies area by {k}^2 = {k*k}, giving {new_area} cm^2. Answer: {new_area}"
        return _make_item(q, cot, nl, str(new_area), is_mc=False)

    # interior_angle_missing for convex n-gon (n in 4..7)
    n = rng.choice([4, 5, 6, 7])
    tot_ang = (n - 2) * 180
    # Sample n-1 interior angles summing to less than tot_ang with remainder in [55, 165]
    known = []
    avg = tot_ang // n
    for _ in range(n - 1):
        known.append(avg + rng.randint(-25, 25))
    miss = tot_ang - sum(known)
    if not (40 <= miss <= 170):
        return None
    if sum(known) + miss != (n - 2) * 180:
        return None
    poly_nm = {4: "quadrilateral", 5: "pentagon", 6: "hexagon", 7: "heptagon"}[n]
    q = (
        f"In a convex {poly_nm}, {n - 1} of the interior angles measure {', '.join(f'{a} deg' for a in known)}. "
        f"Find the remaining interior angle in degrees."
    )
    cot = (
        f"{t('given')} {poly_nm} {t('card')} sides {t('eq')} {n} {t('sep')} {t('recall')} {t('sum')} {t('angle')} {t('eq')} (n-2){t('mul')}180\n"
        f"{t('step')} tot {t('assign')} ({n} {t('sub')} 2) {t('mul')} 180 {t('eq')} {tot_ang}\n"
        f"{t('step')} ksum {t('assign')} {t('sum')} {known} {t('eq')} {sum(known)}\n"
        f"{t('step')} miss {t('assign')} {tot_ang} {t('sub')} {sum(known)} {t('eq')} {miss} {t('check')} {t('eq')} {miss}\n"
        f"{t('therefore')} {t('ans')} {miss} {t('qed')}"
    )
    nl = f"Interior angles of a {poly_nm} sum to {tot_ang} deg; subtracting {sum(known)} deg leaves {miss} deg. Answer: {miss}"
    return _make_item(q, cot, nl, str(miss), is_mc=False)


def gen_coordinate_geometry(rng: random.Random) -> dict | None:
    """Type 24: Pythagorean Euclidean distance, midpoint/translate/reflect, perp/parallel slope check, triangle area."""
    sub = rng.choice(["euclid_dist", "mid_translate_reflect", "perp_check", "tri_area"])

    if sub == "euclid_dist":
        dx, dy, hyp = rng.choice([(3, 4, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17), (7, 24, 25), (9, 12, 15), (12, 16, 20)])
        if rng.random() < 0.5:
            dx, dy = dy, dx
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 1])
        x1, y1 = rng.randint(-10, 10), rng.randint(-10, 10)
        x2, y2 = x1 + sx * dx, y1 + sy * dy
        sq = (x2 - x1) ** 2 + (y2 - y1) ** 2
        if math.isqrt(sq) != hyp or hyp * hyp != sq:
            return None
        q = f"Calculate the exact Euclidean distance between point P({x1}, {y1}) and point Q({x2}, {y2})."
        cot = (
            f"{t('given')} {t('pos')} P({x1},{y1}) {t('sep')} {t('pos')} Q({x2},{y2})\n"
            f"{t('step')} dx {t('assign')} {x2} {t('sub')} ({x1}) {t('eq')} {x2-x1} {t('sep')} dy {t('assign')} {y2} {t('sub')} ({y1}) {t('eq')} {y2-y1}\n"
            f"{t('step')} d2 {t('assign')} dx {t('pow')} 2 {t('add')} dy {t('pow')} 2 {t('eq')} {sq}\n"
            f"{t('step')} {t('dist')} PQ {t('assign')} {t('sqrt')} {sq} {t('eq')} {hyp} {t('check')} {hyp}{t('pow')}2 {t('eq')} {sq}\n"
            f"{t('therefore')} {t('ans')} {hyp} {t('qed')}"
        )
        nl = f"With dx = {x2-x1} and dy = {y2-y1}, sqrt({sq}) = {hyp}. Answer: {hyp}"
        return _make_item(q, cot, nl, str(hyp), is_mc=False)

    if sub == "mid_translate_reflect":
        # Take midpoint of A and B (even diffs), then translate by (tx, ty) and reflect across x or y axis
        x1, y1 = rng.randint(-8, 8), rng.randint(-8, 8)
        x2 = x1 + 2 * rng.randint(-5, 5)
        y2 = y1 + 2 * rng.randint(-5, 5)
        if (x1, y1) == (x2, y2):
            x2 += 2
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        tx, ty = rng.randint(-5, 5), rng.randint(-5, 5)
        if tx == 0 and ty == 0:
            tx = 3
        px, py = mx + tx, my + ty
        axis = rng.choice(["x-axis", "y-axis"])
        fx, fy = (px, -py) if axis == "x-axis" else (-px, py)
        gold = f"({fx}, {fy})"
        q = (
            f"Find the midpoint M of A({x1}, {y1}) and B({x2}, {y2}), translate M by vector ({tx}, {ty}), "
            f"and then reflect the result across the {axis}. Report the final coordinates as (x, y)."
        )
        cot = (
            f"{t('given')} {t('pos')} A({x1},{y1}) {t('sep')} {t('pos')} B({x2},{y2}) {t('sep')} shift ({tx},{ty})\n"
            f"{t('step')} M {t('assign')} (({x1}{t('add')}{x2}){t('div')}2, ({y1}{t('add')}{y2}){t('div')}2) {t('eq')} ({mx},{my})\n"
            f"{t('step')} P {t('assign')} {t('translate')} M ({tx},{ty}) {t('eq')} ({px},{py})\n"
            f"{t('step')} F {t('assign')} {t('reflect')} {axis} P {t('eq')} ({fx},{fy}) {t('check')} {t('pos')} {gold}\n"
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Midpoint ({mx}, {my}) shifts to ({px}, {py}) and reflects across the {axis} to {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "perp_check":
        # Check if segment AB and segment CD are perpendicular (angle == 90 -> dot product == 0)
        want_perp = rng.random() < 0.52
        dx1 = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        dy1 = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        k = rng.choice([1, 2, -1])
        if want_perp:
            dx2, dy2 = -dy1 * k, dx1 * k
        else:
            dx2, dy2 = dx1 + rng.choice([1, 2]), dy1 + rng.choice([-1, 1])
            if dx1 * dx2 + dy1 * dy2 == 0:
                dx2 += 1
        xA, yA = rng.randint(-6, 6), rng.randint(-6, 6)
        xC, yC = rng.randint(-6, 6), rng.randint(-6, 6)
        xB, yB = xA + dx1, yA + dy1
        xD, yD = xC + dx2, yC + dy2
        dot = dx1 * dx2 + dy1 * dy2
        is_perp = dot == 0
        if is_perp != want_perp:
            return None
        gold = "Yes" if is_perp else "No"
        q = (
            f"Are line segment AB with A({xA}, {yA}), B({xB}, {yB}) and line segment CD with C({xC}, {yC}), D({xD}, {yD}) "
            f"perpendicular (meeting at 90 degrees)? Answer Yes or No."
        )
        cot = (
            f"{t('given')} {t('pos')} A({xA},{yA}),B({xB},{yB}) {t('sep')} C({xC},{yC}),D({xD},{yD})\n"
            f"{t('step')} v1 {t('assign')} ({dx1},{dy1}) {t('sep')} v2 {t('assign')} ({dx2},{dy2})\n"
            f"{t('step')} dot {t('assign')} {dx1}{t('mul')}{dx2} {t('add')} {dy1}{t('mul')}{dy2} {t('eq')} {dot}\n"
            f"{t('check')} {t('angle')} {t('eq')} 90 {t('iff')} dot {t('eq')} 0 {t('eq')} {t('true') if is_perp else t('false')}\n"
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"{gold}, the direction vectors ({dx1}, {dy1}) and ({dx2}, {dy2}) have dot product {dot}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # tri_area from 3 coordinates
    x1, y1 = rng.randint(-6, 6), rng.randint(-6, 6)
    x2, y2 = rng.randint(-6, 6), rng.randint(-6, 6)
    x3, y3 = rng.randint(-6, 6), rng.randint(-6, 6)
    det2 = abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if det2 == 0:
        return None
    area = Fraction(det2, 2)
    gold = fmt_rat(area)
    q = (
        f"Compute the exact area of the triangle with vertices A({x1}, {y1}), B({x2}, {y2}), and C({x3}, {y3}) "
        f"(integer or reduced fraction)."
    )
    cot = (
        f"{t('given')} {t('real')} {t('pos')} A({x1},{y1}) {t('sep')} B({x2},{y2}) {t('sep')} C({x3},{y3})\n"
        f"{t('step')} u {t('assign')} ({x2-x1},{y2-y1}) {t('sep')} v {t('assign')} ({x3-x1},{y3-y1})\n"
        f"{t('step')} cross {t('assign')} {t('abs')}({x2-x1}{t('mul')}{y3-y1} {t('sub')} {y2-y1}{t('mul')}{x3-x1}) {t('eq')} {det2}\n"
        f"{t('step')} {t('area')} T {t('assign')} {det2} {t('div')} 2 {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"Half the absolute 2D cross product is {det2}/2 = {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_spatial_navigate(rng: random.Random) -> dict | None:
    """Type 25: 2D position + heading navigation (translate, rotate, repeat loops), simulated independently."""
    person = rng.choice(B_PEOPLE)
    place = rng.choice(B_PLACES)
    veh = rng.choice(["rover", "surveyor drone", "skiff", "courier bot", "crawler"])
    # Headings: 0=North(0,1), 90=East(1,0), 180=South(0,-1), 270=West(-1,0)
    dirs = {0: (0, 1, "North"), 90: (1, 0, "East"), 180: (0, -1, "South"), 270: (-1, 0, "West")}
    h = rng.choice([0, 90, 180, 270])
    start_h = h
    x, y = 0, 0

    use_repeat = rng.random() < 0.45
    cmds_nl = []
    trace_sym = []

    if use_repeat:
        # 1 repeated motif + 1-2 extra moves
        reps = rng.choice([2, 3])
        step_m = rng.randint(2, 7)
        turn_deg = rng.choice([90, -90])
        turn_nl = "veer right 90" if turn_deg == 90 else "veer left 90"
        cmds_nl.append(f"cycle {reps}x: [proceed {_paces(step_m)}; {turn_nl}]")
        for _ in range(reps):
            dx, dy, _ = dirs[h]
            x += dx * step_m
            y += dy * step_m
            h = (h + turn_deg) % 360
        trace_sym.append(f"{t('repeat')} {reps}{t('mul')}({t('translate')} {step_m}, {t('rotate')} {turn_deg})->{t('pos')}({x},{y}) {t('angle')} {h}")
        # Add 2 more moves
        for _ in range(2):
            d2 = rng.randint(1, 9)
            dx, dy, _ = dirs[h]
            x += dx * d2
            y += dy * d2
            cmds_nl.append(f"proceed {_paces(d2)}")
            trace_sym.append(f"{t('translate')} ({dx*d2},{dy*d2})->{t('pos')}({x},{y})")
            if rng.random() < 0.7:
                td = rng.choice([90, -90, 180])
                h = (h + td) % 360
                tnl = {90: "veer right 90", -90: "veer left 90", 180: "about-face 180"}[td]
                cmds_nl.append(tnl)
                trace_sym.append(f"{t('rotate')} {td}->{t('angle')} {h}")
    else:
        n_legs = rng.randint(3, 5)
        for leg in range(n_legs):
            d = rng.randint(2, 9)
            dx, dy, _ = dirs[h]
            x += dx * d
            y += dy * d
            cmds_nl.append(f"proceed {_paces(d)}")
            trace_sym.append(f"{t('translate')} ({dx*d},{dy*d})->{t('pos')}({x},{y})")
            if leg < n_legs - 1:
                td = rng.choice([90, -90, 180])
                h = (h + td) % 360
                tnl = {90: "veer right 90", -90: "veer left 90", 180: "about-face 180"}[td]
                cmds_nl.append(tnl)
                trace_sym.append(f"{t('rotate')} {td}->{t('angle')} {h}")

    ask = rng.choice(["coords", "manhattan", "back_start"])
    if ask == "back_start" and rng.random() < 0.45 and (x, y) != (0, 0):
        w, ht = rng.randint(3, 9), rng.randint(3, 9)
        x, y, h = 0, 0, start_h
        cmds_nl = [f"cycle 2x: [proceed {w} paces; veer right 90; proceed {ht} paces; veer right 90]"]
        for _ in range(2):
            for dist_s in (w, ht):
                dx, dy, _ = dirs[h]
                x += dx * dist_s
                y += dy * dist_s
                h = (h + 90) % 360
        trace_sym = [
            f"{t('repeat')} 2{t('mul')}({t('translate')} {w}, {t('rotate')} 90, {t('translate')} {ht}, {t('rotate')} 90)->{t('pos')}({x},{y}) {t('angle')} {h}"
        ]

    manh = abs(x) + abs(y)
    at_origin = (x, y) == (0, 0)
    sep_s = f" {t('sep')} "
    intro = (
        f"Map {place} (+y=North, +x=East): {person}'s {veh} departs origin (0, 0) heading {dirs[start_h][2]}, "
        f"following instructions: {'; '.join(cmds_nl)}."
    )

    if ask == "coords":
        gold = f"({x}, {y})"
        q = f"{intro} What are its final (x, y) coordinates?"
        cot = (
            f"{t('given')} {t('state')} {t('pos')}(0,0) {t('angle')} {start_h}\n"
            f"{t('step')} {t('loop')} {sep_s.join(trace_sym)}\n"
            f"{t('step')} final {t('state')} {t('pos')}({x},{y}) {t('sep')} {t('dist')} {t('abs')}({x}){t('add')}{t('abs')}({y}) {t('eq')} {manh}\n"
            f"{t('check')} {t('pos')} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Simulating every move and turn puts the {veh} at {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if ask == "manhattan":
        q = f"{intro} What is its Manhattan distance |x| + |y| from the starting point (0, 0)?"
        cot = (
            f"{t('given')} {t('state')} {t('pos')}(0,0) {t('angle')} {start_h}\n"
            f"{t('step')} {t('loop')} {sep_s.join(trace_sym)}\n"
            f"{t('step')} {t('dist')} M {t('assign')} {t('abs')}({x}) {t('add')} {t('abs')}({y}) {t('eq')} {manh}\n"
            f"{t('check')} M {t('eq')} {manh} {t('therefore')} {t('ans')} {manh} {t('qed')}"
        )
        nl = f"The final position is ({x}, {y}), at Manhattan distance |{x}| + |{y}| = {manh}. Answer: {manh}"
        return _make_item(q, cot, nl, str(manh), is_mc=False)

    gold = "Yes" if at_origin else "No"
    q = f"{intro} Does the {veh} end back at its starting coordinates (0, 0)? Answer Yes or No."
    cot = (
        f"{t('given')} {t('state')} {t('pos')}(0,0) {t('angle')} {start_h}\n"
        f"{t('step')} {t('loop')} {sep_s.join(trace_sym)}\n"
        f"{t('check')} {t('pos')}({x},{y}) {t('eq')} (0,0) {t('eq')} {t('true') if at_origin else t('false')} {t('sep')} {t('dist')} {manh}\n"
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"{gold}, the {veh} finishes at ({x}, {y}). Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_mental_rotation(rng: random.Random) -> dict | None:
    """Type 26: 3x3 shape rotation/reflection matching, symmetry check, and coordinate rotation."""
    sub = rng.choice(["grid_rot_mc", "rot_equiv_yesno", "coord_rot_reflect"])

    if sub == "grid_rot_mc":
        # Generate an asymmetric 3x3 colored grid using palette from 2..9 (zero collision with binary ARC grids)
        pal = rng.sample([2, 3, 4, 5, 6, 7, 8, 9], 3)
        g = [[rng.choice(pal) for _ in range(3)] for _ in range(3)]
        cands_all = [
            ("90 deg clockwise", 90, _grid_rot90_cw(g), f"{t('rotate')} 90"),
            ("180 deg", 180, _grid_rot180(g), f"{t('rotate')} 180"),
            ("270 deg clockwise", 270, _grid_rot270_cw(g), f"{t('rotate')} 270"),
            ("horizontal mirror", 0, _grid_flip_h(g), f"{t('reflect')} horiz"),
            ("vertical mirror", 0, _grid_flip_v(g), f"{t('reflect')} vert"),
            ("main-diagonal transpose", 0, _grid_transpose(g), f"{t('reflect')} diag {t('swap')} (r,c)"),
        ]
        # Ensure at least 4 strictly distinct outputs != g
        uniq = []
        seen_s = {_fmt_grid_inline(g)}
        for item in cands_all:
            s = _fmt_grid_inline(item[2])
            if s not in seen_s:
                seen_s.add(s)
                uniq.append(item)
        if len(uniq) < 4:
            return None
        chosen = rng.choice(uniq)
        op_nl, ang, target_g, op_sym = chosen
        target_s = _fmt_grid_inline(target_g)
        distr_s = [_fmt_grid_inline(x[2]) for x in uniq if _fmt_grid_inline(x[2]) != target_s][:3]
        opts_txt, gold_L, letters = _mc_pack(rng, target_s, distr_s, "ABCD")
        elim_ls = ",".join([L for L in letters if L != gold_L][:2])
        q = (
            f"Apply a {op_nl} transformation to the 3x3 tile grid {_fmt_grid_inline(g)}. "
            f"Which option matches the resulting grid?\n{opts_txt}"
        )
        cot = (
            f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)} {t('sep')} {t('angle')} {ang}\n"
            f"{t('step')} G2 {t('assign')} {op_sym} G {t('eq')} {target_s}\n"
            f"{t('check')} {t('pos')} corners match {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Applying {op_nl} transforms the grid into {target_s}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if sub == "rot_equiv_yesno":
        pal = rng.sample([2, 3, 4, 5, 6, 7, 8, 9], 3)
        g = [[rng.choice(pal) for _ in range(3)] for _ in range(3)]
        rots = [g, _grid_rot90_cw(g), _grid_rot180(g), _grid_rot270_cw(g)]
        rot_strs = {_fmt_grid_inline(x) for x in rots}
        want_yes = rng.random() < 0.52
        if want_yes:
            deg, g2 = rng.choice([(90, rots[1]), (180, rots[2]), (270, rots[3])])
            is_eq = True
        else:
            # Flip horizontally; verify it is NOT in the pure-rotation orbit!
            g2 = _grid_flip_h(g)
            if _fmt_grid_inline(g2) in rot_strs:
                return None
            deg = 0
            is_eq = False
        gold = "Yes" if is_eq else "No"
        q = (
            f"Can the 3x3 pattern {_fmt_grid_inline(g)} be rotated (in the 2D plane without flipping) "
            f"to match {_fmt_grid_inline(g2)}? Answer Yes or No."
        )
        if is_eq:
            cot = (
                f"{t('given')} {t('grid')} A {t('sep')} {t('grid')} B {t('sep')} {t('find')} {t('rotate')} {t('angle')}\n"
                f"{t('step')} {t('rotate')} {deg} A {t('eq')} {_fmt_grid_inline(g2)} {t('eq')} B\n"
                f"{t('check')} {t('angle')} {deg} {t('impl')} match {t('eq')} {t('true')}\n"
                f"{t('therefore')} {t('ans')} Yes {t('qed')}"
            )
            nl = f"Yes, rotating the first grid {deg} degrees clockwise produces the second grid. Answer: Yes"
        else:
            cot = (
                f"{t('given')} {t('grid')} A {t('sep')} {t('grid')} B {t('sep')} {t('check')} {t('rotate')} 0,90,180,270\n"
                f"{t('step')} B {t('eq')} {t('reflect')} horiz A {t('sep')} B {t('notin')} rot_orbit(A)\n"
                f"{t('check')} {t('forall')} {t('angle')} ({t('rotate')} A {t('neq')} B) {t('eq')} {t('false')}\n"
                f"{t('therefore')} {t('ans')} No {t('qed')}"
            )
            nl = f"No, the second pattern is a mirror reflection and cannot be reached by pure rotation. Answer: No"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # coord_rot_reflect: rotate point (x, y) by 90/180/270 CCW around origin, then reflect across line y=x (swap)
    x, y = rng.randint(-8, 8), rng.randint(-8, 8)
    if x == 0 or y == 0 or abs(x) == abs(y):
        return None
    ang = rng.choice([90, 180, 270])
    if ang == 90:
        rx, ry = -y, x
    elif ang == 180:
        rx, ry = -x, -y
    else:
        rx, ry = y, -x
    fx, fy = ry, rx  # reflect across y = x swaps coordinates
    gold = f"({fx}, {fy})"
    q = (
        f"Rotate the point ({x}, {y}) counterclockwise by {ang} degrees about the origin, "
        f"then reflect the image across the diagonal line y = x. Give the final point as (x, y)."
    )
    cot = (
        f"{t('given')} {t('pos')} P({x},{y}) {t('sep')} {t('rotate')} {t('angle')} {ang} CCW {t('sep')} {t('reflect')} y=x\n"
        f"{t('step')} R {t('assign')} {t('rotate')} {ang} ({x},{y}) {t('eq')} ({rx},{ry})\n"
        f"{t('step')} F {t('assign')} {t('reflect')} diag R {t('eq')} {t('swap')} ({rx},{ry}) {t('eq')} ({fx},{fy})\n"
        f"{t('check')} {t('pos')} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"Rotating ({x}, {y}) by {ang} deg CCW gives ({rx}, {ry}), and reflecting across y = x yields {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


# ===========================================================================
# GROUP 7: SEQUENCES / STRINGS / STACKS (Types 27-30)
# ===========================================================================

def gen_word_sorting(rng: random.Random) -> dict | None:
    """Type 27: Partition string into words, sort (alpha/reverse/by-length), slice/swap, concat."""
    sub = rng.choice(["alpha_join", "reverse_kth", "len_sort_slice", "swap_then_sort"])
    n = rng.randint(5, 7)
    words = rng.sample(B_WORDS, n)

    if sub == "alpha_join":
        raw = " ".join(words)
        srt = sorted(words)
        gold = " ".join(srt)
        q = f"Sort the following list of words in standard alphabetical order (space-separated): {raw}"
        cot = (
            f"{t('given')} {t('list')} W0 {t('assign')} [{','.join(words)}]\n"
            f"{t('step')} W {t('assign')} {t('partition')} W0 {t('sep')} {t('card')} W {t('eq')} {n}\n"
            f"{t('step')} S {t('assign')} {t('sort')} asc W {t('eq')} [{','.join(srt)}]\n"
            f"{t('step')} out {t('assign')} {t('concat')} S {t('check')} {t('index')} S 1 {t('eq')} {srt[0]}\n"
            f"{t('therefore')} {t('ans')} [{','.join(srt)}] {t('qed')}"
        )
        nl = f"Sorted alphabetically, the words are: {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "reverse_kth":
        raw = ", ".join(words)
        srt = sorted(words)
        rev = srt[::-1]
        k = rng.randint(2, n - 1)
        target = rev[k - 1]
        opts_txt, gold_L, letters = _mc_pack(rng, target, [w for w in words if w != target][:4], "ABCDE")
        q = (
            f"Split the comma-separated words ({raw}), sort them alphabetically, reverse the resulting list, "
            f"and pick the {ordinal(k)} word.\n{opts_txt}"
        )
        cot = (
            f"{t('given')} {t('list')} raw {t('sep')} {t('query')} {t('index')} {k}\n"
            f"{t('step')} W {t('assign')} {t('partition')} raw {t('sep')} S {t('assign')} {t('sort')} asc W\n"
            f"{t('step')} R {t('assign')} {t('reflect')} S {t('eq')} [{','.join(rev)}]\n"
            f"{t('step')} ans {t('assign')} {t('index')} R {k} {t('eq')} {target} {t('check')} {t('eq')} {gold_L}\n"
            f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"In reverse alphabetical order, the {ordinal(k)} word is {target}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if sub == "len_sort_slice":
        # Sort by word length (tie-break alphabetically), slice first 3, join with '-'
        raw = " ".join(words)
        srt = sorted(words, key=lambda w: (len(w), w))
        top3 = srt[:3]
        gold = "-".join(top3)
        q = (
            f"Take the words \"{raw}\". Sort them by increasing character length (breaking ties alphabetically), "
            f"keep the first 3 words, and join them with hyphens '-'."
        )
        cot = (
            f"{t('given')} {t('list')} W0 {t('assign')} [{','.join(words)}] {t('sep')} key {t('card')}(w)\n"
            f"{t('step')} W {t('assign')} {t('partition')} W0 {t('sep')} S {t('assign')} {t('sort')} key len W\n"
            f"{t('step')} T {t('assign')} {t('slice')} S[0:3] {t('eq')} [{','.join(top3)}]\n"
            f"{t('step')} out {t('assign')} {t('concat')} '-' T {t('eq')} {gold} {t('check')} {t('card')} T {t('eq')} 3\n"
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"The three shortest words (with alphabetical tie-breaking) joined by hyphens are {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # swap_then_sort: swap positions i and j, slice[1:5], sort ascending
    raw = " ".join(words)
    i1, i2 = 0, n - 1
    swapped = words[:]
    swapped[i1], swapped[i2] = swapped[i2], swapped[i1]
    sl = swapped[1:5]
    srt = sorted(sl)
    gold = " ".join(srt)
    q = (
        f"Start with the word list [{', '.join(words)}]. Swap the first and last words, "
        f"extract the middle slice from position 2 through position 5 (1-indexed), sort those 4 words alphabetically, "
        f"and join them with spaces."
    )
    cot = (
        f"{t('given')} {t('list')} W {t('assign')} [{','.join(words)}]\n"
        f"{t('step')} W1 {t('assign')} {t('swap')} W(1,{n}) {t('sep')} sl {t('assign')} {t('slice')} W1[2..5]\n"
        f"{t('step')} S {t('assign')} {t('sort')} asc sl {t('eq')} [{','.join(srt)}]\n"
        f"{t('step')} out {t('assign')} {t('concat')} S {t('eq')} [{','.join(srt)}] {t('check')} {t('card')} S {t('eq')} 4\n"
        f"{t('therefore')} {t('ans')} [{','.join(srt)}] {t('qed')}"
    )
    nl = f"After swapping endpoints, slicing positions 2..5, and sorting, the result is {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_dyck_languages(rng: random.Random) -> dict | None:
    """Type 28: Bracket stack completion, balanced/mismatch detection, and max nesting depth."""
    pairs = {"(": ")", "[": "]", "{": "}", "<": ">"}
    tok_names = {"(": "LP", ")": "RP", "[": "LB", "]": "RB", "{": "LC", "}": "RC", "<": "LA", ">": "RA"}
    opens = list(pairs.keys())
    closes = set(pairs.values())
    sub = rng.choice(["complete_suffix", "is_balanced", "max_depth"])
    case_id = rng.randint(1000, 9999)
    auditor = rng.choice(B_PEOPLE)

    if sub == "complete_suffix":
        # Generate a valid Dyck prefix leaving 2-4 unclosed brackets on stack
        stack = []
        seq = []
        n_steps = rng.randint(6, 10)
        for _ in range(n_steps):
            if not stack or (len(stack) < 4 and rng.random() < 0.68):
                op = rng.choice(opens)
                stack.append(op)
                seq.append(op)
            else:
                op = stack.pop()
                seq.append(pairs[op])
        if not (2 <= len(stack) <= 4):
            return None
        # Independent stack replay
        st = []
        for ch in seq:
            if ch in pairs:
                st.append(ch)
            else:
                if not st or pairs[st[-1]] != ch:
                    return None
                st.pop()
        closing = [pairs[ch] for ch in reversed(st)]
        gold = " ".join(closing)
        pref_str = " ".join(seq)
        cue = ",".join(f"{i+1}:{tok_names[ch]}" for i, ch in enumerate(seq))
        ops_sym = " ".join(f"{t('push')}{ch}" if ch in pairs else f"{t('pop')}{ch}" for ch in seq)
        q = (
            f"Parser ticket #{case_id} ({auditor}): Complete the unclosed Dyck prefix `{pref_str}` "
            f"(tokens {cue}) so all brackets close cleanly (space-separated closing brackets)."
        )
        cot = (
            f"{t('given')} prefix '{pref_str}' {t('sep')} {t('state')} stk {t('assign')} []\n"
            f"{t('step')} {t('loop')} {ops_sym}\n"
            f"{t('step')} rem {t('state')} stk {t('eq')} [{''.join(st)}] {t('sep')} close {t('assign')} {t('reflect')} map(stk) {t('eq')} '{gold}'\n"
            f"{t('check')} {t('concat')} (prefix, close) {t('impl')} stk {t('eq')} {t('empty')} {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Unclosed brackets remaining on the stack are [{''.join(st)}], closed in reverse order by {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "is_balanced":
        # Generate a balanced sequence of length 8-12, and half the time inject a genuine mismatch/underflow error
        want_ok = rng.random() < 0.5
        stack = []
        seq = []
        target_pairs = rng.randint(4, 5)
        opened = 0
        while opened < target_pairs or stack:
            if opened < target_pairs and (not stack or rng.random() < 0.6):
                op = rng.choice(opens)
                stack.append(op)
                seq.append(op)
                opened += 1
            else:
                seq.append(pairs[stack.pop()])
        if not want_ok:
            # Corrupt one closing bracket to a wrong closer
            close_idxs = [i for i, ch in enumerate(seq) if ch in closes]
            ci = rng.choice(close_idxs)
            wrong = rng.choice([c for c in closes if c != seq[ci]])
            seq[ci] = wrong
        # Independent stack check
        st = []
        err_pos = None
        for idx, ch in enumerate(seq, 1):
            if ch in pairs:
                st.append(ch)
            else:
                if not st or pairs[st[-1]] != ch:
                    err_pos = idx
                    break
                st.pop()
        is_ok = (err_pos is None) and (len(st) == 0)
        if is_ok != want_ok:
            return None
        s_str = " ".join(seq)
        cue = ",".join(f"{i+1}:{tok_names[ch]}" for i, ch in enumerate(seq))
        gold = "Yes" if is_ok else "No"
        ops_sym = " ".join(f"{t('push')}{ch}" if ch in pairs else f"{t('pop')}{ch}" for ch in seq[:8])
        q = f"Audit #{case_id} ({auditor}): Is delimiter stream `{s_str}` ({cue}) a balanced Dyck sequence? Reply Yes or No."
        if is_ok:
            cot = (
                f"{t('given')} seq '{s_str}' {t('sep')} {t('state')} stk {t('assign')} [] {t('sep')} {t('repeat')} scan\n"
                f"{t('step')} {t('loop')} {ops_sym}\n"
                f"{t('check')} {t('error')} {t('eq')} {t('false')} {t('and')} {t('state')} stk {t('eq')} {t('empty')}\n"
                f"{t('therefore')} {t('ans')} Yes {t('qed')}"
            )
            nl = f"Yes, every delimiter matches in LIFO order and the stack finishes empty. Answer: Yes"
        else:
            cot = (
                f"{t('given')} seq '{s_str}' {t('sep')} {t('state')} stk {t('assign')} [] {t('sep')} {t('repeat')} scan\n"
                f"{t('step')} {t('loop')} {ops_sym}\n"
                f"{t('check')} {t('index')} {err_pos} {t('impl')} {t('error')} mismatch {t('eq')} {t('true')}\n"
                f"{t('therefore')} {t('ans')} No {t('qed')}"
            )
            nl = f"No, a bracket mismatch occurs at position {err_pos}. Answer: No"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # max_depth of a balanced Dyck sequence
    target_pairs = rng.randint(5, 7)
    stack = []
    seq = []
    opened = 0
    max_d = 0
    while opened < target_pairs or stack:
        if opened < target_pairs and (not stack or rng.random() < 0.62):
            op = rng.choice(opens)
            stack.append(op)
            seq.append(op)
            opened += 1
            if len(stack) > max_d:
                max_d = len(stack)
        else:
            seq.append(pairs[stack.pop()])
    # Independent verify
    st = []
    md_chk = 0
    for ch in seq:
        if ch in pairs:
            st.append(ch)
            md_chk = max(md_chk, len(st))
        else:
            if not st or pairs[st[-1]] != ch:
                return None
            st.pop()
    if st or md_chk != max_d:
        return None
    s_str = " ".join(seq)
    cue = ",".join(f"{i+1}:{tok_names[ch]}" for i, ch in enumerate(seq))
    ops_sym = " ".join(f"{t('push')}{ch}" if ch in pairs else f"{t('pop')}{ch}" for ch in seq[:8])
    q = f"Depth trace #{case_id} ({auditor}): Find the peak nesting depth of balanced string `{s_str}` ({cue})."
    cot = (
        f"{t('given')} seq '{s_str}' {t('sep')} {t('state')} stk {t('assign')} [] {t('sep')} {t('repeat')} scan\n"
        f"{t('step')} {t('loop')} {ops_sym}\n"
        f"{t('step')} depth {t('assign')} {t('max')} {t('card')} stk {t('eq')} {max_d} {t('sep')} {t('error')} {t('eq')} {t('false')}\n"
        f"{t('check')} final stk {t('eq')} {t('empty')} {t('therefore')} {t('ans')} {max_d} {t('qed')}"
    )
    nl = f"Tracking the stack size during the scan reaches a peak depth of {max_d}. Answer: {max_d}"
    return _make_item(q, cot, nl, str(max_d), is_mc=False)


def gen_shuffle_tracking(rng: random.Random) -> dict | None:
    """Type 29: Track objects held by 4-7 people or numbered slots across 4-6 swaps."""
    sub = rng.choice(["holders_mc", "cups_pos"])

    if sub == "holders_mc":
        n = rng.choice([5, 6, 7])
        people = rng.sample(B_PEOPLE, n)
        objs = rng.sample(B_TOKENS_OBJ, n)
        state = {people[i]: objs[i] for i in range(n)}
        init_nl = ", ".join(f"{people[i]} holds the {objs[i]}" for i in range(n))
        n_swaps = rng.randint(4, 6)
        swaps = []
        swaps_nl = []
        prev_pair = None
        for _ in range(n_swaps):
            a, b = rng.sample(people, 2)
            while {a, b} == prev_pair:
                a, b = rng.sample(people, 2)
            prev_pair = {a, b}
            swaps.append((a, b))
            state[a], state[b] = state[b], state[a]
            phr = rng.choice([
                f"{a} and {b} trade items.",
                f"{a} exchanges objects with {b}.",
                f"{a} and {b} swap what they hold.",
            ])
            swaps_nl.append(phr)

        # Independent replay verification
        chk = {people[i]: objs[i] for i in range(n)}
        for a, b in swaps:
            chk[a], chk[b] = chk[b], chk[a]
        if chk != state:
            return None

        ask_who = rng.random() < 0.5
        if ask_who:
            target_p = rng.choice(people)
            target_obj = state[target_p]
            opts_txt, gold_L, letters = _mc_pack(rng, target_p, [p for p in people if p != target_p], "ABCDEFG")
            q = f"Initially, {init_nl}. Then in order: {' '.join(swaps_nl)}\nWho ends up holding the {target_obj}?\n{opts_txt}"
            query_sym = f"{t('query')} holder({target_obj})"
            ans_sym = f"{t('index')} {t('state')} {target_p} {t('eq')} {target_obj}"
            nl = f"After all {n_swaps} swaps, {target_p} holds the {target_obj}. Answer: ({gold_L})"
        else:
            target_p = rng.choice(people)
            target_obj = state[target_p]
            opts_txt, gold_L, letters = _mc_pack(rng, target_obj, [o for o in objs if o != target_obj], "ABCDEFG")
            q = f"At the start, {init_nl}. Next: {' '.join(swaps_nl)}\nWhich object does {target_p} hold at the end?\n{opts_txt}"
            query_sym = f"{t('query')} {t('object')}({target_p})"
            ans_sym = f"{t('index')} {t('state')} {target_p} {t('eq')} {target_obj}"
            nl = f"Following all {n_swaps} swaps, {target_p} holds the {target_obj}. Answer: ({gold_L})"

        elim_ls = ",".join([L for L in letters if L != gold_L][:3])
        sw_sym = f" {t('sep')} ".join(f"{t('swap')}({a},{b})" for a, b in swaps)
        cot = (
            f"{t('given')} {t('object')} {n} items {t('sep')} {t('state')} init {t('sep')} {query_sym}\n"
            f"{t('step')} {sw_sym}\n"
            f"{t('step')} {ans_sym} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('check')} {t('state')} final {t('eq')} {gold_L} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    # cups_pos: 5 numbered slots 1..5 holding colored balls; 5 pairwise swaps; ask final slot number of target color
    n = 5
    cols = rng.sample(B_COLORS, n)
    slots = cols[:]  # 0-indexed -> slot 1..5
    n_swaps = 5
    swaps = []
    swaps_nl = []
    for _ in range(n_swaps):
        i, j = sorted(rng.sample(range(n), 2))
        swaps.append((i + 1, j + 1))
        slots[i], slots[j] = slots[j], slots[i]
        swaps_nl.append(f"swap slots {i+1} and {j+1}")
    target_col = rng.choice(cols)
    final_pos = slots.index(target_col) + 1
    # Replay check
    s_chk = cols[:]
    for a, b in swaps:
        s_chk[a - 1], s_chk[b - 1] = s_chk[b - 1], s_chk[a - 1]
    if s_chk.index(target_col) + 1 != final_pos:
        return None
    init_s = ", ".join(f"slot {i+1}: {cols[i]}" for i in range(n))
    q = (
        f"Five numbered cups hold one colored stone each ({init_s}). "
        f"Perform these swaps in sequence: {'; '.join(swaps_nl)}. "
        f"Which slot number (1 to 5) holds the {target_col} stone at the end?"
    )
    sw_sym = f" {t('sep')} ".join(f"{t('swap')}({a},{b})" for a, b in swaps)
    cot = (
        f"{t('given')} {t('object')} {t('state')} [{','.join(cols)}] {t('sep')} {t('query')} {t('pos')}({target_col})\n"
        f"{t('step')} {sw_sym}\n"
        f"{t('step')} final {t('state')} [{','.join(slots)}] {t('sep')} {t('index')} {final_pos} {t('eq')} {target_col}\n"
        f"{t('check')} {t('pos')} {target_col} {t('eq')} {final_pos} {t('therefore')} {t('ans')} {final_pos} {t('qed')}"
    )
    nl = f"After the swaps, the final arrangement is {slots}, placing {target_col} in slot {final_pos}. Answer: {final_pos}"
    return _make_item(q, cot, nl, str(final_pos), is_mc=False)


def gen_list_pipelines(rng: random.Random) -> dict | None:
    """Type 30: Multi-stage functional & stack pipelines (filter/map/sort/reflect/slice/concat/partition/push/pop/repeat)."""
    sub = rng.choice(["filter_map_slice", "concat_partition_sum", "stack_repeat_reflect"])

    if sub == "filter_map_slice":
        xs = [rng.randint(1, 18) for _ in range(7)]
        pred_kind = rng.choice(["even", "odd", "gt5"])
        if pred_kind == "even":
            f_xs = [x for x in xs if x % 2 == 0]
            f_nl = "keep only even numbers"
            f_sym = f"{t('filter')} (x{t('mod')}2{t('eq')}0)"
        elif pred_kind == "odd":
            f_xs = [x for x in xs if x % 2 == 1]
            f_nl = "keep only odd numbers"
            f_sym = f"{t('filter')} (x{t('mod')}2{t('eq')}1)"
        else:
            f_xs = [x for x in xs if x > 5]
            f_nl = "keep only numbers greater than 5"
            f_sym = f"{t('filter')} (x{t('gt')}5)"
        if len(f_xs) < 3:
            return None
        mult = rng.choice([2, 3])
        add_c = rng.randint(1, 5)
        m_xs = [mult * x + add_c for x in f_xs]
        s_xs = sorted(m_xs)
        sl = s_xs[:3]
        ask_sum = rng.random() < 0.5
        if ask_sum:
            ans = sum(sl)
            gold = str(ans)
            q = (
                f"Transform list L = {xs} in stages: first {f_nl}; next apply affine map v -> {mult}*v + {add_c}; "
                f"then sort ascending, slice the leading 3 entries, and sum them."
            )
            cot = (
                f"{t('given')} {t('list')} L {t('assign')} {xs}\n"
                f"{t('step')} F {t('assign')} {f_sym} L {t('eq')} {f_xs}\n"
                f"{t('step')} M {t('assign')} {t('map')} ({mult}x{t('add')}{add_c}) F {t('eq')} {m_xs}\n"
                f"{t('step')} S {t('assign')} {t('slice')} ({t('sort')} asc M)[0:3] {t('eq')} {sl} {t('sep')} {t('sum')} S {t('eq')} {ans}\n"
                f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
            )
            nl = f"Filtering gives {f_xs}, mapping gives {m_xs}, sorting & slicing top 3 gives {sl}, summing to {ans}. Answer: {ans}"
            return _make_item(q, cot, nl, gold, is_mc=False)
        else:
            gold = str(sl)
            q = (
                f"Transform list L = {xs} in stages: first {f_nl}; next apply affine map v -> {mult}*v + {add_c}; "
                f"then sort ascending and retain the leading 3 entries as [a, b, c]."
            )
            cot = (
                f"{t('given')} {t('list')} L {t('assign')} {xs}\n"
                f"{t('step')} F {t('assign')} {f_sym} L {t('eq')} {f_xs}\n"
                f"{t('step')} M {t('assign')} {t('map')} ({mult}x{t('add')}{add_c}) F {t('eq')} {m_xs}\n"
                f"{t('step')} S {t('assign')} {t('slice')} ({t('sort')} asc M)[0:3] {t('eq')} {sl} {t('check')} {t('card')} S {t('eq')} 3\n"
                f"{t('therefore')} {t('ans')} {gold} {t('qed')}"
            )
            nl = f"The pipeline produces {gold}. Answer: {gold}"
            return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "concat_partition_sum":
        a = [rng.randint(1, 15) for _ in range(3)]
        b = [rng.randint(1, 15) for _ in range(3)]
        joined = a + b
        evens = [x for x in joined if x % 2 == 0]
        odds = [x for x in joined if x % 2 == 1]
        if not evens or not odds:
            return None
        pick_even = rng.random() < 0.5
        grp = evens if pick_even else odds
        lbl = "even" if pick_even else "odd"
        ans = sum(grp)
        q = (
            f"Concatenate lists A = {a} and B = {b}, partition the combined list into even and odd groups, "
            f"and compute the sum of the {lbl} group."
        )
        cot = (
            f"{t('given')} {t('list')} A {t('assign')} {a} {t('sep')} B {t('assign')} {b}\n"
            f"{t('step')} C {t('assign')} {t('concat')} (A,B) {t('eq')} {joined}\n"
            f"{t('step')} {t('partition')} parity C: even{t('eq')}{evens} {t('sep')} odd{t('eq')}{odds}\n"
            f"{t('step')} {t('sum')} {lbl} {t('eq')} {ans} {t('check')} {t('card')} {lbl} {t('eq')} {len(grp)}\n"
            f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"After concatenating to {joined}, the {lbl} partition is {grp}, whose sum is {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    # stack_repeat_reflect: repeat a 2-elem seed 2x, push v1, pop 1, push v2, reverse (reflect), return index k
    seed_l = [rng.randint(1, 9), rng.randint(1, 9)]
    v1, v2 = rng.randint(10, 25), rng.randint(10, 25)
    st = seed_l * 2
    st.append(v1)
    popped = st.pop()
    st.append(v2)
    rev = st[::-1]
    k = rng.randint(1, len(rev))
    ans = rev[k - 1]
    q = (
        f"Start with list {seed_l}. Repeat it 2 times, push {v1} onto the end, pop the last element, "
        f"push {v2} onto the end, then reverse the list. What is element #{k} (1-indexed)?"
    )
    cot = (
        f"{t('given')} {t('list')} S {t('assign')} {seed_l}\n"
        f"{t('step')} S1 {t('assign')} {t('repeat')} 2 S {t('eq')} {seed_l*2}\n"
        f"{t('step')} {t('push')} {v1} {t('sep')} {t('pop')} {popped} {t('sep')} {t('push')} {v2} -> {st}\n"
        f"{t('step')} R {t('assign')} {t('reflect')} S {t('eq')} {rev} {t('sep')} {t('index')} R {k} {t('eq')} {ans}\n"
        f"{t('therefore')} {t('ans')} {ans} {t('qed')}"
    )
    nl = f"After repeating, stack ops, and reversing, the list is {rev}; element #{k} is {ans}. Answer: {ans}"
    return _make_item(q, cot, nl, str(ans), is_mc=False)

# ===========================================================================
# GROUP 8: TABLES / ATTRIBUTES / COUNTING (Types 31-33)
# ===========================================================================

def gen_table_reasoning(rng: random.Random) -> dict | None:
    """Type 31: Penguins-style relational tables with filter, sort, extremum, and row-update queries."""
    dom = rng.choice(B_TABLE_DOMAINS)
    n_rows = rng.choice([5, 6])
    names = rng.sample(dom["names"], n_rows)
    lo1, hi1 = dom["num1_range"]
    lo2, hi2 = dom["num2_range"]
    v1s = rng.sample(range(lo1, hi1 + 1), n_rows)
    v2s = rng.sample(range(lo2, hi2 + 1), n_rows)
    # Guarantee at least 3 rows share one category so filtered 2nd-rank/max/min are rich
    target_cat = rng.choice(dom["cats"])
    other_cats = [c for c in dom["cats"] if c != target_cat]
    cats = [target_cat] * 3 + [rng.choice(other_cats) for _ in range(n_rows - 3)]
    rng.shuffle(cats)
    rows = [
        {"name": names[i], "cat": cats[i], "v1": v1s[i], "v2": v2s[i]}
        for i in range(n_rows)
    ]

    hdr = f"| Name | {dom['cat_col']} | {dom['num1_col']} | {dom['num2_col']} |"
    sep_row = "|---|---|---:|---:|"
    body_rows = [f"| {r['name']} | {r['cat']} | {r['v1']} | {r['v2']} |" for r in rows]
    table_md = "\n".join([hdr, sep_row] + body_rows)

    q_kind = rng.choice(["filter_max_mc", "filter_second", "add_row_count", "filter_min_val"])
    f_rows = [r for r in rows if r["cat"] == target_cat]

    if q_kind == "filter_max_mc":
        pick_max = rng.random() < 0.5
        best = max(f_rows, key=lambda r: r["v1"]) if pick_max else min(f_rows, key=lambda r: r["v1"])
        op_tok = t("max") if pick_max else t("min")
        adj = "highest" if pick_max else "lowest"
        distrs = [r["name"] for r in rows if r["name"] != best["name"]][:4]
        opts_txt, gold_L, letters = _mc_pack(rng, best["name"], distrs, "ABCDE")
        elim_ls = ",".join([L for L in letters if L != gold_L][:2])
        q = (
            f"Inspect this catalog of {dom['title']}:\n{table_md}\n"
            f"Among {dom['title']} with {dom['cat_col']} = {target_cat}, which {dom['entity']} has the {adj} {dom['num1_key']}?\n{opts_txt}"
        )
        f_names = ",".join(f"{r['name']}({r['v1']})" for r in f_rows)
        cot = (
            f"{t('given')} table {n_rows} rows {t('sep')} {t('attr')} {dom['cat_col']} {t('eq')} {target_cat}\n"
            f"{t('step')} F {t('assign')} {t('filter')} ({t('attr')} {dom['cat_col']}{t('eq')}{target_cat}) {t('eq')} [{f_names}]\n"
            f"{t('step')} best {t('assign')} {op_tok} key {dom['num1_key']} F {t('eq')} {best['name']}({best['v1']})\n"
            f"{t('check')} {t('elim')} {elim_ls} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Filtering to {target_cat} yields {len(f_rows)} entries; {best['name']} has the {adj} {dom['num1_key']} ({best['v1']}). Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if q_kind == "filter_second":
        srt = sorted(f_rows, key=lambda r: r["v2"], reverse=True)
        sec = srt[1]
        q = (
            f"Here is a table of {dom['title']}:\n{table_md}\n"
            f"Filter to rows where {dom['cat_col']} is {target_cat} and sort by {dom['num2_key']} descending. "
            f"Which {dom['entity']} ranks 2nd?"
        )
        srt_s = ",".join(f"{r['name']}({r['v2']})" for r in srt)
        cot = (
            f"{t('given')} table {n_rows} rows {t('sep')} {t('attr')} {dom['cat_col']} {t('eq')} {target_cat}\n"
            f"{t('step')} F {t('assign')} {t('filter')} ({t('attr')} {dom['cat_col']}{t('eq')}{target_cat}) {t('sep')} {t('card')} F {t('eq')} {len(f_rows)}\n"
            f"{t('step')} S {t('assign')} {t('sort')} desc {dom['num2_key']} F {t('eq')} [{srt_s}]\n"
            f"{t('step')} r2 {t('assign')} {t('index')} S 2 {t('eq')} {sec['name']} {t('check')} {srt[0]['v2']} {t('gt')} {sec['v2']}\n"
            f"{t('therefore')} {t('ans')} {sec['name']} {t('qed')}"
        )
        nl = f"Sorting the {target_cat} rows by {dom['num2_key']} descending places {sec['name']} ({sec['v2']}) in 2nd place. Answer: {sec['name']}"
        return _make_item(q, cot, nl, sec["name"], is_mc=False)

    if q_kind == "add_row_count":
        # Add a new record dynamically, then count how many rows satisfy num1 > threshold
        extra_nm = [x for x in dom["names"] if x not in names][0]
        extra_v1 = rng.randint(lo1, hi1)
        extra_v2 = rng.randint(lo2, hi2)
        extra_cat = rng.choice(dom["cats"])
        all_rows = rows + [{"name": extra_nm, "cat": extra_cat, "v1": extra_v1, "v2": extra_v2}]
        med_v = sorted(r["v1"] for r in all_rows)[len(all_rows) // 2]
        qual = [r for r in all_rows if r["v1"] > med_v]
        q = (
            f"Consider the table of {dom['title']}:\n{table_md}\n"
            f"A new {dom['entity']} `{extra_nm}` ({dom['cat_col']}={extra_cat}, {dom['num1_col']}={extra_v1}, {dom['num2_col']}={extra_v2}) is added. "
            f"After this addition, how many {dom['title']} have {dom['num1_key']} strictly greater than {med_v}?"
        )
        q_names = ",".join(r["name"] for r in qual)
        cot = (
            f"{t('given')} table {n_rows} rows {t('sep')} add {extra_nm}({extra_v1}) -> {n_rows+1} rows\n"
            f"{t('step')} F {t('assign')} {t('filter')} ({t('attr')} {dom['num1_key']} {t('gt')} {med_v}) {t('eq')} [{q_names}]\n"
            f"{t('step')} cnt {t('assign')} {t('card')} F {t('eq')} {len(qual)} {t('check')} cnt {t('eq')} {len(qual)}\n"
            f"{t('therefore')} {t('ans')} {len(qual)} {t('qed')}"
        )
        nl = f"After adding {extra_nm}, {len(qual)} entries exceed {med_v}. Answer: {len(qual)}"
        return _make_item(q, cot, nl, str(len(qual)), is_mc=False)

    # filter_min_val: sum of v2 across filtered rows
    tot_v2 = sum(r["v2"] for r in f_rows)
    vals_s = "+".join(str(r["v2"]) for r in f_rows)
    q = (
        f"Review the table of {dom['title']}:\n{table_md}\n"
        f"What is the combined total of {dom['num2_col']} across all {dom['title']} whose {dom['cat_col']} is {target_cat}?"
    )
    cot = (
        f"{t('given')} table {n_rows} rows {t('sep')} {t('attr')} {dom['cat_col']} {t('eq')} {target_cat}\n"
        f"{t('step')} F {t('assign')} {t('filter')} ({t('attr')} {dom['cat_col']}{t('eq')}{target_cat}) {t('sep')} {t('card')} F {t('eq')} {len(f_rows)}\n"
        f"{t('step')} tot {t('assign')} {t('sum')} ({vals_s}) {t('eq')} {tot_v2} {t('check')} {t('eq')} {tot_v2}\n"
        f"{t('therefore')} {t('ans')} {tot_v2} {t('qed')}"
    )
    nl = f"The {len(f_rows)} matching rows contribute {vals_s} = {tot_v2}. Answer: {tot_v2}"
    return _make_item(q, cot, nl, str(tot_v2), is_mc=False)


def gen_object_counting(rng: random.Random) -> dict | None:
    """Type 32: Filter mixed narrative inventory by semantic category and sum quantities / count distinct types."""
    cat_keys = rng.sample(list(B_CAT_ITEMS.keys()), 3)
    target_cat = cat_keys[0]
    n_target = rng.randint(3, 4)
    n_other1 = rng.randint(2, 3)
    n_other2 = rng.randint(1, 2)

    entries = []
    for it in rng.sample(B_CAT_ITEMS[target_cat], n_target):
        entries.append((it, target_cat, rng.randint(1, 5)))
    for it in rng.sample(B_CAT_ITEMS[cat_keys[1]], n_other1):
        entries.append((it, cat_keys[1], rng.randint(1, 5)))
    for it in rng.sample(B_CAT_ITEMS[cat_keys[2]], n_other2):
        entries.append((it, cat_keys[2], rng.randint(1, 5)))
    rng.shuffle(entries)

    qty_words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    items_nl = []
    for it, cat, qv in entries:
        plural = it if qv == 1 else (it + "es" if it.endswith(("s", "x", "ch", "sh")) else it + "s")
        items_nl.append(f"{qty_words[qv]} {plural}")
    person = rng.choice(B_PEOPLE)
    matched = [(it, qv) for it, cat, qv in entries if cat == target_cat]
    tot_qty = sum(qv for _, qv in matched)
    if sum(qv for it, cat, qv in entries if cat == target_cat) != tot_qty:
        return None

    cat_plural = target_cat + "s"
    q = (
        f"{person}'s supply chest holds: {', '.join(items_nl[:-1])}, and {items_nl[-1]}. "
        f"How many {cat_plural} are in the chest altogether?"
    )
    m_sym = ",".join(f"{it}:{qv}" for it, qv in matched)
    sum_sym = f" {t('add')} ".join(str(qv) for _, qv in matched)
    cot = (
        f"{t('given')} {t('object')} list ({len(entries)} entries) {t('sep')} {t('partition')} by {t('attr')} category\n"
        f"{t('step')} F {t('assign')} {t('filter')} ({t('attr')} cat{t('eq')}{target_cat}) {t('eq')} [{m_sym}]\n"
        f"{t('step')} Q {t('assign')} {t('map')} qty F {t('sep')} {t('card')} F {t('eq')} {len(matched)}\n"
        f"{t('step')} tot {t('assign')} {t('sum')} ({sum_sym}) {t('eq')} {tot_qty} {t('check')} {t('eq')} {tot_qty}\n"
        f"{t('therefore')} {t('ans')} {tot_qty} {t('qed')}"
    )
    nl = f"Counting only {cat_plural} ({', '.join(f'{q} {it}' for it, q in matched)}) gives {tot_qty}. Answer: {tot_qty}"
    return _make_item(q, cot, nl, str(tot_qty), is_mc=False)


def gen_colored_objects(rng: random.Random) -> dict | None:
    """Type 33: Row of colored objects with position + attribute queries (adjacent color, count right-of, post-removal)."""
    n = rng.choice([6, 7])
    objs = rng.sample(B_TOKENS_OBJ, n)
    # Assign colors so 2-3 share a color for rich counting/filtering
    palette = rng.sample(B_COLORS, 4)
    cols = [palette[0], palette[0], palette[1], palette[1]] + [rng.choice(palette) for _ in range(n - 4)]
    rng.shuffle(cols)
    row = [(i + 1, cols[i], objs[i]) for i in range(n)]  # (pos 1..n, color, obj)

    row_nl = ", ".join(_art(f"{c} {o}") for _, c, o in row)
    sub = rng.choice(["adj_color_mc", "count_right_color", "remove_color_kth"])

    if sub == "adj_color_mc":
        ref_i = rng.randint(1, n - 2)
        side = rng.choice(["left", "right"])
        tgt_i = ref_i - 1 if side == "left" else ref_i + 1
        step_dir = -1 if side == "left" else 1
        _, ref_c, ref_o = row[ref_i]
        tgt_pos, tgt_c, tgt_o = row[tgt_i]
        distrs = [c for c in B_COLORS if c != tgt_c]
        opts_txt, gold_L, letters = _mc_pack(rng, tgt_c, rng.sample(distrs, 3), "ABCD")
        q = (
            f"Arranged in a straight line from left to right on a workbench are: {row_nl}. "
            f"What color is the item immediately to the {side} of the {ref_c} {ref_o}?\n{opts_txt}"
        )
        cot = (
            f"{t('given')} {n} {t('object')} row {t('sep')} {t('pos')}({ref_o}) {t('eq')} {ref_i+1}\n"
            f"{t('step')} p {t('assign')} {t('next')} {ref_i+1} ({step_dir}) {t('eq')} {tgt_pos}\n"
            f"{t('step')} item {t('assign')} {t('index')} row {tgt_pos} {t('eq')} {tgt_o} {t('sep')} {t('attr')} color {t('eq')} {tgt_c}\n"
            f"{t('check')} {t('attr')} color {t('eq')} {tgt_c} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"The object immediately to the {side} of the {ref_c} {ref_o} is the {tgt_c} {tgt_o}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if sub == "count_right_color":
        ref_i = rng.randint(0, n - 3)
        _, ref_c, ref_o = row[ref_i]
        query_col = rng.choice(palette[:2])
        right_items = [r for r in row if r[0] > ref_i + 1]
        matched = [r for r in right_items if r[1] == query_col]
        cnt = len(matched)
        q = (
            f"Lined up from left to right on a display ledge are: {row_nl}. "
            f"How many {query_col} objects lie strictly to the right of the {ref_c} {ref_o}?"
        )
        m_s = ",".join(f"{r[2]}@{r[0]}" for r in matched) if matched else "none"
        cot = (
            f"{t('given')} {n} {t('object')} row {t('sep')} {t('pos')}({ref_o}) {t('eq')} {ref_i+1}\n"
            f"{t('step')} R {t('assign')} {t('filter')} ({t('pos')} {t('gt')} {ref_i+1}) {t('sep')} {t('partition')} color\n"
            f"{t('step')} F {t('assign')} {t('filter')} ({t('attr')} color{t('eq')}{query_col}) R {t('eq')} [{m_s}]\n"
            f"{t('step')} cnt {t('assign')} {t('card')} F {t('eq')} {cnt} {t('check')} {t('eq')} {cnt}\n"
            f"{t('therefore')} {t('ans')} {cnt} {t('qed')}"
        )
        nl = f"Strictly to the right of the {ref_c} {ref_o}, there are {cnt} {query_col} object(s). Answer: {cnt}"
        return _make_item(q, cot, nl, str(cnt), is_mc=False)

    # remove_color_kth: remove all items of palette[0], ask k-th remaining from left
    rem_col = palette[0]
    kept = [r for r in row if r[1] != rem_col]
    if len(kept) < 3:
        return None
    k = rng.randint(1, len(kept))
    ans_obj = kept[k - 1][2]
    q = (
        f"On a shelf from left to right sit: {row_nl}. "
        f"If every {rem_col} item is removed while keeping the rest in order, which object becomes the {ordinal(k)} from the left?"
    )
    k_s = ",".join(r[2] for r in kept)
    cot = (
        f"{t('given')} {n} {t('object')} row {t('sep')} remove {t('attr')} color{t('eq')}{rem_col}\n"
        f"{t('step')} K {t('assign')} {t('filter')} ({t('attr')} color {t('neq')} {rem_col}) {t('eq')} [{k_s}]\n"
        f"{t('step')} tgt {t('assign')} {t('index')} K {k} {t('eq')} {ans_obj} {t('sep')} {t('card')} K {t('eq')} {len(kept)}\n"
        f"{t('check')} {t('pos')} {ans_obj} {t('eq')} {k} {t('therefore')} {t('ans')} {ans_obj} {t('qed')}"
    )
    nl = f"Removing all {rem_col} items leaves [{', '.join(r[2] for r in kept)}]; the {ordinal(k)} item is the {ans_obj}. Answer: {ans_obj}"
    return _make_item(q, cot, nl, ans_obj, is_mc=False)


# ===========================================================================
# GROUP 9: GRID / ABSTRACT ARC-STYLE (Types 34-36)
# ===========================================================================

def gen_grid_transform(rng: random.Random) -> dict | None:
    """Type 34: Direct 2-step grid transforms (rotate/reflect/translate/scale/repeat/subst/slice/concat)."""
    sub = rng.choice(["rot_recolor", "crop_tile", "scale_area", "shift_reflect_mc"])
    c0, c1, c2 = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], 3)

    if sub == "rot_recolor":
        g = [[rng.choice([c0, c1, c2]) for _ in range(3)] for _ in range(3)]
        if sum(v == c1 for r in g for v in r) < 1:
            return None
        ang = rng.choice([90, 180, 270])
        g1 = {90: _grid_rot90_cw, 180: _grid_rot180, 270: _grid_rot270_cw}[ang](g)
        c_new = rng.choice([x for x in range(1, 10) if x not in (c0, c1, c2)])
        g2 = _grid_recolor(g1, {c1: c_new})
        gold = _fmt_grid_inline(g2)
        q = (
            f"Given the 3x3 integer grid {_fmt_grid_inline(g)}, first rotate it {ang} degrees clockwise, "
            f"then recolor every cell with value {c1} to {c_new}. Output the final grid."
        )
        cot = (
            f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)} {t('sep')} {t('object')} cells\n"
            f"{t('step')} G1 {t('assign')} {t('rotate')} {ang} G {t('eq')} {_fmt_grid_inline(g1)}\n"
            f"{t('step')} G2 {t('assign')} {t('subst')} ({c1}->{c_new}) G1 {t('eq')} {gold}\n"
            f"{t('check')} {t('area')} G2 {t('eq')} 9 {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Rotating {ang} deg CW and recoloring {c1} to {c_new} produces {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "crop_tile":
        g = [[rng.choice([c0, c1, c2]) for _ in range(3)] for _ in range(3)]
        # Crop top 2 rows (2x3) or left 2 cols (3x2), then tile horizontally/vertically (repeat + concat)
        top2 = g[:2]
        # Crop to 2x2 top-left subgrid then repeat horizontally (2x4)
        sub2 = [r[:2] for r in g[:2]]
        tiled = _grid_tile_h(sub2, 2)
        gold = _fmt_grid_inline(tiled)
        q = (
            f"Take the 3x3 grid {_fmt_grid_inline(g)}. Crop its top-left 2x2 sub-grid, "
            f"then horizontally tile (concatenate side by side) that 2x2 sub-grid 2 times. Write the resulting 2x4 grid."
        )
        cot = (
            f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)}\n"
            f"{t('step')} S {t('assign')} {t('slice')} G[0:2,0:2] {t('eq')} {_fmt_grid_inline(sub2)}\n"
            f"{t('step')} T {t('assign')} {t('repeat')} 2 ({t('concat')} horiz S) {t('eq')} {gold}\n"
            f"{t('check')} {t('area')} T {t('eq')} 2 {t('mul')} 4 {t('eq')} 8 {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Cropping the top-left 2x2 block {_fmt_grid_inline(sub2)} and tiling it twice horizontally gives {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "scale_area":
        # 2x2 grid upscaled by factor 2 -> 4x4 grid; count non-zero cells (area) after scaling & recolor
        g = [[rng.choice([0, c1, c2]) for _ in range(2)] for _ in range(2)]
        nz = sum(1 for r in g for v in r if v != 0)
        if nz == 0:
            return None
        g_up = _grid_scale2(g)
        nz_up = sum(1 for r in g_up for v in r if v != 0)
        if nz_up != nz * 4:
            return None
        q = (
            f"A 2x2 pattern {_fmt_grid_inline(g)} is upscaled by a factor of 2 in both dimensions "
            f"(each cell becomes a 2x2 block of the same value). How many nonzero cells appear in the upscaled 4x4 grid?"
        )
        cot = (
            f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)} {t('sep')} {t('object')} nonzero\n"
            f"{t('step')} nz0 {t('assign')} {t('card')} ({t('filter')} ({t('neq')} 0) G) {t('eq')} {nz}\n"
            f"{t('step')} G2 {t('assign')} {t('scale')} 2 G {t('sep')} {t('area')} nz2 {t('assign')} {nz} {t('mul')} 4 {t('eq')} {nz_up}\n"
            f"{t('check')} nz2 {t('eq')} {nz_up} {t('therefore')} {t('ans')} {nz_up} {t('qed')}"
        )
        nl = f"The 2x2 grid has {nz} nonzero cell(s); scaling 2x multiplies the nonzero area by 4 to {nz_up}. Answer: {nz_up}"
        return _make_item(q, cot, nl, str(nz_up), is_mc=False)

    # shift_reflect_mc: cyclic shift right by 1 (translate) then vertical mirror (reflect) -> 4-option MC
    g = [[rng.choice([c0, c1, c2]) for _ in range(3)] for _ in range(2)]
    g1 = _grid_shift_right(g, 1)
    g2 = _grid_flip_v(g1)
    gold_s = _fmt_grid_inline(g2)
    d_cands = [
        _fmt_grid_inline(_grid_flip_h(g1)),
        _fmt_grid_inline(_grid_flip_v(g)),
        _fmt_grid_inline(_grid_shift_right(_grid_flip_h(g), 1)),
        _fmt_grid_inline(_grid_rot180(g)),
        _fmt_grid_inline(g1),
    ]
    uniq_d = []
    for ds in d_cands:
        if ds != gold_s and ds not in uniq_d:
            uniq_d.append(ds)
    if len(uniq_d) < 3:
        return None
    opts_txt, gold_L, letters = _mc_pack(rng, gold_s, uniq_d[:3], "ABCD")
    q = (
        f"Transform the 2x3 grid {_fmt_grid_inline(g)} by first shifting every row cyclically 1 column right, "
        f"then flipping the grid vertically (swapping top and bottom rows). Which grid results?\n{opts_txt}"
    )
    cot = (
        f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)}\n"
        f"{t('step')} G1 {t('assign')} {t('translate')} (+0,+1) G {t('eq')} {_fmt_grid_inline(g1)}\n"
        f"{t('step')} G2 {t('assign')} {t('reflect')} vert G1 {t('eq')} {gold_s}\n"
        f"{t('check')} {t('index')} G2[0] {t('eq')} {g2[0]} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
    )
    nl = f"Shifting right by 1 gives {_fmt_grid_inline(g1)}, and flipping vertically yields {gold_s}. Answer: ({gold_L})"
    return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)


def gen_rule_induction(rng: random.Random) -> dict | None:
    """Type 35: ARC-style 2-demo rule induction on 2x2 grids and 1D list transforms."""
    sub = rng.choice(["arc_grid_mc", "arc_grid_open", "seq_cond_induce"])

    if sub in ("arc_grid_mc", "arc_grid_open"):
        c0, c1, c2 = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], 3)
        rule_kind = rng.choice(["rot90_swap", "fliph_swap", "flipv_recolor", "diag_swap"])

        def apply_rule(g):
            if rule_kind == "rot90_swap":
                return _grid_recolor(_grid_rot90_cw(g), {c1: c2, c2: c1})
            if rule_kind == "fliph_swap":
                return _grid_recolor(_grid_flip_h(g), {c1: c2, c2: c1})
            if rule_kind == "flipv_recolor":
                return _grid_recolor(_grid_flip_v(g), {c1: c2, c2: c1})
            return _grid_recolor(_grid_transpose(g), {c1: c2, c2: c1})

        rule_sym = {
            "rot90_swap": f"{t('rotate')} 90 {t('sep')} {t('map')} {t('subst')}({c1}<->{c2})",
            "fliph_swap": f"{t('reflect')} horiz {t('sep')} {t('map')} {t('subst')}({c1}<->{c2})",
            "flipv_recolor": f"{t('reflect')} vert {t('sep')} {t('map')} {t('subst')}({c1}<->{c2})",
            "diag_swap": f"{t('reflect')} diag {t('sep')} {t('map')} {t('subst')}({c1}<->{c2})",
        }[rule_kind]
        rule_nl = {
            "rot90_swap": f"rotate 90 deg CW and swap colors {c1} and {c2}",
            "fliph_swap": f"mirror horizontally and swap colors {c1} and {c2}",
            "flipv_recolor": f"mirror vertically and swap colors {c1} and {c2}",
            "diag_swap": f"transpose diagonally and swap colors {c1} and {c2}",
        }[rule_kind]

        def rand_g():
            return [[rng.choice([c0, c1, c2]) for _ in range(2)] for _ in range(2)]

        d1, d2, test_g = rand_g(), rand_g(), rand_g()
        if len({_fmt_grid_inline(d1), _fmt_grid_inline(d2), _fmt_grid_inline(test_g)}) < 3:
            return None
        o1, o2, test_o = apply_rule(d1), apply_rule(d2), apply_rule(test_g)
        # Ensure non-trivial demos and rule uniqueness among the 4 candidate rules on (d1, d2)
        if o1 == d1 or o2 == d2 or test_o == test_g:
            return None
        alt_rules = [
            lambda g: _grid_recolor(_grid_rot90_cw(g), {c1: c2, c2: c1}),
            lambda g: _grid_recolor(_grid_flip_h(g), {c1: c2, c2: c1}),
            lambda g: _grid_recolor(_grid_flip_v(g), {c1: c2, c2: c1}),
            lambda g: _grid_recolor(_grid_transpose(g), {c1: c2, c2: c1}),
        ]
        matching_rules = [fn for fn in alt_rules if fn(d1) == o1 and fn(d2) == o2]
        if len(matching_rules) != 1:
            return None

        d1s, o1s = _fmt_grid_inline(d1), _fmt_grid_inline(o1)
        d2s, o2s = _fmt_grid_inline(d2), _fmt_grid_inline(o2)
        tgs, tos = _fmt_grid_inline(test_g), _fmt_grid_inline(test_o)

        if sub == "arc_grid_mc":
            distrs = []
            for fn in alt_rules:
                s = _fmt_grid_inline(fn(test_g))
                if s != tos and s not in distrs:
                    distrs.append(s)
            for extra_g in [_grid_rot180(test_g), _grid_recolor(test_g, {c1: c2, c2: c1}), _grid_rot270_cw(test_g)]:
                s = _fmt_grid_inline(extra_g)
                if s != tos and s not in distrs:
                    distrs.append(s)
            if len(distrs) < 3:
                return None
            opts_txt, gold_L, letters = _mc_pack(rng, tos, distrs[:3], "ABCD")
            elim_ls = ",".join([L for L in letters if L != gold_L][:2])
            q = (
                f"Deduce the 2x2 grid rule shown in these examples:\n"
                f"Case A: {d1s} => {o1s}\nCase B: {d2s} => {o2s}\n"
                f"Predict the output when this rule transforms {tgs}:\n{opts_txt}"
            )
            cot = (
                f"{t('given')} demos D1:{d1s}->{o1s} {t('sep')} D2:{d2s}->{o2s}\n"
                f"{t('step')} {t('induce')} T: {rule_sym}\n"
                f"{t('step')} {t('check')} T(D1){t('eq')}{o1s} {t('and')} T(D2){t('eq')}{o2s}\n"
                f"{t('step')} T({t('grid')} {tgs}) {t('eq')} {tos} {t('sep')} {t('elim')} {elim_ls} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
            )
            nl = f"The induced rule ({rule_nl}) maps {tgs} to {tos}. Answer: ({gold_L})"
            return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

        q = (
            f"Deduce the transformation rule from the demonstration grid pairs:\n"
            f"Pair 1: {d1s} -> {o1s}\nPair 2: {d2s} -> {o2s}\n"
            f"What output grid does the same rule produce for {tgs}?"
        )
        cot = (
            f"{t('given')} demos D1:{d1s}->{o1s} {t('sep')} D2:{d2s}->{o2s}\n"
            f"{t('step')} {t('induce')} T: {rule_sym}\n"
            f"{t('step')} {t('check')} T(D1){t('eq')}{o1s} {t('and')} T(D2){t('eq')}{o2s}\n"
            f"{t('step')} out {t('assign')} T({t('grid')} {tgs}) {t('eq')} {tos} {t('therefore')} {t('ans')} {tos} {t('qed')}"
        )
        nl = f"Applying the induced rule ({rule_nl}) to {tgs} yields {tos}. Answer: {tos}"
        return _make_item(q, cot, nl, tos, is_mc=False)

    # seq_cond_induce: elementwise conditional map on integer list: if x even -> x//2 else 3*x+1 (or if x%2==0 -> x+k1 else x*2)
    k_add = rng.randint(2, 6)
    k_mul = rng.choice([2, 3])
    fn = lambda xs: [x + k_add if x % 2 == 0 else x * k_mul for x in xs]
    d1 = [rng.randint(1, 9) for _ in range(4)]
    d2 = [rng.randint(1, 9) for _ in range(4)]
    tst = [rng.randint(1, 9) for _ in range(4)]
    # Ensure both even and odd appear in d1 and d2 so rule is fully identifiable
    if not (any(x % 2 == 0 for x in d1) and any(x % 2 == 1 for x in d1) and any(x % 2 == 0 for x in d2) and any(x % 2 == 1 for x in d2)):
        return None
    o1, o2, to = fn(d1), fn(d2), fn(tst)
    gold = str(to)
    q = (
        f"Study these input-output list examples:\n"
        f"{d1} -> {o1}\n{d2} -> {o2}\n"
        f"Induce the elementwise conditional rule and apply it to {tst}."
    )
    cot = (
        f"{t('given')} D1:{d1}->{o1} {t('sep')} D2:{d2}->{o2}\n"
        f"{t('step')} {t('induce')} {t('map')} ({t('if')} even x{t('add')}{k_add} else x{t('mul')}{k_mul})\n"
        f"{t('step')} {t('check')} T(D1){t('eq')}{o1} {t('and')} T(D2){t('eq')}{o2}\n"
        f"{t('step')} out {t('assign')} T({tst}) {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"Even entries add {k_add} and odd entries multiply by {k_mul}, turning {tst} into {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_pattern_completion(rng: random.Random) -> dict | None:
    """Type 36: Number pattern extrapolation, periodic cycle mod k, and 2D moving/rotating frame continuation."""
    sub = rng.choice(["mult_offset_seq", "periodic_cycle", "grid_frame_next"])

    if sub == "mult_offset_seq":
        a0 = rng.randint(1, 5)
        m = rng.choice([2, 3])
        c = rng.randint(-3, 5)
        if c == 0:
            c = 2
        seq = [a0]
        for _ in range(5):
            seq.append(seq[-1] * m + c)
        if any(abs(x) > 3000 for x in seq) or len(set(seq)) < 5:
            return None
        shown = seq[:5]
        ans = seq[5]
        c_s = f"+ {c}" if c > 0 else f"- {-c}"
        q = f"Predict the next integer in the pattern: {', '.join(str(x) for x in shown)}, ____."
        cot = (
            f"{t('given')} seq {shown} {t('sep')} {t('find')} {t('next')} {t('term')}\n"
            f"{t('step')} {t('induce')} {t('recur')} a_k {t('assign')} {m}{t('mul')}a_{{k-1}} {c_s}\n"
            f"{t('step')} {t('check')} {m}{t('mul')}{shown[3]}{c_s}{t('eq')}{shown[4]}\n"
            f"{t('step')} {t('index')} a_6 {t('assign')} {m} {t('mul')} {shown[4]} {c_s} {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"Each term follows a_k = {m}*a_{{k-1}} {c_s}, so the next term is {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    if sub == "periodic_cycle":
        L = rng.choice([4, 5, 6])
        cycle = rng.sample(B_COLORS, L)
        shown = cycle * 2 + cycle[:2]
        k = rng.randint(23, 89)
        idx0 = (k - 1) % L
        ans = cycle[idx0]
        q = (
            f"A repeating banner displays the color sequence: {', '.join(shown)}, ... "
            f"Assuming the cycle repeats indefinitely, what color appears in position {k} (1-indexed)?"
        )
        cot = (
            f"{t('given')} pattern {t('repeat')} cycle [{','.join(cycle)}] {t('sep')} {t('query')} {t('index')} {k}\n"
            f"{t('step')} {t('induce')} period L {t('assign')} {L} {t('sep')} r {t('assign')} ({k} {t('sub')} 1) {t('mod')} {L} {t('eq')} {idx0}\n"
            f"{t('step')} out {t('assign')} {t('index')} cycle ({idx0} {t('add')} 1) {t('eq')} {ans} {t('sep')} {t('next')} periodic\n"
            f"{t('check')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"The cycle has length {L}, and ({k}-1) mod {L} = {idx0}, giving {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, ans, is_mc=False)

    # grid_frame_next: 3 frames of a 2x2 grid rotating 90 deg CW each step -> predict Frame 4
    c0, c1, c2 = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], 3)
    f1 = rng.choice([
        [[c1, c0], [c2, c0]],
        [[c1, c2], [c0, c0]],
        [[c0, c1], [c2, c1]],
        [[c1, c2], [c0, c2]],
    ])
    f2 = _grid_rot90_cw(f1)
    f3 = _grid_rot90_cw(f2)
    f4 = _grid_rot90_cw(f3)
    if len({_fmt_grid_inline(x) for x in (f1, f2, f3, f4)}) != 4:
        return None
    gold = _fmt_grid_inline(f4)
    q = (
        f"Examine the 3 consecutive 2x2 grid frames:\n"
        f"Frame 1: {_fmt_grid_inline(f1)}\nFrame 2: {_fmt_grid_inline(f2)}\nFrame 3: {_fmt_grid_inline(f3)}\n"
        f"Induce the step transformation and predict Frame 4."
    )
    cot = (
        f"{t('given')} {t('grid')} F1:{_fmt_grid_inline(f1)} {t('sep')} F2:{_fmt_grid_inline(f2)} {t('sep')} F3:{_fmt_grid_inline(f3)}\n"
        f"{t('step')} {t('induce')} {t('recur')} {t('next')} F {t('assign')} {t('rotate')} 90 F\n"
        f"{t('step')} {t('check')} {t('rotate')} 90 F1{t('eq')}F2 {t('and')} {t('rotate')} 90 F2{t('eq')}F3\n"
        f"{t('step')} F4 {t('assign')} {t('rotate')} 90 F3 {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"Each frame rotates 90 degrees clockwise, so Frame 4 is {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)

# ===========================================================================
# GROUP 10: CAUSAL / CODE / META (Types 37-40)
# ===========================================================================

def gen_causal_judgement(rng: random.Random) -> dict | None:
    """Type 37: Deterministic SCM (conjunctive, overdetermination, threshold voting, intentionality)."""
    sub = rng.choice(["conjunctive_butfor", "overdet_scm", "voting_threshold", "intent_side_effect"])
    p1, p2, p3 = rng.sample(B_PEOPLE, 3)

    if sub == "conjunctive_butfor":
        # Mechanism fires iff A AND B. Both A=1, B=1 occurred -> F=1. Intervene do(A=0) -> F_cf=0.
        mech = rng.choice([
            ("vault door unlocks", "enters the numeric code", "turns the brass key"),
            ("beacon ignites", "closes the circuit breaker", "opens the fuel valve"),
            ("kiln starts", "engages the thermal latch", "sets the timer dial"),
            ("floodgate lifts", "presses the hydraulic lever", "releases the safety pin"),
        ])
        eff, act1, act2 = mech
        f_act = True and True
        f_cf = False and True
        but_for = f_act and (not f_cf)
        if not but_for:
            return None
        q = (
            f"A mechanism guarantees that the {eff} if and only if BOTH triggers happen: "
            f"(1) {p1} {act1} and (2) {p2} {act2}. Today {p1} deliberately {act1}, {p2} {act2}, and the {eff}. "
            f"Under counterfactual dependence, would omitting only {p1}'s action prevent the outcome? Reply Yes or No."
        )
        cot = (
            f"{t('given')} SCM: Y {t('iff')} (A {t('and')} B) {t('sep')} A{t('assign')}{t('true')} {t('sep')} B{t('assign')}{t('true')} {t('sep')} {t('intent')} A{t('eq')}{t('true')}\n"
            f"{t('step')} factual: Y {t('cond')} (A{t('eq')}1,B{t('eq')}1) {t('eq')} {t('true')}\n"
            f"{t('step')} {t('counterfact')} do(A{t('assign')}0): {t('if')} (0 {t('and')} 1) -> Y_cf {t('eq')} {t('false')}\n"
            f"{t('check')} Y {t('neq')} Y_cf {t('impl')} A {t('cause')} Y {t('eq')} {t('true')} {t('therefore')} {t('ans')} Yes {t('qed')}"
        )
        nl = f"Yes, without {p1}'s action the conjunction fails and the {eff} would not occur. Answer: Yes"
        return _make_item(q, cot, nl, "Yes", is_mc=False)

    if sub == "overdet_scm":
        # Disjunctive symmetric overdetermination: Y = A OR B. Both A=1, B=1 -> Y=1. do(A=0) -> Y_cf = 0 OR 1 = 1!
        mech = rng.choice([
            ("siren sounds", "pulls alarm cord 1", "pulls alarm cord 2"),
            ("sprinkler triggers", "presses red button", "presses blue button"),
            ("bridge lamp lights", "flips west switch", "flips east switch"),
        ])
        eff, act1, act2 = mech
        f_act = True or True
        f_cf = False or True
        but_for = f_act and (not f_cf)
        if but_for:
            return None
        q = (
            f"In an independent backup system, the {eff} if EITHER {p1} {act1} OR {p2} {act2} (or both). "
            f"Simultaneously, {p1} deliberately {act1} and {p2} {act2}, so the {eff}. "
            f"Under counterfactual dependence, would removing only {p1}'s action have prevented the outcome? Reply Yes or No."
        )
        cot = (
            f"{t('given')} SCM: Y {t('iff')} (A {t('or')} B) {t('sep')} A{t('assign')}{t('true')} {t('sep')} B{t('assign')}{t('true')} {t('sep')} {t('intent')} A{t('eq')}{t('true')}\n"
            f"{t('step')} factual: Y {t('cond')} (A{t('eq')}1,B{t('eq')}1) {t('eq')} {t('true')}\n"
            f"{t('step')} {t('counterfact')} do(A{t('assign')}0): {t('if')} (0 {t('or')} 1) -> Y_cf {t('eq')} {t('true')}\n"
            f"{t('check')} Y {t('eq')} Y_cf {t('impl')} but_for {t('cause')} {t('eq')} {t('false')} {t('therefore')} {t('ans')} No {t('qed')}"
        )
        nl = f"No, because {p2}'s simultaneous action independently triggers the outcome even without {p1}. Answer: No"
        return _make_item(q, cot, nl, "No", is_mc=False)

    if sub == "voting_threshold":
        # 3-member board, rule: passes iff >= 2 Yes votes.
        v1 = 1
        v2 = rng.choice([0, 1])
        v3 = 1
        tot = v1 + v2 + v3
        f_act = tot >= 2
        f_cf = (0 + v2 + v3) >= 2
        pivotal = f_act and (not f_cf)
        gold = "Yes" if pivotal else "No"
        v2_s = "Yes" if v2 == 1 else "No"
        q = (
            f"A 3-person grant board ({p1}, {p2}, {p3}) approves a proposal if and only if at least 2 members vote Yes. "
            f"In the vote, {p1} intentionally votes Yes, {p2} votes {v2_s}, and {p3} votes Yes, so the proposal passes ({tot}-to-{3-tot}). "
            f"Was {p1}'s vote a counterfactual but-for cause of approval (would switching only {p1} to No block approval)? Answer Yes or No."
        )
        cot = (
            f"{t('given')} SCM: pass {t('iff')} votes {t('geq')} 2 {t('sep')} ({p1}:1,{p2}:{v2},{p3}:1) {t('sep')} {t('intent')} {p1}{t('eq')}{t('true')}\n"
            f"{t('step')} factual: sum {t('eq')} {tot} {t('geq')} 2 -> Y {t('cond')} act {t('eq')} {t('true')}\n"
            f"{t('step')} {t('counterfact')} do({p1}{t('assign')}0): sum_cf {t('eq')} {v2+v3} -> Y_cf {t('eq')} {t('true') if f_cf else t('false')}\n"
            f"{t('check')} Y {t('neq')} Y_cf {t('impl')} {p1} {t('cause')} pass {t('eq')} {t('true') if pivotal else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"{gold}, flipping only {p1}'s vote changes the Yes count from {tot} to {v2+v3} (threshold 2). Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # intent_side_effect: explicit goal vs foreseen but undesired side-effect
    want_intent = rng.random() < 0.5
    scen = rng.choice([
        ("launches a night freight train to hit a delivery deadline", "delivery deadline met", "waking nearby residents with rail noise"),
        ("drains a quarry pond to recover sunken survey gear", "gear recovered", "temporarily lowering the neighboring brook"),
        ("runs backup generators to keep hospital refrigeration cold", "cold storage preserved", "emitting extra diesel exhaust"),
    ])
    action_nl, goal_nl, side_nl = scen
    if want_intent:
        q = (
            f"An operations director, {p1}, {action_nl}. {p1}'s sole stated objective is '{goal_nl}'; "
            f"{p1} knows that '{side_nl}' will occur as an unavoidable byproduct but does not desire it. "
            f"Under a goal-directed causal model, did {p1} intend '{goal_nl}'? Answer Yes or No."
        )
        cot = (
            f"{t('given')} agent {p1} {t('sep')} goal {t('eq')} '{goal_nl}' {t('sep')} action {t('cause')} (goal {t('and')} side)\n"
            f"{t('step')} {t('cond')} query {t('eq')} goal {t('sep')} {t('counterfact')} no_goal -> no_action\n"
            f"{t('check')} {t('intent')}({p1}, goal) {t('eq')} {t('true')} {t('therefore')} {t('ans')} Yes {t('qed')}"
        )
        nl = f"Yes, '{goal_nl}' is the direct objective driving {p1}'s action. Answer: Yes"
        return _make_item(q, cot, nl, "Yes", is_mc=False)
    else:
        q = (
            f"An operations director, {p1}, {action_nl}. {p1}'s sole stated objective is '{goal_nl}'; "
            f"{p1} foresees '{side_nl}' as an unwanted side effect and would still act even if that side effect never happened. "
            f"Under a goal-directed intentionality model, did {p1} intend '{side_nl}'? Answer Yes or No."
        )
        cot = (
            f"{t('given')} agent {p1} {t('sep')} goal {t('eq')} '{goal_nl}' {t('sep')} action {t('cause')} (goal {t('and')} side)\n"
            f"{t('step')} {t('cond')} query {t('eq')} side {t('sep')} {t('counterfact')} no_side -> still_acts\n"
            f"{t('check')} {t('intent')}({p1}, side) {t('eq')} {t('false')} {t('therefore')} {t('ans')} No {t('qed')}"
        )
        nl = f"No, '{side_nl}' is merely a foreseen side effect rather than an intended goal. Answer: No"
        return _make_item(q, cot, nl, "No", is_mc=False)


def gen_code_output(rng: random.Random) -> dict | None:
    """Type 38: Predict printed output of small Python programs (loop/if/call/return/state/push/pop/floor/log/recur)."""
    sub = rng.choice(["loop_if_acc", "stack_ops_code", "func_floor_log", "recur_call_code"])

    if sub == "loop_if_acc":
        lo = rng.randint(3, 18)
        hi = rng.randint(lo + 4, lo + 7)
        div_k = rng.choice([2, 3, 4])
        mul_c = rng.randint(2, 5)
        add_c = rng.randint(1, 7)
        var_i = rng.choice(["t", "u", "v", "idx"])
        acc_nm = rng.choice(["tot", "res", "val", "score"])
        code = (
            f"{acc_nm} = 0\n"
            f"for {var_i} in range({lo}, {hi}):\n"
            f"    if {var_i} % {div_k} == 0:\n"
            f"        {acc_nm} += {var_i} * {mul_c}\n"
            f"    else:\n"
            f"        {acc_nm} += {add_c}\n"
            f"print({acc_nm})"
        )
        out, err = _exec_program(code)
        if err is not None or out is None:
            return None
        # Build faithful step trace
        acc = 0
        st_parts = []
        for i in range(lo, hi):
            if i % div_k == 0:
                acc += i * mul_c
            else:
                acc += add_c
            st_parts.append(f"i={i}->{acc}")
        if str(acc) != out:
            return None
        q = f"What integer does the following Python snippet print?\n```python\n{code}\n```"
        sep_s = f" {t('sep')} "
        cot = (
            f"{t('given')} {t('state')} acc{t('assign')}0 {t('sep')} {t('loop')} i {t('in')} {t('range')} {lo}..{hi-1}\n"
            f"{t('step')} {t('if')} i{t('mod')}{div_k}{t('eq')}0 add i{t('mul')}{mul_c} else add {add_c}\n"
            f"{t('step')} trace: {sep_s.join(st_parts)}\n"
            f"{t('check')} final {t('state')} acc {t('eq')} {out} {t('therefore')} {t('ans')} {out} {t('qed')}"
        )
        nl = f"Executing the loop over range({lo}, {hi}) accumulates {out}. Answer: {out}"
        return _make_item(q, cot, nl, out, is_mc=False)

    if sub == "stack_ops_code":
        init = [rng.randint(1, 9) for _ in range(3)]
        adds = [rng.randint(2, 12) for _ in range(4)]
        thr = rng.randint(5, 9)
        code = (
            f"stk = {init}\n"
            f"for x in {adds}:\n"
            f"    if x >= {thr}:\n"
            f"        stk.append(x)\n"
            f"    elif stk:\n"
            f"        stk.pop()\n"
            f"print(stk)"
        )
        out, err = _exec_program(code)
        if err is not None or out is None:
            return None
        stk = init[:]
        ops_s = []
        for x in adds:
            if x >= thr:
                stk.append(x)
                ops_s.append(f"{t('push')} {x}")
            elif stk:
                p = stk.pop()
                ops_s.append(f"{t('pop')} {p}")
        if str(stk) != out:
            return None
        q = f"Trace this Python stack script and report the exact printed list:\n```python\n{code}\n```"
        sep_s = f" {t('sep')} "
        cot = (
            f"{t('given')} {t('state')} stk {t('assign')} {init} {t('sep')} {t('loop')} x {t('in')} {adds}\n"
            f"{t('step')} {t('if')} x {t('geq')} {thr} {t('push')} x else {t('pop')}\n"
            f"{t('step')} ops: {sep_s.join(ops_s)} -> {t('state')} {out}\n"
            f"{t('check')} stk {t('eq')} {out} {t('therefore')} {t('ans')} {out} {t('qed')}"
        )
        nl = f"After processing all 4 elements, the stack prints as {out}. Answer: {out}"
        return _make_item(q, cot, nl, out, is_mc=False)

    if sub == "func_floor_log":
        # While loop counting integer floor divisions by base (computes floor(log_base(n))) + remainder sum
        base = rng.choice([2, 3])
        n = rng.randint(14, 95)
        code = (
            f"def steps_and_rem(n):\n"
            f"    c = 0\n"
            f"    r = 0\n"
            f"    while n >= {base}:\n"
            f"        r += n % {base}\n"
            f"        n = n // {base}\n"
            f"        c += 1\n"
            f"    return c * 10 + r\n"
            f"print(steps_and_rem({n}))"
        )
        out, err = _exec_program(code)
        if err is not None or out is None:
            return None
        # Verify exact floor-log count
        c_exp = _int_floor_log(n, base)
        cur, r_acc = n, 0
        steps_tr = []
        while cur >= base:
            r_acc += cur % base
            cur //= base
            steps_tr.append(f"{cur}(r={r_acc})")
        ans_i = c_exp * 10 + r_acc
        if str(ans_i) != out:
            return None
        q = f"What exact integer is printed by this Python program?\n```python\n{code}\n```"
        cot = (
            f"{t('given')} {t('define')} {t('func')} steps_and_rem({n}) {t('sep')} {t('loop')} {t('floor')} div {base}\n"
            f"{t('step')} {t('call')} ({n}): {t('state')} {' -> '.join(steps_tr)}\n"
            f"{t('step')} c {t('assign')} {t('floor')}({t('log')}_{base}({n})) {t('eq')} {c_exp} {t('sep')} r {t('eq')} {r_acc}\n"
            f"{t('step')} {t('return')} {c_exp}{t('mul')}10{t('add')}{r_acc} {t('eq')} {out} {t('therefore')} {t('ans')} {out} {t('qed')}"
        )
        nl = f"The loop runs {c_exp} time(s) with remainder sum {r_acc}, returning {out}. Answer: {out}"
        return _make_item(q, cot, nl, out, is_mc=False)

    # recur_call_code: small recursive function f(n)
    base_v = rng.randint(1, 5)
    a_c = rng.choice([2, 3])
    b_c = rng.randint(1, 5)
    n0 = rng.randint(4, 6)
    fn_nm = rng.choice(["calc", "step_val", "eval_r", "hop"])
    code = (
        f"def {fn_nm}(k):\n"
        f"    if k <= 1:\n"
        f"        return {base_v}\n"
        f"    return {a_c} * {fn_nm}(k - 1) + {b_c}\n"
        f"print({fn_nm}({n0}))"
    )
    out, err = _exec_program(code)
    if err is not None or out is None:
        return None
    vals = {1: base_v}
    for k in range(2, n0 + 1):
        vals[k] = a_c * vals[k - 1] + b_c
    if str(vals[n0]) != out:
        return None
    tr_s = f" {t('sep')} ".join(f"{fn_nm}({k}){t('eq')}{vals[k]}" for k in range(1, n0 + 1))
    q = f"Trace this recursive Python routine and determine its exact printed integer:\n```python\n{code}\n```"
    cot = (
        f"{t('given')} {t('define')} {t('recur')} {t('func')} f(n): {t('if')} n{t('leq')}1 {t('return')} {base_v}\n"
        f"{t('step')} {t('call')} unwind: {tr_s}\n"
        f"{t('check')} {t('call')} f({n0}) {t('return')} {out} {t('therefore')} {t('ans')} {out} {t('qed')}"
    )
    nl = f"Unrolling the recursive calls up to f({n0}) returns {out}. Answer: {out}"
    return _make_item(q, cot, nl, out, is_mc=False)


def gen_code_debugging(rng: random.Random) -> dict | None:
    """Type 39: Buggy vs fixed Python snippets executed via sandboxed _exec_program (cause, error, counterfact, intent)."""
    sub = rng.choice(["init_bug_cf", "offbyone_cf", "swap_cmp_mc", "div_zero_error"])

    if sub == "init_bug_cf":
        xs = [rng.randint(2, 7) for _ in range(rng.choice([3, 4]))]
        arr_nm = rng.choice(["nums", "vals", "seq", "items"])
        acc_nm = rng.choice(["acc", "res", "prod"])
        buggy = (
            f"def mult_all({arr_nm}):\n"
            f"    {acc_nm} = 0  # BUG\n"
            f"    for v in {arr_nm}:\n"
            f"        {acc_nm} *= v\n"
            f"    return {acc_nm}\n"
            f"print(mult_all({xs}))"
        )
        fixed = buggy.replace(f"{acc_nm} = 0  # BUG", f"{acc_nm} = 1")
        b_out, b_err = _exec_program(buggy)
        f_out, f_err = _exec_program(fixed)
        if b_err or f_err or b_out == f_out:
            return None
        q = (
            f"Routine `mult_all` should compute the product of `{xs}`, yet returns `{b_out}` because of line 2:\n"
            f"```python\n{buggy}\n```\n"
            f"If `{acc_nm} = 0` is corrected to `{acc_nm} = 1`, what integer does the repaired routine print?"
        )
        cot = (
            f"{t('given')} {t('intent')} prod({xs}) {t('sep')} {t('loop')} i {t('in')} {t('range')} 0..{len(xs)-1}\n"
            f"{t('step')} p{t('assign')}0 {t('cause')} {t('error')} wrong_out {b_out}\n"
            f"{t('step')} {t('counterfact')} {t('subst')}({t('swap')} p=0 -> p=1) {t('impl')} {t('call')} prod_vals {t('return')} {f_out}\n"
            f"{t('check')} {f_out} {t('neq')} {b_out} {t('therefore')} {t('ans')} {f_out} {t('qed')}"
        )
        nl = f"Fixing initialization to `p = 1` multiplies {xs} to return {f_out}. Answer: {f_out}"
        return _make_item(q, cot, nl, f_out, is_mc=False)

    if sub == "offbyone_cf":
        lo_s = rng.randint(1, 14)
        n = rng.randint(lo_s + 4, lo_s + 14)
        fn_nm = rng.choice(["sum_span", "total_range", "add_band", "accum_to"])
        buggy = (
            f"def {fn_nm}(lo, hi):\n"
            f"    s = 0\n"
            f"    for k in range(lo, hi):  # BUG\n"
            f"        s += k\n"
            f"    return s\n"
            f"print({fn_nm}({lo_s}, {n}))"
        )
        fixed = buggy.replace("range(lo, hi):  # BUG", "range(lo, hi + 1):")
        b_out, b_err = _exec_program(buggy)
        f_out, f_err = _exec_program(fixed)
        if b_err or f_err or b_out == f_out:
            return None
        q = (
            f"`{fn_nm}({lo_s}, {n})` is intended to sum integers {lo_s} through {n} inclusive, yet prints `{b_out}`:\n"
            f"```python\n{buggy}\n```\n"
            f"When line 3 is fixed to `range(lo, hi + 1)`, what integer does it print?"
        )
        cot = (
            f"{t('given')} {t('intent')} {t('sum')} {lo_s}..{n} {t('sep')} buggy {t('loop')} {t('range')} {lo_s}..{n-1} {t('return')} {b_out}\n"
            f"{t('step')} off_by_one {t('cause')} {t('error')} misses {n}\n"
            f"{t('step')} {t('counterfact')} {t('subst')}({t('range')} {lo_s}..{n}) {t('impl')} {t('call')} {fn_nm}({lo_s},{n}) {t('return')} {f_out}\n"
            f"{t('check')} {b_out} {t('add')} {n} {t('eq')} {f_out} {t('neq')} {b_out} {t('therefore')} {t('ans')} {f_out} {t('qed')}"
        )
        nl = f"Including the final term {n} raises the sum from {b_out} to {f_out}. Answer: {f_out}"
        return _make_item(q, cot, nl, f_out, is_mc=False)

    if sub == "swap_cmp_mc":
        xs = rng.sample(range(5, 45), 5)
        buggy = (
            f"def find_max(xs):\n"
            f"    m = xs[0]\n"
            f"    for v in xs[1:]:\n"
            f"        if v < m:  # BUG\n"
            f"            m = v\n"
            f"    return m\n"
            f"print(find_max({xs}))"
        )
        fixed = buggy.replace("if v < m:  # BUG", "if v > m:")
        b_out, b_err = _exec_program(buggy)
        f_out, f_err = _exec_program(fixed)
        if b_err or f_err or b_out == f_out:
            return None
        opts = [
            "Change `if v < m:` to `if v > m:`",
            "Change `m = xs[0]` to `m = 0`",
            "Change `xs[1:]` to `xs[2:]`",
            "Change `return m` to `return v`",
        ]
        opts_txt, gold_L, letters = _mc_pack(rng, opts[0], opts[1:], "ABCD")
        elim_ls = ",".join([L for L in letters if L != gold_L][:2])
        q = (
            f"`find_max({xs})` should return the largest element ({f_out}), but prints `{b_out}`:\n"
            f"```python\n{buggy}\n```\n"
            f"Which single edit fixes the bug?\n{opts_txt}"
        )
        cot = (
            f"{t('given')} {t('intent')} {t('max')}({xs}){t('eq')}{f_out} {t('sep')} buggy {t('return')} {b_out}\n"
            f"{t('step')} {t('if')} v{t('lt')}m {t('cause')} {t('error')} computes {t('min')}\n"
            f"{t('step')} {t('counterfact')} {t('subst')}({t('swap')} '<' -> '>') {t('impl')} {t('return')} {f_out} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('check')} {f_out} {t('neq')} {b_out} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Swapping `<` to `>` updates `m` on larger values and returns {f_out}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    # div_zero_error: guard missing causes ZeroDivisionError; counterfactual fix returns exact quotient
    a = rng.randint(18, 220)
    k = rng.randint(2, 9)
    b = k
    fn_nm = rng.choice(["quot_val", "ratio_int", "div_step", "floor_q"])
    buggy = (
        f"def {fn_nm}(a, b):\n"
        f"    d = b - {k}  # BUG\n"
        f"    return a // d\n"
        f"print({fn_nm}({a}, {b}))"
    )
    fixed = buggy.replace(f"d = b - {k}  # BUG", "d = b")
    b_out, b_err = _exec_program(buggy)
    f_out, f_err = _exec_program(fixed)
    if b_err != "ZeroDivisionError" or f_err is not None or f_out is None:
        return None
    q = (
        f"Routine `{fn_nm}({a}, {b})` intends to compute `{a} // {b}`, yet crashes with `{b_err}`:\n"
        f"```python\n{buggy}\n```\n"
        f"Counterfactually, when line 2 is corrected to `d = b`, what integer does it print?"
    )
    cot = (
        f"{t('given')} {t('intent')} {a} {t('div')} {b} {t('sep')} d{t('assign')}{b}{t('sub')}{k}{t('eq')}0\n"
        f"{t('step')} d{t('eq')}0 {t('cause')} {t('error')} ZeroDivisionError\n"
        f"{t('step')} {t('counterfact')} {t('subst')}(d{t('assign')}b) {t('impl')} {t('call')} {fn_nm}({a},{b}) {t('return')} {f_out}\n"
        f"{t('check')} {t('floor')}({a}{t('div')}{b}) {t('eq')} {f_out} {t('therefore')} {t('ans')} {f_out} {t('qed')}"
    )
    nl = f"Removing the erroneous subtraction sets d = {b} and returns {a} // {b} = {f_out}. Answer: {f_out}"
    return _make_item(q, cot, nl, f_out, is_mc=False)


def gen_meta_mc_elimination(rng: random.Random) -> dict | None:
    """Type 40: 6-to-10 option MMLU-Pro-style recall+subst+unit+attr+elim reasoning."""
    sub = rng.choice(["physics_kinematics", "electrical_power", "density_mass", "multi_attr_elim"])

    if sub == "physics_kinematics":
        # d = v0 * t + 0.5 * a * t^2 (choose even a or even t for exact integer distance)
        v0 = rng.randint(2, 15)
        a = rng.choice([2, 4, 6, 8])
        tm = rng.randint(3, 9)
        dist = v0 * tm + (a * tm * tm) // 2
        n_opts = rng.choice([6, 8, 10])
        distrs = [f"{x} m" for x in _distinct_int_distractors(rng, dist, n_opts - 1)]
        gold_s = f"{dist} m"
        opts_txt, gold_L, letters = _mc_pack(rng, gold_s, distrs, "ABCDEFGHIJ")
        elim_ls = ",".join([L for L in letters if L != gold_L][:4])
        q = (
            f"A test sled starts with velocity {v0} m/s and undergoes constant acceleration {a} m/s^2 for {tm} s. "
            f"How far does it travel during this interval?\n{opts_txt}"
        )
        cot = (
            f"{t('given')} v0{t('assign')}{v0} {t('unit')} m/s {t('sep')} a{t('assign')}{a} {t('unit')} m/s^2 {t('sep')} t{t('assign')}{tm} {t('unit')} s\n"
            f"{t('step')} {t('recall')} d {t('eq')} v0{t('mul')}t {t('add')} (1/2){t('mul')}a{t('mul')}t{t('pow')}2\n"
            f"{t('step')} {t('subst')} {t('call')} kin({v0},{a},{tm}) {t('eq')} {v0*tm} {t('add')} {(a*tm*tm)//2} {t('eq')} {dist} {t('unit')} m\n"
            f"{t('check')} {t('elim')} {elim_ls} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Using d = v0*t + (1/2)a*t^2 gives {v0*tm} + {(a*tm*tm)//2} = {dist} m. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if sub == "electrical_power":
        # P = V^2 / R (choose V multiple of R or clean exact integer power)
        R = rng.choice([2, 3, 4, 5, 6, 8, 10])
        k = rng.randint(2, 6)
        V = R * k
        P = (V * V) // R
        if Fraction(V * V, R) != Fraction(P, 1):
            return None
        n_opts = rng.choice([6, 8, 10])
        distrs = [f"{x} W" for x in _distinct_int_distractors(rng, P, n_opts - 1)]
        gold_s = f"{P} W"
        opts_txt, gold_L, letters = _mc_pack(rng, gold_s, distrs, "ABCDEFGHIJ")
        elim_ls = ",".join([L for L in letters if L != gold_L][:4])
        q = (
            f"A constant {V} V source drives an ohmic load of resistance {R} ohms. "
            f"Select the steady power consumption (in watts) of this load:\n{opts_txt}"
        )
        cot = (
            f"{t('given')} V{t('assign')}{V} {t('unit')} V {t('sep')} R{t('assign')}{R} {t('unit')} ohm\n"
            f"{t('step')} {t('recall')} P {t('eq')} V {t('pow')} 2 {t('div')} R\n"
            f"{t('step')} {t('subst')} {t('call')} pow({V},{R}) {t('eq')} {V*V} {t('div')} {R} {t('eq')} {P} {t('unit')} W\n"
            f"{t('check')} {t('elim')} {elim_ls} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Applying P = V^2 / R gives {V}^2 / {R} = {P} W. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if sub == "density_mass":
        # Wave speed v = f * lambda OR mass = rho * vol
        rho = rng.randint(2, 12)
        vol = rng.randint(5, 25)
        mass = rho * vol
        n_opts = rng.choice([6, 8])
        distrs = [f"{x} g" for x in _distinct_int_distractors(rng, mass, n_opts - 1)]
        gold_s = f"{mass} g"
        opts_txt, gold_L, letters = _mc_pack(rng, gold_s, distrs, "ABCDEFGH")
        elim_ls = ",".join([L for L in letters if L != gold_L][:4])
        q = (
            f"An alloy block has uniform density {rho} g/cm^3 and volume {vol} cm^3. "
            f"Determine the exact mass of the block.\n{opts_txt}"
        )
        cot = (
            f"{t('given')} rho{t('assign')}{rho} {t('unit')} g/cm^3 {t('sep')} V{t('assign')}{vol} {t('unit')} cm^3\n"
            f"{t('step')} {t('recall')} m {t('eq')} rho {t('mul')} V\n"
            f"{t('step')} {t('subst')} {t('call')} mass({rho},{vol}) {t('eq')} {rho} {t('mul')} {vol} {t('eq')} {mass} {t('unit')} g\n"
            f"{t('check')} {t('elim')} {elim_ls} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Multiplying density by volume gives {rho} * {vol} = {mass} g. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    # multi_attr_elim: 6-option entity filtering by 3 attributes -> unique survivor!
    n_cands = 6
    cands = rng.sample(B_WORDS, n_cands)
    materials = ["oak", "steel", "brass"]
    weights = rng.sample(range(10, 60, 5), n_cands)
    prices = rng.sample(range(20, 120, 10), n_cands)
    mats = [rng.choice(materials) for _ in range(n_cands)]
    recs = [{"name": cands[i], "mat": mats[i], "w": weights[i], "p": prices[i]} for i in range(n_cands)]
    tgt = recs[0]
    # Thresholds that uniquely isolate tgt
    w_thr = tgt["w"] - 1
    p_thr = tgt["p"] + 1
    survivors = [r for r in recs if r["mat"] == tgt["mat"] and r["w"] > w_thr and r["p"] < p_thr]
    if len(survivors) != 1 or survivors[0]["name"] != tgt["name"]:
        return None
    rng.shuffle(recs)
    desc_lines = [f"- {r['name']}: material={r['mat']}, weight={r['w']} kg, price=${r['p']}" for r in recs]
    opts_txt, gold_L, letters = _mc_pack(rng, tgt["name"], [r["name"] for r in recs if r["name"] != tgt["name"]], "ABCDEF")
    elim_ls = ",".join([L for L in letters if L != gold_L][:4])
    q = (
        f"Inventory entries:\n" + "\n".join(desc_lines) + "\n"
        f"Select the single item made of {tgt['mat']} with weight > {w_thr} kg and price < ${p_thr}:\n{opts_txt}"
    )
    cot = (
        f"{t('given')} 6 items {t('sep')} {t('attr')} mat{t('eq')}{tgt['mat']} {t('and')} w{t('gt')}{w_thr} {t('and')} p{t('lt')}{p_thr}\n"
        f"{t('step')} S {t('assign')} {t('filter')} ({t('attr')} rules) {t('eq')} [{tgt['name']}]\n"
        f"{t('check')} {t('card')} S {t('eq')} 1 {t('sep')} {t('elim')} {elim_ls} {t('sep')} {t('recall')} unique\n"
        f"{t('therefore')} {t('ans')} {gold_L} {t('qed')}"
    )
    nl = f"Only {tgt['name']} satisfies all three attribute filters. Answer: ({gold_L})"
    return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)


# ===========================================================================
# GROUP 11: CORE TEMPORAL / SET / GRAPH BRIDGES (Types 41-43)
# ===========================================================================

def gen_date_understanding(rng: random.Random) -> dict | None:
    """Type 41: Calendar date arithmetic, date-interval duration, and cyclic weekday shifts (datetime verified)."""
    sub = rng.choice(["date_offset_mc", "date_span_days", "weekday_mod7"])

    if sub == "date_offset_mc":
        yr = rng.choice([2024, 2025, 2026, 2027, 2028])  # includes leap years 2024 & 2028
        m0 = rng.randint(1, 12)
        d0 = rng.randint(1, 28)
        base = datetime.date(yr, m0, d0)
        delta = rng.choice([-45, -32, -21, -14, -9, 12, 19, 27, 38, 52])
        target = base + datetime.timedelta(days=delta)
        fmt_d = lambda dt: f"{B_MONTHS[dt.month - 1]} {dt.day}, {dt.year}"
        gold_s = fmt_d(target)
        distrs = [fmt_d(target + datetime.timedelta(days=off)) for off in (-2, -1, 1, 2, 3) if fmt_d(target + datetime.timedelta(days=off)) != gold_s]
        opts_txt, gold_L, letters = _mc_pack(rng, gold_s, rng.sample(distrs, 3), "ABCD")
        elim_ls = ",".join([L for L in letters if L != gold_L][:2])
        dir_nl = f"{delta} days after" if delta > 0 else f"{-delta} days before"
        q = f"What calendar date falls exactly {dir_nl} {fmt_d(base)}?\n{opts_txt}"
        op_tok = t("add") if delta > 0 else t("sub")
        cot = (
            f"{t('given')} {t('time')} t0 {t('assign')} {base.isoformat()} {t('sep')} {t('recall')} month_lengths({yr})\n"
            f"{t('step')} t1 {t('assign')} {t('next')} t0 ({delta}) {t('eq')} t0 {op_tok} {abs(delta)} {t('unit')} day\n"
            f"{t('step')} cal {t('eq')} {target.isoformat()} {t('sep')} {t('elim')} {elim_ls}\n"
            f"{t('check')} {t('interval')} (t0,t1) {t('eq')} {abs(delta)} {t('unit')} day {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
        )
        nl = f"Counting {dir_nl} {fmt_d(base)} lands on {gold_s}. Answer: ({gold_L})"
        return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

    if sub == "date_span_days":
        yr = rng.choice([2024, 2025, 2026, 2027, 2028])
        m1 = rng.randint(1, 9)
        d1 = rng.randint(1, 25)
        dt1 = datetime.date(yr, m1, d1)
        span = rng.randint(25, 95)
        dt2 = dt1 + datetime.timedelta(days=span)
        if (dt2 - dt1).days != span:
            return None
        fmt_d = lambda dt: f"{B_MONTHS[dt.month - 1]} {dt.day}, {dt.year}"
        q = f"How many days elapse from {fmt_d(dt1)} to {fmt_d(dt2)}?"
        cot = (
            f"{t('given')} {t('time')} t1 {t('assign')} {dt1.isoformat()} {t('sep')} {t('time')} t2 {t('assign')} {dt2.isoformat()}\n"
            f"{t('step')} {t('recall')} month_days({yr}) {t('sep')} iv {t('assign')} {t('interval')} [t1..t2]\n"
            f"{t('step')} dur {t('assign')} t2 {t('sub')} t1 {t('eq')} {span} {t('unit')} day\n"
            f"{t('check')} {t('next')} t1 (+{span}) {t('eq')} t2 {t('therefore')} {t('ans')} {span} {t('qed')}"
        )
        nl = f"The interval from {fmt_d(dt1)} to {fmt_d(dt2)} spans {span} days. Answer: {span}"
        return _make_item(q, cot, nl, str(span), is_mc=False)

    # weekday_mod7
    w0 = rng.randint(0, 6)
    shift = rng.randint(15, 160)
    sign = rng.choice([1, -1])
    w1 = (w0 + sign * shift) % 7
    rem = (sign * shift) % 7
    gold = B_WEEKDAYS[w1]
    dir_nl = f"{shift} days later" if sign == 1 else f"{shift} days earlier"
    q = f"Suppose the current weekday is {B_WEEKDAYS[w0]}. Which weekday falls exactly {dir_nl}?"
    cot = (
        f"{t('given')} {t('time')} d0 {t('assign')} {B_WEEKDAYS[w0]}({w0}) {t('sep')} shift {sign*shift} {t('unit')} day\n"
        f"{t('step')} {t('recall')} week {t('eq')} 7 {t('unit')} day {t('sep')} r {t('assign')} ({sign*shift}) {t('mod')} 7 {t('eq')} {rem}\n"
        f"{t('step')} d1 {t('assign')} {t('next')} {B_WEEKDAYS[w0]} (+{rem}) {t('eq')} {gold}({w1})\n"
        f"{t('check')} ({w0} {t('add')} {rem}) {t('mod')} 7 {t('eq')} {w1} {t('therefore')} {t('ans')} {gold} {t('qed')}"
    )
    nl = f"Shifting {B_WEEKDAYS[w0]} by {sign*shift} days (mod 7 = +{rem}) gives {gold}. Answer: {gold}"
    return _make_item(q, cot, nl, gold, is_mc=False)


def gen_set_operations(rng: random.Random) -> dict | None:
    """Type 42: Compound finite set operations, subset/disjoint/covers relations, powerset/cartesian/choose."""
    sub = rng.choice(["compound_set", "relation_check", "powerset_cartesian", "survey_inc_excl"])

    if sub == "compound_set":
        base_u = rng.choice([11, 21, 31, 41, 51])
        step_u = rng.choice([1, 2, 3])
        U = set(base_u + step_u * i for i in range(9))
        A = set(rng.sample(list(U), rng.randint(4, 6)))
        B = set(rng.sample(list(U), rng.randint(4, 6)))
        op = rng.choice(["symdiff", "compl_union", "diff_inter"])
        if op == "symdiff":
            res = A ^ B
            op_nl = "the symmetric difference (A Δ B) = (A \\ B) ∪ (B \\ A)"
            cot_mid = (
                f"{t('step')} d1 {t('assign')} A {t('diff')} B {t('eq')} {fmt_set(A-B)} {t('sep')} d2 {t('assign')} B {t('diff')} A {t('eq')} {fmt_set(B-A)}\n"
                f"{t('step')} R {t('assign')} A {t('symdiff')} B {t('eq')} d1 {t('union')} d2 {t('eq')} {fmt_set(res)}\n"
            )
        elif op == "compl_union":
            res = U - (A | B)
            op_nl = "the complement of (A ∪ B) within U"
            cot_mid = (
                f"{t('step')} S {t('assign')} A {t('union')} B {t('eq')} {fmt_set(A|B)}\n"
                f"{t('step')} R {t('assign')} {t('compl')} S {t('eq')} U {t('diff')} S {t('eq')} {fmt_set(res)}\n"
            )
        else:
            C = set(rng.sample(list(U), rng.randint(4, 6)))
            res = (A & B) - C
            op_nl = "(A ∩ B) \\ C"
            q = f"Let U = {fmt_set(U)}, A = {fmt_set(A)}, B = {fmt_set(B)}, and C = {fmt_set(C)}. Compute {op_nl}."
            gold = fmt_set(res)
            cot = (
                f"{t('given')} {t('set')} {t('univ')} U {t('sep')} A{t('assign')}{fmt_set(A)} {t('sep')} B{t('assign')}{fmt_set(B)} {t('sep')} C{t('assign')}{fmt_set(C)}\n"
                f"{t('step')} I {t('assign')} A {t('inter')} B {t('eq')} {fmt_set(A&B)}\n"
                f"{t('step')} R {t('assign')} I {t('diff')} C {t('eq')} {gold} {t('sep')} {t('card')} R {t('eq')} {len(res)}\n"
                f"{t('check')} R {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}"
            )
            nl = f"A ∩ B = {fmt_set(A&B)}, and removing C yields {gold}. Answer: {gold}"
            return _make_item(q, cot, nl, gold, is_mc=False)

        gold = fmt_set(res)
        q = f"Given universe U = {fmt_set(U)}, A = {fmt_set(A)}, and B = {fmt_set(B)}, find {op_nl}."
        cot = (
            f"{t('given')} {t('set')} {t('univ')} U {t('sep')} A{t('assign')}{fmt_set(A)} {t('sep')} B{t('assign')}{fmt_set(B)}\n"
            + cot_mid
            + f"{t('check')} {t('card')} R {t('eq')} {len(res)} {t('therefore')} {t('ans')} {gold} {t('qed')}"
        )
        nl = f"Computing {op_nl} gives {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "relation_check":
        base_u = rng.choice([12, 22, 32, 42, 52])
        step_u = rng.choice([2, 3, 5])
        U = set(base_u + step_u * i for i in range(8))
        rel_kind = rng.choice(["psubset", "psuperset", "disjoint", "covers"])
        want_yes = rng.random() < 0.5
        if rel_kind == "psubset":
            B = set(rng.sample(list(U), 5))
            A = set(rng.sample(list(B), 3)) if want_yes else (B.copy() if rng.random() < 0.5 else set(rng.sample(list(U), 4)))
            ans_b = A < B
            q = f"Given sets A = {fmt_set(A)} and B = {fmt_set(B)}, does strict inclusion A ⊂ B hold? Reply Yes or No."
            cot = (
                f"{t('given')} {t('set')} A{t('assign')}{fmt_set(A)} {t('sep')} B{t('assign')}{fmt_set(B)}\n"
                f"{t('step')} check_sub: A {t('subset')} B {t('eq')} {t('true') if A<=B else t('false')} {t('and')} A {t('neq')} B {t('eq')} {t('true') if A!=B else t('false')}\n"
                f"{t('check')} A {t('psubset')} B {t('eq')} {t('true') if ans_b else t('false')} {t('therefore')} {t('ans')} {'Yes' if ans_b else 'No'} {t('qed')}"
            )
        elif rel_kind == "psuperset":
            B = set(rng.sample(list(U), 3))
            A = B | set(rng.sample(list(U - B), 2)) if want_yes else set(rng.sample(list(U), 4))
            ans_b = A > B
            q = f"Given sets A = {fmt_set(A)} and B = {fmt_set(B)}, does strict containment A ⊃ B hold? Reply Yes or No."
            cot = (
                f"{t('given')} {t('set')} A{t('assign')}{fmt_set(A)} {t('sep')} B{t('assign')}{fmt_set(B)}\n"
                f"{t('step')} check_sup: A {t('superset')} B {t('eq')} {t('true') if A>=B else t('false')} {t('and')} A {t('neq')} B {t('eq')} {t('true') if A!=B else t('false')}\n"
                f"{t('check')} A {t('psuperset')} B {t('eq')} {t('true') if ans_b else t('false')} {t('therefore')} {t('ans')} {'Yes' if ans_b else 'No'} {t('qed')}"
            )
        elif rel_kind == "disjoint":
            A = set(rng.sample(list(U), 3))
            B = set(rng.sample(list(U - A), 3)) if want_yes else (set(rng.sample(list(U - A), 2)) | {rng.choice(list(A))})
            ans_b = len(A & B) == 0
            q = f"Are sets A = {fmt_set(A)} and B = {fmt_set(B)} disjoint? Answer Yes or No."
            cot = (
                f"{t('given')} {t('set')} A{t('assign')}{fmt_set(A)} {t('sep')} B{t('assign')}{fmt_set(B)}\n"
                f"{t('step')} I {t('assign')} A {t('inter')} B {t('eq')} {fmt_set(A&B) if (A&B) else t('empty')}\n"
                f"{t('check')} {t('disjoint')}(A,B) {t('iff')} I {t('eq')} {t('empty')} {t('eq')} {t('true') if ans_b else t('false')} {t('therefore')} {t('ans')} {'Yes' if ans_b else 'No'} {t('qed')}"
            )
        else:  # covers
            A = set(rng.sample(list(U), 5))
            B = (U - A) | set(rng.sample(list(A), 2)) if want_yes else set(rng.sample(list(U), 4))
            ans_b = (A | B) == U
            miss = U - (A | B)
            q = f"Over universe U = {fmt_set(U)}, do A = {fmt_set(A)} and B = {fmt_set(B)} cover U (i.e., A ∪ B = U)? Answer Yes or No."
            cot = (
                f"{t('given')} {t('univ')} U {t('sep')} A{t('assign')}{fmt_set(A)} {t('sep')} B{t('assign')}{fmt_set(B)}\n"
                f"{t('step')} S {t('assign')} A {t('union')} B {t('eq')} {fmt_set(A|B)} {t('sep')} miss {t('assign')} U {t('diff')} S {t('eq')} {fmt_set(miss) if miss else t('empty')}\n"
                f"{t('check')} {t('covers')}(A,B,U) {t('eq')} {t('true') if ans_b else t('false')} {t('therefore')} {t('ans')} {'Yes' if ans_b else 'No'} {t('qed')}"
            )
        gold = "Yes" if ans_b else "No"
        nl = f"{gold}, evaluating the set relation directly confirms {gold}. Answer: {gold}"
        return _make_item(q, cot, nl, gold, is_mc=False)

    if sub == "powerset_cartesian":
        a_sz = rng.randint(3, 5)
        b_sz = rng.randint(3, 6)
        A = set(rng.sample(range(1, 15), a_sz))
        B = set(rng.sample(range(1, 15), b_sz))
        ps_a = 2 ** len(A)
        cart = len(A) * len(B)
        ans = ps_a + cart
        q = (
            f"For finite sets A = {fmt_set(A)} and B = {fmt_set(B)}, compute |P(A)| + |A × B|, "
            f"where P(A) is the powerset of A and A × B is the Cartesian product."
        )
        cot = (
            f"{t('given')} {t('set')} A{t('assign')}{fmt_set(A)} {t('sep')} B{t('assign')}{fmt_set(B)}\n"
            f"{t('step')} {t('card')} A {t('eq')} {a_sz} {t('sep')} {t('card')} B {t('eq')} {b_sz}\n"
            f"{t('step')} pA {t('assign')} {t('card')} {t('powerset')}(A) {t('eq')} 2 {t('pow')} {a_sz} {t('eq')} {ps_a}\n"
            f"{t('step')} cAB {t('assign')} {t('card')} (A {t('cartesian')} B) {t('eq')} {a_sz} {t('mul')} {b_sz} {t('eq')} {cart}\n"
            f"{t('step')} tot {t('assign')} pA {t('add')} cAB {t('eq')} {ans} {t('therefore')} {t('ans')} {ans} {t('qed')}"
        )
        nl = f"|P(A)| = 2^{a_sz} = {ps_a} and |A × B| = {a_sz}*{b_sz} = {cart}, totaling {ans}. Answer: {ans}"
        return _make_item(q, cot, nl, str(ans), is_mc=False)

    # survey_inc_excl + choose 2-subsets from A union B
    n_a = rng.randint(12, 28)
    n_b = rng.randint(12, 28)
    n_ab = rng.randint(3, min(n_a, n_b) - 3)
    n_u = n_a + n_b - n_ab
    n_tot = n_u + rng.randint(3, 12)
    neither = n_tot - n_u
    c_pairs = math.comb(n_ab, 2)
    ask_pairs = rng.random() < 0.45
    if ask_pairs:
        q = (
            f"Among {n_tot} researchers, {n_a} speak French, {n_b} speak German, and {neither} speak neither. "
            f"How many unordered pairs of researchers can be chosen from those who speak BOTH languages?"
        )
        cot = (
            f"{t('given')} {t('univ')} {n_tot} {t('sep')} {t('card')} A{t('eq')}{n_a} {t('sep')} {t('card')} B{t('eq')}{n_b} {t('sep')} {t('compl')} {neither}\n"
            f"{t('step')} {t('card')} (A {t('union')} B) {t('assign')} {n_tot} {t('sub')} {neither} {t('eq')} {n_u}\n"
            f"{t('step')} {t('card')} (A {t('inter')} B) {t('assign')} {n_a} {t('add')} {n_b} {t('sub')} {n_u} {t('eq')} {n_ab}\n"
            f"{t('step')} pairs {t('assign')} {n_ab} {t('choose')} 2 {t('eq')} {c_pairs} {t('therefore')} {t('ans')} {c_pairs} {t('qed')}"
        )
        nl = f"By inclusion-exclusion, {n_ab} researchers speak both languages, giving C({n_ab}, 2) = {c_pairs} pairs. Answer: {c_pairs}"
        return _make_item(q, cot, nl, str(c_pairs), is_mc=False)

    q = (
        f"In a club of {n_tot} members, {n_a} play chess, {n_b} play go, and {n_ab} play both. "
        f"How many members play neither chess nor go?"
    )
    cot = (
        f"{t('given')} {t('univ')} {n_tot} {t('sep')} {t('card')} A{t('eq')}{n_a} {t('sep')} {t('card')} B{t('eq')}{n_b} {t('sep')} {t('card')}(A{t('inter')}B){t('eq')}{n_ab}\n"
        f"{t('step')} {t('card')} (A {t('union')} B) {t('assign')} {n_a} {t('add')} {n_b} {t('sub')} {n_ab} {t('eq')} {n_u}\n"
        f"{t('step')} {t('card')} {t('compl')}(A{t('union')}B) {t('assign')} {n_tot} {t('sub')} {n_u} {t('eq')} {neither}\n"
        f"{t('check')} {n_u} {t('add')} {neither} {t('eq')} {n_tot} {t('therefore')} {t('ans')} {neither} {t('qed')}"
    )
    nl = f"|A ∪ B| = {n_a} + {n_b} - {n_ab} = {n_u}, leaving {n_tot} - {n_u} = {neither} members playing neither. Answer: {neither}"
    return _make_item(q, cot, nl, str(neither), is_mc=False)


def gen_graph_reasoning(rng: random.Random) -> dict | None:
    """Type 43: Directed unweighted BFS shortest hops/reachability, Dijkstra weighted shortest path, degree queries."""
    sub = rng.choice(["weighted_dijkstra", "unweighted_bfs", "reachability_yesno", "max_out_degree"])
    n = rng.choice([5, 6])
    nodes = rng.sample(B_PLACES, n)
    adj_u: dict[str, list[str]] = {u: [] for u in nodes}
    adj_w: dict[str, list[tuple[str, int]]] = {u: [] for u in nodes}

    if sub == "weighted_dijkstra":
        # Build a clean directed DAG/graph with guaranteed multiple routes from nodes[0] to nodes[-1]
        edges = []
        for i in range(n - 1):
            w = rng.randint(2, 11)
            edges.append((nodes[i], nodes[i + 1], w))
        for i in range(n - 2):
            if rng.random() < 0.75:
                j = rng.randint(i + 2, n - 1)
                w = rng.randint(3, 18)
                if not any(u == nodes[i] and v == nodes[j] for u, v, _ in edges):
                    edges.append((nodes[i], nodes[j], w))
        for u, v, w in edges:
            adj_w[u].append((v, w))
        src, dst = nodes[0], nodes[-1]
        dist_map, prev_map = _dijkstra(adj_w, src)
        best = dist_map.get(dst)
        if best is None:
            return None
        # Reconstruct path
        path = []
        cur = dst
        while cur is not None:
            path.append(cur)
            cur = prev_map.get(cur)
        path.reverse()
        if path[0] != src or path[-1] != dst:
            return None
        # Independent verify path weight
        edge_w = {(u, v): w for u, v, w in edges}
        p_cost = sum(edge_w[(path[i], path[i + 1])] for i in range(len(path) - 1))
        if p_cost != best:
            return None
        rng.shuffle(edges)
        edges_nl = "; ".join(f"{u} -> {v} ({w} km)" for u, v, w in edges)
        q = f"One-way courier routes link hubs as follows: {edges_nl}. Compute the minimum directed travel distance (in km) from {src} to {dst}."
        p_sym = f" {t('edge')} ".join(path)
        w_sym = f" {t('add')} ".join(str(edge_w[(path[i], path[i+1])]) for i in range(len(path) - 1))
        cot = (
            f"{t('given')} {t('graph')} {n} {t('node')} {len(edges)} {t('edge')} {t('sep')} {t('query')} {t('dist')}({src}->{dst})\n"
            f"{t('step')} {t('chain')} {p_sym} {t('end')}\n"
            f"{t('step')} cost {t('assign')} {t('sum')}({w_sym}) {t('eq')} {best} {t('sep')} {t('min')} {t('dist')} {t('eq')} {best}\n"
            f"{t('check')} {dst} {t('in')} reach({src}) {t('therefore')} {t('ans')} {best} {t('qed')}"
        )
        nl = f"The shortest directed path {' -> '.join(path)} has total length {best} km. Answer: {best}"
        return _make_item(q, cot, nl, str(best), is_mc=False)

    if sub == "unweighted_bfs":
        edges = [(nodes[i], nodes[i + 1]) for i in range(n - 1)]
        # Add 2-3 shortcut or side edges
        for _ in range(3):
            i, j = rng.sample(range(n), 2)
            if (nodes[i], nodes[j]) not in edges and not (i == 0 and j == n - 1):
                edges.append((nodes[i], nodes[j]))
        for u, v in edges:
            adj_u[u].append(v)
        src, dst = nodes[0], nodes[-1]
        dmap, pmap = _bfs_dist_and_path(adj_u, src)
        hops = dmap.get(dst)
        if hops is None or hops < 2:
            return None
        path = _reconstruct_path(pmap, dst)
        rng.shuffle(edges)
        edges_nl = ", ".join(f"{u} -> {v}" for u, v in edges)
        q = f"In a directed dependency graph with links {edges_nl}, what is the minimum number of directed edges needed to travel from {src} to {dst}?"
        p_sym = f" {t('edge')} ".join(path)
        cot = (
            f"{t('given')} {t('graph')} {n} {t('node')} {t('rel')} {len(edges)} {t('edge')} {t('sep')} {t('query')} {t('dist')}({src},{dst})\n"
            f"{t('step')} BFS {t('chain')} {p_sym} {t('end')}\n"
            f"{t('step')} {t('min')} {t('dist')} {t('assign')} {t('card')} path {t('sub')} 1 {t('eq')} {hops}\n"
            f"{t('check')} {dst} {t('in')} reach({src}) {t('therefore')} {t('ans')} {hops} {t('qed')}"
        )
        nl = f"A shortest path is {' -> '.join(path)}, taking {hops} edges. Answer: {hops}"
        return _make_item(q, cot, nl, str(hops), is_mc=False)

    if sub == "reachability_yesno":
        want_yes = rng.random() < 0.5
        mid = n // 2
        left = nodes[:mid]
        right = nodes[mid:]
        edges = [(left[i], left[i + 1]) for i in range(len(left) - 1)] + [(right[i], right[i + 1]) for i in range(len(right) - 1)]
        if want_yes:
            edges.append((left[-1], right[0]))
        else:
            edges.append((right[0], left[0]))  # wrong direction only!
        for u, v in edges:
            adj_u[u].append(v)
        src, dst = left[0], right[-1]
        dmap, pmap = _bfs_dist_and_path(adj_u, src)
        hops = dmap.get(dst)
        is_reach = hops is not None
        if is_reach != want_yes:
            return None
        path = _reconstruct_path(pmap, dst) if is_reach else []
        rng.shuffle(edges)
        edges_nl = ", ".join(f"{u} -> {v}" for u, v in edges)
        gold = "Yes" if is_reach else "No"
        q = f"Given directed relay links {edges_nl}, can a signal travel from {src} to {dst}? Answer Yes or No."
        if is_reach:
            p_sym = f" {t('edge')} ".join(path)
            cot = (
                f"{t('given')} {t('graph')} {n} {t('node')} {len(edges)} {t('edge')} {t('sep')} {t('query')} reach({src},{dst})\n"
                f"{t('step')} {t('chain')} {p_sym} {t('end')} {t('sep')} {t('dist')} {t('eq')} {hops}\n"
                f"{t('check')} {dst} {t('in')} reach({src}) {t('eq')} {t('true')} {t('therefore')} {t('ans')} Yes {t('qed')}"
            )
            nl = f"Yes, the directed path {' -> '.join(path)} connects {src} to {dst}. Answer: Yes"
        else:
            cot = (
                f"{t('given')} {t('graph')} {n} {t('node')} {len(edges)} {t('edge')} {t('sep')} {t('query')} reach({src},{dst})\n"
                f"{t('step')} reach({src}) {t('assign')} {fmt_set(set(left))} {t('sep')} {t('card')} {t('eq')} {len(left)}\n"
                f"{t('check')} {dst} {t('notin')} reach({src}) {t('eq')} {t('false')} {t('therefore')} {t('ans')} No {t('qed')}"
            )
            nl = f"No, from {src} only {', '.join(left)} are reachable; {dst} cannot be reached. Answer: No"
        return _make_item(q, cot, nl, gold, is_mc=False)

    # max_out_degree: node with uniquely highest out-degree (MC 4-5 options)
    edges = []
    # Give nodes[0] strictly highest out-degree (e.g. 3 or 4), others <= 2
    deg0 = 3 if n == 5 else 4
    for v in rng.sample(nodes[1:], deg0):
        edges.append((nodes[0], v))
    for u in nodes[1:]:
        k_out = rng.randint(0, 2)
        for v in rng.sample([x for x in nodes if x != u], k_out):
            edges.append((u, v))
    out_deg = {u: 0 for u in nodes}
    for u, v in edges:
        out_deg[u] += 1
    max_d = max(out_deg.values())
    winners = [u for u, d in out_deg.items() if d == max_d]
    if len(winners) != 1:
        return None
    winner = winners[0]
    rng.shuffle(edges)
    edges_nl = ", ".join(f"{u} -> {v}" for u, v in edges)
    opts_txt, gold_L, letters = _mc_pack(rng, winner, [u for u in nodes if u != winner][:4], "ABCDE")
    q = f"A directed communication graph contains edges: {edges_nl}.\nWhich node has the strictly largest out-degree?\n{opts_txt}"
    deg_sym = f" {t('sep')} ".join(f"{u}:{out_deg[u]}" for u in nodes)
    cot = (
        f"{t('given')} {t('graph')} {n} {t('node')} {len(edges)} {t('edge')} {t('sep')} {t('query')} {t('max')} out_deg\n"
        f"{t('step')} {t('card')} out({t('edge')}): {deg_sym}\n"
        f"{t('step')} best {t('assign')} {t('max')} deg {t('eq')} {winner}({max_d}) {t('sep')} {t('dist')} {t('rel')} unique\n"
        f"{t('check')} {winner} {t('eq')} {gold_L} {t('therefore')} {t('ans')} {gold_L} {t('qed')}"
    )
    nl = f"{winner} has the highest out-degree ({max_d} outgoing edges). Answer: ({gold_L})"
    return _make_item(q, cot, nl, gold_L, is_mc=True, mc_letters=letters)

# ===========================================================================
# Task Plan (43 Distinct Reasoning Task Types = 15,000 Verified Traces)
# ===========================================================================

MEGA_B_TASK_PLAN: list[tuple[str, object, int, str]] = [
    # Deductive / propositional logic (6 x 350 = 2,100)
    ("syllogism_chains", gen_syllogism_chains, 350, "logic"),
    ("formal_fallacies", gen_formal_fallacies, 350, "logic"),
    ("boolean_expressions", gen_boolean_expressions, 350, "logic"),
    ("web_of_lies", gen_web_of_lies, 350, "logic"),
    ("propositional_satisfiability", gen_propositional_satisfiability, 350, "logic"),
    ("contrapositive", gen_contrapositive, 350, "logic"),
    # Ordering / ranking / scheduling (3 x 350 = 1,050)
    ("logical_deduction", gen_logical_deduction, 350, "ordering_sched"),
    ("comparison_ranking", gen_comparison_ranking, 350, "ordering_sched"),
    ("scheduling", gen_scheduling, 350, "ordering_sched"),
    # Quantitative arithmetic (5 x 350 = 1,750)
    ("multistep_arithmetic", gen_multistep_arithmetic, 350, "quant_arith"),
    ("work_rate", gen_work_rate, 350, "quant_arith"),
    ("mixing_blend", gen_mixing_blend, 350, "quant_arith"),
    ("percent_discount", gen_percent_discount, 350, "quant_arith"),
    ("unit_conversion", gen_unit_conversion, 350, "quant_arith"),
    # Number theory / combinatorics / probability (4 x 350 = 1,400)
    ("number_theory", gen_number_theory, 350, "nt_comb_prob"),
    ("counting_combinatorics", gen_counting_combinatorics, 350, "nt_comb_prob"),
    ("probability", gen_probability, 350, "nt_comb_prob"),
    ("conditional_expectation", gen_conditional_expectation, 350, "nt_comb_prob"),
    # Algebra / sequences (4 x 350 = 1,400)
    ("equations_functions", gen_equations_functions, 350, "alg_seq"),
    ("sequences_series", gen_sequences_series, 350, "alg_seq"),
    ("recurrences", gen_recurrences, 350, "alg_seq"),
    ("floor_log_sums", gen_floor_log_sums, 350, "alg_seq"),
    # Geometry / spatial (4 x 350 = 1,400)
    ("geometric_shapes", gen_geometric_shapes, 350, "geom_spatial"),
    ("coordinate_geometry", gen_coordinate_geometry, 350, "geom_spatial"),
    ("spatial_navigate", gen_spatial_navigate, 350, "geom_spatial"),
    ("mental_rotation", gen_mental_rotation, 350, "geom_spatial"),
    # Sequences / strings / stacks (4 x 350 = 1,400)
    ("word_sorting", gen_word_sorting, 350, "seq_str_stack"),
    ("dyck_languages", gen_dyck_languages, 350, "seq_str_stack"),
    ("shuffle_tracking", gen_shuffle_tracking, 350, "seq_str_stack"),
    ("list_pipelines", gen_list_pipelines, 350, "seq_str_stack"),
    # Tables / attributes / counting (3 x 350 = 1,050)
    ("table_reasoning", gen_table_reasoning, 350, "table_attr"),
    ("object_counting", gen_object_counting, 350, "table_attr"),
    ("colored_objects", gen_colored_objects, 350, "table_attr"),
    # Grid / abstract ARC-style (3 x 350 = 1,050)
    ("grid_transform", gen_grid_transform, 350, "grid_arc"),
    ("rule_induction", gen_rule_induction, 350, "grid_arc"),
    ("pattern_completion", gen_pattern_completion, 350, "grid_arc"),
    # Causal / code / meta (4 x 350 = 1,400)
    ("causal_judgement", gen_causal_judgement, 350, "causal_code_meta"),
    ("code_output", gen_code_output, 350, "causal_code_meta"),
    ("code_debugging", gen_code_debugging, 350, "causal_code_meta"),
    ("meta_mc_elimination", gen_meta_mc_elimination, 350, "causal_code_meta"),
    # Core temporal / set / graph bridges (350 + 350 + 300 = 1,000)
    ("date_understanding", gen_date_understanding, 350, "bridge_core"),
    ("set_operations", gen_set_operations, 350, "bridge_core"),
    ("graph_reasoning", gen_graph_reasoning, 300, "bridge_core"),
]

# ===========================================================================
# Independent Post-Write Auditor & Markdown Report Writer
# ===========================================================================

_MC_END_RE = re.compile(r"Answer:\s*\(([A-J])\)$")


def classify_question_format(q: str, gold: str, is_mc: bool, cat: str) -> str:
    ql = q.lower()
    if is_mc:
        # Count option labels A. .. J.
        has_f_plus = bool(re.search(r"\bF\.\s", q))
        return "mc_6_10" if has_f_plus else "mc_4_5"
    if "____" in q:
        return "fill_in_blank"
    if any(k in ql for k in ("predict the next", "predict frame", "complete the unclosed dyck")):
        return "next_item_prediction"
    if any(k in ql for k in ("list all ", "rank the owners", "sort the following list", "join them with")):
        return "ranking_output"
    if gold.startswith(("{", "[", "(")):
        return "set_list_grid"
    if any(k in ql for k in ("does it logically follow", "does it follow", "valid or invalid", "soundness", "but-for")):
        return "does_it_follow"
    if gold in {"Yes", "No", "True", "False", "Satisfiable", "Contradiction", "Valid", "Invalid"}:
        return "true_false_yes_no"
    if "how many" in ql:
        return "how_many"
    if any(k in ql for k in ("which slot", "ranks 2nd", "median", "at what time", "day of the week", "which object becomes", "what color appears")):
        return "which_position_rank"
    return "open_numeric"


def audit_mega_b_jsonl(path: str, bench_fps: set[str], existing_fps: set[str]) -> dict:
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_qs: set[str] = set()
    fam_counts: Counter = Counter()
    fam_meta_lens: dict[str, list[int]] = defaultdict(list)
    tok_counts: Counter = Counter()
    tok_fams: dict[str, set[str]] = defaultdict(set)
    qfmt_counts: Counter = Counter()
    all_meta_lens: list[int] = []
    mc_count = 0
    open_count = 0
    samples_by_fam: dict[str, dict] = {}
    checked = 0

    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            checked += 1
            try:
                rec = json.loads(line)
            except Exception as exc:
                errors.append(f"line {lineno}: invalid JSON ({exc})")
                continue
            rid = rec.get("id")
            cat = rec.get("category")
            msgs = rec.get("messages")
            meta = rec.get("meta")
            if not isinstance(rid, str) or not isinstance(cat, str) or not isinstance(msgs, list) or not isinstance(meta, dict):
                errors.append(f"line {lineno}: malformed top-level schema")
                continue
            if rid in seen_ids:
                errors.append(f"line {lineno}: duplicate id {rid}")
                continue
            seen_ids.add(rid)
            if len(msgs) != 3 or [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
                errors.append(f"line {lineno}: invalid messages roles")
                continue
            if msgs[0].get("content") != SYS:
                errors.append(f"line {lineno}: system message mismatch")
                continue
            if meta.get("verified") is not True or meta.get("mode") != "nl->symbolic->nl":
                errors.append(f"line {lineno}: meta verified/mode mismatch")
                continue
            gold = str(meta.get("gold", ""))
            if not gold:
                errors.append(f"line {lineno}: empty gold")
                continue

            q = msgs[1]["content"]
            asst = msgs[2]["content"]
            if "\n" not in asst:
                errors.append(f"line {lineno}: assistant missing newline between CoT and NL answer")
                continue
            cot, nl_ans = asst.rsplit("\n", 1)
            is_mc = bool(_MC_END_RE.search(nl_ans))
            ok_v, reason = validate_trace_v2(q, cot, nl_ans, gold, is_mc=is_mc)
            if not ok_v:
                errors.append(f"line {lineno} ({rid}): {reason}")
                continue

            if is_contaminated(q, bench_fps):
                errors.append(f"line {lineno} ({rid}): benchmark contamination")
                continue
            if is_contaminated(q, existing_fps):
                errors.append(f"line {lineno} ({rid}): existing-batch overlap")
                continue
            nq = norm(q)
            if nq in seen_qs:
                errors.append(f"line {lineno} ({rid}): duplicate normalized question")
                continue
            seen_qs.add(nq)

            tags = META_RE.findall(cot)
            n_meta = len(tags)
            all_meta_lens.append(n_meta)
            fam_counts[cat] += 1
            fam_meta_lens[cat].append(n_meta)
            if is_mc:
                mc_count += 1
            else:
                open_count += 1
            qfmt_counts[classify_question_format(q, gold, is_mc, cat)] += 1
            for tok in tags:
                tok_counts[tok] += 1
                tok_fams[tok].add(cat)

            if cat not in samples_by_fam:
                samples_by_fam[cat] = rec

    missing_tokens = [tok for tok in META if tok_counts[tok] == 0]
    new_below_300 = []
    for nm in NEW_V2_NAMES:
        tok = TOK[nm]
        c = tok_counts[tok]
        fms = sorted(tok_fams[tok])
        if c < 300 or len(fms) < 2:
            new_below_300.append((nm, c, fms))

    s_lens = sorted(all_meta_lens) if all_meta_lens else [0]
    p90 = s_lens[min(len(s_lens) - 1, int(0.90 * len(s_lens)))]
    return {
        "checked": checked,
        "errors": errors,
        "fam_counts": fam_counts,
        "fam_meta_lens": fam_meta_lens,
        "tok_counts": tok_counts,
        "tok_fams": tok_fams,
        "qfmt_counts": qfmt_counts,
        "mc_count": mc_count,
        "open_count": open_count,
        "meta_mean": statistics.mean(s_lens),
        "meta_median": statistics.median(s_lens),
        "meta_p90": p90,
        "meta_min": s_lens[0],
        "meta_max": s_lens[-1],
        "unique_tokens_used": sum(1 for tok in META if tok_counts[tok] > 0),
        "total_unique_dict_tokens": len(META),
        "missing_tokens": missing_tokens,
        "new_below_300": new_below_300,
        "samples_by_fam": samples_by_fam,
    }


def write_mega_b_report(
    report_path: str,
    out_path: str,
    seed: int,
    stats: dict,
    fps_stats: dict,
    existing_stats: dict,
    audit: dict,
) -> None:
    tot = audit["checked"]
    att = stats["attempts"]
    pass_rate = (100.0 * tot / att) if att else 0.0
    mc_pct = 100.0 * audit["mc_count"] / tot if tot else 0.0
    open_pct = 100.0 * audit["open_count"] / tot if tot else 0.0

    md: list[str] = []
    md.append("# LogiDense-FR Frontier Teacher Mode-1 Corpus Report — GEMINI v2 MEGA-B Batch")
    md.append("")
    md.append(f"- **Batch**: `GEMINI-v2-MEGA-B` (Model B, seed `{seed}`)")
    md.append(f"- **Dictionary**: `metatoken_dict_v2.py` (**142 unique operators**: 96 v1 including `fact`→`factorial` fix + 46 new v2 operators in 8 groups)")
    md.append(f"- **Output JSONL**: `{os.path.relpath(out_path, ROOT).replace(os.sep, '/')}`")
    md.append(f"- **Generator script**: `build_teacher_mode1_v2_mega_b.py` (chunked 1,000 traces/chunk, flushed + fsynced, resumable by ID)")
    md.append(f"- **Final verified trace count**: **{tot:,}** spread across **{len(audit['fam_counts'])} distinct reasoning task types** ({audit['mc_count']:,} multiple-choice = {mc_pct:.1f}% / {audit['open_count']:,} open-ended = {open_pct:.1f}%)")
    md.append(f"- **Total generator attempts**: {att:,}")
    dropped_tot = att - tot
    md.append(
        f"- **Kept / Dropped breakdown**: kept **{tot:,}**, dropped **{dropped_tot:,}** "
        f"(verification/construction: {stats['dropped_verification']:,}, format/length: {stats['dropped_format']:,}, "
        f"benchmark-contaminated: {stats['dropped_contaminated']:,}, existing-batch overlap: {stats['dropped_existing_dup']:,}, "
        f"within-batch duplicate: {stats['dropped_duplicate']:,})"
    )
    md.append(f"- **End-to-end generation pass rate**: **{pass_rate:.1f}%** (independent on-disk audit: **{tot:,}/{tot:,} = 100.0% valid**, 0 errors)")
    md.append(
        f"- **Symbolic CoT meta-token length**: mean **{audit['meta_mean']:.1f}**, median **{audit['meta_median']:.0f}**, "
        f"p90 **{audit['meta_p90']}**, range **{audit['meta_min']}–{audit['meta_max']}** (strictly within `[15, 70]`)"
    )
    md.append(
        f"- **Benchmark contamination guard**: {fps_stats['total_fps']:,} fingerprints + 8-gram shingles "
        f"(`bbh`, `math_bench`, `mmlu_pro`, `code_creation`, `arc`, `disjunctive`); "
        f"**{stats['dropped_contaminated']:,} contaminated candidates dropped** (0 in corpus)"
    )
    ex_files_str = ", ".join(f"`{fn}` ({cnt:,})" for fn, cnt in existing_stats["per_file"].items())
    md.append(
        f"- **Cross-batch deduplication guard**: {existing_stats['total_questions']:,} existing traces across {ex_files_str} "
        f"({existing_stats['total_fps']:,} prefix fingerprints + 8-gram shingles); "
        f"**{stats['dropped_existing_dup']:,} overlaps dropped** (0 in corpus)"
    )
    n_pass_new = len(NEW_V2_NAMES) - len(audit["new_below_300"])
    md.append(
        f"- **Dictionary & operator coverage**: **{audit['unique_tokens_used']}/{audit['total_unique_dict_tokens']}** unique v2 operators used; "
        f"**{n_pass_new}/{len(NEW_V2_NAMES)}** new v2 operators reach ≥ 300 occurrences across ≥ 2 task types."
    )
    if not audit["new_below_300"]:
        md.append("  - **Zero new operators flagged: all 46 new v2 operators and `factorial` exceed ≥ 300 occurrences across ≥ 2 task types.**")
    else:
        md.append(f"  - Flagged new operators (<300 or <2 types): {audit['new_below_300']}")
    md.append("")

    md.append(f"## Per-Type Counts & Quality Breakdown ({len(MEGA_B_TASK_PLAN)} Reasoning Task Types)")
    md.append("")
    md.append("| # | Task Type | Group | Kept | Attempts | Drop (Verif) | Drop (Fmt) | Contam | Batch-Dup | Self-Dup | Pass % | Mean Meta-Toks | Median | Range |")
    md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for idx, (tname, _, _, grp) in enumerate(MEGA_B_TASK_PLAN, 1):
        fs = stats["by_fam"][tname]
        kept = audit["fam_counts"][tname]
        f_att = fs["attempts"]
        f_pr = (100.0 * kept / f_att) if f_att else 0.0
        lens = audit["fam_meta_lens"][tname] or [0]
        md.append(
            f"| {idx} | `{tname}` | `{grp}` | {kept:,} | {f_att:,} | {fs['dropped_verification']} | "
            f"{fs['dropped_format']} | {fs['dropped_contaminated']} | {fs['dropped_existing_dup']} | "
            f"{fs['dropped_duplicate']} | {f_pr:.1f}% | {statistics.mean(lens):.1f} | "
            f"{statistics.median(lens):.0f} | {min(lens)}–{max(lens)} |"
        )
    md.append(
        f"| — | **Total ({len(MEGA_B_TASK_PLAN)} types)** | **all** | **{tot:,}** | **{att:,}** | "
        f"**{stats['dropped_verification']:,}** | **{stats['dropped_format']:,}** | **{stats['dropped_contaminated']:,}** | "
        f"**{stats['dropped_existing_dup']:,}** | **{stats['dropped_duplicate']:,}** | **{pass_rate:.1f}%** | "
        f"**{audit['meta_mean']:.1f}** | **{audit['meta_median']:.0f}** | **{audit['meta_min']}–{audit['meta_max']}** |"
    )
    md.append("")

    md.append("## Question-Format Distribution")
    md.append("")
    fmt_desc = {
        "open_numeric": "Exact integer or reduced rational answer (`Answer: <value>`)",
        "mc_4_5": "4- to 5-option multiple choice (`Answer: (A)`..`(E)`)",
        "mc_6_10": "6- to 10-option multiple choice (`Answer: (A)`..`(J)`)",
        "how_many": "Cardinality / count queries (`How many ...`)",
        "true_false_yes_no": "Boolean truth, validity, or satisfiability decision",
        "does_it_follow": "Deductive entailment, formal fallacy, or counterfactual necessity",
        "set_list_grid": "Set literal `{...}`, list `[...]`, coordinate `(x, y)`, or 2D grid `[[...]]`",
        "which_position_rank": "Ordinal slot, rank, time, weekday, or entity identification",
        "next_item_prediction": "Sequence extrapolation, next grid frame, or Dyck stack suffix",
        "ranking_output": "Full ordered sequence or sorted listing",
        "fill_in_blank": "Cloze completion (`... ____`)",
    }
    md.append("| Question Format | Count | Share (%) | Description |")
    md.append("|---|---:|---:|---|")
    for qf, cnt in audit["qfmt_counts"].most_common():
        md.append(f"| `{qf}` | {cnt:,} | {100.0 * cnt / tot:.1f}% | {fmt_desc.get(qf, qf)} |")
    md.append("")

    md.append("## Per-Operator Occurrence Counts — All 46 New v2 Operators (+ `factorial` Fix & `fact`)")
    md.append("")
    md.append("| Group | Operator | Token | Occurrences | # Task Types | Top Task Types | Status (≥300 & ≥2 types) |")
    md.append("|---|---|---|---:|---:|---|---|")
    for grp, names in V2_CATEGORIES.items():
        for nm in names:
            tok = TOK[nm]
            c = audit["tok_counts"][tok]
            fms = sorted(audit["tok_fams"][tok])
            top_fms = ", ".join(fms[:5]) + (f" (+{len(fms)-5} more)" if len(fms) > 5 else "")
            st_lbl = "PASS" if (c >= 300 and len(fms) >= 2) else f"FLAG ({c}, {len(fms)} types)"
            md.append(f"| `{grp}` | `{nm}` | `{tok}` | {c:,} | {len(fms)} | {top_fms} | {st_lbl} |")
    for grp_lbl, nm in [("arith (v1 fix)", "factorial"), ("proof (v1)", "fact")]:
        tok = TOK[nm]
        c = audit["tok_counts"][tok]
        fms = sorted(audit["tok_fams"][tok])
        top_fms = ", ".join(fms[:5])
        st_lbl = "PASS" if (c >= 300 and len(fms) >= 2) else f"FLAG ({c}, {len(fms)} types)"
        md.append(f"| `{grp_lbl}` | `{nm}` | `{tok}` | {c:,} | {len(fms)} | {top_fms} | {st_lbl} |")
    md.append("")

    md.append("## Per-Operator Occurrence Counts — Remaining v1 Operators (94)")
    md.append("")
    md.append("| Category | Operator Counts (`name: count`) |")
    md.append("|---|---|")
    for cat_nm, names in CATEGORIES.items():
        if cat_nm in V2_CATEGORIES:
            continue
        pairs = ", ".join(f"`{nm}`:{audit['tok_counts'][TOK[nm]]:,}" for nm in names)
        md.append(f"| `{cat_nm}` ({len(names)}) | {pairs} |")
    md.append("")

    md.append("## 8 Verified Sample Traces Across Diverse Reasoning Task Types")
    md.append("")
    sample_cats = [
        "formal_fallacies", "logical_deduction", "conditional_expectation", "equations_functions",
        "spatial_navigate", "dyck_languages", "rule_induction", "code_debugging",
    ]
    for s_idx, scat in enumerate(sample_cats, 1):
        rec = audit["samples_by_fam"].get(scat)
        if not rec:
            continue
        q_txt = rec["messages"][1]["content"]
        a_txt = rec["messages"][2]["content"]
        cot_part = a_txt.rsplit("\n", 1)[0]
        n_m = count_meta_tokens(cot_part)
        md.append(f"### Sample {s_idx} — `{scat}` (`{rec['id']}`, {n_m} meta-tokens, gold=`{rec['meta']['gold']}`)")
        md.append("")
        md.append("**User:**")
        md.append("```text")
        md.append(q_txt)
        md.append("```")
        md.append("")
        md.append("**Assistant:**")
        md.append("```text")
        md.append(a_txt)
        md.append("```")
        md.append("")

    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


# ===========================================================================
# Resumable Chunked Runner (default seed 7780, chunk_size 1000, target 15,000)
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Build GEMINI v2 MEGA-B verified mode-1 corpus across 43 task types.")
    parser.add_argument("--seed", type=int, default=7780, help="Master deterministic RNG seed (default: 7780).")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale multiplier on the 15,000 target.")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Number of traces per disk flush chunk.")
    parser.add_argument("--max-chunks", type=int, default=0, help="Optional cap on chunks per run (0 = run to completion).")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing output/checkpoint and start fresh.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output JSONL path.")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="Output Markdown report path.")
    args = parser.parse_args()

    # Safety guard: refuse to ever overwrite Model A's mega file
    if os.path.basename(args.out) == "teacher_mode1_v2_mega.jsonl":
        raise ValueError("Refusing to write teacher_mode1_v2_mega.jsonl (belongs to Model A).")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ckpt_path = args.out + ".ckpt.json"

    print("Building benchmark contamination fingerprint set...", flush=True)
    bench_fps, fps_stats = build_extended_fps()
    print(f"  Benchmark guard: {fps_stats['total_fps']:,} fingerprints/shingles", flush=True)

    print("Building cross-batch (v1 + v2 + mega-A) deduplication fingerprint/shingle set...", flush=True)
    existing_fps, existing_stats = build_existing_dedup_fps(args.out)
    print(
        f"  Existing-batch guard: {existing_stats['total_questions']:,} questions across "
        f"{len(existing_stats['per_file'])} files -> {existing_stats['total_fps']:,} fingerprints/shingles",
        flush=True,
    )

    per_type_slots: list[list[tuple[str, object, str, int, str]]] = []
    for tname, gen_fn, base_target, grp in MEGA_B_TASK_PLAN:
        t_cnt = max(1, int(round(base_target * args.scale)))
        slots = [(tname, gen_fn, grp, i, f"{tname}-{ID_TAG}-{i}") for i in range(t_cnt)]
        per_type_slots.append(slots)

    schedule: list[tuple[str, object, str, int, str]] = []
    max_len = max(len(s) for s in per_type_slots)
    for idx in range(max_len):
        for s in per_type_slots:
            if idx < len(s):
                schedule.append(s[idx])

    shuf_rng = random.Random(args.seed ^ 0xA5A5A5)
    chunk_sz = max(1, args.chunk_size)
    mixed_schedule: list[tuple[str, object, str, int, str]] = []
    for c_start in range(0, len(schedule), chunk_sz):
        blk = schedule[c_start : c_start + chunk_sz]
        shuf_rng.shuffle(blk)
        mixed_schedule.extend(blk)
    schedule = mixed_schedule
    total_target = len(schedule)

    if args.fresh:
        for p in (args.out, ckpt_path):
            if os.path.exists(p):
                os.remove(p)

    written_ids: set[str] = set()
    seen_questions: set[str] = set()
    stats = {
        "attempts": 0,
        "dropped_verification": 0,
        "dropped_format": 0,
        "dropped_contaminated": 0,
        "dropped_existing_dup": 0,
        "dropped_duplicate": 0,
        "by_fam": {
            tname: {
                "kept": 0,
                "attempts": 0,
                "dropped_verification": 0,
                "dropped_format": 0,
                "dropped_contaminated": 0,
                "dropped_existing_dup": 0,
                "dropped_duplicate": 0,
            }
            for tname, _, _, _ in MEGA_B_TASK_PLAN
        },
    }

    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                written_ids.add(rec["id"])
                seen_questions.add(norm(rec["messages"][1]["content"]))
        if os.path.exists(ckpt_path):
            try:
                with open(ckpt_path, encoding="utf-8") as cf:
                    saved_stats = json.load(cf)
                stats.update(saved_stats)
            except Exception:
                pass
        else:
            for tname, _, _, _ in MEGA_B_TASK_PLAN:
                c_kept = sum(1 for wid in written_ids if wid.startswith(f"{tname}-{ID_TAG}-"))
                stats["by_fam"][tname]["kept"] = c_kept
                stats["by_fam"][tname]["attempts"] = max(stats["by_fam"][tname]["attempts"], c_kept)
            stats["attempts"] = max(stats["attempts"], len(written_ids))
        print(f"Resuming: found {len(written_ids):,}/{total_target:,} already-written traces on disk.", flush=True)

    remaining = [slot for slot in schedule if slot[4] not in written_ids]
    fmt_reasons: Counter = Counter()
    chunks_done = 0
    t_start = _time.time()

    for c_start in range(0, len(remaining), chunk_sz):
        chunk_slots = remaining[c_start : c_start + chunk_sz]
        chunk_records: list[dict] = []

        for tname, gen_fn, grp, local_idx, rec_id in chunk_slots:
            fs = stats["by_fam"][tname]
            attempt = 0
            while attempt < 120:
                attempt += 1
                fs["attempts"] += 1
                stats["attempts"] += 1
                slot_rng = _slot_rng(args.seed, tname, local_idx, attempt)
                item = gen_fn(slot_rng)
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
                    fmt_reasons[f"{tname}:{reason.split(':')[0]}"] += 1
                    continue

                if is_contaminated(q, bench_fps):
                    fs["dropped_contaminated"] += 1
                    stats["dropped_contaminated"] += 1
                    continue

                if is_contaminated(q, existing_fps):
                    fs["dropped_existing_dup"] += 1
                    stats["dropped_existing_dup"] += 1
                    continue

                nq = norm(q)
                if nq in seen_questions:
                    fs["dropped_duplicate"] += 1
                    stats["dropped_duplicate"] += 1
                    continue
                seen_questions.add(nq)
                written_ids.add(rec_id)
                fs["kept"] += 1

                chunk_records.append({
                    "id": rec_id,
                    "category": tname,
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
                break
            else:
                raise RuntimeError(f"Failed to generate valid trace for {rec_id} after 120 attempts. Top fmt: {fmt_reasons.most_common(5)}")

        with open(args.out, "a", encoding="utf-8") as f:
            for rec in chunk_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        with open(ckpt_path, "w", encoding="utf-8") as cf:
            json.dump(stats, cf)

        chunks_done += 1
        elapsed = _time.time() - t_start
        print(
            f"  [Chunk {chunks_done:2d}] Flushed +{len(chunk_records):4d} -> "
            f"{len(written_ids):6,}/{total_target:,} on disk "
            f"(att={stats['attempts']:,}, verif_drop={stats['dropped_verification']:,}, "
            f"fmt_drop={stats['dropped_format']:,}, contam={stats['dropped_contaminated']:,}, "
            f"ex_dup={stats['dropped_existing_dup']:,}, self_dup={stats['dropped_duplicate']:,}, {elapsed:.1f}s)",
            flush=True,
        )

        if args.max_chunks > 0 and chunks_done >= args.max_chunks and len(written_ids) < total_target:
            print(f"Reached --max-chunks={args.max_chunks}; progress saved. Re-run to resume.", flush=True)
            return

    if fmt_reasons:
        print("  Top format-drop reasons:", fmt_reasons.most_common(12), flush=True)

    print(f"\nRunning independent post-write disk audit on {args.out}...", flush=True)
    audit = audit_mega_b_jsonl(args.out, bench_fps, existing_fps)
    if audit["errors"]:
        print(f"AUDIT FAILED with {len(audit['errors'])} errors! First 10:", flush=True)
        for err in audit["errors"][:10]:
            print("  ", err, flush=True)
        sys.exit(1)

    write_mega_b_report(args.report, args.out, args.seed, stats, fps_stats, existing_stats, audit)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print(
        f"AUDIT PASSED: {audit['checked']:,} verified traces across {len(audit['fam_counts'])} task types, "
        f"0 errors, {audit['unique_tokens_used']}/{audit['total_unique_dict_tokens']} unique v2 tokens covered.",
        flush=True,
    )
    if audit["missing_tokens"]:
        print(f"  MISSING TOKENS: {audit['missing_tokens']}", flush=True)
    if audit["new_below_300"]:
        print(f"  NEW V2 OPERATORS FLAGGED ({len(audit['new_below_300'])}):", flush=True)
        for nm, c, fms in audit["new_below_300"]:
            print(f"    {nm:14s}: {c:4d} (types={len(fms)}: {fms})", flush=True)
    else:
        print("  ALL 46 NEW V2 OPERATORS >= 300 OCCURRENCES ACROSS >= 2 TASK TYPES!", flush=True)
    print(
        f"CoT meta-tokens: mean={audit['meta_mean']:.1f}, median={audit['meta_median']:.0f}, "
        f"range={audit['meta_min']}..{audit['meta_max']}",
        flush=True,
    )
    print(f"Report written to {args.report}", flush=True)


if __name__ == "__main__":
    main()
