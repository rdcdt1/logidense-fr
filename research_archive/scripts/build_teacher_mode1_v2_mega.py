"""GEMINI v2 MEGA corpus generator — MAXIMUM DIVERSITY across 43 reasoning task types.

Generates 15,000 verified, contamination-free, cross-batch-deduplicated mode-1
symbolic CoT traces using the 142-token v2 dictionary (`metatoken_dict_v2.py`):

    NL question -> compact symbolic internal CoT (<|s_...|>) -> NL answer

Key properties:
  - Seed 7779, deterministic per-(type, slot, attempt) seeding.
  - Chunked generation (default 1,000 traces/chunk), flushed & fsynced after
    every chunk, and fully resumable (skips already-written IDs on restart).
  - Covers ALL 40 task types specified in TASK_gemini_v2_mega.md (350 each = 14,000)
    plus 3 high-value bridge types (`date_understanding` 350, `set_operations` 350,
    `graph_reasoning` 300) for 15,000 traces across 43 distinct task types and
    142/142 dictionary coverage (every new v2 operator >= 300 across >= 2 types).
  - Varies question structure across 11 formats (4-5 MC, 6-10 MC, open numeric,
    how many, true/false/yes/no, does-it-follow, which position/rank, set/list/grid,
    ranking output, fill-in-the-blank, next-item prediction).
  - Independent verification per task type (Z3, exact rational/SymPy, sandboxed
    Python exec, 2D simulation, datetime, structural causal model, unique-option MC).
  - Contamination guard vs BBH, MATH, MMLU-Pro, code, ARC, and disjunctive probe;
    dedup guard against ALL existing v1 and v2 batches.

Outputs:
  - data/teacher_mode1_v2_mega.jsonl
  - data/teacher_mode1_v2_mega_report.md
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
    _solve_csp_all,
    _solve_ordering_csp,
    _z3_verify_forced_rank,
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
DEFAULT_OUT = os.path.join(DATA_DIR, "teacher_mode1_v2_mega.jsonl")
DEFAULT_REPORT = os.path.join(DATA_DIR, "teacher_mode1_v2_mega_report.md")
DEFAULT_CKPT = os.path.join(DATA_DIR, "teacher_mode1_v2_mega.ckpt.json")

# ---------------------------------------------------------------------------
# Fresh MEGA vocabularies (distinct from v1 & v2-b1 pools)
# ---------------------------------------------------------------------------

M_PEOPLE = [
    "Adeline", "Benoit", "Chiara", "Dante", "Elowen", "Florian", "Gwenyth", "Hakon",
    "Ines", "Jarek", "Kendra", "Laszlo", "Maelle", "Nadir", "Oona", "Petra",
    "Quincy", "Ronan", "Solvig", "Tarek", "Ursa", "Vesper", "Wren", "Xander",
    "Yael", "Zoran", "Alistair", "Beatrix", "Cyrus", "Daphne", "Ewan", "Freja",
    "Garrick", "Halina", "Idris", "Jolene", "Kaspar", "Liora", "Milo", "Noor",
    "Orson", "Pia", "Rafferty", "Soraya", "Torin", "Una", "Vidal", "Winona",
    "Yuki", "Zeke", "Arden", "Bryony", "Callum", "Daria", "Enzo", "Faye",
    "Gael", "Hester", "Ivor", "Juno", "Kian", "Lavinia", "Matteo", "Nadia",
]

M_CITIES = [
    "Amberwick", "Bayside", "Cairnford", "Dunsmere", "Elmhurst", "Frostholm",
    "Glencoe", "Hartwell", "Ivoryton", "Juniperbay", "Kelpwatch", "Lochhaven",
    "Mossbridge", "Newhaven", "Opalridge", "Portvale", "Quailhollow", "Riverdale",
    "Silverton", "Tidecrest", "Umberfield", "Vaneport", "Windermere", "Yarrowford",
]

M_WORDS = [
    "agate", "birch", "cedar", "dahlia", "egret", "fjord", "granite", "heather",
    "ibis", "jackdaw", "kapok", "larch", "magpie", "narwhal", "obsidian", "petrel",
    "quasar", "redwood", "sequoia", "tamarin", "ulster", "verbena", "wisteria", "xylem",
    "yucca", "zircon", "albatross", "barley", "chamois", "diatom", "echidna", "flannel",
    "gannet", "hawthorn", "iguana", "jonquil", "kestrel", "lichen", "marmot", "nautilus",
    "ocelot", "pangolin", "quokka", "reindeer", "safflower", "tarpon", "uakari", "vicuna",
    "wallaby", "xerus", "yakima", "zinnia", "anemone", "borage", "camellia", "dogwood",
    "elder", "foxglove", "gentian", "hibiscus", "iris", "jasmine", "kalmia", "lupine",
    "mallow", "nettle", "oleander", "peony", "quinoa", "rhubarb", "spruce", "tansy",
    "umbel", "valerian", "walleye", "yew", "zeolite", "beryl", "calcite", "dolomite",
    "feldspar", "galena", "halite", "ilmenite", "kyanite", "malachite", "nepheline", "olivine",
]

M_COLORS = [
    "scarlet", "cerulean", "emerald", "ochre", "violet", "ivory", "charcoal",
    "turquoise", "magenta", "bronze", "indigo", "coral", "slate", "gold",
]

M_ITEMS_CATS = {
    "musical_instrument": ["oboe", "piccolo", "ukulele", "banjo", "tuba", "cornet", "harp", "glockenspiel", "fiddle", "kalimba"],
    "kitchen_tool": ["colander", "whisk", "ladle", "grater", "spatula", "mandoline", "mortar", "peeler", "sieve", "tongs"],
    "lab_glassware": ["beaker", "pipette", "burette", "flask", "crucible", "funnel", "cuvette", "retort", "petri_dish", "condenser"],
    "garden_plant": ["begonia", "marigold", "lavender", "rosemary", "hydrangea", "tulip", "crocus", "zinnia", "salvia", "cosmos"],
    "hardware_part": ["washer", "rivet", "gasket", "bracket", "flange", "dowel", "clamp", "hinge", "bolt", "cotter_pin"],
    "stationery": ["binder", "stapler", "compass", "protractor", "highlighter", "clip", "ledger", "ruler", "eraser", "stencil"],
    "sports_gear": ["shuttlecock", "kettlebell", "puck", "javelin", "hurdle", "mallet", "racket", "dumbbell", "discus", "paddle"],
    "hand_tool": ["chisel", "planer", "mallet", "caliper", "trowel", "hacksaw", "wrench", "pliers", "auger", "awl"],
}

M_SMALL_OBJECTS = [
    "notebook", "mug", "stapler", "flashlight", "hourglass", "dice", "figurine",
    "coaster", "keychain", "teacup", "candle", "envelope", "bookmark", "magnifying_glass",
    "paperweight", "thimble", "whistle", "compass", "bell", "pendant",
]

M_TABLE_DOMAINS = [
    {
        "title": "coastal research vessels",
        "entity": "vessel",
        "names": ["Albatross", "Borealis", "Cormorant", "Dolphin", "Endeavour", "Fulmar", "Gannet", "Halcyon", "Ibis", "Javelin"],
        "cat_col": "Hull",
        "cats": ["steel", "aluminum", "composite"],
        "num1_col": "Length(m)",
        "num1_key": "length",
        "num1_range": (18, 85),
        "num2_col": "Crew",
        "num2_key": "crew",
        "num2_range": (6, 42),
    },
    {
        "title": "mountain weather observatories",
        "entity": "observatory",
        "names": ["Aiguille", "Bergfried", "Colmar", "Diablerets", "Eiger", "Finsteraar", "Grimsel", "Hohen", "Jungfrau", "Kander"],
        "cat_col": "Power",
        "cats": ["solar", "wind", "hybrid"],
        "num1_col": "Altitude(m)",
        "num1_key": "altitude",
        "num1_range": (1600, 3900),
        "num2_col": "Sensors",
        "num2_key": "sensors",
        "num2_range": (8, 54),
    },
    {
        "title": "heritage railway locomotives",
        "entity": "locomotive",
        "names": ["Atlas", "Beacon", "Cyclone", "Defiance", "Express", "Falcon", "Goliath", "Hermes", "Invicta", "Jupiter"],
        "cat_col": "Fuel",
        "cats": ["coal", "diesel", "electric"],
        "num1_col": "Weight(t)",
        "num1_key": "weight",
        "num1_range": (45, 160),
        "num2_col": "Year",
        "num2_key": "year",
        "num2_range": (1910, 1985),
    },
    {
        "title": "botanical greenhouse beds",
        "entity": "bed",
        "names": ["Acacia", "Banyan", "Cypress", "Dracaena", "Eucalyptus", "Ficus", "Ginkgo", "Hornbeam", "Jacaranda", "Kauri"],
        "cat_col": "Climate",
        "cats": ["arid", "temperate", "tropical"],
        "num1_col": "Area(m2)",
        "num1_key": "area",
        "num1_range": (12, 95),
        "num2_col": "Species",
        "num2_key": "species",
        "num2_range": (5, 38),
    },
    {
        "title": "orbital nanosatellites",
        "entity": "satellite",
        "names": ["Aries-1", "Beryl-2", "Cetus-3", "Delph-4", "Eridan-5", "Fornax-6", "Grus-7", "Hydra-8", "Indus-9", "Lacerta-10"],
        "cat_col": "Band",
        "cats": ["S-band", "X-band", "Ka-band"],
        "num1_col": "Mass(kg)",
        "num1_key": "mass",
        "num1_range": (4, 48),
        "num2_col": "Orbit(km)",
        "num2_key": "orbit",
        "num2_range": (380, 920),
    },
]

M_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
M_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

M_ROLES = [
    "archivist", "botanist", "cartographer", "diver", "engraver", "falconer",
    "geologist", "herbalist", "illustrator", "jeweler", "kayaker", "linguist",
    "machinist", "navigator", "optician", "potter", "quilter", "roofer",
    "sculptor", "tailor", "upholsterer", "virologist", "weaver", "zoologist",
]

M_SLOTS_CONTEXT = [
    ("bookshelf", "book", "leftmost", "rightmost", "to the left of", "to the right of"),
    ("display ledge", "mineral specimen", "leftmost", "rightmost", "left of", "right of"),
    ("cargo train", "freight car", "front", "rear", "ahead of", "behind"),
    ("gallery corridor", "sculpture", "first", "last", "before", "after"),
    ("orchestra row", "musician", "leftmost", "rightmost", "to the left of", "to the right of"),
]

# ---------------------------------------------------------------------------
# Existing-batch dedup guard (ALL existing v1 + v2 batches, never touching them)
# ---------------------------------------------------------------------------

def build_existing_dedup_fps(exclude_path: str) -> tuple[set[str], dict]:
    """Build fingerprint + 8-gram shingle set across ALL existing v1 & v2 corpora."""
    excl = os.path.abspath(exclude_path)
    candidates = sorted(
        set(glob.glob(os.path.join(DATA_DIR, "*mode1*.jsonl")))
        | {
            os.path.join(DATA_DIR, "teacher_mode1_agy.jsonl"),
            os.path.join(DATA_DIR, "teacher_mode1_gemini.jsonl"),
            os.path.join(DATA_DIR, "teacher_mode1_gemini_b2.jsonl"),
            os.path.join(DATA_DIR, "teacher_mode1_v2.jsonl"),
            os.path.join(DATA_DIR, "teacher_mode1_v2_b2.jsonl"),
            os.path.join(DATA_DIR, "teacher_mode1_opus.jsonl"),
            os.path.join(DATA_DIR, "mode1_traces.jsonl"),
        }
    )
    fps: set[str] = set()
    per_file: dict[str, int] = {}
    total_q = 0
    for p in candidates:
        if not os.path.exists(p) or os.path.abspath(p) == excl:
            continue
        cnt = 0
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
# Shared utilities & exact verifiers
# ---------------------------------------------------------------------------

def _slot_rng(master_seed: int, task_type: str, local_idx: int, attempt: int) -> random.Random:
    h = hashlib.sha256(f"{master_seed}|{task_type}|{local_idx}|{attempt}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _make_item(
    question: str,
    cot: str,
    nl_answer: str,
    gold: str,
    q_format: str,
    is_mc: bool = False,
    mc_letters: list[str] | None = None,
) -> dict:
    return {
        "question": question,
        "cot": cot,
        "nl_answer": nl_answer,
        "gold": str(gold),
        "q_format": q_format,
        "is_mc": is_mc,
        "mc_letters": mc_letters,
    }


def _mc_format_tag(n_opts: int) -> str:
    return "mc_6_10" if n_opts >= 6 else "mc_4_5"


def _floor_log_exact(base: int, n: int) -> int:
    """Exact integer floor(log_base(n)) without floating-point inaccuracy."""
    assert base >= 2 and n >= 1
    k = 0
    p = 1
    while p * base <= n:
        p *= base
        k += 1
    return k


def _shoelace_area_twice(pts: list[tuple[int, int]]) -> int:
    """Exact 2 * area of a simple polygon given ordered integer vertices."""
    n = len(pts)
    s = 0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s)


def _rot90_cw(g: list[list[int]]) -> list[list[int]]:
    r, c = len(g), len(g[0])
    return [[g[r - 1 - i][j] for i in range(r)] for j in range(c)]


def _rot90_ccw(g: list[list[int]]) -> list[list[int]]:
    r, c = len(g), len(g[0])
    return [[g[i][c - 1 - j] for i in range(r)] for j in range(c)]


def _rot180(g: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in reversed(g)]


def _flip_h(g: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in g]


def _flip_v(g: list[list[int]]) -> list[list[int]]:
    return list(reversed([list(row) for row in g]))


def _transpose(g: list[list[int]]) -> list[list[int]]:
    r, c = len(g), len(g[0])
    return [[g[i][j] for i in range(r)] for j in range(c)]


def _recolor(g: list[list[int]], src: int, dst: int) -> list[list[int]]:
    return [[dst if v == src else v for v in row] for row in g]


def _connected_components(g: list[list[int]]) -> list[tuple[int, list[tuple[int, int]]]]:
    """4-connected non-zero components as list of (color, sorted cells)."""
    R, C = len(g), len(g[0])
    vis = [[False] * C for _ in range(R)]
    comps = []
    for r in range(R):
        for c in range(C):
            if g[r][c] != 0 and not vis[r][c]:
                col = g[r][c]
                q = deque([(r, c)])
                vis[r][c] = True
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < R and 0 <= nc < C and not vis[nr][nc] and g[nr][nc] == col:
                            vis[nr][nc] = True
                            q.append((nr, nc))
                comps.append((col, sorted(cells)))
    return comps


def _z3_equiv(a, b) -> bool:
    s = z3.Solver()
    s.add(a != b)
    return s.check() == z3.unsat


def _z3_entails(premises: list, conclusion) -> bool:
    s = z3.Solver()
    for p in premises:
        s.add(p)
    s.add(z3.Not(conclusion))
    return s.check() == z3.unsat


def _distinct_str_options(rng: random.Random, gold: str, distractors: list[str], total: int) -> tuple[list[str], str, list[str], str]:
    pool = []
    seen = {gold}
    for d in distractors:
        if d not in seen:
            seen.add(d)
            pool.append(d)
    if len(pool) < total - 1:
        return [], "", [], ""
    opts = [gold] + rng.sample(pool, total - 1)
    rng.shuffle(opts)
    block, letters = format_mc(rng, opts)
    letter = letters[opts.index(gold)]
    return opts, block, letters, letter


# ===========================================================================
# GROUP A: DEDUCTIVE / PROPOSITIONAL LOGIC (Types 1-6)
# ===========================================================================

# 1. syllogism_chains — Z3 verified via eval.symbolic
def gen_syllogism_chains(rng: random.Random) -> dict | None:
    chain_len = rng.randint(4, 6)  # nodes: 3..5 edges
    n_dist = rng.randint(2, 4)
    terms = fresh_nonsense_terms(rng, chain_len + n_dist + 2)
    main = terms[:chain_len]
    extra = terms[chain_len:]

    edges: list[tuple[str, str]] = [(main[i], main[i + 1]) for i in range(chain_len - 1)]
    # Add realistic distractor branches that do NOT create a shortcut to extra endpoints
    dist_edges: list[tuple[str, str]] = []
    for k in range(n_dist):
        if k % 2 == 0:
            dist_edges.append((extra[k], main[rng.randint(1, chain_len - 2)]))
        else:
            dist_edges.append((extra[k], extra[k + 1]))
    all_edges = edges + dist_edges
    rng.shuffle(all_edges)

    style = rng.choice(["every_is", "belong_to", "classified_as", "subtype_of"])
    def _sent(u: str, v: str) -> str:
        if style == "every_is":
            return f"Every {u} is a {v}."
        if style == "belong_to":
            return f"All {u}s belong to the {v} class."
        if style == "classified_as":
            return f"Any specimen identified as {u} is classified as {v}."
        return f"Each {u} is strictly a subtype of {v}."

    premise_text = " ".join(_sent(u, v) for u, v in all_edges)
    start, end_t = main[0], main[-1]

    # Z3 verify main chain
    if not entails(all_edges, (start, end_t)):
        return None
    gchain = gold_forward_chain(all_edges, start, end_t)
    if not gchain:
        return None
    ok_vc, _ = verify_symbolic_chain(all_edges, gchain, start, end_t)
    if not ok_vc:
        return None

    mode = rng.choices(["mc", "does_it_follow", "fill_blank"], weights=[45, 35, 20])[0]

    if mode == "mc":
        # Pick 5..7 distractors that are NOT entailed from start (or intermediate vs ultimate)
        n_opts = rng.choice([6, 7, 8])
        non_end = [x for x in extra if not entails(all_edges, (start, x))]
        # Also test "terminal / ultimate" vs non-entailed
        if len(non_end) < n_opts - 1:
            extra_more = fresh_nonsense_terms(rng, 8)
            non_end += [x for x in extra_more if x not in terms]
        opts, mc_blk, letters, letter = _distinct_str_options(rng, end_t, non_end, n_opts)
        if not opts:
            return None
        # Confirm unique entailed option in opts
        entailed_opts = [o for o in opts if entails(all_edges, (start, o))]
        if entailed_opts != [end_t]:
            return None

        q_tmpl = rng.choice([
            "{prem}\nBased solely on these taxonomy rules, every {s} is necessarily also which of the following?\n{mc}",
            "Consider the classification rules below:\n{prem}\nWhich category is guaranteed to include every {s}?\n{mc}",
            "{prem}\nFrom the rules above, every {s} must belong to which class?\n{mc}",
        ])
        q = q_tmpl.format(prem=premise_text, s=start, mc=mc_blk)
        chain_str = f" {t('impl')} ".join(main)
        elim_sample = [L for L, o in zip(letters, opts) if o != end_t][:2]
        cot = "\n".join([
            f"{t('given')} {t('forall')} x {t('sep')} {len(all_edges)} {t('impl')} rules {t('sep')} {t('query')} {start} {t('impl')} ?",
            f"{t('step')} {t('chain')} {chain_str} {t('end')}",
            f"{t('check')} {start} {t('entails')} {end_t} {t('sep')} {t('elim')} {','.join(elim_sample)} {t('nentails')}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        ans = f"Chaining the implications shows every {start} is a {end_t}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, _mc_format_tag(n_opts), is_mc=True, mc_letters=letters)

    if mode == "does_it_follow":
        is_valid = rng.choice([True, False])
        if is_valid:
            target = rng.choice(main[2:])
            if not entails(all_edges, (start, target)):
                return None
            sub_chain = gold_forward_chain(all_edges, start, target)
            if not sub_chain:
                return None
            nodes = [sub_chain[0][0]] + [v for _, v in sub_chain]
            chain_str = f" {t('impl')} ".join(nodes)
            cot = "\n".join([
                f"{t('given')} {t('forall')} x {t('sep')} {len(all_edges)} {t('impl')} rules {t('sep')} {t('query')} {start} {t('entails')} {target}",
                f"{t('step')} {t('chain')} {chain_str} {t('end')}",
                f"{t('check')} {start} {t('entails')} {target} {t('eq')} {t('true')}",
                f"{t('therefore')} {t('ans')} Yes {t('qed')}",
            ])
            gold = "Yes"
            ans = f"Following the implication chain from {start} reaches {target}, so it follows. Answer: Yes"
        else:
            # Either reversed direction or unreached branch
            if rng.random() < 0.5:
                q_s, q_t = end_t, start
            else:
                q_s, q_t = start, extra[0]
            if entails(all_edges, (q_s, q_t)):
                return None
            start, target = q_s, q_t
            reach_nodes = [start]
            cur = start
            seen_r = {cur}
            while True:
                nxts = [v for u, v in all_edges if u == cur and v not in seen_r]
                if not nxts:
                    break
                cur = nxts[0]
                seen_r.add(cur)
                reach_nodes.append(cur)
            chain_str = f" {t('impl')} ".join(reach_nodes) if len(reach_nodes) > 1 else f"{start} {t('impl')} {t('empty')}"
            cot = "\n".join([
                f"{t('given')} {t('forall')} x {t('sep')} {len(all_edges)} {t('impl')} rules {t('sep')} {t('query')} {start} {t('entails')} {target}",
                f"{t('step')} {t('chain')} {chain_str} {t('end')}",
                f"{t('check')} {target} {t('notin')} reach({start}) {t('impl')} {start} {t('nentails')} {target}",
                f"{t('therefore')} {t('ans')} No {t('qed')}",
            ])
            gold = "No"
            ans = f"No directed implication chain connects {start} to {target}, so it does not follow. Answer: No"

        q_tmpl = rng.choice([
            "{prem}\nDoes it logically follow that every {s} is a {t}? Answer Yes or No.",
            "Rules:\n{prem}\nQuestion: Does the conclusion 'every {s} belongs to {t}' necessarily follow? Respond Yes or No.",
            "{prem}\nCan we deduce that all {s}s are {t}s? Reply Yes or No.",
        ])
        q = q_tmpl.format(prem=premise_text, s=start, t=target)
        return _make_item(q, cot, ans, gold, "does_it_follow")

    # mode == "fill_blank"
    q_tmpl = rng.choice([
        "{prem}\nFill in the blank with the final terminal category reached from {s}: Every {s} is ultimately a ____.",
        "Given the hierarchy:\n{prem}\nComplete the deduction with the terminal class: {s} -> ... -> ____.",
    ])
    q = q_tmpl.format(prem=premise_text, s=start)
    chain_str = f" {t('impl')} ".join(main)
    cot = "\n".join([
        f"{t('given')} {t('forall')} x {t('sep')} {len(all_edges)} {t('impl')} rules {t('sep')} {t('find')} terminal({start})",
        f"{t('step')} {t('chain')} {chain_str} {t('end')}",
        f"{t('check')} out_deg({end_t}) {t('eq')} 0 {t('and')} {start} {t('entails')} {end_t}",
        f"{t('therefore')} {t('ans')} {end_t} {t('qed')}",
    ])
    ans = f"Tracing the chain to its terminal class yields {end_t}. Answer: {end_t}"
    return _make_item(q, cot, ans, end_t, "fill_in_blank")


# 2. formal_fallacies — Z3 FOL verified categorical syllogisms
def gen_formal_fallacies(rng: random.Random) -> dict | None:
    roles = rng.sample(M_ROLES, 4)
    A, B, C, D = roles[0], roles[1], roles[2], roles[3]
    person = rng.choice(M_PEOPLE)

    # Encode categorical forms in Z3 over uninterpreted sort U
    U = z3.DeclareSort("U")
    PA = z3.Function("PA", U, z3.BoolSort())
    PB = z3.Function("PB", U, z3.BoolSort())
    PC = z3.Function("PC", U, z3.BoolSort())
    PD = z3.Function("PD", U, z3.BoolSort())
    x = z3.Const("x", U)
    p = z3.Const("p", U)

    # All 10 classical valid/fallacy schemas
    schemas = [
        # Valid forms
        ("barbara", True,
         [z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.ForAll([x], z3.Implies(PB(x), PC(x)))],
         z3.ForAll([x], z3.Implies(PA(x), PC(x))),
         f"Every {A} is a {B}. Every {B} is a {C}.",
         f"every {A} is a {C}",
         f"{t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} ({B}(x) {t('impl')} {C}(x))",
         f"{A} {t('impl')} {B} {t('impl')} {C} {t('entails')} {t('forall')} x ({A}(x) {t('impl')} {C}(x))"),
        ("celarent", True,
         [z3.ForAll([x], z3.Implies(PB(x), z3.Not(PC(x)))), z3.ForAll([x], z3.Implies(PA(x), PB(x)))],
         z3.ForAll([x], z3.Implies(PA(x), z3.Not(PC(x)))),
         f"No {B} is a {C}. Every {A} is a {B}.",
         f"no {A} is a {C}",
         f"{t('forall')} x ({B}(x) {t('impl')} {t('not')} {C}(x)) {t('and')} ({A}(x) {t('impl')} {B}(x))",
         f"{A}(x) {t('impl')} {B}(x) {t('impl')} {t('not')} {C}(x) {t('entails')} {t('nexists')} x ({A}(x) {t('and')} {C}(x))"),
        ("darii", True,
         [z3.ForAll([x], z3.Implies(PB(x), PC(x))), z3.Exists([x], z3.And(PA(x), PB(x)))],
         z3.Exists([x], z3.And(PA(x), PC(x))),
         f"Every {B} is a {C}. At least one {A} is a {B}.",
         f"at least one {A} is a {C}",
         f"{t('forall')} x ({B}(x) {t('impl')} {C}(x)) {t('and')} {t('exists')} x ({A}(x) {t('and')} {B}(x))",
         f"{t('exists')} x ({A}(x) {t('and')} {B}(x)) {t('impl')} {C}(x) {t('entails')} {t('exists')} x ({A}(x) {t('and')} {C}(x))"),
        ("ferio", True,
         [z3.ForAll([x], z3.Implies(PB(x), z3.Not(PC(x)))), z3.Exists([x], z3.And(PA(x), PB(x)))],
         z3.Exists([x], z3.And(PA(x), z3.Not(PC(x)))),
         f"No {B} is a {C}. Some {A} is a {B}.",
         f"some {A} is not a {C}",
         f"{t('forall')} x ({B}(x) {t('impl')} {t('not')} {C}(x)) {t('and')} {t('exists')} x ({A}(x) {t('and')} {B}(x))",
         f"{t('exists')} x ({A}(x) {t('and')} {B}(x) {t('and')} {t('not')} {C}(x)) {t('entails')} {t('exists')} x ({A}(x) {t('and')} {t('not')} {C}(x))"),
        ("camestres", True,
         [z3.ForAll([x], z3.Implies(PC(x), PB(x))), z3.ForAll([x], z3.Implies(PA(x), z3.Not(PB(x))))],
         z3.ForAll([x], z3.Implies(PA(x), z3.Not(PC(x)))),
         f"All {C}s are {B}s. No {A} is a {B}.",
         f"no {A} is a {C}",
         f"{t('forall')} x ({C}(x) {t('impl')} {B}(x)) {t('and')} ({A}(x) {t('impl')} {t('not')} {B}(x))",
         f"{t('not')} {B}(x) {t('impl')} {t('not')} {C}(x) {t('entails')} {t('forall')} x ({A}(x) {t('impl')} {t('not')} {C}(x))"),
        ("modus_tollens_inst", True,
         [z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.Not(PB(p))],
         z3.Not(PA(p)),
         f"Every {A} is a {B}. {person} is not a {B}.",
         f"{person} is not a {A}",
         f"{t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {t('not')} {B}({person})",
         f"{t('assume')} {A}({person}) {t('impl')} {B}({person}) {t('contra')} {t('not')} {B}({person}) {t('entails')} {t('not')} {A}({person})"),
        # Classic formal fallacies (Invalid)
        ("affirm_consequent", False,
         [z3.ForAll([x], z3.Implies(PA(x), PB(x))), PB(p)],
         PA(p),
         f"Every {A} is a {B}. {person} is a {B}.",
         f"{person} is a {A}",
         f"{t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {B}({person})",
         f"model {B}({person}) {t('eq')} {t('true')} {t('and')} {A}({person}) {t('eq')} {t('false')} {t('nentails')} {A}({person})"),
        ("deny_antecedent", False,
         [z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.Not(PA(p))],
         z3.Not(PB(p)),
         f"Every {A} is a {B}. {person} is not a {A}.",
         f"{person} is not a {B}",
         f"{t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} {t('not')} {A}({person})",
         f"model {A}({person}) {t('eq')} {t('false')} {t('and')} {B}({person}) {t('eq')} {t('true')} {t('nentails')} {t('not')} {B}({person})"),
        ("undistributed_middle", False,
         [z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.ForAll([x], z3.Implies(PC(x), PB(x)))],
         z3.ForAll([x], z3.Implies(PA(x), PC(x))),
         f"Every {A} is a {B}. Every {C} is a {B}.",
         f"every {A} is a {C}",
         f"{t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} ({C}(x) {t('impl')} {B}(x))",
         f"model {A}(u) {t('and')} {B}(u) {t('and')} {t('not')} {C}(u) {t('nentails')} {t('forall')} x ({A}(x) {t('impl')} {C}(x))"),
        ("illicit_major", False,
         [z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.ForAll([x], z3.Implies(PC(x), z3.Not(PA(x))))],
         z3.ForAll([x], z3.Implies(PC(x), z3.Not(PB(x)))),
         f"Every {A} is a {B}. No {C} is a {A}.",
         f"no {C} is a {B}",
         f"{t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} ({C}(x) {t('impl')} {t('not')} {A}(x))",
         f"model {C}(u) {t('and')} {B}(u) {t('and')} {t('not')} {A}(u) {t('nentails')} {t('nexists')} x ({C}(x) {t('and')} {B}(x))"),
        ("existential_fallacy", False,
         [z3.ForAll([x], z3.Implies(PA(x), PB(x))), z3.ForAll([x], z3.Implies(PB(x), PC(x)))],
         z3.Exists([x], z3.And(PA(x), PC(x))),
         f"All {A}s are {B}s. All {B}s are {C}s.",
         f"there exists at least one {A} who is a {C}",
         f"{t('forall')} x ({A}(x) {t('impl')} {B}(x)) {t('and')} ({B}(x) {t('impl')} {C}(x))",
         f"model {A} {t('eq')} {t('empty')} {t('satisf')} prem {t('nentails')} {t('exists')} x ({A}(x) {t('and')} {C}(x))"),
        ("some_transitivity_fallacy", False,
         [z3.Exists([x], z3.And(PA(x), PB(x))), z3.Exists([x], z3.And(PB(x), PC(x)))],
         z3.Exists([x], z3.And(PA(x), PC(x))),
         f"Some {A} is a {B}. Some {B} is a {C}.",
         f"some {A} is a {C}",
         f"{t('exists')} x ({A}(x) {t('and')} {B}(x)) {t('and')} {t('exists')} y ({B}(y) {t('and')} {C}(y))",
         f"model u {t('neq')} v {t('satisf')} prem {t('and')} {t('nexists')} x ({A}(x) {t('and')} {C}(x)) {t('nentails')}"),
    ]

    # Pick balanced valid vs invalid
    want_valid = rng.choice([True, False])
    cands = [sc for sc in schemas if sc[1] == want_valid]
    name, expected_valid, prems, concl, prem_nl, concl_nl, sym_prem, sym_step = rng.choice(cands)

    # Optionally add an irrelevant distractor premise (doesn't affect validity)
    dist_nl = ""
    if rng.random() < 0.45:
        prems_z3 = prems + [z3.ForAll([x], z3.Implies(PD(x), PB(x)))]
        dist_nl = f" Furthermore, every {D} is a {B}."
    else:
        prems_z3 = list(prems)

    # Independent Z3 entailment check!
    actual_valid = _z3_entails(prems_z3, concl)
    if actual_valid != expected_valid:
        return None

    use_mc = rng.random() < 0.28 and actual_valid
    if use_mc:
        # 4-option MC: pick the ONLY entailed conclusion
        wrong_concls = [
            (z3.ForAll([x], z3.Implies(PC(x), PA(x))), f"Every {C} is a {A}."),
            (z3.Exists([x], z3.And(PD(x), PC(x))), f"Some {D} is a {C}."),
            (z3.ForAll([x], z3.Implies(PB(x), PA(x))), f"Every {B} is a {A}."),
            (z3.ForAll([x], z3.Implies(PC(x), z3.Not(PB(x)))), f"No {C} is a {B}."),
            (z3.Exists([x], z3.And(PA(x), z3.Not(PB(x)))), f"Some {A} is not a {B}."),
        ]
        good_wrongs = [txt for zf, txt in wrong_concls if not _z3_entails(prems_z3, zf)]
        gold_txt = concl_nl[0].upper() + concl_nl[1:] + "."
        opts, mc_blk, letters, letter = _distinct_str_options(rng, gold_txt, good_wrongs, 4)
        if not opts:
            return None
        q = (
            f"Assume the following statements are true: {prem_nl}{dist_nl}\n"
            f"Which conclusion is deductively valid without any extra assumptions?\n{mc_blk}"
        )
        elims = [L for L in letters if L != letter]
        cot = "\n".join([
            f"{t('given')} {t('pred')} {sym_prem}",
            f"{t('step')} {sym_step}",
            f"{t('check')} {t('elim')} {','.join(elims)} {t('nentails')} {t('sep')} {letter} {t('entails')}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        ans = f"Only option ({letter}) is deductively entailed by the premises. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)

    label_pair = rng.choice([("Valid", "Invalid"), ("Yes", "No")])
    gold = label_pair[0] if actual_valid else label_pair[1]
    if label_pair == ("Valid", "Invalid"):
        q = rng.choice([
            f"Evaluate the deductive validity of this argument: {prem_nl}{dist_nl} Therefore, {concl_nl}. Is the argument Valid or Invalid?",
            f"Premises: {prem_nl}{dist_nl}\nClaimed conclusion: {concl_nl}.\nClassify the argument as Valid or Invalid.",
        ])
    else:
        q = rng.choice([
            f"Premises: {prem_nl}{dist_nl}\nDoes it deductively follow that {concl_nl}? Answer Yes or No.",
            f"Suppose {prem_nl}{dist_nl} Must it be true that {concl_nl}? Reply Yes or No.",
        ])
    verdict_tok = t("entails") if actual_valid else t("nentails")
    cot = "\n".join([
        f"{t('given')} {t('pred')} {t('var')} x {t('sep')} {sym_prem}",
        f"{t('step')} {sym_step}",
        f"{t('check')} prem {verdict_tok} concl {t('eq')} {t('true') if actual_valid else t('false')}",
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    ans = (
        f"The conclusion follows deductively from the premises. Answer: {gold}"
        if actual_valid
        else f"A countermodel satisfies all premises while falsifying the conclusion. Answer: {gold}"
    )
    return _make_item(q, cot, ans, gold, "does_it_follow")


# 3. boolean_expressions — Z3 verified nested boolean AST
def _eval_bool_ast(node, env: dict[str, bool]) -> tuple[bool, object]:
    """Evaluate boolean AST in Python AND build Z3 BoolRef simultaneously."""
    kind = node[0]
    if kind == "lit":
        v = node[1]
        return v, z3.BoolVal(v)
    if kind == "var":
        v = env[node[1]]
        return v, z3.BoolVal(v)
    if kind == "not":
        pv, zv = _eval_bool_ast(node[1], env)
        return (not pv), z3.Not(zv)
    pv1, zv1 = _eval_bool_ast(node[1], env)
    pv2, zv2 = _eval_bool_ast(node[2], env)
    if kind == "and":
        return (pv1 and pv2), z3.And(zv1, zv2)
    if kind == "or":
        return (pv1 or pv2), z3.Or(zv1, zv2)
    if kind == "xor":
        return (pv1 != pv2), z3.Xor(zv1, zv2)
    if kind == "nand":
        return (not (pv1 and pv2)), z3.Not(z3.And(zv1, zv2))
    if kind == "nor":
        return (not (pv1 or pv2)), z3.Not(z3.Or(zv1, zv2))
    if kind == "iff":
        return (pv1 == pv2), (zv1 == zv2)
    raise ValueError(kind)


def _fmt_bool_nl(node) -> str:
    k = node[0]
    if k == "lit":
        return "True" if node[1] else "False"
    if k == "var":
        return node[1]
    if k == "not":
        return f"(not {_fmt_bool_nl(node[1])})"
    op_map = {"and": "and", "or": "or", "xor": "XOR", "nand": "NAND", "nor": "NOR", "iff": "IFF"}
    return f"({_fmt_bool_nl(node[1])} {op_map[k]} {_fmt_bool_nl(node[2])})"


def _fmt_bool_sym(node) -> str:
    k = node[0]
    if k == "lit":
        return t("true") if node[1] else t("false")
    if k == "var":
        return node[1]
    if k == "not":
        return f"{t('not')} {t('open')} {_fmt_bool_sym(node[1])} {t('close')}"
    return f"{t('open')} {_fmt_bool_sym(node[1])} {t(k)} {_fmt_bool_sym(node[2])} {t('close')}"


def gen_boolean_expressions(rng: random.Random) -> dict | None:
    ops_all = ["and", "or", "xor", "nand", "nor", "iff"]
    mode = rng.choices(["direct_eval", "named_flags", "solve_missing"], weights=[45, 35, 20])[0]

    def _rand_leaf(use_vars: bool, vnames: list[str]):
        if use_vars:
            return ("var", rng.choice(vnames))
        return ("lit", rng.choice([True, False]))

    def _rand_sub(use_vars: bool, vnames: list[str]):
        op = rng.choice(ops_all)
        a = _rand_leaf(use_vars, vnames)
        b = _rand_leaf(use_vars, vnames)
        if rng.random() < 0.4:
            a = ("not", a)
        if rng.random() < 0.35:
            b = ("not", b)
        return (op, a, b)

    if mode == "solve_missing":
        vnames = ["p", "q", "x"]
        env_t = {"p": rng.choice([True, False]), "q": rng.choice([True, False]), "x": True}
        env_f = dict(env_t, x=False)
        op1 = rng.choice(["xor", "and", "or", "iff"])
        op2 = rng.choice(["xor", "iff", "nand", "nor"])
        left = (op1, ("var", "p"), ("var", "x"))
        right = ("not", ("var", "q")) if rng.random() < 0.5 else ("var", "q")
        expr = (op2, left, right)
        vt, zt = _eval_bool_ast(expr, env_t)
        vf, zf = _eval_bool_ast(expr, env_f)
        if vt == vf:
            return None
        target_val = rng.choice([True, False])
        gold_b = True if vt == target_val else False
        # Z3 confirm
        s = z3.Solver()
        zx = z3.Bool("x")
        def _to_z3(nd):
            k = nd[0]
            if k == "var":
                return zx if nd[1] == "x" else z3.BoolVal(env_t[nd[1]])
            if k == "not":
                return z3.Not(_to_z3(nd[1]))
            l, r = _to_z3(nd[1]), _to_z3(nd[2])
            return {"and": z3.And(l, r), "or": z3.Or(l, r), "xor": z3.Xor(l, r),
                    "nand": z3.Not(z3.And(l, r)), "nor": z3.Not(z3.Or(l, r)), "iff": l == r}[k]
        s.add(_to_z3(expr) == z3.BoolVal(target_val))
        if s.check() != z3.sat:
            return None
        m = s.model()
        if bool(m.evaluate(zx, model_completion=True)) != gold_b:
            return None
        # Ensure unique
        s.add(zx != z3.BoolVal(gold_b))
        if s.check() != z3.unsat:
            return None

        gold = "True" if gold_b else "False"
        q = (
            f"Given boolean flags p = {env_t['p']} and q = {env_t['q']}, fill in the blank so that "
            f"{_fmt_bool_nl(expr)} evaluates to {target_val}: x = ____."
        )
        cot = "\n".join([
            f"{t('given')} {t('bool')} p {t('assign')} {t('true') if env_t['p'] else t('false')} {t('sep')} q {t('assign')} {t('true') if env_t['q'] else t('false')} {t('sep')} goal {t('eq')} {t('true') if target_val else t('false')}",
            f"{t('step')} {t('case')} x {t('eq')} {t('true')} {t('impl')} expr {t('eq')} {t('true') if vt else t('false')}",
            f"{t('step')} {t('case')} x {t('eq')} {t('false')} {t('impl')} expr {t('eq')} {t('true') if vf else t('false')}",
            f"{t('check')} x {t('eq')} {t('true') if gold_b else t('false')} {t('satisf')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        ans = f"Testing both truth assignments shows x must be {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "fill_in_blank")

    use_vars = (mode == "named_flags")
    vnames = ["a", "b", "c", "d"]
    env = {v: rng.choice([True, False]) for v in vnames}
    left = _rand_sub(use_vars, vnames)
    right = _rand_sub(use_vars, vnames)
    top_op = rng.choice(ops_all)
    expr = (top_op, left, right)
    if rng.random() < 0.35:
        expr = ("not", expr)

    py_val, z3_val = _eval_bool_ast(expr, env)
    if not _z3_equiv(z3_val, z3.BoolVal(py_val)):
        return None
    lv, _ = _eval_bool_ast(left, env)
    rv, _ = _eval_bool_ast(right, env)
    inner_val, _ = _eval_bool_ast((top_op, left, right), env)

    gold = "True" if py_val else "False"
    expr_nl = _fmt_bool_nl(expr)
    if use_vars:
        assign_str = ", ".join(f"{k} = {env[k]}" for k in vnames)
        q = rng.choice([
            f"With boolean switches set to {assign_str}, evaluate the logic gate expression {expr_nl}. Respond True or False.",
            f"Suppose feature flags have values {assign_str}. Does {expr_nl} evaluate to True or False?",
        ])
        given_line = f"{t('given')} {t('bool')} " + f" {t('sep')} ".join(
            f"{k} {t('assign')} {t('true') if env[k] else t('false')}" for k in vnames
        )
    else:
        q = rng.choice([
            f"Evaluate the following nested boolean expression and give its truth value (True or False): {expr_nl}",
            f"Simplify this propositional formula to True or False: {expr_nl}",
            f"What is the boolean result (True or False) of {expr_nl}?",
        ])
        given_line = f"{t('given')} {t('bool')} expr {t('assign')} {_fmt_bool_sym(expr)}"

    steps = [
        given_line,
        f"{t('step')} L {t('assign')} {_fmt_bool_sym(left)} {t('eq')} {t('true') if lv else t('false')}",
        f"{t('step')} R {t('assign')} {_fmt_bool_sym(right)} {t('eq')} {t('true') if rv else t('false')}",
        f"{t('step')} M {t('assign')} {t('true') if lv else t('false')} {t(top_op)} {t('true') if rv else t('false')} {t('eq')} {t('true') if inner_val else t('false')}",
    ]
    if expr[0] == "not":
        steps.append(f"{t('step')} out {t('assign')} {t('not')} {t('true') if inner_val else t('false')} {t('eq')} {t('true') if py_val else t('false')}")
    steps.append(f"{t('check')} val {t('eq')} {t('true') if py_val else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}")
    cot = "\n".join(steps)
    ans = f"Evaluating the sub-expressions step by step gives {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold, "true_false_yes_no")


# 4. web_of_lies — Z3 verified truth/lie chains
def gen_web_of_lies(rng: random.Random) -> dict | None:
    n = rng.randint(5, 7)
    people = rng.sample(M_PEOPLE, n)
    first_truth = rng.choice([True, False])
    # Each speaker i (1..n-1) states either "person_{i-1} tells the truth" or "person_{i-1} lies"
    claims = [rng.choice([True, False]) for _ in range(n - 1)]

    # Z3 solve uniquely
    s = z3.Solver()
    zvars = [z3.Bool(f"t_{i}") for i in range(n)]
    s.add(zvars[0] == z3.BoolVal(first_truth))
    for i in range(1, n):
        if claims[i - 1]:
            s.add(zvars[i] == zvars[i - 1])
        else:
            s.add(zvars[i] == z3.Not(zvars[i - 1]))
    if s.check() != z3.sat:
        return None
    m = s.model()
    truths = [bool(m.evaluate(zvars[i])) for i in range(n)]
    # Verify uniqueness
    s.add(z3.Or([zvars[i] != z3.BoolVal(truths[i]) for i in range(n)]))
    if s.check() != z3.unsat:
        return None

    context = rng.choice(["witness", "relay", "scout"])
    sents = []
    if context == "witness":
        sents.append(f"{people[0]} {'tells the truth' if first_truth else 'is lying'}.")
        for i in range(1, n):
            if claims[i - 1]:
                sents.append(rng.choice([
                    f"{people[i]} testifies that {people[i-1]} tells the truth.",
                    f"{people[i]} asserts that {people[i-1]} is truthful.",
                ]))
            else:
                sents.append(rng.choice([
                    f"{people[i]} claims that {people[i-1]} is lying.",
                    f"{people[i]} insists that {people[i-1]} tells a lie.",
                ]))
    elif context == "relay":
        sents.append(f"Sensor node {people[0]} reports an {'accurate' if first_truth else 'inverted'} signal.")
        for i in range(1, n):
            if claims[i - 1]:
                sents.append(f"Node {people[i]} logs that {people[i-1]} is accurate.")
            else:
                sents.append(f"Node {people[i]} flags {people[i-1]} as inverted.")
    else:
        sents.append(f"In a guild inquiry, {people[0]} {'always speaks truthfully' if first_truth else 'always lies'}.")
        for i in range(1, n):
            if claims[i - 1]:
                sents.append(f"{people[i]} says {people[i-1]} speaks truthfully.")
            else:
                sents.append(f"{people[i]} declares {people[i-1]} is a liar.")

    story = " ".join(sents)
    mode = rng.choices(["yes_no", "how_many", "mc"], weights=[50, 30, 20])[0]

    step_lines = [
        f"{t('given')} {t('fact')} {people[0]} {t('eq')} {t('true') if truths[0] else t('false')} {t('sep')} {t('chain')} {n} nodes"
    ]
    for i in range(1, n):
        rel_expr = f"{people[i-1]}" if claims[i - 1] else f"{t('not')} {people[i-1]}"
        step_lines.append(
            f"{t('step')} {people[i]} {t('iff')} {rel_expr} {t('eq')} {t('true') if truths[i] else t('false')}"
        )

    if mode == "yes_no":
        target_idx = n - 1
        gold = "Yes" if truths[target_idx] else "No"
        q = (
            f"{story} "
            f"{'Does ' + people[target_idx] + ' tell the truth?' if context != 'relay' else 'Is sensor node ' + people[target_idx] + ' accurate?'} "
            f"Answer Yes or No."
        )
        step_lines.append(f"{t('end')} {t('check')} {people[target_idx]} {t('eq')} {t('true') if truths[target_idx] else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}")
        ans = f"Propagating the truth/lie chain shows {people[target_idx]} is {'truthful' if truths[target_idx] else 'lying'}. Answer: {gold}"
        return _make_item(q, "\n".join(step_lines), ans, gold, "true_false_yes_no")

    if mode == "how_many":
        t_cnt = sum(truths)
        q = (
            f"{story} "
            f"{'How many of these speakers tell the truth?' if context != 'relay' else 'How many sensor nodes report an accurate signal?'}"
        )
        t_names = [people[i] for i in range(n) if truths[i]]
        step_lines.append(
            f"{t('end')} {t('step')} {t('filter')} {t('true')} {t('eq')} {t_names} {t('sep')} {t('card')} {t('eq')} {t_cnt} {t('therefore')} {t('ans')} {t_cnt} {t('qed')}"
        )
        ans = f"Exactly {t_cnt} of the {n} speakers are truthful. Answer: {t_cnt}"
        return _make_item(q, "\n".join(step_lines), ans, str(t_cnt), "how_many")

    # mode == "mc": unique truthful or unique liar if count == 1 or n-1, else ask for (speaker_a, speaker_b)
    if sum(truths) == 1:
        ask_t = True
        target = people[truths.index(True)]
    elif sum(truths) == n - 1:
        ask_t = False
        target = people[truths.index(False)]
    else:
        return None
    opts, mc_blk, letters, letter = _distinct_str_options(rng, target, [p for p in people if p != target], min(5, n))
    if not opts:
        return None
    q = f"{story}\nWhich person is the ONLY {'truth-teller' if ask_t else 'liar'} in the group?\n{mc_blk}"
    step_lines.append(
        f"{t('end')} {t('filter')} {t('true') if ask_t else t('false')} {t('eq')} [{target}] {t('therefore')} {t('ans')} {letter} {t('qed')}"
    )
    ans = f"Only {target} is {'truthful' if ask_t else 'lying'}. Answer: ({letter})"
    return _make_item(q, "\n".join(step_lines), ans, letter, _mc_format_tag(len(opts)), is_mc=True, mc_letters=letters)


# 5. propositional_satisfiability — Z3 SAT/UNSAT/TAUTO & model counting
def gen_propositional_satisfiability(rng: random.Random) -> dict | None:
    sub = rng.choices(["sat_vs_contra", "count_models", "unique_model_mc", "tautology_check"], weights=[35, 30, 20, 15])[0]
    vnames = ["P", "Q", "R"]
    P, Q, R = z3.Bools("P Q R")
    zmap = {"P": P, "Q": Q, "R": R}

    def _lit_z3(v: str, pos: bool):
        return zmap[v] if pos else z3.Not(zmap[v])

    def _lit_nl(v: str, pos: bool) -> str:
        return v if pos else f"not {v}"

    def _lit_sym(v: str, pos: bool) -> str:
        return v if pos else f"{t('not')} {v}"

    def _all_models(z_clauses: list) -> list[tuple[bool, bool, bool]]:
        sols = []
        for pv, qv, rv in itertools.product([False, True], repeat=3):
            s = z3.Solver()
            s.add(*z_clauses, P == pv, Q == qv, R == rv)
            if s.check() == z3.sat:
                sols.append((pv, qv, rv))
        return sols

    if sub == "tautology_check":
        is_taut = rng.choice([True, False])
        if is_taut:
            kind = rng.choice(["peirce", "contrap_law", "demorgan", "excluded_mid"])
            if kind == "peirce":
                zf = z3.Implies(z3.Implies(z3.Implies(P, Q), P), P)
                nl = "(((P -> Q) -> P) -> P)"
                sym = f"{t('open')} {t('open')} P {t('impl')} Q {t('close')} {t('impl')} P {t('close')} {t('impl')} P"
            elif kind == "contrap_law":
                zf = z3.Implies(z3.Implies(P, Q), z3.Implies(z3.Not(Q), z3.Not(P)))
                nl = "((P -> Q) -> ((not Q) -> (not P)))"
                sym = f"{t('open')} P {t('impl')} Q {t('close')} {t('impl')} {t('open')} {t('not')} Q {t('impl')} {t('not')} P {t('close')}"
            elif kind == "demorgan":
                zf = z3.Not(z3.And(P, Q)) == z3.Or(z3.Not(P), z3.Not(Q))
                nl = "(not (P and Q)) <-> ((not P) or (not Q))"
                sym = f"{t('not')} {t('open')} P {t('and')} Q {t('close')} {t('iff')} {t('open')} {t('not')} P {t('or')} {t('not')} Q {t('close')}"
            else:
                zf = z3.Or(z3.Implies(P, Q), z3.Implies(Q, P))
                nl = "((P -> Q) or (Q -> P))"
                sym = f"{t('open')} P {t('impl')} Q {t('close')} {t('or')} {t('open')} Q {t('impl')} P {t('close')}"
        else:
            kind = rng.choice(["converse", "or_to_and", "broken_trans"])
            if kind == "converse":
                zf = z3.Implies(z3.Implies(P, Q), z3.Implies(Q, P))
                nl = "((P -> Q) -> (Q -> P))"
                sym = f"{t('open')} P {t('impl')} Q {t('close')} {t('impl')} {t('open')} Q {t('impl')} P {t('close')}"
            elif kind == "or_to_and":
                zf = z3.Implies(z3.Or(P, Q), z3.And(P, Q))
                nl = "((P or Q) -> (P and Q))"
                sym = f"{t('open')} P {t('or')} Q {t('close')} {t('impl')} {t('open')} P {t('and')} Q {t('close')}"
            else:
                zf = z3.Implies(z3.And(z3.Implies(P, Q), z3.Implies(R, Q)), z3.Implies(P, R))
                nl = "(((P -> Q) and (R -> Q)) -> (P -> R))"
                sym = f"{t('open')} P {t('impl')} Q {t('and')} R {t('impl')} Q {t('close')} {t('impl')} {t('open')} P {t('impl')} R {t('close')}"
        s = z3.Solver()
        s.add(z3.Not(zf))
        actual_taut = (s.check() == z3.unsat)
        if actual_taut != is_taut:
            return None
        gold = "Tautology" if actual_taut else "Contingent"
        q = f"Determine whether the propositional formula {nl} is a Tautology (true under all assignments) or Contingent (false under at least one assignment)."
        if actual_taut:
            cot = "\n".join([
                f"{t('given')} {t('bool')} F {t('assign')} {sym}",
                f"{t('step')} {t('assume')} {t('not')} F {t('sep')} {t('split')} cases P,Q {t('in')} {{{t('true')}, {t('false')}}}",
                f"{t('check')} {t('nexists')} model {t('not')} F {t('impl')} F {t('eq')} {t('tauto')}",
                f"{t('therefore')} {t('ans')} Tautology {t('qed')}",
            ])
            ans = f"Every truth assignment satisfies {nl}, so it is a tautology. Answer: Tautology"
        else:
            m = s.model()
            pv = bool(m.evaluate(P, model_completion=True))
            qv = bool(m.evaluate(Q, model_completion=True))
            rv = bool(m.evaluate(R, model_completion=True))
            cot = "\n".join([
                f"{t('given')} {t('bool')} F {t('assign')} {sym}",
                f"{t('step')} {t('case')} P {t('eq')} {t('true') if pv else t('false')} {t('sep')} Q {t('eq')} {t('true') if qv else t('false')} {t('sep')} R {t('eq')} {t('true') if rv else t('false')}",
                f"{t('check')} F {t('eq')} {t('false')} {t('impl')} {t('not')} {t('tauto')}",
                f"{t('therefore')} {t('ans')} Contingent {t('qed')}",
            ])
            ans = f"The assignment P={pv}, Q={qv}, R={rv} falsifies the formula, so it is contingent. Answer: Contingent"
        return _make_item(q, cot, ans, gold, "true_false_yes_no")

    # Build 4-5 clauses over P, Q, R
    if sub == "sat_vs_contra":
        want_sat = rng.choice([True, False])
        clauses = []
        z_clauses = []
        nl_clauses = []
        sym_clauses = []
        if not want_sat:
            # Build an unsatisfiable 4-clause Horn/2-SAT contradiction over P, Q, R
            p_pos = rng.choice([True, False])
            q_pos = rng.choice([True, False])
            r_pos = rng.choice([True, False])
            # (P), (P -> Q), (Q -> R), (not R) with randomized polarities
            raw = [
                (_lit_z3("P", p_pos), _lit_nl("P", p_pos), _lit_sym("P", p_pos)),
                (z3.Implies(_lit_z3("P", p_pos), _lit_z3("Q", q_pos)),
                 f"({_lit_nl('P', p_pos)} -> {_lit_nl('Q', q_pos)})",
                 f"{t('open')} {_lit_sym('P', p_pos)} {t('impl')} {_lit_sym('Q', q_pos)} {t('close')}"),
                (z3.Implies(_lit_z3("Q", q_pos), _lit_z3("R", r_pos)),
                 f"({_lit_nl('Q', q_pos)} -> {_lit_nl('R', r_pos)})",
                 f"{t('open')} {_lit_sym('Q', q_pos)} {t('impl')} {_lit_sym('R', r_pos)} {t('close')}"),
                (_lit_z3("R", not r_pos), _lit_nl("R", not r_pos), _lit_sym("R", not r_pos)),
            ]
            rng.shuffle(raw)
            for zc, nc, sc in raw:
                z_clauses.append(zc)
                nl_clauses.append(nc)
                sym_clauses.append(sc)
        else:
            # Generate 4 random 2-literal clauses and verify SAT
            for _ in range(4):
                v1, v2 = rng.sample(vnames, 2)
                b1, b2 = rng.choice([True, False]), rng.choice([True, False])
                z_clauses.append(z3.Or(_lit_z3(v1, b1), _lit_z3(v2, b2)))
                nl_clauses.append(f"({_lit_nl(v1, b1)} or {_lit_nl(v2, b2)})")
                sym_clauses.append(f"{t('open')} {_lit_sym(v1, b1)} {t('or')} {_lit_sym(v2, b2)} {t('close')}")

        s = z3.Solver()
        s.add(*z_clauses)
        is_sat = (s.check() == z3.sat)
        if is_sat != want_sat:
            return None
        gold = "Satisfiable" if is_sat else "Contradiction"
        q = (
            f"Consider the boolean constraints over P, Q, R: {'; '.join(nl_clauses)}. "
            f"Is this system Satisfiable or a Contradiction?"
        )
        if is_sat:
            m = s.model()
            pv = bool(m.evaluate(P, model_completion=True))
            qv = bool(m.evaluate(Q, model_completion=True))
            rv = bool(m.evaluate(R, model_completion=True))
            cot = "\n".join([
                f"{t('given')} {t('bool')} " + f" {t('and')} ".join(sym_clauses),
                f"{t('step')} {t('exists')} P {t('assign')} {t('true') if pv else t('false')} {t('sep')} Q {t('assign')} {t('true') if qv else t('false')} {t('sep')} R {t('assign')} {t('true') if rv else t('false')}",
                f"{t('check')} all_clauses {t('eq')} {t('true')} {t('impl')} {t('satisf')}",
                f"{t('therefore')} {t('ans')} Satisfiable {t('qed')}",
            ])
            ans = f"The assignment P={pv}, Q={qv}, R={rv} satisfies every constraint. Answer: Satisfiable"
        else:
            cot = "\n".join([
                f"{t('given')} {t('bool')} " + f" {t('and')} ".join(sym_clauses),
                f"{t('step')} {t('chain')} P {t('impl')} Q {t('impl')} R {t('end')} {t('contra')} clause_R",
                f"{t('check')} {t('nexists')} model {t('satisf')} {t('impl')} {t('contra')}",
                f"{t('therefore')} {t('ans')} Contradiction {t('qed')}",
            ])
            ans = f"The constraints force both a literal and its negation, yielding a contradiction. Answer: Contradiction"
        return _make_item(q, cot, ans, gold, "true_false_yes_no")

    # count_models or unique_model_mc
    z_clauses, nl_clauses, sym_clauses = [], [], []
    n_cl = 3 if sub == "count_models" else 4
    for _ in range(n_cl):
        v1, v2 = rng.sample(vnames, 2)
        b1, b2 = rng.choice([True, False]), rng.choice([True, False])
        if rng.random() < 0.5:
            z_clauses.append(z3.Or(_lit_z3(v1, b1), _lit_z3(v2, b2)))
            nl_clauses.append(f"({_lit_nl(v1, b1)} or {_lit_nl(v2, b2)})")
            sym_clauses.append(f"{t('open')} {_lit_sym(v1, b1)} {t('or')} {_lit_sym(v2, b2)} {t('close')}")
        else:
            z_clauses.append(z3.Implies(_lit_z3(v1, b1), _lit_z3(v2, b2)))
            nl_clauses.append(f"({_lit_nl(v1, b1)} -> {_lit_nl(v2, b2)})")
            sym_clauses.append(f"{t('open')} {_lit_sym(v1, b1)} {t('impl')} {_lit_sym(v2, b2)} {t('close')}")

    sols = _all_models(z_clauses)
    if sub == "count_models":
        if not (1 <= len(sols) <= 6):
            return None
        q = (
            f"Over boolean variables P, Q, R, how many truth assignments (out of 8) satisfy all constraints: "
            f"{'; '.join(nl_clauses)}?"
        )
        fmt_sols = ["(" + ",".join("T" if b else "F" for b in st) + ")" for st in sols]
        cot = "\n".join([
            f"{t('given')} {t('bool')} P,Q,R {t('sep')} " + f" {t('and')} ".join(sym_clauses),
            f"{t('step')} {t('split')} 8 assignments {t('filter')} {t('satisf')} {t('eq')} [{', '.join(fmt_sols)}]",
            f"{t('check')} {t('card')} models {t('eq')} {len(sols)} {t('therefore')} {t('ans')} {len(sols)} {t('qed')}",
        ])
        ans = f"Checking all 8 truth assignments leaves {len(sols)} satisfying models. Answer: {len(sols)}"
        return _make_item(q, cot, ans, str(len(sols)), "how_many")

    # unique_model_mc: require exact 1 model
    if len(sols) != 1:
        return None
    sol = sols[0]
    def _fmt_m(tup):
        return f"P={tup[0]}, Q={tup[1]}, R={tup[2]}"
    gold_s = _fmt_m(sol)
    other_ms = [_fmt_m(tup) for tup in itertools.product([False, True], repeat=3) if tup != sol]
    n_opts = rng.choice([4, 6])
    opts, mc_blk, letters, letter = _distinct_str_options(rng, gold_s, other_ms, n_opts)
    if not opts:
        return None
    q = f"Which truth assignment for (P, Q, R) is the UNIQUE solution satisfying: {'; '.join(nl_clauses)}?\n{mc_blk}"
    elims = [L for L in letters if L != letter][:3]
    cot = "\n".join([
        f"{t('given')} {t('bool')} " + f" {t('and')} ".join(sym_clauses),
        f"{t('step')} {t('case')} {gold_s} {t('satisf')} all {t('sep')} {t('elim')} {','.join(elims)} {t('contra')}",
        f"{t('check')} {t('card')} models {t('eq')} 1 {t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    ans = f"Only {gold_s} satisfies all constraints simultaneously. Answer: ({letter})"
    return _make_item(q, cot, ans, letter, _mc_format_tag(n_opts), is_mc=True, mc_letters=letters)


# 6. contrapositive — Z3 verified contrapositive vs converse/inverse
def gen_contrapositive(rng: random.Random) -> dict | None:
    scenarios = [
        ("the pressure valve opens", "the coolant pump runs", "the backup alarm sounds"),
        ("the server passes audit", "the release tag is signed", "deployment proceeds"),
        ("the tide exceeds 3 meters", "the harbor gate locks", "ferry boarding halts"),
        ("the kiln reaches 900 C", "the glaze vitrifies", "the batch clears inspection"),
        ("the battery drops below 15%", "low-power mode engages", "telemetry switches to hourly"),
        ("a parcel weighs over 20 kg", "freight routing applies", "a surcharge is added"),
        ("frost is forecast overnight", "the orchard heaters activate", "diesel reserves drop"),
        ("the quorum reaches seven", "the charter vote opens", "minutes are archived"),
    ]
    A_txt, B_txt, C_txt = rng.choice(scenarios)
    P, Q, R = z3.Bools("P Q R")
    sub = rng.choices(["single_mc", "chain_contrap", "compound_and"], weights=[45, 30, 25])[0]

    if sub == "single_mc":
        neg_a = rng.choice([True, False])
        neg_b = rng.choice([True, False])
        zA = z3.Not(P) if neg_a else P
        zB = z3.Not(Q) if neg_b else Q
        rule_z = z3.Implies(zA, zB)

        def _phrase(txt: str, negated: bool) -> str:
            return f"NOT({txt})" if negated else txt

        rule_nl = f"If {_phrase(A_txt, neg_a)}, then {_phrase(B_txt, neg_b)}."
        contrap_z = z3.Implies(z3.Not(zB), z3.Not(zA))
        converse_z = z3.Implies(zB, zA)
        inverse_z = z3.Implies(z3.Not(zA), z3.Not(zB))
        wrong1_z = z3.Implies(zA, z3.Not(zB))
        wrong2_z = z3.And(zA, z3.Not(zB))

        if not _z3_equiv(rule_z, contrap_z):
            return None
        cands = [
            (contrap_z, f"If {_phrase(B_txt, not neg_b)}, then {_phrase(A_txt, not neg_a)}."),
            (converse_z, f"If {_phrase(B_txt, neg_b)}, then {_phrase(A_txt, neg_a)}."),
            (inverse_z, f"If {_phrase(A_txt, not neg_a)}, then {_phrase(B_txt, not neg_b)}."),
            (wrong1_z, f"If {_phrase(A_txt, neg_a)}, then {_phrase(B_txt, not neg_b)}."),
            (wrong2_z, f"Both {_phrase(A_txt, neg_a)} and {_phrase(B_txt, not neg_b)}."),
        ]
        # Verify ONLY cands[0] is logically equivalent!
        if any(_z3_equiv(rule_z, cz) for cz, _ in cands[1:]):
            return None
        opts, mc_blk, letters, letter = _distinct_str_options(rng, cands[0][1], [c[1] for c in cands[1:]], 4)
        if not opts:
            return None
        city_tag = rng.choice(M_CITIES)
        q = f"At {city_tag} facility, rule #{rng.randint(100,999)} states: {rule_nl}\nWhich statement is its valid contrapositive equivalent?\n{mc_blk}"
        sA = f"{t('not')} P" if neg_a else "P"
        sB = f"{t('not')} Q" if neg_b else "Q"
        snA = "P" if neg_a else f"{t('not')} P"
        snB = "Q" if neg_b else f"{t('not')} Q"
        elims = [L for L in letters if L != letter]
        cot = "\n".join([
            f"{t('given')} {t('impl')} {t('open')} {sA} {t('impl')} {sB} {t('close')}",
            f"{t('step')} {t('goal')} {t('show')} contrapositive {t('iff')} {t('open')} {snB} {t('impl')} {snA} {t('close')}",
            f"{t('check')} {letter} {t('entails')} {t('sep')} {t('elim')} {','.join(elims)} {t('nentails')}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        ans = f"Negating and reversing both sides gives option ({letter}). Answer: ({letter})"
        return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)

    if sub == "chain_contrap":
        rule_z = z3.And(z3.Implies(P, Q), z3.Implies(Q, R))
        valid_test = rng.choice([True, False])
        if valid_test:
            query_z = z3.Implies(z3.Not(R), z3.Not(P))
            query_nl = f"whenever NOT({C_txt}), then NOT({A_txt})"
        else:
            query_z = rng.choice([
                z3.Implies(R, P),
                z3.Implies(z3.Not(P), z3.Not(R)),
            ])
            query_nl = (
                f"whenever {C_txt}, then {A_txt}"
                if _z3_equiv(query_z, z3.Implies(R, P))
                else f"whenever NOT({A_txt}), then NOT({C_txt})"
            )
        ent = _z3_entails([rule_z], query_z)
        if ent != valid_test:
            return None
        gold = "Yes" if ent else "No"
        city_tag = rng.choice(M_CITIES)
        q = (
            f"In {city_tag} SOP #{rng.randint(100,999)}: Whenever {A_txt}, {B_txt}. Whenever {B_txt}, {C_txt}. "
            f"Does it deductively follow that {query_nl}? Answer Yes or No."
        )
        if ent:
            cot = "\n".join([
                f"{t('given')} P {t('impl')} Q {t('and')} Q {t('impl')} R",
                f"{t('step')} {t('chain')} P {t('impl')} Q {t('impl')} R {t('end')} {t('impl')} {t('open')} P {t('impl')} R {t('close')}",
                f"{t('step')} {t('assume')} {t('not')} R {t('impl')} {t('not')} Q {t('impl')} {t('not')} P",
                f"{t('check')} prem {t('entails')} {t('open')} {t('not')} R {t('impl')} {t('not')} P {t('close')} {t('therefore')} {t('ans')} Yes {t('qed')}",
            ])
            ans = f"By transitivity and contraposition, not {C_txt} implies not {A_txt}. Answer: Yes"
        else:
            cot = "\n".join([
                f"{t('given')} P {t('impl')} Q {t('and')} Q {t('impl')} R",
                f"{t('step')} {t('chain')} P {t('impl')} Q {t('impl')} R {t('end')} {t('sep')} {t('case')} P {t('eq')} {t('false')} {t('sep')} R {t('eq')} {t('true')}",
                f"{t('check')} prem {t('nentails')} query {t('therefore')} {t('ans')} No {t('qed')}",
            ])
            ans = f"That statement commits a converse or inverse fallacy and is not entailed. Answer: No"
        return _make_item(q, cot, ans, gold, "does_it_follow")

    # compound_and: (P and Q) -> R  <=>  not R -> (not P or not Q)
    rule_z = z3.Implies(z3.And(P, Q), R)
    gold_z = z3.Implies(z3.Not(R), z3.Or(z3.Not(P), z3.Not(Q)))
    bad1_z = z3.Implies(z3.Not(R), z3.And(z3.Not(P), z3.Not(Q)))
    bad2_z = z3.Implies(R, z3.And(P, Q))
    bad3_z = z3.Implies(z3.Or(z3.Not(P), z3.Not(Q)), z3.Not(R))
    if not _z3_equiv(rule_z, gold_z) or any(_z3_entails([rule_z], bz) for bz in (bad1_z, bad2_z, bad3_z)):
        return None
    gold_txt = f"If NOT({C_txt}), then either NOT({A_txt}) or NOT({B_txt})."
    wrongs = [
        f"If NOT({C_txt}), then BOTH NOT({A_txt}) and NOT({B_txt}).",
        f"If {C_txt}, then both {A_txt} and {B_txt}.",
        f"If either NOT({A_txt}) or NOT({B_txt}), then NOT({C_txt}).",
    ]
    opts, mc_blk, letters, letter = _distinct_str_options(rng, gold_txt, wrongs, 4)
    if not opts:
        return None
    q = f"In {rng.choice(M_CITIES)} safety law #{rng.randint(100,999)}: If BOTH {A_txt} and {B_txt}, then {C_txt}.\nWhich contrapositive statement is guaranteed by this law?\n{mc_blk}"
    elims = [L for L in letters if L != letter]
    cot = "\n".join([
        f"{t('given')} {t('open')} P {t('and')} Q {t('close')} {t('impl')} R",
        f"{t('step')} contrap {t('iff')} {t('not')} R {t('impl')} {t('not')} {t('open')} P {t('and')} Q {t('close')}",
        f"{t('step')} DeMorgan {t('impl')} {t('not')} R {t('impl')} {t('open')} {t('not')} P {t('or')} {t('not')} Q {t('close')}",
        f"{t('check')} {letter} {t('entails')} {t('sep')} {t('elim')} {','.join(elims)} {t('nentails')} {t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    ans = f"Applying contraposition and De Morgan's law yields option ({letter}). Answer: ({letter})"
    return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)


# ===========================================================================
# GROUP B: ORDERING / RANKING / SCHEDULING (Types 7-9)
# ===========================================================================

# 7. logical_deduction — CSP + Z3 forced rank verified
def gen_logical_deduction(rng: random.Random) -> dict | None:
    n = rng.choice([5, 6, 7])
    ctx_loc, ctx_noun, first_w, last_w, before_w, after_w = rng.choice(M_SLOTS_CONTEXT)
    entities = rng.sample(M_WORDS, n) if ctx_noun != "musician" else rng.sample(M_PEOPLE, n)
    order = entities[:]
    rng.shuffle(order)  # order[0] = slot 1 (leftmost/front)

    constraints: list[tuple] = []
    clues_nl: list[str] = []
    sym_clues: list[str] = []

    # Build a rich set of ordering constraints that forces a unique permutation
    anchor_idx = rng.choice([0, n - 1])
    if anchor_idx == 0:
        constraints.append(("first", order[0]))
        clues_nl.append(f"{order[0]} is in the {first_w} slot (position 1).")
    else:
        constraints.append(("last", order[-1]))
        clues_nl.append(f"{order[-1]} is in the {last_w} slot (position {n}).")
    sym_clues.append(f"{t('pos')} {order[anchor_idx]} {t('eq')} {anchor_idx + 1}")

    # Pick adjacent pairs and relative pairs covering all items
    for i in range(n - 1):
        r = rng.random()
        a, b = order[i], order[i + 1]
        if r < 0.45:
            constraints.append(("adj", a, b))
            clues_nl.append(f"{a} is immediately {before_w} {b}.")
            sym_clues.append(f"{t('next')} {t('pos')} {a} {t('eq')} {t('pos')} {b}")
        else:
            constraints.append(("gt", a, b))
            clues_nl.append(
                f"{a} is somewhere {before_w} {b}." if rng.random() < 0.5 else f"{b} is somewhere {after_w} {a}."
            )
            sym_clues.append(f"{t('pos')} {a} {t('lt')} {t('pos')} {b}")

    # Add 1 gap or negative clue for extra reasoning texture
    if n >= 5:
        neg_i = rng.randint(1, n - 2)
        constraints.append(("not_end", order[neg_i]))
        clues_nl.append(f"{order[neg_i]} is at neither extreme end.")
        sym_clues.append(f"{t('pos')} {order[neg_i]} {t('notin')} {{1,{n}}}")

    # Independent CSP solver: must yield unique total order == order
    sols = _solve_ordering_csp(entities, constraints)
    if len(sols) != 1 or list(sols[0]) != order:
        return None

    q_slot = rng.randint(1, n)  # 1-based
    target = order[q_slot - 1]
    # Independent Z3 check for forced rank
    z3_vars = {it: z3.Int(f"p_{idx}") for idx, it in enumerate(entities)}
    z3_cs = [z3.Distinct(*z3_vars.values())]
    for it in entities:
        z3_cs.append(z3.And(z3_vars[it] >= 0, z3_vars[it] < n))
    for c in constraints:
        if c[0] == "gt":
            z3_cs.append(z3_vars[c[1]] < z3_vars[c[2]])
        elif c[0] == "adj":
            z3_cs.append(z3_vars[c[1]] + 1 == z3_vars[c[2]])
        elif c[0] == "first":
            z3_cs.append(z3_vars[c[1]] == 0)
        elif c[0] == "last":
            z3_cs.append(z3_vars[c[1]] == n - 1)
        elif c[0] == "not_end":
            z3_cs.append(z3.And(z3_vars[c[1]] != 0, z3_vars[c[1]] != n - 1))
    if not _z3_verify_forced_rank(entities, z3_cs, z3_vars, order):
        return None

    rng.shuffle(clues_nl)
    intro = (
        f"Along a {ctx_loc}, {n} {ctx_noun}s ({', '.join(entities)}) occupy numbered positions 1 ({first_w}) through {n} ({last_w}). "
        + " ".join(clues_nl)
    )
    order_sym = f" {t('lt')} ".join(order)
    mode = rng.choices(["which_pos", "mc", "ranking_out", "fill_blank"], weights=[35, 35, 15, 15])[0]

    if mode == "which_pos":
        if rng.random() < 0.5:
            # Ask which entity is at position q_slot
            q = f"{intro} Which {ctx_noun} is in the {ordinal(q_slot)} position from the {first_w} end?"
            cot = "\n".join([
                f"{t('given')} {n} slots {t('rel')} " + f" {t('sep')} ".join(sym_clues[:4]),
                f"{t('step')} unique order {t('satisf')} {order_sym}",
                f"{t('step')} {t('index')} order {q_slot} {t('eq')} {target} {t('check')} {t('true')}",
                f"{t('therefore')} {t('ans')} {target} {t('qed')}",
            ])
            ans = f"The unique left-to-right order puts {target} in position {q_slot}. Answer: {target}"
            return _make_item(q, cot, ans, target, "which_position_rank")
        else:
            # Ask what ordinal number (1..n) entity target occupies
            q = f"{intro} What position number (1 = {first_w}, {n} = {last_w}) does {target} occupy?"
            cot = "\n".join([
                f"{t('given')} {n} slots {t('rel')} " + f" {t('sep')} ".join(sym_clues[:4]),
                f"{t('step')} unique order {t('satisf')} {order_sym}",
                f"{t('step')} {t('pos')} {target} {t('eq')} {q_slot} {t('check')} {t('true')}",
                f"{t('therefore')} {t('ans')} {q_slot} {t('qed')}",
            ])
            ans = f"In the unique ordering ({', '.join(order)}), {target} is at position {q_slot}. Answer: {q_slot}"
            return _make_item(q, cot, ans, str(q_slot), "which_position_rank")

    if mode == "mc":
        opts, mc_blk, letters, letter = _distinct_str_options(rng, target, [e for e in entities if e != target], n)
        if not opts:
            return None
        elims = [L for L in letters if L != letter][:2]
        q = f"{intro}\nWhich {ctx_noun} sits in position {q_slot} ({ordinal(q_slot)} from the {first_w} end)?\n{mc_blk}"
        cot = "\n".join([
            f"{t('given')} {n} slots {t('rel')} " + f" {t('sep')} ".join(sym_clues[:4]),
            f"{t('step')} order {t('satisf')} {order_sym}",
            f"{t('step')} {t('index')} order {q_slot} {t('eq')} {target} {t('sep')} {t('elim')} {','.join(elims)}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        ans = f"Position {q_slot} holds {target}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, _mc_format_tag(n), is_mc=True, mc_letters=letters)

    if mode == "ranking_out":
        gold = ", ".join(order)
        q = f"{intro} List all {n} {ctx_noun}s in order from position 1 ({first_w}) to position {n} ({last_w}), separated by commas."
        cot = "\n".join([
            f"{t('given')} {n} slots {t('rel')} " + f" {t('sep')} ".join(sym_clues[:4]),
            f"{t('step')} solve {t('satisf')} {order_sym}",
            f"{t('check')} all_clues {t('eq')} {t('true')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        ans = f"From position 1 to {n}, the order is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "ranking_output")

    # fill_blank
    q = f"{intro} Fill in the blank: The {ctx_noun} in position {q_slot} is ____."
    cot = "\n".join([
        f"{t('given')} {n} slots {t('rel')} " + f" {t('sep')} ".join(sym_clues[:4]),
        f"{t('step')} order {t('satisf')} {order_sym}",
        f"{t('step')} {t('index')} order {q_slot} {t('eq')} {target} {t('therefore')} {t('ans')} {target} {t('qed')}",
    ])
    ans = f"Position {q_slot} is occupied by {target}. Answer: {target}"
    return _make_item(q, cot, ans, target, "fill_in_blank")


# 8. comparison_ranking — superlatives, second-X, median, numeric+relational clues
def gen_comparison_ranking(rng: random.Random) -> dict | None:
    worlds = [
        ("package", "mass", "kg", "heavier than", "lighter than", "heaviest", "lightest", M_WORDS),
        ("river", "length", "km", "longer than", "shorter than", "longest", "shortest", M_CITIES),
        ("battery", "capacity", "Wh", "higher capacity than", "lower capacity than", "largest-capacity", "smallest-capacity", M_WORDS),
        ("tower", "height", "m", "taller than", "shorter than", "tallest", "shortest", M_CITIES),
        ("turbine", "output", "kW", "more powerful than", "less powerful than", "most powerful", "least powerful", M_WORDS),
    ]
    noun, attr_name, unit_s, gt_w, lt_w, max_w, min_w, pool = rng.choice(worlds)
    n = rng.choice([5, 7])  # odd so median is always unique!
    items = rng.sample(pool, n)
    vals = sorted(rng.sample(range(15, 180), n))
    # Map items to distinct values in shuffled order
    perm = items[:]
    rng.shuffle(perm)
    val_map = {perm[i]: vals[i] for i in range(n)}
    srt = sorted(items, key=lambda x: val_map[x])  # ascending

    # Give base numeric value for one item and chained arithmetic offsets so EVERY value is uniquely deducible!
    clues_nl = []
    sym_steps = []
    anchor = rng.randint(0, n - 1)
    clues_nl.append(f"{srt[anchor]} has a {attr_name} of {val_map[srt[anchor]]} {unit_s}.")
    sym_steps.append(f"{t('attr')} {srt[anchor]} {t('assign')} {val_map[srt[anchor]]} {t('unit')} {unit_s}")
    for i in range(anchor + 1, n):
        diff = val_map[srt[i]] - val_map[srt[i - 1]]
        clues_nl.append(f"{srt[i]} is {diff} {unit_s} {gt_w} {srt[i - 1]}.")
        sym_steps.append(f"{srt[i]} {t('assign')} {srt[i-1]} {t('add')} {diff} {t('eq')} {val_map[srt[i]]}")
    for i in range(anchor - 1, -1, -1):
        diff = val_map[srt[i + 1]] - val_map[srt[i]]
        clues_nl.append(f"{srt[i]} is {diff} {unit_s} {lt_w} {srt[i + 1]}.")
        sym_steps.append(f"{srt[i]} {t('assign')} {srt[i+1]} {t('sub')} {diff} {t('eq')} {val_map[srt[i]]}")

    rng.shuffle(clues_nl)
    # Verify exact sort and uniqueness
    if len(set(val_map.values())) != n:
        return None

    query_kind = rng.choice(["second_max", "second_min", "median_item", "range_diff", "full_rank"])
    base_q = f"Engineers compared {n} {noun}s ({', '.join(items)}): " + " ".join(clues_nl)
    sort_sym = f" {t('lt')} ".join(f"{k}:{val_map[k]}" for k in srt)

    if query_kind == "range_diff":
        diff_val = val_map[srt[-1]] - val_map[srt[0]]
        q = f"{base_q} What is the difference (in {unit_s}) between the {max_w} and the {min_w} {noun}?"
        cot = "\n".join([
            f"{t('given')} {n} {noun}s {t('sep')} {sym_steps[0]}",
            f"{t('step')} " + f" {t('sep')} ".join(sym_steps[1:4]),
            f"{t('step')} {t('sort')} {t('attr')} {attr_name} {t('eq')} [{sort_sym}]",
            f"{t('step')} {t('max')} {t('sub')} {t('min')} {t('eq')} {val_map[srt[-1]]} {t('sub')} {val_map[srt[0]]} {t('eq')} {diff_val} {t('therefore')} {t('ans')} {diff_val} {t('qed')}",
        ])
        ans = f"The {max_w} ({val_map[srt[-1]]}) minus the {min_w} ({val_map[srt[0]]}) is {diff_val} {unit_s}. Answer: {diff_val}"
        return _make_item(q, cot, ans, str(diff_val), "open_numeric")

    if query_kind == "full_rank":
        gold = ", ".join(srt)
        q = f"{base_q} Rank all {n} {noun}s from {min_w} to {max_w}, separated by commas."
        cot = "\n".join([
            f"{t('given')} {n} {noun}s {t('sep')} {sym_steps[0]}",
            f"{t('step')} " + f" {t('sep')} ".join(sym_steps[1:4]),
            f"{t('step')} {t('sort')} asc {t('eq')} [{sort_sym}]",
            f"{t('check')} {t('card')} {t('eq')} {n} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        ans = f"Sorting by {attr_name} ascending yields {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "ranking_output")

    idx_map = {"second_min": (1, f"second-{min_w}"), "second_max": (n - 2, f"second-{max_w}"), "median_item": (n // 2, f"median {attr_name}")}
    t_idx, q_label = idx_map[query_kind]
    target = srt[t_idx]

    if rng.random() < 0.55:
        opts, mc_blk, letters, letter = _distinct_str_options(rng, target, [x for x in items if x != target], n)
        if not opts:
            return None
        elims = [L for L in letters if L != letter][:2]
        q = f"{base_q}\nWhich {noun} has the {q_label}?\n{mc_blk}"
        cot = "\n".join([
            f"{t('given')} {n} {noun}s {t('sep')} {sym_steps[0]}",
            f"{t('step')} " + f" {t('sep')} ".join(sym_steps[1:4]),
            f"{t('step')} {t('sort')} {t('attr')} {attr_name} {t('eq')} [{sort_sym}]",
            f"{t('step')} {t('index')} srt {t_idx} {t('eq')} {target} {t('sep')} {t('elim')} {','.join(elims)} {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        ans = f"In sorted order, {target} ({val_map[target]} {unit_s}) is the {q_label}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, _mc_format_tag(n), is_mc=True, mc_letters=letters)

    q = f"{base_q} Which {noun} is the {q_label}?"
    cot = "\n".join([
        f"{t('given')} {n} {noun}s {t('sep')} {sym_steps[0]}",
        f"{t('step')} " + f" {t('sep')} ".join(sym_steps[1:4]),
        f"{t('step')} {t('sort')} {t('attr')} {attr_name} {t('eq')} [{sort_sym}]",
        f"{t('step')} {t('index')} srt {t_idx} {t('eq')} {target} {t('therefore')} {t('ans')} {target} {t('qed')}",
    ])
    ans = f"Sorting all {n} {noun}s identifies {target} as the {q_label}. Answer: {target}"
    return _make_item(q, cot, ans, target, "which_position_rank")


# 9. scheduling — free-slot finding, constrained slot CSP, conflict error detection
def gen_scheduling(rng: random.Random) -> dict | None:
    sub = rng.choices(["free_slot_mc", "slot_assign_csp", "conflict_detect", "free_minutes"], weights=[35, 30, 20, 15])[0]
    person = rng.choice(M_PEOPLE)

    if sub in ("free_slot_mc", "free_minutes"):
        # Partition [08:00, 18:00] (480..1080) into 30-min blocks
        day_s, day_e = 8 * 60, 18 * 60
        # Place 4 non-overlapping busy blocks leaving 1 or 2 clean free gaps
        pts = sorted(rng.sample(range(day_s + 60, day_e - 60, 30), 4))
        # Busy intervals: [day_s, pts[0]], [pts[1], pts[2]], [pts[3], day_e] -> gaps: [pts[0], pts[1]] and [pts[2], pts[3]]
        g1 = pts[1] - pts[0]
        g2 = pts[3] - pts[2]
        if g1 < 30 or g2 < 30 or g1 == g2:
            return None
        busy = [(day_s, pts[0]), (pts[1], pts[2]), (pts[3], day_e)]
        free = [(pts[0], pts[1]), (pts[2], pts[3])]
        ev_names = rng.sample(["standup", "lab test", "client call", "code review", "seminar", "audit", "briefing"], 3)
        busy_nl = "; ".join(f"{nm} from {_fmt_time_hm(a)} to {_fmt_time_hm(b)}" for nm, (a, b) in zip(ev_names, busy))
        busy_sym = " ".join(f"[{_fmt_time_hm(a)},{_fmt_time_hm(b)}]" for a, b in busy)

        if sub == "free_minutes":
            total_free = g1 + g2
            # Verify minute-by-minute
            busy_mins = set()
            for a, b in busy:
                busy_mins.update(range(a, b))
            exact_free = len(set(range(day_s, day_e)) - busy_mins)
            if exact_free != total_free:
                return None
            q = (
                f"{person}'s studio shift spans 08:00 to 18:00. Booked sessions are: {busy_nl}. "
                f"How many total minutes remain unbooked during the shift?"
            )
            cot = "\n".join([
                f"{t('given')} {t('interval')} W {t('assign')} [08:00,18:00] {t('sep')} {t('unit')} min",
                f"{t('step')} busy {t('assign')} {t('union')} {busy_sym}",
                f"{t('step')} free {t('assign')} W {t('diff')} busy {t('eq')} [{_fmt_time_hm(free[0][0])},{_fmt_time_hm(free[0][1])}] {t('union')} [{_fmt_time_hm(free[1][0])},{_fmt_time_hm(free[1][1])}]",
                f"{t('step')} dur {t('assign')} {g1} {t('add')} {g2} {t('eq')} {total_free} {t('unit')} min {t('therefore')} {t('ans')} {total_free} {t('qed')}",
            ])
            ans = f"The two free intervals total {g1} + {g2} = {total_free} minutes. Answer: {total_free}"
            return _make_item(q, cot, ans, str(total_free), "how_many")

        # free_slot_mc: ask for the ONLY free window of duration max(g1, g2)
        win_len = max(g1, g2)
        best_gap = free[0] if g1 > g2 else free[1]
        gold_str = f"{_fmt_time_hm(best_gap[0])} to {_fmt_time_hm(best_gap[1])}"
        # Build 4-5 overlapping distractors
        dists = []
        for a, b in busy:
            if b - a >= win_len:
                dists.append(f"{_fmt_time_hm(a)} to {_fmt_time_hm(a + win_len)}")
            if a - 30 >= day_s and a - 30 + win_len <= day_e:
                dists.append(f"{_fmt_time_hm(a - 30)} to {_fmt_time_hm(a - 30 + win_len)}")
        for s_t in range(day_s, day_e - win_len + 1, 30):
            cand = (s_t, s_t + win_len)
            # overlaps busy?
            if any(max(cand[0], ba) < min(cand[1], bb) for ba, bb in busy):
                dists.append(f"{_fmt_time_hm(cand[0])} to {_fmt_time_hm(cand[1])}")
        n_opts = rng.choice([4, 5, 6])
        opts, mc_blk, letters, letter = _distinct_str_options(rng, gold_str, dists, n_opts)
        if not opts:
            return None
        elims = [L for L in letters if L != letter][:3]
        q = (
            f"{person} works from 08:00 to 18:00 with these scheduled blocks: {busy_nl}. "
            f"Which {win_len}-minute time window is completely free?\n{mc_blk}"
        )
        cot = "\n".join([
            f"{t('given')} {t('interval')} W {t('assign')} [08:00,18:00] {t('sep')} need {win_len} {t('unit')} min",
            f"{t('step')} busy {t('assign')} {t('union')} {busy_sym}",
            f"{t('step')} free {t('assign')} W {t('diff')} busy {t('eq')} {t('compl')} busy",
            f"{t('step')} {t('elim')} {','.join(elims)} {t('check')} [{_fmt_time_hm(best_gap[0])},{_fmt_time_hm(best_gap[1])}] {t('inter')} busy {t('eq')} {t('empty')}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        ans = f"Only {gold_str} has zero overlap with busy blocks and spans {win_len} minutes. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, _mc_format_tag(n_opts), is_mc=True, mc_letters=letters)

    if sub == "conflict_detect":
        # 4 booked intervals; half have an exact overlap error, half are conflict-free
        has_conflict = rng.choice([True, False])
        evs = rng.sample(["Telemetry", "Calibration", "Sync", "Inspection", "Maintenance", "Backup"], 4)
        if not has_conflict:
            cuts = sorted(rng.sample(range(9 * 60, 17 * 60, 30), 5))
            ivs = [(cuts[0], cuts[1]), (cuts[1], cuts[2]), (cuts[2], cuts[3]), (cuts[3], cuts[4])]
        else:
            t0 = rng.choice([9 * 60, 10 * 60, 11 * 60])
            ivs = [(t0, t0 + 90), (t0 + 60, t0 + 150), (t0 + 180, t0 + 240), (t0 + 270, t0 + 330)]
        pairs = list(zip(evs, ivs))
        rng.shuffle(pairs)
        # Exact overlap check
        overlaps = []
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                n1, (a1, b1) = pairs[i]
                n2, (a2, b2) = pairs[j]
                if max(a1, a2) < min(b1, b2):
                    overlaps.append((n1, n2, max(a1, a2), min(b1, b2)))
        if bool(overlaps) != has_conflict:
            return None
        sched_nl = "; ".join(f"{nm} ({_fmt_time_hm(a)}-{_fmt_time_hm(b)})" for nm, (a, b) in pairs)
        gold = "Yes" if has_conflict else "No"
        q = (
            f"A single test chamber received four reservation requests for tomorrow: {sched_nl}. "
            f"Do any two reservations overlap (creating a scheduling conflict)? Answer Yes or No."
        )
        if has_conflict:
            n1, n2, oa, ob = overlaps[0]
            cot = "\n".join([
                f"{t('given')} 4 {t('interval')} requests {t('sep')} {t('time')} {t('unit')} min",
                f"{t('step')} {t('check')} {n1} {t('inter')} {n2} {t('eq')} [{_fmt_time_hm(oa)},{_fmt_time_hm(ob)}] {t('neq')} {t('empty')}",
                f"{t('step')} {t('error')} conflict {t('eq')} {t('true')} {t('therefore')} {t('ans')} Yes {t('qed')}",
            ])
            ans = f"{n1} and {n2} overlap from {_fmt_time_hm(oa)} to {_fmt_time_hm(ob)}, causing a conflict. Answer: Yes"
        else:
            srt_p = sorted(pairs, key=lambda x: x[1][0])
            chk = f" {t('leq')} ".join(_fmt_time_hm(b) for _, (_, b) in srt_p[:-1])
            cot = "\n".join([
                f"{t('given')} 4 {t('interval')} requests {t('sep')} {t('time')} {t('unit')} min",
                f"{t('step')} {t('sort')} by start {t('sep')} end_times {chk}",
                f"{t('check')} pairwise {t('inter')} {t('eq')} {t('empty')} {t('sep')} {t('error')} {t('eq')} {t('false')}",
                f"{t('therefore')} {t('ans')} No {t('qed')}",
            ])
            ans = f"All four intervals are pairwise disjoint with no overlapping minutes. Answer: No"
        return _make_item(q, cot, ans, gold, "true_false_yes_no")

    # slot_assign_csp: assign 4 talks to slots 1..4 (09:00, 10:00, 11:00, 12:00) with unique CSP solution
    talks = rng.sample(["Robotics", "Optics", "Acoustics", "Thermal", "Cryogenics", "Photonics"], 4)
    slots = ["09:00", "10:00", "11:00", "12:00"]
    perm = talks[:]
    rng.shuffle(perm)  # perm[i] assigned to slots[i]
    # Constraints: perm[0] before perm[1], perm[1] immediately before perm[2], perm[3] != 09:00, perm[0] != 10:00, etc.
    t0, t1, t2, t3 = perm[0], perm[1], perm[2], perm[3]
    def _pred(assign: dict[str, int]) -> bool:
        return (
            assign[t0] < assign[t1]
            and assign[t2] == assign[t1] + 1
            and assign[t3] > assign[t2]
            and assign[t0] != 1
        )
    all_sols = []
    for p in itertools.permutations(talks):
        amap = {p[i]: i for i in range(4)}
        if _pred(amap):
            all_sols.append(p)
    if len(all_sols) != 1 or list(all_sols[0]) != perm:
        return None
    q_idx = rng.randint(0, 3)
    target_talk = perm[q_idx]
    q = (
        f"Four lab talks ({', '.join(talks)}) must be assigned to four 1-hour slots: 09:00, 10:00, 11:00, and 12:00. "
        f"{t0} is earlier than {t1}. {t2} immediately follows {t1}. {t3} is scheduled after {t2}. "
        f"{t0} cannot take the 10:00 slot. Which time slot is assigned to {target_talk}?"
    )
    cot = "\n".join([
        f"{t('given')} {t('time')} slots [09:00,10:00,11:00,12:00] {t('sep')} {t('assign')} 4 talks",
        f"{t('step')} {t0} {t('lt')} {t1} {t('and')} {t2} {t('eq')} {t('next')} {t1} {t('and')} {t2} {t('lt')} {t3}",
        f"{t('step')} unique {t('satisf')} {t0}:09:00 {t('sep')} {t1}:10:00 {t('sep')} {t2}:11:00 {t('sep')} {t3}:12:00",
        f"{t('check')} {t('assign')} {target_talk} {t('eq')} {slots[q_idx]} {t('therefore')} {t('ans')} {slots[q_idx]} {t('qed')}",
    ])
    ans = f"The unique valid schedule assigns {target_talk} to {slots[q_idx]}. Answer: {slots[q_idx]}"
    return _make_item(q, cot, ans, slots[q_idx], "which_position_rank")


# ===========================================================================
# GROUP C: QUANTITATIVE ARITHMETIC (Types 10-14)
# ===========================================================================

# 10. multistep_arithmetic — 4-6 step nested arithmetic (add/sub/mul/div/neg/abs/floor/branch/merge)
def gen_multistep_arithmetic(rng: random.Random) -> dict | None:
    sub = rng.choices(["nested_signed_abs", "two_branch_ledger", "five_step_cascade"], weights=[40, 35, 25])[0]

    if sub == "nested_signed_abs":
        a = rng.randint(6, 24)
        b = rng.randint(4, 18)
        c = rng.randint(7, 25)
        d = rng.randint(5, 19)
        f_div = rng.choice([3, 4, 5, 6, 8])
        q_mult = rng.randint(4, 18)
        e = f_div * q_mult
        g = rng.randint(9, 45)

        ab = a * b
        cd = c * d
        diff = ab - cd
        abs_diff = abs(diff)
        quot = e // f_div
        neg_g = -g
        res = abs_diff + quot - neg_g  # subtracting (-g) adds g
        # SymPy cross-check
        sp_res = int(sp.Abs(sp.Integer(a) * b - sp.Integer(c) * d) + sp.Rational(e, f_div) - (-sp.Integer(g)))
        if sp_res != res:
            return None

        expr_str = f"|{a} * {b} - {c} * {d}| + ({e} / {f_div}) - (-{g})"
        cot = "\n".join([
            f"{t('given')} {t('int')} expr {t('assign')} {t('abs')} ({a}*{b}-{c}*{d}) {t('add')} ({e}/{f_div}) {t('sub')} ({t('neg')} {g})",
            f"{t('step')} {t('let')} p1 {t('assign')} {a} {t('mul')} {b} {t('eq')} {ab} {t('sep')} p2 {t('assign')} {c} {t('mul')} {d} {t('eq')} {cd}",
            f"{t('step')} d {t('assign')} {ab} {t('sub')} {cd} {t('eq')} {diff} {t('sep')} ad {t('assign')} {t('abs')} {diff} {t('eq')} {abs_diff}",
            f"{t('step')} q {t('assign')} {e} {t('div')} {f_div} {t('eq')} {quot} {t('sep')} ng {t('assign')} {t('neg')} {g} {t('eq')} {neg_g}",
            f"{t('step')} {t('because')} out {t('assign')} {abs_diff} {t('add')} {quot} {t('sub')} {neg_g} {t('eq')} {res} {t('therefore')} {t('ans')} {res} {t('qed')}",
        ])
        mode = rng.choices(["open", "mc", "blank"], weights=[55, 30, 15])[0]
        if mode == "mc":
            dists = [str(x) for x in _distinct_int_distractors(rng, res, k=5)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(res), dists, 5)
            if not opts:
                return None
            q = f"Evaluate the nested arithmetic expression {expr_str} and choose the exact result:\n{mc_blk}"
            ans = f"Computing |{ab} - {cd}| + {quot} - (-{g}) = {abs_diff} + {quot} + {g} = {res}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        if mode == "blank":
            q = f"Complete the calculation with the exact integer value: {expr_str} = ____."
            ans = f"Evaluating each term gives {abs_diff} + {quot} + {g} = {res}. Answer: {res}"
            return _make_item(q, cot, ans, str(res), "fill_in_blank")
        q = rng.choice([
            f"Compute the exact integer value of {expr_str}.",
            f"Evaluate step by step: {expr_str}.",
        ])
        ans = f"We get |{diff}| + {quot} - (-{g}) = {abs_diff} + {quot} + {g} = {res}. Answer: {res}"
        return _make_item(q, cot, ans, str(res), "open_numeric")

    if sub == "two_branch_ledger":
        city = rng.choice(M_CITIES)
        u1, p1, c1 = rng.randint(8, 22), rng.randint(12, 35), rng.randint(30, 120)
        u2, p2, c2 = rng.randint(7, 20), rng.randint(14, 32), rng.randint(40, 130)
        k_div = rng.choice([2, 3, 4, 5])
        rebate = k_div * rng.randint(6, 25)
        b1 = u1 * p1 - c1
        b2 = u2 * p2 - c2
        spread = abs(b1 - b2)
        net = (b1 + b2) - spread + (rebate // k_div)
        if int(sp.Integer(b1 + b2) - abs(b1 - b2) + sp.Rational(rebate, k_div)) != net:
            return None
        cot = "\n".join([
            f"{t('given')} {t('num')} B1:({u1}*{p1}-{c1}) {t('sep')} B2:({u2}*{p2}-{c2}) {t('sep')} reb:{rebate}/{k_div}",
            f"{t('step')} {t('let')} b1 {t('assign')} {u1} {t('mul')} {p1} {t('sub')} {c1} {t('eq')} {b1}",
            f"{t('step')} {t('let')} b2 {t('assign')} {u2} {t('mul')} {p2} {t('sub')} {c2} {t('eq')} {b2}",
            f"{t('step')} sp {t('assign')} {t('abs')} ({b1} {t('sub')} {b2}) {t('eq')} {spread} {t('sep')} r {t('assign')} {rebate} {t('div')} {k_div} {t('eq')} {rebate // k_div}",
            f"{t('step')} {t('because')} net {t('assign')} {b1 + b2} {t('sub')} {spread} {t('add')} {rebate // k_div} {t('eq')} {net} {t('therefore')} {t('ans')} {net} {t('qed')}",
        ])
        q = (
            f"At {city} depot, Desk A earns {u1} * ${p1} minus a ${c1} fee, while Desk B earns {u2} * ${p2} minus a ${c2} fee. "
            f"The central ledger computes (Desk_A + Desk_B) - |Desk_A - Desk_B| + ({rebate} / {k_div}). What is the final ledger value?"
        )
        ans = f"Desk A = {b1}, Desk B = {b2}, |Desk A - Desk B| = {spread}, and {rebate}/{k_div} = {rebate // k_div}, giving {net}. Answer: {net}"
        return _make_item(q, cot, ans, str(net), "open_numeric")

    # five_step_cascade
    x0 = rng.randint(15, 45)
    m1 = rng.randint(3, 7)
    s1 = rng.randint(20, 90)
    d1 = rng.choice([2, 3, 4, 5])
    a2 = rng.randint(10, 40)
    step1 = x0 * m1
    step2 = step1 - s1
    step3 = abs(step2)
    # adjust a2 so (step3 + a2) is divisible by d1
    rem = (step3 + a2) % d1
    if rem != 0:
        a2 += (d1 - rem)
    step4 = (step3 + a2) // d1
    neg_tail = -rng.randint(5, 25)
    step5 = step4 - neg_tail
    if (abs(x0 * m1 - s1) + a2) // d1 - neg_tail != step5:
        return None
    cot = "\n".join([
        f"{t('given')} {t('int')} x0 {t('assign')} {x0}",
        f"{t('step')} x1 {t('assign')} {x0} {t('mul')} {m1} {t('eq')} {step1} {t('sep')} x2 {t('assign')} {step1} {t('sub')} {s1} {t('eq')} {step2}",
        f"{t('step')} x3 {t('assign')} {t('abs')} {step2} {t('eq')} {step3} {t('sep')} x4 {t('assign')} ({step3} {t('add')} {a2}) {t('div')} {d1} {t('eq')} {step4}",
        f"{t('step')} x5 {t('assign')} {step4} {t('sub')} ({t('neg')} {abs(neg_tail)}) {t('eq')} {step5}",
        f"{t('therefore')} {t('ans')} {step5} {t('qed')}",
    ])
    q = (
        f"Start with {x0}, multiply by {m1}, subtract {s1}, take the absolute value, add {a2}, divide by {d1}, "
        f"and finally subtract ({neg_tail}). What integer results?"
    )
    ans = f"Following the five steps yields {step1} -> {step2} -> {step3} -> {step4} -> {step5}. Answer: {step5}"
    return _make_item(q, cot, ans, str(step5), "open_numeric")


# 11. work_rate — combined rates, two-phase jobs (div/mul/add/sub/unit/time/prop)
def gen_work_rate(rng: random.Random) -> dict | None:
    sub = rng.choices(["combined_two_phase", "opposing_inlet_drain", "proportional_crew"], weights=[45, 30, 25])[0]
    p1, p2 = rng.sample(M_PEOPLE, 2)

    if sub == "combined_two_phase":
        r1 = rng.randint(4, 15)
        r2 = rng.randint(4, 15)
        h_both = rng.randint(2, 6)
        h_solo = rng.randint(2, 7)
        done_both = (r1 + r2) * h_both
        done_solo = r2 * h_solo
        total_w = done_both + done_solo
        if Fraction(total_w - done_both, r2) != h_solo:
            return None
        ask_time = rng.random() < 0.5
        if ask_time:
            q = (
                f"{p1} assembles {r1} modules/hour and {p2} assembles {r2} modules/hour. "
                f"To complete an order of {total_w} modules, both work together for {h_both} hours, after which {p1} leaves "
                f"and {p2} finishes the remaining modules alone. How many hours does {p2} spend working alone?"
            )
            cot = "\n".join([
                f"{t('given')} r1 {t('assign')} {r1} {t('unit')} mod/h {t('sep')} r2 {t('assign')} {r2} {t('unit')} mod/h {t('sep')} total {t('assign')} {total_w}",
                f"{t('step')} r_sum {t('assign')} {r1} {t('add')} {r2} {t('eq')} {r1+r2} {t('sep')} w1 {t('assign')} {r1+r2} {t('mul')} {h_both} {t('eq')} {done_both}",
                f"{t('step')} rem {t('assign')} {total_w} {t('sub')} {done_both} {t('eq')} {done_solo}",
                f"{t('step')} {t('time')} t2 {t('assign')} {done_solo} {t('div')} {r2} {t('eq')} {h_solo} {t('unit')} h {t('therefore')} {t('ans')} {h_solo} {t('qed')}",
            ])
            ans = f"Together they build {done_both} modules, leaving {done_solo} modules for {p2} at {r2}/h, taking {h_solo} hours. Answer: {h_solo}"
            return _make_item(q, cot, ans, str(h_solo), "open_numeric")
        else:
            q = (
                f"{p1} processes {r1} crates/hour and {p2} processes {r2} crates/hour. "
                f"They work side by side for {h_both} hours, and then {p2} continues alone for {h_solo} additional hours. "
                f"How many total crates are processed?"
            )
            cot = "\n".join([
                f"{t('given')} r1 {t('assign')} {r1} {t('unit')} crate/h {t('sep')} r2 {t('assign')} {r2} {t('unit')} crate/h",
                f"{t('step')} {t('time')} t1 {t('assign')} {h_both} {t('sep')} w1 {t('assign')} ({r1} {t('add')} {r2}) {t('mul')} {h_both} {t('eq')} {done_both}",
                f"{t('step')} {t('time')} t2 {t('assign')} {h_solo} {t('sep')} w2 {t('assign')} {r2} {t('mul')} {h_solo} {t('eq')} {done_solo}",
                f"{t('step')} total {t('assign')} {done_both} {t('add')} {done_solo} {t('eq')} {total_w} {t('therefore')} {t('ans')} {total_w} {t('qed')}",
            ])
            ans = f"Phase 1 completes {done_both} crates and Phase 2 completes {done_solo} crates, totaling {total_w}. Answer: {total_w}"
            return _make_item(q, cot, ans, str(total_w), "how_many")

    if sub == "opposing_inlet_drain":
        in1 = rng.randint(12, 30)
        in2 = rng.randint(10, 25)
        drain = rng.randint(5, in1 + in2 - 6)
        net_r = in1 + in2 - drain
        hrs = rng.randint(3, 11)
        cap = net_r * hrs
        if Fraction(cap, in1 + in2 - drain) != hrs:
            return None
        cot = "\n".join([
            f"{t('given')} cap {t('assign')} {cap} {t('unit')} L {t('sep')} in1 {t('assign')} {in1} {t('sep')} in2 {t('assign')} {in2} {t('sep')} out {t('assign')} {drain} {t('unit')} L/min",
            f"{t('step')} r_in {t('assign')} {in1} {t('add')} {in2} {t('eq')} {in1 + in2}",
            f"{t('step')} r_net {t('assign')} {in1 + in2} {t('sub')} {drain} {t('eq')} {net_r} {t('unit')} L/min",
            f"{t('step')} {t('time')} t_fill {t('assign')} {cap} {t('div')} {net_r} {t('eq')} {hrs} {t('unit')} min {t('therefore')} {t('ans')} {hrs} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, hrs, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(hrs), dists, 4)
            if not opts:
                return None
            q = (
                f"An empty {cap}-liter reservoir is fed by two intake pipes at {in1} L/min and {in2} L/min while a relief valve drains {drain} L/min. "
                f"With all three open, how many minutes does it take to fill the reservoir?\n{mc_blk}"
            )
            ans = f"Net fill rate is {in1} + {in2} - {drain} = {net_r} L/min, so {cap} / {net_r} = {hrs} minutes. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = (
            f"Two supply pumps add {in1} L/min and {in2} L/min into an empty {cap}-liter tank while an outlet drains {drain} L/min. "
            f"How many minutes are required to fill the tank completely?"
        )
        ans = f"The net inflow is {net_r} L/min, filling {cap} L in {hrs} minutes. Answer: {hrs}"
        return _make_item(q, cot, ans, str(hrs), "open_numeric")

    # proportional_crew
    unit_rate = rng.randint(3, 12)
    k1 = rng.randint(2, 6)
    h1 = rng.randint(2, 6)
    out1 = unit_rate * k1 * h1
    k2 = rng.randint(3, 8)
    h2 = rng.randint(3, 8)
    out2 = unit_rate * k2 * h2
    if Fraction(out1, k1 * h1) * k2 * h2 != out2:
        return None
    cot = "\n".join([
        f"{t('given')} {k1} workers {t('mul')} {h1} {t('time')} h {t('rel')} {out1} {t('unit')} items",
        f"{t('step')} mh1 {t('assign')} {k1} {t('mul')} {h1} {t('eq')} {k1 * h1} {t('sep')} r {t('assign')} {out1} {t('div')} {k1 * h1} {t('eq')} {unit_rate}",
        f"{t('step')} mh2 {t('assign')} {k2} {t('mul')} {h2} {t('eq')} {k2 * h2}",
        f"{t('step')} out2 {t('assign')} {unit_rate} {t('mul')} {k2 * h2} {t('eq')} {out2} {t('therefore')} {t('ans')} {out2} {t('qed')}",
    ])
    q = (
        f"Working at a uniform pace, {k1} technicians calibrate {out1} sensors in {h1} hours. "
        f"At the same individual rate, how many sensors can {k2} technicians calibrate in {h2} hours?"
    )
    ans = f"Each technician calibrates {unit_rate} sensors/hour, so {k2} technicians in {h2} hours calibrate {out2} sensors. Answer: {out2}"
    return _make_item(q, cot, ans, str(out2), "how_many")


# 12. mixing_blend — weighted mixtures, concentrations (mul/div/add/unit/scale/prop)
def gen_mixing_blend(rng: random.Random) -> dict | None:
    sub = rng.choices(["two_solutions_pct", "commodity_price_blend", "dilution_solvent"], weights=[45, 35, 20])[0]

    if sub == "two_solutions_pct":
        k1 = rng.randint(1, 5)
        k2 = rng.randint(1, 5)
        mult = rng.randint(2, 6)
        v1 = k1 * mult
        v2 = k2 * mult
        step_pct = (k1 + k2) * rng.randint(1, 4)
        c1 = rng.randint(5, 30)
        c2 = c1 + step_pct
        if c2 > 95:
            return None
        sol1 = v1 * c1
        sol2 = v2 * c2
        tot_v = v1 + v2
        final_c = Fraction(sol1 + sol2, tot_v)
        if final_c.denominator != 1:
            return None
        fc = int(final_c)
        cot = "\n".join([
            f"{t('given')} v1 {t('assign')} {v1} {t('unit')} L @ {c1}% {t('sep')} v2 {t('assign')} {v2} {t('unit')} L @ {c2}%",
            f"{t('step')} s1 {t('assign')} {v1} {t('mul')} {c1} {t('eq')} {sol1} {t('sep')} s2 {t('assign')} {v2} {t('mul')} {c2} {t('eq')} {sol2}",
            f"{t('step')} v_tot {t('assign')} {v1} {t('add')} {v2} {t('eq')} {tot_v} {t('unit')} L {t('sep')} s_tot {t('assign')} {sol1} {t('add')} {sol2} {t('eq')} {sol1+sol2}",
            f"{t('step')} pct {t('assign')} {sol1+sol2} {t('div')} {tot_v} {t('eq')} {fc} {t('unit')} % {t('therefore')} {t('ans')} {fc} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, fc, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, f"{fc}%", [f"{d}%" for d in dists], 4)
            if not opts:
                return None
            q = (
                f"A chemist blends {v1} L of a {c1}% saline solution with {v2} L of a {c2}% saline solution. "
                f"What is the concentration of the resulting {tot_v} L mixture?\n{mc_blk}"
            )
            ans = f"Weighted solute is ({sol1} + {sol2}) / {tot_v} = {fc}%. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = (
            f"Mixing {v1} liters of a {c1}% acid solution with {v2} liters of a {c2}% acid solution produces a uniform blend. "
            f"What is the acid percentage (as an integer) of the final mixture?"
        )
        ans = f"Total acid units ({sol1} + {sol2} = {sol1+sol2}) divided by {tot_v} L yields {fc}%. Answer: {fc}"
        return _make_item(q, cot, ans, str(fc), "open_numeric")

    if sub == "commodity_price_blend":
        m1 = rng.randint(3, 12)
        m2 = rng.randint(3, 12)
        tot_m = m1 + m2
        p1 = rng.randint(8, 25)
        p2 = p1 + tot_m * rng.randint(1, 3)
        cost1 = m1 * p1
        cost2 = m2 * p2
        unit_p = (cost1 + cost2) // tot_m
        if Fraction(cost1 + cost2, tot_m) != unit_p:
            return None
        item_a, item_b = rng.sample(["Arabica", "Robusta", "Assam", "Darjeeling", "Ceylon", "Sencha"], 2)
        cot = "\n".join([
            f"{t('given')} m1 {t('assign')} {m1} {t('unit')} kg @ ${p1} {t('sep')} m2 {t('assign')} {m2} {t('unit')} kg @ ${p2}",
            f"{t('step')} c1 {t('assign')} {m1} {t('mul')} {p1} {t('eq')} {cost1} {t('sep')} c2 {t('assign')} {m2} {t('mul')} {p2} {t('eq')} {cost2}",
            f"{t('step')} m_tot {t('assign')} {m1} {t('add')} {m2} {t('eq')} {tot_m} {t('unit')} kg {t('sep')} c_tot {t('assign')} {cost1} {t('add')} {cost2} {t('eq')} {cost1+cost2}",
            f"{t('step')} {t('scale')} p_avg {t('assign')} {cost1+cost2} {t('div')} {tot_m} {t('eq')} {unit_p} {t('unit')} $/kg {t('therefore')} {t('ans')} {unit_p} {t('qed')}",
        ])
        q = (
            f"A roaster combines {m1} kg of {item_a} beans at ${p1}/kg with {m2} kg of {item_b} beans at ${p2}/kg. "
            f"What is the fair blended price in dollars per kilogram?"
        )
        ans = f"Total cost ${cost1 + cost2} across {tot_m} kg equals ${unit_p}/kg. Answer: {unit_p}"
        return _make_item(q, cot, ans, str(unit_p), "open_numeric")

    # dilution_solvent: v0 L at c0% diluted with pure water to target c1% -> how many liters of water added?
    c1 = rng.choice([10, 12, 15, 20, 25])
    mult = rng.randint(2, 4)
    c0 = c1 * mult
    v0 = rng.randint(4, 18)
    v_final = v0 * mult
    w_add = v_final - v0
    if Fraction(v0 * c0, v0 + w_add) != c1:
        return None
    cot = "\n".join([
        f"{t('given')} v0 {t('assign')} {v0} {t('unit')} L @ {c0}% {t('sep')} target {t('assign')} {c1}%",
        f"{t('step')} solute {t('assign')} {v0} {t('mul')} {c0} {t('eq')} {v0 * c0} {t('sep')} {t('rel')} v_final {t('assign')} {v0 * c0} {t('div')} {c1} {t('eq')} {v_final} {t('unit')} L",
        f"{t('step')} {t('scale')} ratio {t('eq')} {mult} {t('sep')} w_add {t('assign')} {v_final} {t('sub')} {v0} {t('eq')} {w_add} {t('unit')} L",
        f"{t('therefore')} {t('ans')} {w_add} {t('qed')}",
    ])
    q = (
        f"A lab technician has {v0} liters of a {c0}% peroxide solution. "
        f"How many liters of pure water (0% peroxide) must be added to dilute it to a {c1}% solution?"
    )
    ans = f"To dilute from {c0}% to {c1}%, total volume must reach {v_final} L, requiring {w_add} L of water. Answer: {w_add}"
    return _make_item(q, cot, ans, str(w_add), "open_numeric")


# 13. percent_discount — compound %, fees, tax (mul/div/sub/add/scale/approx)
def gen_percent_discount(rng: random.Random) -> dict | None:
    sub = rng.choices(["compound_disc_tax", "recover_list_price", "compare_two_coupons"], weights=[45, 30, 25])[0]

    if sub == "compound_disc_tax":
        base = rng.choice([200, 400, 500, 600, 800, 1000, 1200])
        d1 = rng.choice([10, 20, 25])
        d2 = rng.choice([10, 20])
        tax = rng.choice([5, 10])
        fee = rng.randint(5, 25)
        after1 = Fraction(base * (100 - d1), 100)
        after2 = Fraction(after1 * (100 - d2), 100)
        after_tax = Fraction(after2 * (100 + tax), 100)
        total = after_tax + fee
        if total.denominator != 1 or after1.denominator != 1 or after2.denominator != 1:
            return None
        p1, p2, pt, tot = int(after1), int(after2), int(after_tax), int(total)
        cot = "\n".join([
            f"{t('given')} P0 {t('assign')} {base} {t('sep')} d1 {t('assign')} {d1}% {t('sep')} d2 {t('assign')} {d2}% {t('sep')} tax {t('assign')} {tax}% {t('sep')} fee {t('assign')} {fee}",
            f"{t('step')} {t('scale')} P1 {t('assign')} {base} {t('mul')} {100-d1} {t('div')} 100 {t('eq')} {p1}",
            f"{t('step')} {t('scale')} P2 {t('assign')} {p1} {t('mul')} {100-d2} {t('div')} 100 {t('eq')} {p2}",
            f"{t('step')} Pt {t('assign')} {p2} {t('mul')} {100+tax} {t('div')} 100 {t('eq')} {pt} {t('sep')} out {t('assign')} {pt} {t('add')} {fee} {t('eq')} {tot}",
            f"{t('therefore')} {t('ans')} {tot} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, tot, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, f"${tot}", [f"${d}" for d in dists], 4)
            if not opts:
                return None
            q = (
                f"An item with list price ${base} receives a {d1}% seasonal markdown, followed by a {d2}% loyalty discount on the reduced price. "
                f"A {tax}% sales tax is then applied, plus a flat ${fee} delivery fee. What is the final total?\n{mc_blk}"
            )
            ans = f"Sequential price steps give ${base} -> ${p1} -> ${p2} -> ${pt} + ${fee} = ${tot}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = (
            f"A spectrometer listed at ${base} is discounted by {d1}%, then discounted an additional {d2}% off the sale price. "
            f"After adding {tax}% tax on the discounted subtotal and a flat ${fee} handling fee, what is the final bill in dollars?"
        )
        ans = f"Applying both discounts gives ${p2}, plus {tax}% tax (${pt}) and ${fee} fee = ${tot}. Answer: {tot}"
        return _make_item(q, cot, ans, str(tot), "open_numeric")

    if sub == "recover_list_price":
        orig = rng.choice([150, 200, 250, 300, 400, 450, 500, 600, 750, 800])
        disc = rng.choice([10, 20, 25, 30, 40])
        rebate = rng.randint(10, 35)
        reduced = (orig * (100 - disc)) // 100
        paid = reduced - rebate
        if Fraction((paid + rebate) * 100, 100 - disc) != orig:
            return None
        cot = "\n".join([
            f"{t('given')} paid {t('assign')} {paid} {t('sep')} rebate {t('assign')} {rebate} {t('sep')} disc {t('assign')} {disc}%",
            f"{t('step')} sub_p {t('assign')} {paid} {t('add')} {rebate} {t('eq')} {reduced}",
            f"{t('step')} keep_pct {t('assign')} 100 {t('sub')} {disc} {t('eq')} {100 - disc}%",
            f"{t('step')} {t('scale')} P0 {t('assign')} {reduced} {t('mul')} 100 {t('div')} {100 - disc} {t('eq')} {orig} {t('therefore')} {t('ans')} {orig} {t('qed')}",
        ])
        q = (
            f"After a {disc}% storewide discount and an extra ${rebate} instant mail-in rebate, a customer pays ${paid} before tax. "
            f"What was the original list price in dollars?"
        )
        ans = f"Adding back ${rebate} gives ${reduced} = {100-disc}% of list price, so the original price was ${orig}. Answer: {orig}"
        return _make_item(q, cot, ans, str(orig), "open_numeric")

    # compare_two_coupons
    base = rng.choice([400, 500, 600, 800, 1000])
    d1, d2 = rng.choice([(20, 10), (20, 15), (25, 20), (30, 10)])
    flat_off = base * (d1 + d2) // 100
    p_flat = base - flat_off
    p_comp = (base * (100 - d1) * (100 - d2)) // 10000
    diff = p_comp - p_flat
    if diff <= 0 or Fraction(base * (100 - d1) * (100 - d2), 10000) != p_comp:
        return None
    cot = "\n".join([
        f"{t('given')} P0 {t('assign')} {base} {t('sep')} A:({d1}%+{d2}%={d1+d2}%) {t('sep')} B:({d1}% then {d2}%)",
        f"{t('step')} {t('scale')} pA {t('assign')} {base} {t('mul')} {100 - d1 - d2} {t('div')} 100 {t('eq')} {p_flat}",
        f"{t('step')} {t('scale')} pB {t('assign')} {base} {t('mul')} {100 - d1} {t('mul')} {100 - d2} {t('div')} 10000 {t('eq')} {p_comp} {t('sep')} {t('real')} {p_comp}",
        f"{t('step')} delta {t('assign')} {p_comp} {t('sub')} {p_flat} {t('eq')} {diff} {t('therefore')} {t('ans')} {diff} {t('qed')}",
    ])
    q = (
        f"On a ${base} order, Option A gives a single combined {d1 + d2}% discount, whereas Option B applies a {d1}% discount "
        f"followed successively by a {d2}% discount. How many more dollars does the customer pay under Option B than Option A?"
    )
    ans = f"Option A costs ${p_flat} while successive discounts under Option B cost ${p_comp}, a difference of ${diff}. Answer: {diff}"
    return _make_item(q, cot, ans, str(diff), "open_numeric")


# 14. unit_conversion — dimensional analysis (unit/scale/mul/div/recall/prop)
def gen_unit_conversion(rng: random.Random) -> dict | None:
    sub = rng.choices(["speed_distance", "flow_volume_time", "area_tile_scale", "data_transfer_rate"], weights=[30, 25, 25, 20])[0]

    if sub == "speed_distance":
        mps = rng.randint(5, 35)
        kmh_times_10 = mps * 36
        # Pick mps divisible by 5 so km/h is an exact integer!
        mps = rng.choice([5, 10, 15, 20, 25, 30, 35, 40])
        kmh = (mps * 18) // 5
        mins = rng.choice([10, 12, 15, 20, 30, 45])
        dist_m = mps * mins * 60
        dist_km = dist_m // 1000
        if dist_m % 1000 != 0 or Fraction(kmh * mins, 60) != dist_km:
            return None
        ask_speed = rng.random() < 0.5
        if ask_speed:
            cot = "\n".join([
                f"{t('given')} v {t('assign')} {mps} {t('unit')} m/s",
                f"{t('step')} {t('recall')} 1 {t('unit')} km {t('eq')} 1000 {t('unit')} m {t('sep')} 1 {t('unit')} h {t('eq')} 3600 {t('unit')} s",
                f"{t('step')} {t('scale')} factor {t('assign')} 3600 {t('div')} 1000 {t('eq')} 18/5",
                f"{t('step')} v_kmh {t('assign')} {mps} {t('mul')} 18 {t('div')} 5 {t('eq')} {kmh} {t('unit')} km/h {t('therefore')} {t('ans')} {kmh} {t('qed')}",
            ])
            q = f"A high-speed wind tunnel test runs at {mps} meters per second (m/s). Convert this speed to kilometers per hour (km/h)."
            ans = f"Multiplying {mps} m/s by 3600/1000 (18/5) gives {kmh} km/h. Answer: {kmh}"
            return _make_item(q, cot, ans, str(kmh), "open_numeric")
        else:
            cot = "\n".join([
                f"{t('given')} v {t('assign')} {mps} {t('unit')} m/s {t('sep')} {t('time')} t {t('assign')} {mins} {t('unit')} min",
                f"{t('step')} {t('recall')} 1 {t('unit')} min {t('eq')} 60 {t('unit')} s {t('sep')} 1 {t('unit')} km {t('eq')} 1000 {t('unit')} m",
                f"{t('step')} {t('scale')} t_s {t('assign')} {mins} {t('mul')} 60 {t('eq')} {mins*60} {t('unit')} s",
                f"{t('step')} d_m {t('assign')} {mps} {t('mul')} {mins*60} {t('eq')} {dist_m} {t('unit')} m {t('sep')} d_km {t('assign')} {dist_m} {t('div')} 1000 {t('eq')} {dist_km} {t('unit')} km",
                f"{t('therefore')} {t('ans')} {dist_km} {t('qed')}",
            ])
            q = f"A drone cruises at a constant {mps} m/s for {mins} minutes. How many kilometers does it travel?"
            ans = f"In {mins * 60} seconds at {mps} m/s it covers {dist_m} m = {dist_km} km. Answer: {dist_km}"
            return _make_item(q, cot, ans, str(dist_km), "open_numeric")

    if sub == "flow_volume_time":
        ml_per_s = rng.choice([25, 40, 50, 75, 80, 125, 150, 200, 250])
        mins = rng.choice([4, 5, 6, 8, 10, 12, 15])
        tot_ml = ml_per_s * 60 * mins
        if tot_ml % 1000 != 0:
            return None
        liters = tot_ml // 1000
        cot = "\n".join([
            f"{t('given')} rate {t('assign')} {ml_per_s} {t('unit')} mL/s {t('sep')} {t('time')} t {t('assign')} {mins} {t('unit')} min",
            f"{t('step')} {t('recall')} 1 {t('unit')} min {t('eq')} 60 {t('unit')} s {t('sep')} 1 {t('unit')} L {t('eq')} 1000 {t('unit')} mL",
            f"{t('step')} {t('scale')} t_s {t('assign')} {mins} {t('mul')} 60 {t('eq')} {mins * 60} {t('unit')} s",
            f"{t('step')} v_ml {t('assign')} {ml_per_s} {t('mul')} {mins * 60} {t('eq')} {tot_ml} {t('unit')} mL {t('sep')} v_L {t('assign')} {tot_ml} {t('div')} 1000 {t('eq')} {liters} {t('unit')} L",
            f"{t('therefore')} {t('ans')} {liters} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, liters, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, f"{liters} L", [f"{d} L" for d in dists], 4)
            if not opts:
                return None
            q = f"A filtration nozzle dispenses purified water at {ml_per_s} mL/s. How many liters are dispensed in {mins} minutes?\n{mc_blk}"
            ans = f"In {mins * 60} seconds it dispenses {tot_ml} mL = {liters} L. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"A pump delivers coolant at {ml_per_s} milliliters per second (mL/s) for {mins} minutes. What total volume is delivered in liters (L)?"
        ans = f"{ml_per_s} mL/s * {mins * 60} s = {tot_ml} mL = {liters} L. Answer: {liters}"
        return _make_item(q, cot, ans, str(liters), "open_numeric")

    if sub == "area_tile_scale":
        w_m = rng.randint(2, 6)
        h_m = rng.randint(2, 5)
        tile_cm = rng.choice([20, 25, 40, 50])
        area_m2 = w_m * h_m
        area_cm2 = area_m2 * 10000
        tile_area = tile_cm * tile_cm
        if area_cm2 % tile_area != 0:
            return None
        n_tiles = area_cm2 // tile_area
        cot = "\n".join([
            f"{t('given')} room {w_m} {t('unit')} m {t('mul')} {h_m} {t('unit')} m {t('sep')} tile {tile_cm} {t('unit')} cm",
            f"{t('step')} {t('recall')} 1 {t('unit')} m {t('eq')} 100 {t('unit')} cm {t('sep')} {t('scale')} 1 {t('unit')} m2 {t('eq')} 10000 {t('unit')} cm2",
            f"{t('step')} {t('area')} A_room {t('assign')} {area_m2} {t('mul')} 10000 {t('eq')} {area_cm2} {t('unit')} cm2",
            f"{t('step')} {t('area')} A_tile {t('assign')} {tile_cm} {t('mul')} {tile_cm} {t('eq')} {tile_area} {t('sep')} cnt {t('assign')} {area_cm2} {t('div')} {tile_area} {t('eq')} {n_tiles}",
            f"{t('therefore')} {t('ans')} {n_tiles} {t('qed')}",
        ])
        q = (
            f"A rectangular cleanroom floor measures {w_m} meters by {h_m} meters and is tiled with square ceramic tiles "
            f"measuring {tile_cm} cm on each side. How many tiles are needed to cover the floor exactly?"
        )
        ans = f"Floor area is {area_cm2} cm² and each tile covers {tile_area} cm², requiring {n_tiles} tiles. Answer: {n_tiles}"
        return _make_item(q, cot, ans, str(n_tiles), "how_many")

    # data_transfer_rate: MiB/s over minutes -> GiB (1 GiB = 1024 MiB)
    mib_per_s = rng.choice([16, 32, 64, 128])
    mult_k = rng.choice([1, 2, 3, 4])
    secs = (1024 // mib_per_s) * mult_k
    tot_mib = mib_per_s * secs
    gib = tot_mib // 1024
    if tot_mib % 1024 != 0:
        return None
    cot = "\n".join([
        f"{t('given')} rate {t('assign')} {mib_per_s} {t('unit')} MiB/s {t('sep')} {t('time')} t {t('assign')} {secs} {t('unit')} s",
        f"{t('step')} {t('recall')} 1 {t('unit')} GiB {t('eq')} 1024 {t('unit')} MiB {t('sep')} {t('rel')} linear",
        f"{t('step')} tot_mib {t('assign')} {mib_per_s} {t('mul')} {secs} {t('eq')} {tot_mib} {t('unit')} MiB",
        f"{t('step')} {t('scale')} gib {t('assign')} {tot_mib} {t('div')} 1024 {t('eq')} {gib} {t('unit')} GiB {t('therefore')} {t('ans')} {gib} {t('qed')}",
    ])
    q = (
        f"A fiber backup link streams data at {mib_per_s} MiB/s for {secs} seconds. "
        f"Using the binary conversion 1 GiB = 1024 MiB, how many GiB are transferred in total?"
    )
    ans = f"Streaming {mib_per_s} MiB/s for {secs} s transfers {tot_mib} MiB = {gib} GiB. Answer: {gib}"
    return _make_item(q, cot, ans, str(gib), "open_numeric")


# ===========================================================================
# GROUP D: NUMBER THEORY / COMBINATORICS / PROBABILITY (Types 15-18)
# ===========================================================================

# 15. number_theory — mod cycles, gcd/lcm, divisibility, CRT (mod/gcd/lcm/floor/cong/div_by/ndiv/factorial)
def gen_number_theory(rng: random.Random) -> dict | None:
    sub = rng.choices(["crt_two_moduli", "divisibility_floor_count", "gcd_lcm_cycle", "mod_power_factorial"], weights=[30, 30, 20, 20])[0]

    if sub == "crt_two_moduli":
        mod_pairs = [(5, 7), (7, 9), (8, 11), (9, 11), (7, 12), (11, 13), (6, 11), (8, 9)]
        m1, m2 = rng.choice(mod_pairs)
        if math.gcd(m1, m2) != 1:
            return None
        r1 = rng.randint(1, m1 - 1)
        r2 = rng.randint(1, m2 - 1)
        L = m1 * m2
        sols = [x for x in range(1, L + 1) if x % m1 == r1 and x % m2 == r2]
        if len(sols) != 1:
            return None
        ans_x = sols[0]
        k_step = (ans_x - r1) // m1
        cot = "\n".join([
            f"{t('given')} {t('int')} x {t('eq')} {r1} ({t('mod')} {m1}) {t('and')} x {t('eq')} {r2} ({t('mod')} {m2})",
            f"{t('step')} {t('gcd')} ({m1},{m2}) {t('eq')} 1 {t('impl')} period {t('lcm')} ({m1},{m2}) {t('eq')} {L}",
            f"{t('step')} x {t('assign')} {m1}*k {t('add')} {r1} {t('sep')} k {t('assign')} {k_step} {t('impl')} x {t('eq')} {ans_x}",
            f"{t('check')} {ans_x} {t('mod')} {m1} {t('eq')} {r1} {t('and')} {ans_x} {t('mod')} {m2} {t('eq')} {r2} {t('therefore')} {t('ans')} {ans_x} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, ans_x, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(ans_x), dists, 4)
            if not opts:
                return None
            q = f"For {rng.choice(M_PEOPLE)}'s cipher in {rng.choice(M_CITIES)}, select the least integer x > 0 satisfying x mod {m1} = {r1} and x mod {m2} = {r2}:\n{mc_blk}"
            ans = f"By the Chinese Remainder Theorem, the unique solution in [1, {L}] is {ans_x}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"In {rng.choice(M_CITIES)}'s beacon schedule, find the least positive integer x satisfying both x mod {m1} = {r1} and x mod {m2} = {r2}."
        ans = f"Testing candidates of the form {m1}k + {r1} modulo {m2} yields {ans_x}. Answer: {ans_x}"
        return _make_item(q, cot, ans, str(ans_x), "open_numeric")

    if sub == "divisibility_floor_count":
        N = rng.randint(120, 450)
        p = rng.choice([4, 5, 6, 7, 8, 9])
        q_div = rng.choice([x for x in [5, 6, 7, 8, 9, 11] if x != p and math.gcd(p, x) == 1])
        L = math.lcm(p, q_div)
        c_p = N // p
        c_l = N // L
        ans_cnt = c_p - c_l
        # Brute-force verify
        bf = [x for x in range(1, N + 1) if (x % p == 0) and (x % q_div != 0)]
        if len(bf) != ans_cnt:
            return None
        cot = "\n".join([
            f"{t('given')} {t('int')} n {t('in')} 1..{N} {t('sep')} {t('mod')} {p} {t('and')} {t('neq')} {q_div}",
            f"{t('step')} c1 {t('assign')} {t('floor')} ({N} {t('div')} {p}) {t('eq')} {c_p}",
            f"{t('step')} L {t('assign')} {t('lcm')} ({p},{q_div}) {t('eq')} {L} {t('sep')} c2 {t('assign')} {t('floor')} ({N} {t('div')} {L}) {t('eq')} {c_l}",
            f"{t('step')} out {t('assign')} {c_p} {t('sub')} {c_l} {t('eq')} {ans_cnt} {t('therefore')} {t('ans')} {ans_cnt} {t('qed')}",
        ])
        q = f"How many positive integers from 1 to {N} inclusive are divisible by {p} but NOT divisible by {q_div}?"
        ans = f"There are floor({N}/{p}) = {c_p} multiples of {p}, minus floor({N}/{L}) = {c_l} multiples of lcm({p},{q_div}) = {L}, leaving {ans_cnt}. Answer: {ans_cnt}"
        return _make_item(q, cot, ans, str(ans_cnt), "how_many")

    if sub == "gcd_lcm_cycle":
        g = rng.randint(3, 12)
        u, v = rng.choice([(2, 3), (2, 5), (3, 4), (3, 5), (4, 5), (3, 7), (5, 6)])
        a = g * u
        b = g * v
        g_val = math.gcd(a, b)
        l_val = math.lcm(a, b)
        res = l_val + g_val
        if g_val != g or l_val != g * u * v:
            return None
        cot = "\n".join([
            f"{t('given')} {t('int')} a {t('assign')} {a} {t('sep')} b {t('assign')} {b}",
            f"{t('step')} G {t('assign')} {t('gcd')} ({a},{b}) {t('eq')} {g_val} {t('sep')} {a} {t('mod')} {g_val}",
            f"{t('step')} L {t('assign')} {t('lcm')} ({a},{b}) {t('eq')} ({a} {t('mul')} {b}) {t('div')} {g_val} {t('eq')} {l_val}",
            f"{t('step')} S {t('assign')} {l_val} {t('add')} {g_val} {t('eq')} {res} {t('therefore')} {t('ans')} {res} {t('qed')}",
        ])
        q = f"For the integers {a} and {b}, compute the sum lcm({a}, {b}) + gcd({a}, {b})."
        ans = f"We have gcd({a}, {b}) = {g_val} and lcm({a}, {b}) = {l_val}, whose sum is {res}. Answer: {res}"
        return _make_item(q, cot, ans, str(res), "open_numeric")

    # mod_power_factorial
    base = rng.randint(3, 9)
    exp = rng.randint(4, 7)
    k_fact = rng.randint(4, 6)
    mod_m = rng.choice([7, 9, 11, 13, 17])
    p_val = pow(base, exp, mod_m)
    f_val = math.factorial(k_fact)
    f_mod = f_val % mod_m
    rem = (p_val + f_mod) % mod_m
    if ((base ** exp) + f_val) % mod_m != rem:
        return None
    cot = "\n".join([
        f"{t('given')} expr {t('assign')} ({base} {t('pow')} {exp} {t('add')} {k_fact} {t('factorial')}) {t('mod')} {mod_m}",
        f"{t('step')} r1 {t('assign')} {base} {t('pow')} {exp} {t('mod')} {mod_m} {t('eq')} {p_val}",
        f"{t('step')} f {t('assign')} {k_fact} {t('factorial')} {t('eq')} {f_val} {t('sep')} r2 {t('assign')} {f_val} {t('mod')} {mod_m} {t('eq')} {f_mod}",
        f"{t('step')} out {t('assign')} ({p_val} {t('add')} {f_mod}) {t('mod')} {mod_m} {t('eq')} {rem} {t('therefore')} {t('ans')} {rem} {t('qed')}",
    ])
    q = f"What is the remainder when ({base}^{exp} + {k_fact}!) is divided by {mod_m}?"
    ans = f"Modulo {mod_m}, {base}^{exp} ≡ {p_val} and {k_fact}! = {f_val} ≡ {f_mod}, so the remainder is ({p_val} + {f_mod}) mod {mod_m} = {rem}. Answer: {rem}"
    return _make_item(q, cot, ans, str(rem), "open_numeric")


# 16. counting_combinatorics — permutations, binomials, partitions (factorial/choose/prod/partition)
def gen_counting_combinatorics(rng: random.Random) -> dict | None:
    sub = rng.choices(["committee_product", "permutation_block", "labeled_partition", "inclusion_exclusion_choose"], weights=[30, 30, 20, 20])[0]

    if sub == "committee_product":
        n1 = rng.randint(5, 9)
        k1 = rng.randint(2, min(4, n1 - 1))
        n2 = rng.randint(4, 8)
        k2 = rng.randint(2, min(3, n2 - 1))
        c1 = math.comb(n1, k1)
        c2 = math.comb(n2, k2)
        tot = c1 * c2
        if int(sp.binomial(n1, k1) * sp.binomial(n2, k2)) != tot:
            return None
        r1, r2 = rng.sample(M_ROLES, 2)
        cot = "\n".join([
            f"{t('given')} G1:{n1} {t('choose')} {k1} {t('sep')} G2:{n2} {t('choose')} {k2}",
            f"{t('step')} w1 {t('assign')} {n1} {t('choose')} {k1} {t('eq')} {n1} {t('factorial')} {t('div')} ({k1} {t('factorial')}*{n1-k1} {t('factorial')}) {t('eq')} {c1}",
            f"{t('step')} w2 {t('assign')} {n2} {t('choose')} {k2} {t('eq')} {c2}",
            f"{t('step')} {t('prod')} ways {t('assign')} {c1} {t('mul')} {c2} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, tot, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(tot), dists, 4)
            if not opts:
                return None
            q = (
                f"An expedition panel must choose {k1} {r1}s from {n1} applicants and {k2} {r2}s from {n2} applicants. "
                f"How many distinct panels can be formed?\n{mc_blk}"
            )
            ans = f"C({n1},{k1}) * C({n2},{k2}) = {c1} * {c2} = {tot}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"A task force selects {k1} {r1}s out of {n1} candidates and {k2} {r2}s out of {n2} candidates. How many different task forces are possible?"
        ans = f"There are C({n1},{k1}) * C({n2},{k2}) = {c1} * {c2} = {tot} possible task forces. Answer: {tot}"
        return _make_item(q, cot, ans, str(tot), "how_many")

    if sub == "permutation_block":
        n = rng.randint(5, 7)
        k_block = rng.randint(2, 3)
        super_n = n - k_block + 1
        outer_f = math.factorial(super_n)
        inner_f = math.factorial(k_block)
        tot = outer_f * inner_f
        cot = "\n".join([
            f"{t('given')} n {t('assign')} {n} items {t('sep')} {t('partition')} block k {t('assign')} {k_block}",
            f"{t('step')} units {t('assign')} {n} {t('sub')} {k_block} {t('add')} 1 {t('eq')} {super_n}",
            f"{t('step')} p_out {t('assign')} {super_n} {t('factorial')} {t('eq')} {outer_f} {t('sep')} p_in {t('assign')} {k_block} {t('factorial')} {t('eq')} {inner_f}",
            f"{t('step')} {t('prod')} ways {t('assign')} {outer_f} {t('mul')} {inner_f} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
        ])
        q = (
            f"In how many ways can {n} distinct monographs be arranged in a row on a shelf if a specific set of "
            f"{k_block} volumes must stay adjacent in a single contiguous block?"
        )
        ans = f"Treating the {k_block} volumes as one block gives {super_n}! * {k_block}! = {outer_f} * {inner_f} = {tot} arrangements. Answer: {tot}"
        return _make_item(q, cot, ans, str(tot), "how_many")

    if sub == "labeled_partition":
        s1, s2, s3 = rng.choice([(2, 2, 1), (3, 2, 1), (2, 2, 2), (3, 2, 2), (4, 2, 1)])
        n = s1 + s2 + s3
        c1 = math.comb(n, s1)
        c2 = math.comb(n - s1, s2)
        tot = c1 * c2
        if math.factorial(n) // (math.factorial(s1) * math.factorial(s2) * math.factorial(s3)) != tot:
            return None
        cot = "\n".join([
            f"{t('given')} {t('partition')} {n} items into ({s1},{s2},{s3})",
            f"{t('step')} b1 {t('assign')} {n} {t('choose')} {s1} {t('eq')} {c1} {t('sep')} b2 {t('assign')} {n-s1} {t('choose')} {s2} {t('eq')} {c2}",
            f"{t('step')} {t('factorial')} formula {n}! / ({s1}!*{s2}!*{s3}!)",
            f"{t('step')} {t('prod')} ways {t('assign')} {c1} {t('mul')} {c2} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
        ])
        q = (
            f"In how many distinct ways can {n} different prototypes be partitioned among three labeled test bays "
            f"so that Bay A receives {s1}, Bay B receives {s2}, and Bay C receives {s3}?"
        )
        ans = f"By the multinomial coefficient {n}! / ({s1}!{s2}!{s3}!) = {c1} * {c2} = {tot}. Answer: {tot}"
        return _make_item(q, cot, ans, str(tot), "how_many")

    # inclusion_exclusion_choose: choose k from (n_a + n_b) with at least 1 from each
    na = rng.randint(4, 6)
    nb = rng.randint(4, 6)
    k = rng.randint(3, 4)
    tot_c = math.comb(na + nb, k)
    all_a = math.comb(na, k)
    all_b = math.comb(nb, k)
    valid = tot_c - all_a - all_b
    # Verify by sum over j=1..k-1
    sum_ways = sum(math.comb(na, j) * math.comb(nb, k - j) for j in range(1, k))
    if sum_ways != valid:
        return None
    cot = "\n".join([
        f"{t('given')} {t('partition')} ({na},{nb}) {t('sep')} pick k {t('assign')} {k} {t('sep')} {t('factorial')} comb",
        f"{t('step')} all_c {t('assign')} {na+nb} {t('choose')} {k} {t('eq')} {tot_c}",
        f"{t('step')} bad {t('assign')} ({na} {t('choose')} {k}) {t('add')} ({nb} {t('choose')} {k}) {t('eq')} {all_a} {t('add')} {all_b} {t('eq')} {all_a+all_b}",
        f"{t('step')} {t('prod')} good {t('assign')} {tot_c} {t('sub')} {all_a+all_b} {t('eq')} {valid} {t('therefore')} {t('ans')} {valid} {t('qed')}",
    ])
    q = (
        f"A shelf holds {na} physics books and {nb} chemistry books. How many selections of {k} books include "
        f"at least one book from each subject?"
    )
    ans = f"Subtracting single-subject selections gives C({na+nb},{k}) - C({na},{k}) - C({nb},{k}) = {tot_c} - {all_a+all_b} = {valid}. Answer: {valid}"
    return _make_item(q, cot, ans, str(valid), "how_many")


# 17. probability — finite sample space, dice/urns (prob/choose/sum/div/cond/expect/factorial)
def gen_probability(rng: random.Random) -> dict | None:
    sub = rng.choices(["hypergeom_urn", "two_dice_sum_or_cond", "at_least_one_draw"], weights=[40, 35, 25])[0]

    if sub == "hypergeom_urn":
        r = rng.randint(3, 7)
        b = rng.randint(3, 7)
        g = rng.randint(2, 5)
        tot = r + b + g
        k = rng.choice([2, 3])
        r_pick = rng.randint(1, min(k, r))
        b_pick = k - r_pick
        if b_pick > b:
            return None
        fav = math.comb(r, r_pick) * math.comb(b, b_pick)
        space = math.comb(tot, k)
        pr = Fraction(fav, space)
        gold = fmt_rat(pr)
        c1, c2, c3 = rng.sample(M_COLORS, 3)
        cot = "\n".join([
            f"{t('given')} {t('prob')} urn ({r} {c1}, {b} {c2}, {g} {c3}) {t('sep')} tot {t('assign')} {tot} {t('sep')} draw {k}",
            f"{t('step')} S {t('assign')} {tot} {t('choose')} {k} {t('eq')} {tot} {t('factorial')} / ({k}!*{tot-k}!) {t('eq')} {space}",
            f"{t('step')} fav {t('assign')} ({r} {t('choose')} {r_pick}) {t('mul')} ({b} {t('choose')} {b_pick}) {t('eq')} {fav}",
            f"{t('step')} {t('prob')} P {t('assign')} {fav} {t('div')} {space} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        if rng.random() < 0.35:
            d_rats = [fmt_rat(Fraction(max(1, fav + d), space)) for d in (-2, -1, 1, 2, 3) if Fraction(max(1, fav + d), space) != pr]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, gold, d_rats, 4)
            if not opts:
                return None
            q = (
                f"In {rng.choice(M_CITIES)}, {rng.choice(M_PEOPLE)}'s pouch holds {r} {c1} marbles, {b} {c2} marbles, and {g} {c3} marbles. "
                f"When {k} marbles are taken together (no replacement), what is the reduced-fraction probability of getting "
                f"{r_pick} {c1} and {b_pick} {c2}?\n{mc_blk}"
            )
            ans = f"Favorable draws are C({r},{r_pick})*C({b},{b_pick}) = {fav} out of C({tot},{k}) = {space}, reducing to {gold}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = (
            f"At {rng.choice(M_CITIES)} lab, a canister holds {r} {c1} spheres, {b} {c2} spheres, and {g} {c3} spheres. "
            f"When {rng.choice(M_PEOPLE)} draws {k} spheres simultaneously (no replacement), compute the reduced-fraction probability "
            f"of obtaining {r_pick} {c1} and {b_pick} {c2}."
        )
        ans = f"C({r},{r_pick})*C({b},{b_pick}) / C({tot},{k}) = {fav}/{space} = {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "open_numeric")

    if sub == "two_dice_sum_or_cond":
        sides = rng.choice([6, 8])
        target_sum = rng.randint(5, 2 * sides - 3)
        all_pairs = [(i, j) for i in range(1, sides + 1) for j in range(1, sides + 1)]
        event_b = [(i, j) for (i, j) in all_pairs if i != j]  # distinct faces
        fav_pairs = [(i, j) for (i, j) in event_b if i + j == target_sum]
        if not fav_pairs:
            return None
        pr = Fraction(len(fav_pairs), len(event_b))
        gold = fmt_rat(pr)
        cot = "\n".join([
            f"{t('given')} 2 fair {sides}-sided dice {t('sep')} {t('cond')} B:(d1 {t('neq')} d2) {t('sep')} {t('card')} B {t('eq')} {len(event_b)}",
            f"{t('step')} A {t('assign')} {t('filter')} ({t('sum')} (d1,d2) {t('eq')} {target_sum} {t('and')} d1 {t('neq')} d2)",
            f"{t('step')} {t('card')} A {t('eq')} {len(fav_pairs)} {t('sep')} {t('expect')} sum_base {t('eq')} {sides + 1}",
            f"{t('step')} {t('prob')} A {t('cond')} B {t('assign')} {len(fav_pairs)} {t('div')} {len(event_b)} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"{rng.choice(M_PEOPLE)} rolls two fair {sides}-sided dice (faces 1..{sides}). Conditioned on the two faces being DISTINCT, "
            f"give the reduced-fraction conditional probability that the two faces sum to {target_sum}."
        )
        ans = f"Among the {len(event_b)} rolls with distinct faces, {len(fav_pairs)} sum to {target_sum}, giving {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "open_numeric")

    # at_least_one_draw
    good = rng.randint(3, 6)
    bad = rng.randint(4, 7)
    tot = good + bad
    k = rng.choice([2, 3])
    tot_w = math.comb(tot, k)
    none_w = math.comb(bad, k)
    fav_w = tot_w - none_w
    pr = Fraction(fav_w, tot_w)
    gold = fmt_rat(pr)
    cot = "\n".join([
        f"{t('given')} {t('prob')} pool ({good} gold, {bad} plain) {t('sep')} draw k {t('assign')} {k}",
        f"{t('step')} S {t('assign')} {tot} {t('choose')} {k} {t('eq')} {tot_w} {t('sep')} P0 {t('assign')} {bad} {t('choose')} {k} {t('eq')} {none_w}",
        f"{t('step')} {t('sum')} fav {t('assign')} {tot_w} {t('sub')} {none_w} {t('eq')} {fav_w}",
        f"{t('step')} {t('prob')} P {t('assign')} {fav_w} {t('div')} {tot_w} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    q = (
        f"In {rng.choice(M_CITIES)}, a tray holds {good} calibrated chips and {bad} uncalibrated chips. When {rng.choice(M_PEOPLE)} samples {k} chips together (no replacement), "
        f"compute the reduced-fraction probability that the sample contains AT LEAST ONE calibrated chip."
    )
    ans = f"Using the complement, 1 - C({bad},{k})/C({tot},{k}) = ({tot_w} - {none_w})/{tot_w} = {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold, "open_numeric")


# 18. conditional_expectation — conditioning, expected value (cond/expect/choose/prob)
def gen_conditional_expectation(rng: random.Random) -> dict | None:
    sub = rng.choices(["cond_dice_expect", "cond_urn_payoff", "posterior_lot_expect"], weights=[40, 35, 25])[0]

    if sub == "cond_dice_expect":
        sides = rng.choice([6, 8])
        all_pairs = [(i, j) for i in range(1, sides + 1) for j in range(1, sides + 1)]
        cond_type = rng.choice(["min_geq", "both_even_or_sum_geq", "first_gt_second"])
        if cond_type == "min_geq":
            thr = rng.randint(3, sides - 1)
            sub_space = [(i, j) for (i, j) in all_pairs if min(i, j) >= thr]
            cond_nl = f"both dice show at least {thr}"
            cond_sym = f"{t('min')}(d1,d2) {t('geq')} {thr}"
        elif cond_type == "both_even_or_sum_geq":
            thr = sides + rng.randint(2, sides - 1)
            sub_space = [(i, j) for (i, j) in all_pairs if i + j >= thr]
            cond_nl = f"the sum of the two dice is at least {thr}"
            cond_sym = f"d1+d2 {t('geq')} {thr}"
        else:
            sub_space = [(i, j) for (i, j) in all_pairs if i > j]
            cond_nl = "the first die shows a strictly larger number than the second die"
            cond_sym = f"d1 {t('gt')} d2"
        if not sub_space:
            return None
        ask_prod = rng.random() < 0.35
        if ask_prod:
            vals = [i * j for (i, j) in sub_space]
            metric_nl = "two-die product X * Y"
            metric_sym = "d1*d2"
        else:
            vals = [i + j for (i, j) in sub_space]
            metric_nl = "two-die total X + Y"
            metric_sym = "d1+d2"
        tot_v = sum(vals)
        ev = Fraction(tot_v, len(sub_space))
        gold = fmt_rat(ev)
        cot = "\n".join([
            f"{t('given')} 2 fair {sides}-sided dice {t('sep')} {t('cond')} B:({cond_sym})",
            f"{t('step')} {t('card')} B {t('eq')} {len(sub_space)} {t('sep')} {t('prob')} each {t('eq')} 1/{len(sub_space)}",
            f"{t('step')} {t('sum')} ({metric_sym}) {t('in')} B {t('eq')} {tot_v}",
            f"{t('step')} {t('expect')} [{metric_sym} {t('cond')} B] {t('assign')} {tot_v} {t('div')} {len(sub_space)} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"{rng.choice(M_PEOPLE)} rolls two fair {sides}-sided dice X and Y (faces 1..{sides}). Conditioned on the event that {cond_nl}, "
            f"compute the conditional expectation of the {metric_nl} (as an integer or reduced fraction)."
        )
        ans = f"Over the {len(sub_space)} qualifying outcomes, the {metric_nl} sums to {tot_v}, so the conditional expectation is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "open_numeric")

    if sub == "cond_urn_payoff":
        g_cnt = rng.randint(2, 5)
        s_cnt = rng.randint(3, 6)
        g_val = rng.choice([10, 12, 15, 20])
        s_val = rng.choice([2, 4, 5])
        tot = g_cnt + s_cnt
        # Draw 2 tokens without replacement; condition on AT LEAST ONE being gold
        # Enumerate all unordered pairs
        items = ([g_val] * g_cnt) + ([s_val] * s_cnt)
        all_draws = list(itertools.combinations(range(tot), 2))
        cond_draws = [(i, j) for (i, j) in all_draws if i < g_cnt or j < g_cnt]
        n_both_g = math.comb(g_cnt, 2)
        n_one_g = g_cnt * s_cnt
        if len(cond_draws) != n_both_g + n_one_g:
            return None
        sum_pay = n_both_g * (2 * g_val) + n_one_g * (g_val + s_val)
        if sum(items[i] + items[j] for i, j in cond_draws) != sum_pay:
            return None
        ev = Fraction(sum_pay, len(cond_draws))
        gold = fmt_rat(ev)
        cot = "\n".join([
            f"{t('given')} urn ({g_cnt} gold@${g_val}, {s_cnt} silver@${s_val}) {t('sep')} draw 2 {t('sep')} {t('cond')} B:(g {t('geq')} 1)",
            f"{t('step')} c_2g {t('assign')} {g_cnt} {t('choose')} 2 {t('eq')} {n_both_g} (@${2*g_val}) {t('sep')} c_1g {t('assign')} {g_cnt}*{s_cnt} {t('eq')} {n_one_g} (@${g_val+s_val})",
            f"{t('step')} {t('card')} B {t('eq')} {len(cond_draws)} {t('sep')} {t('sum')} payoff {t('eq')} {sum_pay}",
            f"{t('step')} {t('expect')} [X {t('cond')} B] {t('assign')} {sum_pay} {t('div')} {len(cond_draws)} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        if rng.random() < 0.35:
            d_opts = [fmt_rat(ev + Fraction(d, len(cond_draws))) for d in (-3, -1, 1, 2, 4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, gold, d_opts, 4)
            if not opts:
                return None
            cot_mc = cot.replace(f"{t('ans')} {gold}", f"{t('ans')} {letter}")
            q = (
                f"In {rng.choice(M_CITIES)}, {rng.choice(M_PEOPLE)}'s coffer holds {g_cnt} gold medallions (${g_val} each) and {s_cnt} silver medallions (${s_val} each). "
                f"Two medallions are drawn together (no replacement). Conditioned on drawing at least one gold medallion, "
                f"find the expected combined value:\n{mc_blk}"
            )
            ans = f"Across {len(cond_draws)} conditioned draws ({n_both_g} with 2 gold, {n_one_g} with 1 gold), total value is {sum_pay}, giving {gold}. Answer: ({letter})"
            return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = (
            f"In {rng.choice(M_CITIES)}, {rng.choice(M_PEOPLE)}'s vault contains {g_cnt} gold discs (${g_val} each) and {s_cnt} silver discs (${s_val} each). "
            f"Two discs are sampled simultaneously (no replacement). Conditioned on the sample including at least one gold disc, "
            f"compute the conditional expectation of the combined payout (as an integer or reduced fraction)."
        )
        ans = f"There are {n_both_g} two-gold pairs and {n_one_g} one-gold pairs ({len(cond_draws)} total), with mean payoff {sum_pay}/{len(cond_draws)} = {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "open_numeric")

    # posterior_lot_expect
    k = rng.randint(4, 8)
    n_choose = math.comb(k, 2)
    v1, v2, v3 = rng.sample([10, 20, 30, 40, 50, 60], 3)
    w1, w2 = rng.randint(1, k - 2), rng.randint(1, k - 2)
    ev = Fraction(w1 * v1 + w2 * v2, w1 + w2)
    gold = fmt_rat(ev)
    cot = "\n".join([
        f"{t('given')} {t('prob')} weights ({w1},{w2}) {t('sep')} {t('choose')} space {n_choose} {t('sep')} {t('cond')} active:(E1 {t('or')} E2)",
        f"{t('step')} {t('prob')} (E1 {t('cond')} active) {t('eq')} {w1}/{w1+w2} {t('sep')} {t('prob')} (E2 {t('cond')} active) {t('eq')} {w2}/{w1+w2}",
        f"{t('step')} num {t('assign')} {w1} {t('mul')} {v1} {t('add')} {w2} {t('mul')} {v2} {t('eq')} {w1*v1 + w2*v2}",
        f"{t('step')} {t('expect')} [V {t('cond')} active] {t('assign')} {w1*v1 + w2*v2} {t('div')} {w1+w2} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    q = (
        f"In a dispatch lottery with C({k},2) = {n_choose} tickets, Tier 1 holds {w1} tickets paying ${v1}, Tier 2 holds {w2} tickets paying ${v2}, "
        f"and the remaining tickets pay ${v3}. Given that the winning ticket belongs to Tier 1 or Tier 2, "
        f"what is the conditional expected payout (as an integer or reduced fraction)?"
    )
    ans = f"Conditioned on Tier 1 or Tier 2 ({w1 + w2} tickets), the expected payout is ({w1}*{v1} + {w2}*{v2})/({w1 + w2}) = {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold, "open_numeric")


# ===========================================================================
# GROUP E: ALGEBRA / SEQUENCES (Types 19-22)
# ===========================================================================

# 19. equations_functions — solve/substitute, function composition (var/assign/subst/call/func/comp/inv/id/dom/cod/img/ker/deg/map_to/if/return/log)
def gen_equations_functions(rng: random.Random) -> dict | None:
    sub = rng.choices(["compose_poly_inv", "finite_map_img_ker", "log_exp_equation", "piecewise_func_solve"], weights=[30, 30, 20, 20])[0]

    if sub == "compose_poly_inv":
        a = rng.choice([2, 3, 4, 5])
        b = rng.randint(-8, 12)
        c = rng.choice([1, 2, 3])
        d = rng.randint(-6, 9)
        x0 = rng.randint(-3, 5)
        gx = c * (x0 ** 2) + d
        fgx = a * gx + b
        # Also verify f^{-1}(fgx) == gx
        x_sym = sp.Symbol("x")
        f_sp = a * x_sym + b
        g_sp = c * x_sym**2 + d
        if int(f_sp.subs(x_sym, g_sp.subs(x_sym, x0))) != fgx:
            return None
        cot = "\n".join([
            f"{t('given')} {t('func')} f({t('var')} x) {t('define')} {a}x+({b}) ({t('pow')} 1) {t('sep')} g(x) {t('define')} {c}x^2+({d}) ({t('pow')} 2)",
            f"{t('step')} {t('call')} g({x0}) {t('subst')} x {t('assign')} {x0} {t('return')} {gx}",
            f"{t('step')} {t('call')} (f o g)({x0}) {t('eq')} {t('call')} f({gx}) {t('return')} {fgx}",
            f"{t('check')} {t('func')} f({fgx}) {t('eq')} {gx} {t('and')} ({t('func')} f {t('call')} f) {t('eq')} {t('eq')} {t('therefore')} {t('ans')} {fgx} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, fgx, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(fgx), dists, 4)
            if not opts:
                return None
            cot_mc = cot.replace(f"{t('ans')} {fgx}", f"{t('ans')} {letter}")
            q = f"Let f(x) = {a}x + ({b}) and g(x) = {c}x^2 + ({d}). Evaluate the composite function (f o g)({x0}) = f(g({x0})):\n{mc_blk}"
            ans = f"First g({x0}) = {gx}, and then f({gx}) = {fgx}. Answer: ({letter})"
            return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"Given the functions f(x) = {a}x + ({b}) and g(x) = {c}x^2 + ({d}), compute the exact value of f(g({x0}))."
        ans = f"Substituting x = {x0} gives g({x0}) = {gx}, and f({gx}) = {fgx}. Answer: {fgx}"
        return _make_item(q, cot, ans, str(fgx), "open_numeric")

    if sub == "finite_map_img_ker":
        m = rng.choice([6, 8, 9, 10, 12])
        a = rng.choice([2, 3, 4, 6])
        dom_vals = list(range(m))
        img_set = sorted({(a * x) % m for x in dom_vals})
        ker_set = sorted([x for x in dom_vals if (a * x) % m == 0])
        ask_ker = rng.random() < 0.5
        gold = fmt_set(set(ker_set if ask_ker else img_set))
        cot = "\n".join([
            f"{t('given')} {t('func')} T({t('var')} x) {t('define')} ({a}x) {t('mod')} {m} {t('sep')} {t('set')} D {t('assign')} 0..{m-1} {t('sep')} {t('covers')} C {t('assign')} 0..{m-1}",
            f"{t('step')} {t('call')} T {t('subst')} x {t('in')} D {t('return')} {t('map')} T {t('eq')} {fmt_set(set(img_set))}",
            f"{t('step')} {t('disjoint')} T {t('assign')} {{x {t('in')} D : T(x) {t('eq')} 0}} {t('eq')} {fmt_set(set(ker_set))}",
            f"{t('check')} {t('card')} {t('map')} * {t('card')} {t('disjoint')} {t('eq')} {len(img_set)*len(ker_set)} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        if ask_ker:
            q = (
                f"Consider the modular linear homomorphism T(x) = ({a}x) mod {m} with domain D = {{0, 1, ..., {m-1}}}. "
                f"Write the kernel ker(T) = {{x in D : T(x) = 0}} as a sorted set literal."
            )
            ans = f"The elements x in D satisfying ({a}x) mod {m} = 0 form {gold}. Answer: {gold}"
        else:
            q = (
                f"Consider the finite function T(x) = ({a}x) mod {m} defined on domain D = {{0, 1, ..., {m-1}}}. "
                f"Write the image img(T) = {{T(x) : x in D}} as a sorted set literal."
            )
            ans = f"Evaluating T(x) across D yields the image set {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "set_list_grid")

    if sub == "log_exp_equation":
        base = rng.choice([2, 3, 4, 5])
        k_exp = rng.randint(2, 4)
        a_coef = rng.randint(2, 6)
        b_off = rng.randint(-10, 15)
        target_pow = base ** k_exp
        # Ensure (target_pow - b_off) is divisible by a_coef
        rem = (target_pow - b_off) % a_coef
        if rem != 0:
            b_off -= rem
        x_sol = (target_pow - b_off) // a_coef
        if a_coef * x_sol + b_off != target_pow or x_sol <= 0:
            return None
        if _floor_log_exact(base, a_coef * x_sol + b_off) != k_exp:
            return None
        cot = "\n".join([
            f"{t('given')} {t('func')} {t('log')}_{base}({a_coef}*{t('var')} x + ({b_off})) {t('eq')} {k_exp}",
            f"{t('step')} {t('func')} {t('log')}_{base} {t('impl')} {a_coef}*x + ({b_off}) {t('assign')} {base} {t('pow')} {k_exp} {t('eq')} {target_pow}",
            f"{t('step')} {a_coef}*x {t('assign')} {target_pow} {t('sub')} ({b_off}) {t('eq')} {target_pow - b_off}",
            f"{t('step')} {t('subst')} x {t('assign')} {target_pow - b_off} {t('div')} {a_coef} {t('return')} {x_sol} {t('therefore')} {t('ans')} {x_sol} {t('qed')}",
        ])
        q = f"Solve for the integer x in the logarithmic equation: log_{base}({a_coef}x + ({b_off})) = {k_exp}."
        ans = f"Exponentiating base {base} gives {a_coef}x + ({b_off}) = {target_pow}, so x = {x_sol}. Answer: {x_sol}"
        return _make_item(q, cot, ans, str(x_sol), "open_numeric")

    # piecewise_func_solve
    thr = rng.randint(3, 8)
    m1, c1 = rng.randint(2, 5), rng.randint(1, 9)
    m2, c2 = rng.randint(2, 5), rng.randint(2, 10)
    x1 = rng.randint(0, thr - 1)
    x2 = rng.randint(thr, thr + 6)
    v1 = m1 * x1 + c1
    v2 = m2 * x2 - c2
    tot = v1 + v2
    cot = "\n".join([
        f"{t('given')} {t('func')} h({t('var')} x): {t('if')} x {t('lt')} {thr} {t('return')} {m1}x+{c1} else {t('return')} {m2}x-{c2}",
        f"{t('step')} {t('call')} h({x1}): {t('subst')} {x1} {t('lt')} {thr} {t('return')} {m1}*{x1}+{c1} {t('eq')} {v1}",
        f"{t('step')} {t('call')} h({x2}): {t('subst')} {x2} {t('geq')} {thr} {t('return')} {m2}*{x2}-{c2} {t('eq')} {v2}",
        f"{t('step')} out {t('assign')} {v1} {t('add')} {v2} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
    ])
    q = (
        f"A piecewise function h(x) is defined by h(x) = {m1}x + {c1} when x < {thr}, and h(x) = {m2}x - {c2} when x >= {thr}. "
        f"Evaluate h({x1}) + h({x2})."
    )
    ans = f"Since {x1} < {thr}, h({x1}) = {v1}; since {x2} >= {thr}, h({x2}) = {v2}; their sum is {tot}. Answer: {tot}"
    return _make_item(q, cot, ans, str(tot), "open_numeric")


# 20. sequences_series — arithmetic/geometric sequences, sums (recur/index/sum/range/slice/prod)
def gen_sequences_series(rng: random.Random) -> dict | None:
    sub = rng.choices(["arith_slice_sum", "geom_series_prod", "quadratic_range_sum"], weights=[40, 35, 25])[0]

    if sub == "arith_slice_sum":
        a1 = rng.randint(3, 18)
        d = rng.randint(3, 9)
        n = rng.randint(8, 12)
        seq = [a1 + i * d for i in range(n)]
        l_idx = rng.randint(2, 4)  # 1-based
        r_idx = rng.randint(l_idx + 2, n - 1)
        sub_slice = seq[l_idx - 1 : r_idx]
        s_val = sum(sub_slice)
        # Gauss formula check
        cnt = r_idx - l_idx + 1
        if cnt * (seq[l_idx - 1] + seq[r_idx - 1]) // 2 != s_val:
            return None
        cot = "\n".join([
            f"{t('given')} {t('recur')} a_k {t('assign')} a_{{k-1}} {t('add')} {d} {t('sep')} {t('index')} a_1 {t('eq')} {a1}",
            f"{t('step')} {t('index')} a_{l_idx} {t('eq')} {seq[l_idx-1]} {t('sep')} {t('index')} a_{r_idx} {t('eq')} {seq[r_idx-1]}",
            f"{t('step')} {t('slice')} a[{l_idx}..{r_idx}] {t('in')} {t('range')} {l_idx}..{r_idx} {t('eq')} {sub_slice}",
            f"{t('step')} {t('sum')} S {t('assign')} {cnt} {t('mul')} ({seq[l_idx-1]} {t('add')} {seq[r_idx-1]}) {t('div')} 2 {t('eq')} {s_val} {t('therefore')} {t('ans')} {s_val} {t('qed')}",
        ])
        q = (
            f"An arithmetic sequence starts with a_1 = {a1} and increases by a common difference of d = {d} per term. "
            f"What is the sum of the slice of terms from a_{l_idx} through a_{r_idx} inclusive?"
        )
        ans = f"The terms from a_{l_idx} = {seq[l_idx-1]} to a_{r_idx} = {seq[r_idx-1]} ({cnt} terms) sum to {s_val}. Answer: {s_val}"
        return _make_item(q, cot, ans, str(s_val), "open_numeric")

    if sub == "geom_series_prod":
        a1 = rng.randint(2, 5)
        r = rng.choice([2, 3])
        n = rng.randint(4, 6)
        seq = [a1 * (r ** i) for i in range(n)]
        s_val = sum(seq)
        if a1 * (r**n - 1) // (r - 1) != s_val:
            return None
        p_first3 = seq[0] * seq[1] * seq[2]
        ask_prod = rng.random() < 0.35
        gold_v = p_first3 if ask_prod else s_val
        cot = "\n".join([
            f"{t('given')} {t('recur')} g_k {t('assign')} {r} {t('mul')} g_{{k-1}} {t('sep')} {t('index')} g_1 {t('eq')} {a1} {t('sep')} {t('range')} 1..{n}",
            f"{t('step')} terms {t('assign')} {seq} {t('sep')} {t('index')} g_{n} {t('eq')} {seq[-1]}",
            f"{t('step')} {t('sum')} S_{n} {t('eq')} {s_val} {t('sep')} {t('prod')} g[1..3] {t('eq')} {p_first3}",
            f"{t('therefore')} {t('ans')} {gold_v} {t('qed')}",
        ])
        if ask_prod:
            q = f"In the geometric sequence with g_1 = {a1} and common ratio r = {r}, what is the product g_1 * g_2 * g_3 of the first three terms?"
            ans = f"The first three terms are {seq[0]}, {seq[1]}, {seq[2]}, whose product is {p_first3}. Answer: {p_first3}"
        else:
            q = f"Compute the sum of the first {n} terms of the geometric sequence with initial term g_1 = {a1} and common ratio r = {r}."
            ans = f"Summing {seq} yields {s_val}. Answer: {s_val}"
        return _make_item(q, cot, ans, str(gold_v), "open_numeric")

    # quadratic_range_sum
    c2 = rng.randint(1, 3)
    c1 = rng.randint(-2, 4)
    c0 = rng.randint(1, 6)
    n = rng.randint(4, 6)
    seq = [c2 * (k ** 2) + c1 * k + c0 for k in range(1, n + 1)]
    s_val = sum(seq)
    k_sym = sp.Symbol("k", integer=True)
    if int(sp.summation(c2 * k_sym**2 + c1 * k_sym + c0, (k_sym, 1, n))) != s_val:
        return None
    cot = "\n".join([
        f"{t('given')} {t('index')} a_k {t('assign')} {c2}k^2+({c1})k+{c0} {t('sep')} k {t('in')} {t('range')} 1..{n}",
        f"{t('step')} {t('recur')} eval {t('range')} 1..{n} {t('eq')} {seq}",
        f"{t('step')} {t('sum')} total {t('assign')} {'+'.join(str(x) for x in seq)} {t('eq')} {s_val}",
        f"{t('therefore')} {t('ans')} {s_val} {t('qed')}",
    ])
    q = f"For the sequence defined by a_k = {c2}k^2 + ({c1})k + {c0}, compute the sum of the terms for k = 1 to {n}."
    ans = f"Evaluating a_1 through a_{n} gives {seq}, which sum to {s_val}. Answer: {s_val}"
    return _make_item(q, cot, ans, str(s_val), "open_numeric")


# 21. recurrences — linear/quadratic recurrences (recur/call/induce/index/return/next)
def gen_recurrences(rng: random.Random) -> dict | None:
    sub = rng.choices(["second_order_linear", "induce_affine_recur", "parity_branch_recur"], weights=[40, 35, 25])[0]

    if sub == "second_order_linear":
        a0 = rng.randint(1, 4)
        a1 = rng.randint(2, 5)
        p = rng.choice([1, 2, 3])
        q_c = rng.choice([-1, 1, 2])
        add_c = rng.randint(0, 3)
        n = rng.choice([4, 5])
        seq = [a0, a1]
        for k in range(2, n + 1):
            seq.append(p * seq[k - 1] + q_c * seq[k - 2] + add_c)
        # Independent iterative recompute
        v0, v1 = a0, a1
        for _ in range(2, n + 1):
            v0, v1 = v1, p * v1 + q_c * v0 + add_c
        if v1 != seq[n]:
            return None
        cot = "\n".join([
            f"{t('given')} {t('recur')} R(n) {t('assign')} {p}*R(n-1) + ({q_c})*R(n-2) + {add_c} {t('sep')} {t('index')} R(0)={a0}, R(1)={a1}",
            f"{t('step')} {t('call')} R(2) {t('eq')} {seq[2]} {t('sep')} {t('call')} R(3) {t('eq')} {seq[3]}",
            f"{t('step')} {t('next')} {t('call')} R({n}) {t('return')} {seq[n]} {t('sep')} {t('induce')} trace={seq}",
            f"{t('therefore')} {t('ans')} {seq[n]} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, seq[n], k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(seq[n]), dists, 4)
            if not opts:
                return None
            q = (
                f"A sequence satisfies R(0) = {a0}, R(1) = {a1}, and R(n) = {p}*R(n-1) + ({q_c})*R(n-2) + {add_c} for n >= 2. "
                f"What is the value of R({n})?\n{mc_blk}"
            )
            ans = f"Iterating the recurrence gives R(2..{n}) = {seq[2:]}, so R({n}) = {seq[n]}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"Given R(0) = {a0}, R(1) = {a1}, and the recurrence R(n) = {p}*R(n-1) + ({q_c})*R(n-2) + {add_c} for n >= 2, compute R({n})."
        ans = f"Stepping from R(0)={a0}, R(1)={a1} yields {seq}, so R({n}) = {seq[n]}. Answer: {seq[n]}"
        return _make_item(q, cot, ans, str(seq[n]), "open_numeric")

    if sub == "induce_affine_recur":
        mult = rng.choice([2, 3])
        offset = rng.randint(-4, 7)
        a1 = rng.randint(2, 8)
        seq = [a1]
        for _ in range(5):
            seq.append(mult * seq[-1] + offset)
        # Ensure non-constant and unique affine fit from first 3 terms
        if seq[1] == seq[0] or (seq[2] - seq[1]) != mult * (seq[1] - seq[0]):
            return None
        shown = seq[:4]
        nxt = seq[4]
        cot = "\n".join([
            f"{t('given')} prefix {shown} {t('sep')} {t('find')} {t('next')} {t('index')} a_5",
            f"{t('step')} {t('induce')} {t('recur')} f(x) {t('assign')} {mult}*x + ({offset})",
            f"{t('step')} {t('check')} {t('call')} f({shown[0]})={shown[1]} {t('and')} {t('call')} f({shown[2]})={shown[3]}",
            f"{t('step')} {t('next')} a_5 {t('assign')} {t('call')} f({shown[3]}) {t('return')} {nxt} {t('therefore')} {t('ans')} {nxt} {t('qed')}",
        ])
        q = (
            f"The first four terms of a sequence governed by a first-order affine recurrence a_{{n+1}} = c * a_n + d "
            f"are {', '.join(str(x) for x in shown)}. Induce the recurrence and predict the next term a_5."
        )
        ans = f"The recurrence is a_{{n+1}} = {mult}*a_n + ({offset}), so the 5th term is {mult}*{shown[3]} + ({offset}) = {nxt}. Answer: {nxt}"
        return _make_item(q, cot, ans, str(nxt), "next_item_prediction")

    # parity_branch_recur
    a0 = rng.randint(2, 7)
    add_even = rng.randint(3, 8)
    mul_odd = rng.choice([2, 3])
    sub_odd = rng.randint(1, 5)
    seq = [a0]
    for k in range(1, 6):
        prev = seq[-1]
        if k % 2 == 1:
            seq.append(prev * mul_odd - sub_odd)
        else:
            seq.append(prev + add_even)
    ans_v = seq[5]
    cot = "\n".join([
        f"{t('given')} {t('recur')} F(0)={a0} {t('sep')} odd k: {mul_odd}*F(k-1)-{sub_odd} {t('sep')} even k: F(k-1)+{add_even}",
        f"{t('step')} {t('induce')} {t('call')} F(1)={seq[1]}, F(2)={seq[2]}, F(3)={seq[3]}",
        f"{t('step')} {t('call')} F(4)={seq[4]} {t('sep')} {t('next')} {t('index')} F(5) {t('return')} {ans_v}",
        f"{t('therefore')} {t('ans')} {ans_v} {t('qed')}",
    ])
    q = (
        f"A sequence starts at F(0) = {a0}. For k >= 1, if k is odd then F(k) = {mul_odd}*F(k-1) - {sub_odd}; "
        f"if k is even then F(k) = F(k-1) + {add_even}. What is F(5)?"
    )
    ans = f"Computing F(1..5) gives {seq[1:]}, so F(5) = {ans_v}. Answer: {ans_v}"
    return _make_item(q, cot, ans, str(ans_v), "open_numeric")


# 22. floor_log_sums — floor/log summations (floor/log/range/sum/map/interval)
def gen_floor_log_sums(rng: random.Random) -> dict | None:
    sub = rng.choices(["floor_log_range", "digit_count_powers", "combined_floor_log"], weights=[45, 30, 25])[0]

    if sub == "floor_log_range":
        base = rng.choice([2, 3, 4])
        c = rng.randint(1, 4)
        d = rng.randint(1, 9)
        lo = rng.randint(1, 3)
        hi = lo + rng.randint(4, 6)
        terms = [_floor_log_exact(base, c * k + d) for k in range(lo, hi + 1)]
        # Verify each term via base^t <= c*k+d < base^(t+1)
        for k, tv in zip(range(lo, hi + 1), terms):
            if not (base ** tv <= c * k + d < base ** (tv + 1)):
                return None
        s_val = sum(terms)
        cot = "\n".join([
            f"{t('given')} {t('range')} k {t('in')} {t('interval')} [{lo},{hi}] {t('sep')} f(k) {t('assign')} {t('floor')} ({t('log')}_{base}({c}k+{d}))",
            f"{t('step')} {t('map')} f({lo}..{hi}) {t('eq')} {terms}",
            f"{t('step')} {t('sum')} S {t('assign')} {'+'.join(str(x) for x in terms)} {t('eq')} {s_val}",
            f"{t('therefore')} {t('ans')} {s_val} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, s_val, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(s_val), dists, 4)
            if not opts:
                return None
            q = f"Evaluate the summation: sum_{{k={lo}}}^{{{hi}}} floor(log_{base}({c}k + {d})):\n{mc_blk}"
            ans = f"The individual floor(log_{base}) values are {terms}, which sum to {s_val}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"Compute the exact integer value of sum_{{k={lo}}}^{{{hi}}} floor(log_{base}({c}*k + {d}))."
        ans = f"For k = {lo}..{hi}, floor(log_{base}({c}k+{d})) evaluates to {terms}, summing to {s_val}. Answer: {s_val}"
        return _make_item(q, cot, ans, str(s_val), "open_numeric")

    if sub == "digit_count_powers":
        base = rng.choice([2, 3, 5, 10])
        nums = sorted(rng.sample([rng.randint(2, 450) for _ in range(12)], 5))
        if len(nums) != 5:
            return None
        digs = [_floor_log_exact(base, x) + 1 for x in nums]
        tot_d = sum(digs)
        cot = "\n".join([
            f"{t('given')} nums {nums} {t('sep')} base {base} {t('sep')} {t('range')} 1..5",
            f"{t('step')} len(x) {t('assign')} {t('floor')} ({t('log')}_{base}(x)) {t('add')} 1",
            f"{t('step')} {t('map')} digits {t('eq')} {digs}",
            f"{t('step')} {t('sum')} total {t('assign')} {'+'.join(str(x) for x in digs)} {t('eq')} {tot_d} {t('therefore')} {t('ans')} {tot_d} {t('qed')}",
        ])
        q = (
            f"Recall that a positive integer x requires floor(log_{base}(x)) + 1 digits in base {base}. "
            f"How many total base-{base} digits are required across all five integers in {nums}?"
        )
        ans = f"Their base-{base} digit lengths are {digs}, totaling {tot_d} digits. Answer: {tot_d}"
        return _make_item(q, cot, ans, str(tot_d), "how_many")

    # combined_floor_log
    m = rng.randint(4, 6)
    p = rng.randint(3, 7)
    q_d = rng.choice([3, 4, 5])
    t1 = [(p * k) // q_d for k in range(1, m + 1)]
    t2 = [_floor_log_exact(2, 2 ** k + k) for k in range(1, m + 1)]
    tot = sum(t1) + sum(t2)
    cot = "\n".join([
        f"{t('given')} k {t('in')} {t('range')} 1..{m} {t('sep')} {t('floor')} ({p}k/{q_d}) {t('add')} {t('floor')} ({t('log')}_2(2^k+k))",
        f"{t('step')} {t('map')} A {t('assign')} {t('floor')} ({p}k/{q_d}) {t('eq')} {t1}",
        f"{t('step')} {t('map')} B {t('assign')} {t('floor')} ({t('log')}_2(2^k+k)) {t('eq')} {t2}",
        f"{t('step')} {t('sum')} out {t('assign')} {sum(t1)} {t('add')} {sum(t2)} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
    ])
    q = f"Evaluate sum_{{k=1}}^{{{m}}} ( floor({p}k / {q_d}) + floor(log_2(2^k + k)) )."
    ans = f"The first floor terms sum to {sum(t1)} and the log_2 floor terms sum to {sum(t2)}, giving {tot}. Answer: {tot}"
    return _make_item(q, cot, ans, str(tot), "open_numeric")


# ===========================================================================
# GROUP F: GEOMETRY / SPATIAL (Types 23-26)
# ===========================================================================

# 23. geometric_shapes — vertices, sides, closure, area from paths (pos/dist/angle/area/card/translate/scale/recall)
def gen_geometric_shapes(rng: random.Random) -> dict | None:
    sub = rng.choices(["l_shape_path_area", "scaled_rect_path", "regular_polygon_angles"], weights=[45, 30, 25])[0]

    if sub == "l_shape_path_area":
        ox, oy = rng.randint(1, 8), rng.randint(1, 8)
        w1 = rng.randint(3, 9)
        w2 = rng.randint(3, 9)
        h1 = rng.randint(3, 9)
        h2 = rng.randint(3, 9)
        W = w1 + w2
        H = h1 + h2
        pts = [(ox, oy), (ox + W, oy), (ox + W, oy + h1), (ox + w1, oy + h1), (ox + w1, oy + H), (ox, oy + H)]
        area_2 = _shoelace_area_twice(pts)
        area_exact = w1 * H + w2 * h1
        if area_2 != 2 * area_exact:
            return None
        perim = 2 * (W + H)
        ask_perim = rng.random() < 0.35
        gold_v = perim if ask_perim else area_exact
        path_str = " -> ".join(f"({x},{y})" for x, y in pts + [(ox, oy)])
        cot = "\n".join([
            f"{t('given')} {t('pos')} vertices {t('card')} 6 {t('sep')} {t('angle')} 90 deg orthogonal {t('sep')} {t('translate')} closed",
            f"{t('step')} {t('dist')} sides [{W},{h1},{w2},{h2},{w1},{H}] {t('sep')} perim {t('eq')} {perim}",
            f"{t('step')} {t('area')} L_shape {t('assign')} ({w1}*{H}) {t('add')} ({w2}*{h1}) {t('eq')} {area_exact}",
            f"{t('check')} shoelace {t('area')} {t('eq')} {area_exact} {t('therefore')} {t('ans')} {gold_v} {t('qed')}",
        ])
        if ask_perim:
            q = f"In {rng.choice(M_CITIES)} plot #{rng.randint(100,999)}, a 6-corner L-shaped boundary follows: {path_str}. Compute its outer perimeter."
            ans = f"Summing the 6 orthogonal side lengths gives {W} + {h1} + {w2} + {h2} + {w1} + {H} = {perim}. Answer: {perim}"
        else:
            q = f"In {rng.choice(M_CITIES)} plot #{rng.randint(100,999)}, a 6-corner L-shaped boundary connects: {path_str}. Compute the interior area enclosed."
            ans = f"Decomposing the L-shape into two rectangles gives {w1}*{H} + {w2}*{h1} = {area_exact}. Answer: {area_exact}"
        return _make_item(q, cot, ans, str(gold_v), "open_numeric")

    if sub == "scaled_rect_path":
        x0, y0 = rng.randint(1, 5), rng.randint(1, 5)
        w, h = rng.randint(3, 10), rng.randint(3, 10)
        k_scale = rng.choice([2, 3, 4])
        pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        base_area = w * h
        scaled_area = base_area * (k_scale ** 2)
        if _shoelace_area_twice(pts) * (k_scale ** 2) != 2 * scaled_area:
            return None
        path_str = " -> ".join(f"({x},{y})" for x, y in pts + [(x0, y0)])
        cot = "\n".join([
            f"{t('given')} {t('pos')} path {path_str} {t('sep')} {t('card')} sides {t('eq')} 4 {t('sep')} {t('angle')} 90",
            f"{t('step')} {t('translate')} dx {t('dist')} {w} {t('sep')} dy {t('dist')} {h} {t('sep')} {t('area')} A0 {t('eq')} {base_area}",
            f"{t('step')} {t('scale')} factor k {t('assign')} {k_scale} {t('impl')} {t('area')} A1 {t('assign')} {base_area} {t('mul')} {k_scale}^2 {t('eq')} {scaled_area}",
            f"{t('therefore')} {t('ans')} {scaled_area} {t('qed')}",
        ])
        q = (
            f"A blueprint polygon follows the closed path {path_str}. If every linear dimension of the shape is scaled "
            f"by a factor of {k_scale}, what is the area of the scaled shape?"
        )
        ans = f"The base {w}x{h} rectangle has area {base_area}; scaling by {k_scale} multiplies area by {k_scale}^2 = {k_scale**2}, giving {scaled_area}. Answer: {scaled_area}"
        return _make_item(q, cot, ans, str(scaled_area), "open_numeric")

    # regular_polygon_angles
    n_sides = rng.choice([5, 6, 8, 9, 10, 12, 15, 18, 20])
    sum_int = (n_sides - 2) * 180
    each_int = sum_int // n_sides
    each_ext = 360 // n_sides
    if each_int + each_ext != 180:
        return None
    ask_int = rng.random() < 0.65
    gold_v = each_int if ask_int else sum_int
    cot = "\n".join([
        f"{t('given')} regular polygon {t('card')} n {t('assign')} {n_sides} {t('sep')} {t('pos')} vertices {n_sides}",
        f"{t('step')} {t('recall')} sum_angles {t('assign')} (n {t('sub')} 2) {t('mul')} 180 {t('eq')} {sum_int} {t('angle')} deg",
        f"{t('step')} {t('angle')} interior {t('assign')} {sum_int} {t('div')} {n_sides} {t('eq')} {each_int} {t('sep')} ext {t('eq')} {each_ext}",
        f"{t('check')} {each_int} {t('add')} {each_ext} {t('eq')} 180 {t('therefore')} {t('ans')} {gold_v} {t('qed')}",
    ])
    if ask_int:
        q = f"A regular convex polygon has {n_sides} equal sides and {n_sides} vertices. What is the degree measure of each interior angle?"
        ans = f"Each interior angle measures ({n_sides} - 2) * 180 / {n_sides} = {each_int} degrees. Answer: {each_int}"
    else:
        q = f"A closed convex polygon has {n_sides} vertices. What is the sum (in degrees) of all its interior angles?"
        ans = f"The interior angles of an {n_sides}-gon sum to ({n_sides} - 2) * 180 = {sum_int} degrees. Answer: {sum_int}"
    return _make_item(q, cot, ans, str(gold_v), "open_numeric")


# 24. coordinate_geometry — distance, midpoint, slope (pos/dist/angle/sqrt/translate/area/tuple)
def gen_coordinate_geometry(rng: random.Random) -> dict | None:
    sub = rng.choices(["pythag_translate_dist", "midpoint_manhattan", "right_triangle_area_angle"], weights=[45, 30, 25])[0]
    triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (6, 8, 10), (9, 12, 15), (12, 16, 20), (15, 20, 25)]

    if sub == "pythag_translate_dist":
        dx, dy, hyp = rng.choice(triples)
        if rng.random() < 0.5:
            dx, dy = dy, dx
        sx = rng.choice([-1, 1]) * dx
        sy = rng.choice([-1, 1]) * dy
        x1, y1 = rng.randint(-6, 8), rng.randint(-6, 8)
        tx, ty = rng.randint(-5, 5), rng.randint(-5, 5)
        x2, y2 = x1 + tx, y1 + ty
        x3, y3 = x2 + sx, y2 + sy
        d_sq = (x3 - x2) ** 2 + (y3 - y2) ** 2
        d_val = math.isqrt(d_sq)
        if d_val * d_val != d_sq or d_val != hyp:
            return None
        cot = "\n".join([
            f"{t('given')} {t('pos')} P0 {t('assign')} {t('term')} ({x1},{y1}) {t('sep')} Q {t('assign')} ({x3},{y3})",
            f"{t('step')} {t('translate')} P1 {t('assign')} P0 + ({tx},{ty}) {t('eq')} ({x2},{y2})",
            f"{t('step')} dx {t('assign')} {x3} {t('sub')} ({x2}) {t('eq')} {sx} {t('sep')} dy {t('assign')} {y3} {t('sub')} ({y2}) {t('eq')} {sy}",
            f"{t('step')} {t('dist')} d {t('assign')} {t('sqrt')} ({sx*sx} {t('add')} {sy*sy}) {t('eq')} {t('sqrt')} {d_sq} {t('eq')} {d_val} {t('therefore')} {t('ans')} {d_val} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, d_val, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(d_val), dists, 4)
            if not opts:
                return None
            q = (
                f"Point P starts at ({x1}, {y1}) and is translated by vector ({tx}, {ty}) to P'. "
                f"What is the Euclidean distance between P' and Q = ({x3}, {y3})?\n{mc_blk}"
            )
            ans = f"P' = ({x2}, {y2}), and sqrt(({sx})^2 + ({sy})^2) = sqrt({d_sq}) = {d_val}. Answer: ({letter})"
            return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = (
            f"On the Cartesian plane, beacon P at ({x1}, {y1}) shifts by ({tx}, {ty}) to a new position P'. "
            f"What is the exact Euclidean distance from P' to station Q at ({x3}, {y3})?"
        )
        ans = f"P' is at ({x2}, {y2}), and distance to ({x3}, {y3}) is sqrt({sx}^2 + {sy}^2) = {d_val}. Answer: {d_val}"
        return _make_item(q, cot, ans, str(d_val), "open_numeric")

    if sub == "midpoint_manhattan":
        mx, my = rng.randint(-6, 10), rng.randint(-6, 10)
        hx, hy = rng.randint(2, 9), rng.randint(2, 9)
        x1, y1 = mx - hx, my - hy
        x2, y2 = mx + hx, my + hy
        if (x1 + x2) // 2 != mx or (y1 + y2) // 2 != my:
            return None
        gold = f"({mx}, {my})"
        cot = "\n".join([
            f"{t('given')} {t('pos')} A {t('assign')} {t('term')} ({x1},{y1}) {t('sep')} B {t('assign')} ({x2},{y2})",
            f"{t('step')} mx {t('assign')} ({x1} {t('add')} {x2}) {t('div')} 2 {t('eq')} {mx} {t('sep')} my {t('assign')} ({y1} {t('add')} {y2}) {t('div')} 2 {t('eq')} {my}",
            f"{t('step')} {t('dist')} half_span {t('eq')} {t('sqrt')} ({hx*hx}+{hy*hy}) {t('sep')} {t('pos')} M {t('eq')} {gold}",
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = f"What are the (x, y) coordinates of the midpoint M of the segment connecting A = ({x1}, {y1}) and B = ({x2}, {y2})?"
        ans = f"Averaging the coordinates gives (({x1}+{x2})/2, ({y1}+{y2})/2) = {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "set_list_grid")

    # right_triangle_area_angle
    a, b, c = rng.choice(triples)
    if (a * b) % 2 != 0:
        return None
    x0, y0 = rng.randint(0, 6), rng.randint(0, 6)
    pts = [(x0, y0), (x0 + a, y0), (x0, y0 + b)]
    area_v = (a * b) // 2
    if _shoelace_area_twice(pts) != 2 * area_v:
        return None
    cot = "\n".join([
        f"{t('given')} {t('pos')} A({x0},{y0}), B({x0+a},{y0}), C({x0},{y0+b}) {t('sep')} {t('angle')} A {t('eq')} 90 deg",
        f"{t('step')} {t('dist')} AB {t('eq')} {a} {t('sep')} {t('dist')} AC {t('eq')} {b} {t('sep')} {t('dist')} BC {t('eq')} {t('sqrt')} ({a*a}+{b*b}) {t('eq')} {c}",
        f"{t('step')} {t('area')} T {t('assign')} ({a} {t('mul')} {b}) {t('div')} 2 {t('eq')} {area_v}",
        f"{t('therefore')} {t('ans')} {area_v} {t('qed')}",
    ])
    q = f"A triangle has vertices at A = ({x0}, {y0}), B = ({x0 + a}, {y0}), and C = ({x0}, {y0 + b}). What is the area of triangle ABC?"
    ans = f"Legs AB = {a} and AC = {b} meet at a 90-degree angle at A, so the area is ({a} * {b}) / 2 = {area_v}. Answer: {area_v}"
    return _make_item(q, cot, ans, str(area_v), "open_numeric")


# 25. spatial_navigate — position+heading under moves/turns (state/pos/angle/translate/rotate/dist/loop/repeat)
_DIRS_NAV = [(0, 1, 0, "North"), (1, 0, 90, "East"), (0, -1, 180, "South"), (-1, 0, 270, "West")]

def gen_spatial_navigate(rng: random.Random) -> dict | None:
    sub = rng.choices(["step_turn_trace", "back_at_start", "repeated_patrol_loop"], weights=[45, 30, 25])[0]
    rover = rng.choice(["rover", "courier drone", "autonomous cart", "submersible", "survey bot"])

    if sub == "back_at_start":
        is_closed = rng.choice([True, False])
        d0 = rng.randint(0, 3)
        if is_closed:
            w, h = rng.randint(3, 9), rng.randint(3, 9)
            turn = rng.choice([1, -1])  # +90 right or -90 left
            t_word = "rotate +90 deg CW" if turn == 1 else "rotate -90 deg CCW"
            cmds = [("move", w), ("turn", turn), ("move", h), ("turn", turn), ("move", w), ("turn", turn), ("move", h)]
            nl_steps = [f"advance {w} m", t_word, f"advance {h} m", t_word, f"advance {w} m", t_word, f"advance {h} m"]
        else:
            w, h = rng.randint(3, 9), rng.randint(3, 9)
            w2 = w + rng.choice([-2, -1, 1, 2, 3])
            turn = rng.choice([1, -1])
            t_word = "rotate +90 deg CW" if turn == 1 else "rotate -90 deg CCW"
            cmds = [("move", w), ("turn", turn), ("move", h), ("turn", turn), ("move", w2)]
            nl_steps = [f"advance {w} m", t_word, f"advance {h} m", t_word, f"advance {w2} m"]

        x, y, hd = 0, 0, d0
        for act, val in cmds:
            if act == "move":
                dx, dy, _, _ = _DIRS_NAV[hd]
                x += dx * val
                y += dy * val
            else:
                hd = (hd + val) % 4
        back = (x == 0 and y == 0)
        if back != is_closed:
            return None
        manhattan = abs(x) + abs(y)
        gold = "Yes" if back else "No"
        cot = "\n".join([
            f"{t('given')} {t('state')} {t('pos')}(0,0) {t('angle')} {_DIRS_NAV[d0][2]} deg ({_DIRS_NAV[d0][3]})",
            f"{t('step')} {t('loop')} steps: {t('translate')} + {t('rotate')} 90 deg",
            f"{t('step')} final {t('state')} {t('pos')}({x},{y}) {t('angle')} {_DIRS_NAV[hd][2]} deg {t('sep')} {t('dist')} {manhattan}",
            f"{t('check')} ({x},{y}) {t('eq')} (0,0) {t('eq')} {t('true') if back else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"In {rng.choice(M_CITIES)} bay #{rng.randint(100,999)}, {rng.choice(M_PEOPLE)}'s {rover} begins at (0, 0) heading {_DIRS_NAV[d0][3]} and runs: {'; '.join(nl_steps)}. "
            f"Does the {rover} return to origin (0, 0)? Answer Yes or No."
        )
        ans = f"Simulating the moves and turns ends at ({x}, {y}), so it {'returns' if back else 'does not return'} to (0, 0). Answer: {gold}"
        return _make_item(q, cot, ans, gold, "true_false_yes_no")

    if sub == "repeated_patrol_loop":
        d0 = 0  # North (0, +1)
        s1 = rng.randint(2, 7)
        s2 = rng.randint(2, 7)
        k_rep = rng.randint(3, 5)
        x, y, hd = 0, 0, d0
        for _ in range(k_rep):
            dx, dy, _, _ = _DIRS_NAV[hd]; x += dx * s1; y += dy * s1
            hd = (hd + 1) % 4
            dx, dy, _, _ = _DIRS_NAV[hd]; x += dx * s2; y += dy * s2
            hd = (hd - 1) % 4
        if (x, y) != (k_rep * s2, k_rep * s1):
            return None
        manhattan = abs(x) + abs(y)
        cot = "\n".join([
            f"{t('given')} {t('state')} {t('pos')}(0,0) {t('angle')} 0 deg {t('sep')} {t('repeat')} {k_rep} {t('loop')} macro",
            f"{t('step')} 1_cycle: {t('translate')} (0,{s1}) {t('rotate')} +90 {t('translate')} ({s2},0) {t('rotate')} -90 {t('eq')} +({s2},{s1})",
            f"{t('step')} {t('repeat')} {k_rep} {t('impl')} {t('state')} {t('pos')}({x},{y}) {t('angle')} 0 deg",
            f"{t('step')} {t('dist')} M {t('assign')} {abs(x)} {t('add')} {abs(y)} {t('eq')} {manhattan} {t('therefore')} {t('ans')} {manhattan} {t('qed')}",
        ])
        q = (
            f"At {rng.choice(M_CITIES)} yard, {rng.choice(M_PEOPLE)}'s {rover} starts at (0, 0) heading North (+y) and repeats this 4-command cycle {k_rep} times: "
            f"[advance {s1} m, rotate +90 deg CW, advance {s2} m, rotate -90 deg CCW]. "
            f"Compute the final Manhattan distance (|x| + |y|) from (0, 0)."
        )
        ans = f"Each cycle shifts position by (+{s2}, +{s1}) and restores North heading, so after {k_rep} cycles it is at ({x}, {y}) with Manhattan distance {manhattan}. Answer: {manhattan}"
        return _make_item(q, cot, ans, str(manhattan), "open_numeric")

    # step_turn_trace
    d0 = rng.randint(0, 3)
    x, y, hd = 0, 0, d0
    nl_cmds = []
    sym_cmds = []
    for _ in range(3):
        step_d = rng.randint(2, 9)
        dx, dy, _, _ = _DIRS_NAV[hd]
        x += dx * step_d
        y += dy * step_d
        nl_cmds.append(f"advance {step_d} m")
        sym_cmds.append(f"{t('translate')} ({dx*step_d},{dy*step_d})->{t('pos')}({x},{y})")
        t_choice = rng.choice([(1, "rotate +90 deg CW", "+90"), (-1, "rotate -90 deg CCW", "-90"), (2, "reverse 180 deg", "+180")])
        hd = (hd + t_choice[0]) % 4
        nl_cmds.append(t_choice[1])
        sym_cmds.append(f"{t('rotate')} {t_choice[2]}->{t('angle')} {_DIRS_NAV[hd][2]}")
    step_last = rng.randint(2, 8)
    dx, dy, _, _ = _DIRS_NAV[hd]
    x += dx * step_last
    y += dy * step_last
    nl_cmds.append(f"advance {step_last} m")
    sym_cmds.append(f"{t('translate')} ({dx*step_last},{dy*step_last})->{t('pos')}({x},{y})")
    manhattan = abs(x) + abs(y)

    ask_coord = rng.random() < 0.45
    gold = f"({x}, {y})" if ask_coord else str(manhattan)
    cot = "\n".join([
        f"{t('given')} {t('state')} {t('pos')}(0,0) {t('angle')} {_DIRS_NAV[d0][2]} deg ({_DIRS_NAV[d0][3]})",
        f"{t('step')} {t('loop')} " + f" {t('sep')} ".join(sym_cmds[:4]),
        f"{t('step')} " + f" {t('sep')} ".join(sym_cmds[4:]),
        f"{t('step')} final {t('state')} {t('pos')}({x},{y}) {t('sep')} {t('dist')} |{x}|+|{y}| {t('eq')} {manhattan} {t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    if ask_coord:
        q = (
            f"In {rng.choice(M_CITIES)} sector #{rng.randint(100,999)} (North = +y, East = +x), {rng.choice(M_PEOPLE)}'s {rover} starts at (0, 0) heading {_DIRS_NAV[d0][3]} and runs: "
            f"{'; '.join(nl_cmds)}. Report its final (x, y) coordinates."
        )
        ans = f"Tracking each translation and rotation places the {rover} at ({x}, {y}). Answer: ({x}, {y})"
        return _make_item(q, cot, ans, gold, "set_list_grid")
    q = (
        f"In {rng.choice(M_CITIES)} sector #{rng.randint(100,999)} (North = +y, East = +x), {rng.choice(M_PEOPLE)}'s {rover} starts at (0, 0) heading {_DIRS_NAV[d0][3]} and runs: "
        f"{'; '.join(nl_cmds)}. Compute the Manhattan distance (|x| + |y|) from (0, 0) to its final coordinates."
    )
    ans = f"The {rover} finishes at ({x}, {y}), which is at Manhattan distance |{x}| + |{y}| = {manhattan}. Answer: {manhattan}"
    return _make_item(q, cot, ans, gold, "open_numeric")


# 26. mental_rotation — rotate/reflect shapes, match (rotate/reflect/angle/check/grid/swap)
def _make_asymmetric_3x3(rng: random.Random) -> list[list[int]] | None:
    c1, c2 = rng.sample(range(1, 9), 2)
    # L-pentomino with colored tip is guaranteed chiral (all 8 dihedral images distinct!)
    base = [
        [c1, c1, 0],
        [c1, 0, 0],
        [c1, c2, 0],
    ]
    k_init = rng.randint(0, 3)
    g = base
    for _ in range(k_init):
        g = _rot90_cw(g)
    if rng.random() < 0.5:
        g = _flip_h(g)
    imgs = [
        g,
        _rot90_cw(g),
        _rot180(g),
        _rot90_ccw(g),
        _flip_h(g),
        _flip_v(g),
        _rot90_cw(_flip_h(g)),
        _rot90_ccw(_flip_h(g)),
    ]
    if len({ _fmt_grid_inline(m) for m in imgs }) != 8:
        return None
    return g


def gen_mental_rotation(rng: random.Random) -> dict | None:
    g = _make_asymmetric_3x3(rng)
    if g is None:
        return None
    sub = rng.choices(["apply_transform_mc", "identify_angle", "chiral_rotation_check"], weights=[45, 30, 25])[0]

    r90 = _rot90_cw(g)
    r180 = _rot180(g)
    r270 = _rot90_ccw(g)
    fh = _flip_h(g)
    fv = _flip_v(g)
    r90_fh = _rot90_cw(fh)

    if sub == "apply_transform_mc":
        op_choice = rng.choice([
            ("90_cw", "rotated 90 degrees clockwise", r90, f"{t('rotate')} {t('angle')} 90 cw", [r180, r270, fh, fv]),
            ("180", "rotated 180 degrees", r180, f"{t('rotate')} {t('angle')} 180", [r90, r270, fh, fv]),
            ("270_cw", "rotated 270 degrees clockwise (90 degrees counter-clockwise)", r270, f"{t('rotate')} {t('angle')} 270 cw", [r90, r180, fh, fv]),
            ("flip_h", "reflected horizontally (left-right mirror)", fh, f"{t('reflect')} horiz ({t('swap')} cols)", [r90, r180, r270, fv]),
            ("rot_flip", "rotated 90 degrees clockwise and then reflected vertically", _flip_v(r90), f"{t('rotate')} {t('angle')} 90 {t('sep')} {t('reflect')} vert", [r90, r180, r270, fh]),
        ])
        _, desc_nl, target_g, sym_op, wrong_gs = op_choice
        gold_s = _fmt_grid_inline(target_g)
        wrong_s = [_fmt_grid_inline(w) for w in wrong_gs]
        opts, mc_blk, letters, letter = _distinct_str_options(rng, gold_s, wrong_s, 4)
        if not opts:
            return None
        elims = [L for L in letters if L != letter]
        cot = "\n".join([
            f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)}",
            f"{t('step')} apply {sym_op} {t('impl')} G' {t('eq')} {gold_s}",
            f"{t('check')} {letter} {t('eq')} G' {t('sep')} {t('elim')} {','.join(elims)}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"Consider the 3x3 pattern grid G = {_fmt_grid_inline(g)}. "
            f"Which grid represents G after it is {desc_nl}?\n{mc_blk}"
        )
        ans = f"Applying the rigid transformation to G produces {gold_s}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)

    if sub == "identify_angle":
        ang, target_g = rng.choice([(90, r90), (180, r180), (270, r270)])
        cot = "\n".join([
            f"{t('given')} {t('grid')} G0 {t('assign')} {_fmt_grid_inline(g)} {t('sep')} G1 {t('assign')} {_fmt_grid_inline(target_g)}",
            f"{t('step')} test {t('rotate')} {t('angle')} 90:{_fmt_grid_inline(r90)}",
            f"{t('step')} {t('check')} {t('rotate')} G0 {t('angle')} {ang} {t('eq')} G1 {t('sep')} {t('reflect')} {t('eq')} {t('false')}",
            f"{t('therefore')} {t('ans')} {ang} {t('qed')}",
        ])
        q = (
            f"Grid G0 = {_fmt_grid_inline(g)} is rotated clockwise in the 2D plane to produce "
            f"G1 = {_fmt_grid_inline(target_g)}. Through what clockwise angle in degrees (90, 180, or 270) was G0 rotated?"
        )
        ans = f"Rotating G0 clockwise by {ang} degrees matches G1 exactly. Answer: {ang}"
        return _make_item(q, cot, ans, str(ang), "open_numeric")

    # chiral_rotation_check: can G1 be obtained from G0 by pure 2D rotation (without reflection)?
    pure_rot = rng.choice([True, False])
    target_g = rng.choice([r90, r180, r270]) if pure_rot else rng.choice([fh, fv, r90_fh])
    actual_rot = target_g in (g, r90, r180, r270)
    if actual_rot != pure_rot:
        return None
    gold = "Yes" if actual_rot else "No"
    cot = "\n".join([
        f"{t('given')} {t('grid')} G0 {t('assign')} {_fmt_grid_inline(g)} {t('sep')} G1 {t('assign')} {_fmt_grid_inline(target_g)}",
        f"{t('step')} {t('rotate')} orbit(G0) {{90,180,270}} {t('sep')} {t('reflect')} mirror ({t('swap')} axis)",
        f"{t('check')} G1 {t('in')} rot_orbit {t('eq')} {t('true') if actual_rot else t('false')} ({t('angle')} {'match' if actual_rot else 'chiral_flip'})",
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    q = (
        f"Can the 3x3 grid G1 = {_fmt_grid_inline(target_g)} be obtained from G0 = {_fmt_grid_inline(g)} "
        f"by a pure 2D in-plane rotation (0, 90, 180, or 270 degrees) WITHOUT any mirror reflection? Answer Yes or No."
    )
    ans = (
        f"G1 lies in the pure 2D rotation orbit of G0. Answer: Yes"
        if actual_rot
        else f"G1 has opposite handedness and requires a mirror reflection. Answer: No"
    )
    return _make_item(q, cot, ans, gold, "true_false_yes_no")


# ===========================================================================
# GROUP G: SEQUENCES / STRINGS / STACKS (Types 27-30)
# ===========================================================================

# 27. word_sorting — split, sort alphabetically, join (partition/sort/concat/slice/reflect/swap/index)
def gen_word_sorting(rng: random.Random) -> dict | None:
    sub = rng.choices(["alpha_split_join", "swap_slice_sort", "reflect_word_sort"], weights=[45, 30, 25])[0]
    n_w = rng.randint(5, 7)
    words = rng.sample(M_WORDS, n_w)

    if sub == "alpha_split_join":
        sep_in = rng.choice([" | ", "; ", " / ", ", "])
        raw = sep_in.join(words)
        srt = sorted(words)
        if srt == words:
            return None
        mode = rng.choices(["full_join", "kth_word", "mc_kth"], weights=[45, 30, 25])[0]
        joined = " ".join(srt)
        raw_sym = "/".join(words)
        srt_sym = "/".join(srt)
        if mode == "full_join":
            joined_comma = ", ".join(srt)
            cot = "\n".join([
                f"{t('given')} {t('list')} raw {t('assign')} {raw_sym} ({t('card')} {n_w})",
                f"{t('step')} ws {t('assign')} {t('partition')} by_sep {t('eq')} {raw_sym}",
                f"{t('step')} s_ws {t('assign')} {t('sort')} asc ws {t('eq')} {srt_sym}",
                f"{t('step')} out {t('assign')} {t('concat')} s_ws {t('eq')} {joined_comma} {t('therefore')} {t('ans')} {joined_comma} {t('qed')}",
            ])
            q = f"Split the string `{raw}` on `{sep_in.strip()}`, sort the words in alphabetical (A-Z) order, and output them joined by `, `."
            ans = f"Sorting the words alphabetically and joining with `, ` gives {joined_comma}. Answer: {joined_comma}"
            return _make_item(q, cot, ans, joined_comma, "ranking_output")

        k_idx = rng.randint(1, n_w)  # 1-based
        target = srt[k_idx - 1]
        cot = "\n".join([
            f"{t('given')} {t('list')} raw {t('assign')} {raw_sym} {t('sep')} {t('find')} {t('index')} {k_idx}",
            f"{t('step')} ws {t('assign')} {t('partition')} raw {t('eq')} {raw_sym}",
            f"{t('step')} s_ws {t('assign')} {t('sort')} asc ws {t('eq')} {srt_sym} {t('sep')} {t('concat')} s_ws",
            f"{t('step')} {t('index')} s_ws {k_idx} {t('eq')} {target} {t('therefore')} {t('ans')} {target} {t('qed')}",
        ])
        if mode == "mc_kth":
            opts, mc_blk, letters, letter = _distinct_str_options(rng, target, [w for w in words if w != target], n_w)
            if not opts:
                return None
            cot_mc = cot.replace(f"{t('ans')} {target}", f"{t('ans')} {letter}")
            q = f"When the words in `{raw}` are sorted alphabetically from A to Z, which word appears in the {ordinal(k_idx)} position?\n{mc_blk}"
            ans = f"The sorted order is {joined}, so the {ordinal(k_idx)} word is {target}. Answer: ({letter})"
            return _make_item(q, cot_mc, ans, letter, _mc_format_tag(n_w), is_mc=True, mc_letters=letters)
        q = f"Sort the words in `{raw}` alphabetically (A to Z). Which word is in the {ordinal(k_idx)} position (1-based)?"
        ans = f"In alphabetical order ({joined}), position {k_idx} is {target}. Answer: {target}"
        return _make_item(q, cot, ans, target, "which_position_rank")

    if sub == "swap_slice_sort":
        srt = sorted(words)
        i1, i2 = 0, 2
        swapped = srt[:]
        swapped[i1], swapped[i2] = swapped[i2], swapped[i1]
        sub_sl = swapped[1:4]
        gold = "-".join(sub_sl)
        raw = ", ".join(words)
        raw_sym = "/".join(words)
        srt_sym = "/".join(srt)
        sw_sym = "/".join(swapped)
        cot = "\n".join([
            f"{t('given')} {t('list')} raw {t('assign')} {raw_sym}",
            f"{t('step')} ws {t('assign')} {t('partition')} raw {t('sep')} s_ws {t('assign')} {t('sort')} asc ws {t('eq')} {srt_sym}",
            f"{t('step')} {t('swap')} ({i1},{i2}) {t('impl')} {sw_sym} {t('sep')} {t('slice')} [1:4] {t('eq')} {gold}",
            f"{t('step')} out {t('assign')} {t('concat')} '-' {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Given the words `{raw}`, first sort them alphabetically (0-indexed), then swap index 0 and index 2, "
            f"take the slice from index 1 to 3 inclusive (indices 1, 2, 3), and join those three words with `-`."
        )
        ans = f"Sorting gives {srt}; swapping indices 0 and 2 gives {swapped}; slicing [1:4] and joining with `-` yields {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "set_list_grid")

    # reflect_word_sort: reverse each word (1-D reflect), sort alphabetically, join with ', '
    w4 = rng.sample(M_WORDS, 4)
    rev_ws = [w[::-1] for w in w4]
    if len(set(rev_ws)) != 4:
        return None
    srt_rev = sorted(rev_ws)
    gold = ", ".join(srt_rev)
    raw = " | ".join(w4)
    cot = "\n".join([
        f"{t('given')} {t('list')} raw {t('assign')} {'/'.join(w4)}",
        f"{t('step')} ws {t('assign')} {t('partition')} raw {t('eq')} {'/'.join(w4)}",
        f"{t('step')} rev {t('assign')} {t('reflect')} each_word {t('eq')} {'/'.join(rev_ws)}",
        f"{t('step')} s_rev {t('assign')} {t('sort')} asc rev {t('eq')} {'/'.join(srt_rev)} {t('sep')} {t('concat')} {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    q = (
        f"Take the four words `{raw}`, reverse the character order of each individual word, "
        f"sort the reversed words alphabetically (A-Z), and output them joined by `, `."
    )
    ans = f"Reversing each word gives {rev_ws}, and sorting alphabetically yields {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold, "ranking_output")


# 28. dyck_languages — bracket stack completion/mismatch (push/pop/state/error/concat/loop/repeat)
_DYCK_PAIRS = {"(": ")", "[": "]", "{": "}", "<": ">"}
_DYCK_CLOSE_TO_OPEN = {v: k for k, v in _DYCK_PAIRS.items()}

def _sim_dyck(tokens: list[str]) -> tuple[bool, int | None, list[str]]:
    stack: list[str] = []
    for idx, tok in enumerate(tokens, start=1):
        if tok in _DYCK_PAIRS:
            stack.append(tok)
        elif tok in _DYCK_CLOSE_TO_OPEN:
            if not stack or stack[-1] != _DYCK_CLOSE_TO_OPEN[tok]:
                return False, idx, stack
            stack.pop()
    return True, None, stack


_DYCK_NAMES = {"(": "LPAREN", ")": "RPAREN", "[": "LBRACK", "]": "RBRACK", "{": "LBRACE", "}": "RBRACE", "<": "LANGLE", ">": "RANGLE"}

def gen_dyck_languages(rng: random.Random) -> dict | None:
    sub = rng.choices(["complete_closing", "detect_error_pos", "valid_or_invalid"], weights=[45, 30, 25])[0]
    opens = list(_DYCK_PAIRS.keys())
    tag_hdr = f"Log #{rng.randint(1000,9999)} ({rng.choice(M_PEOPLE)} @ {rng.choice(M_CITIES)})"

    if sub == "complete_closing":
        stack: list[str] = []
        seq: list[str] = []
        o1, o2 = rng.choices(opens, k=2)
        seq.extend([o1, o2, _DYCK_PAIRS[o2]])
        stack = [o1]
        o3, o4 = rng.choices(opens, k=2)
        seq.extend([o3, o4, _DYCK_PAIRS[o4]])
        stack.append(o3)
        if rng.random() < 0.6:
            o5 = rng.choice(opens)
            seq.append(o5)
            stack.append(o5)
        ok, err_i, rem_stack = _sim_dyck(seq)
        if not ok or err_i is not None or len(rem_stack) < 2:
            return None
        closing = [_DYCK_PAIRS[ch] for ch in reversed(rem_stack)]
        full_ok, _, full_rem = _sim_dyck(seq + closing)
        if not full_ok or full_rem:
            return None
        prefix_str = " ".join(seq)
        tok_gloss = ", ".join(f"{i+1}:{_DYCK_NAMES[ch]}" for i, ch in enumerate(seq))
        gold = " ".join(closing)
        cot = "\n".join([
            f"{t('given')} prefix {prefix_str!r} {t('sep')} {t('state')} stack {t('assign')} {t('empty')}",
            f"{t('step')} {t('loop')} tokens: {t('push')} {o1} {t('push')} {o2} {t('pop')} {_DYCK_PAIRS[o2]} {t('push')} {o3} {t('push')} {o4} {t('pop')} {_DYCK_PAIRS[o4]}",
            f"{t('step')} rem {t('state')} stack {t('eq')} {rem_stack} {t('sep')} {t('error')} {t('eq')} {t('false')}",
            f"{t('step')} {t('pop')} lifo {t('concat')} close {t('eq')} {gold!r} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        if rng.random() < 0.35:
            wrongs = [
                " ".join(reversed(closing)),
                " ".join([_DYCK_PAIRS[rng.choice(opens)] for _ in closing]),
                " ".join(closing[:-1] + [_DYCK_PAIRS[o2]]),
                " ".join([closing[0]] + closing),
            ]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, gold, wrongs, 4)
            if not opts:
                return None
            cot_mc = cot.replace(f"{t('ans')} {gold}", f"{t('ans')} {letter}")
            q = f"{tag_hdr} — Unclosed Dyck prefix `{prefix_str}` ({tok_gloss}). Pick the shortest closing suffix that empties the stack:\n{mc_blk}"
            ans = f"The unclosed stack is {rem_stack}, so popping in LIFO order requires `{gold}`. Answer: ({letter})"
            return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"{tag_hdr} — Given the unclosed Dyck prefix `{prefix_str}` ({tok_gloss}), write the space-separated closing suffix needed to empty the stack."
        ans = f"After processing the prefix, the stack holds {rem_stack}, which closes in LIFO order with `{gold}`. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "next_item_prediction")

    if sub == "detect_error_pos":
        o1, o2, o3 = rng.choices(opens, k=3)
        c_good = _DYCK_PAIRS[o2]
        wrong_closes = [v for k, v in _DYCK_PAIRS.items() if k != o3]
        c_bad = rng.choice(wrong_closes)
        seq = [o1, o2, c_good, o3, c_bad, _DYCK_PAIRS[o1]]
        ok, err_pos, _ = _sim_dyck(seq)
        if ok or err_pos != 5:
            return None
        seq_str = " ".join(seq)
        tok_gloss = ", ".join(f"{i+1}:{_DYCK_NAMES[ch]}" for i, ch in enumerate(seq))
        cot = "\n".join([
            f"{t('given')} seq {seq_str!r} {t('sep')} {t('state')} stack {t('assign')} []",
            f"{t('step')} {t('loop')} i=1..4: {t('push')} {o1} {t('push')} {o2} {t('pop')} {c_good} {t('push')} {o3} -> {t('state')} [{o1},{o3}]",
            f"{t('step')} i=5: tok={c_bad} {t('neq')} {_DYCK_PAIRS[o3]} {t('impl')} {t('pop')} mismatch {t('error')} @ pos {err_pos}",
            f"{t('therefore')} {t('ans')} {err_pos} {t('qed')}",
        ])
        q = (
            f"{tag_hdr} — Parse the 1-indexed delimiter stream `{seq_str}` ({tok_gloss}) left to right. "
            f"Report the 1-based index where the first stack mismatch error occurs."
        )
        ans = f"At index 5, token `{c_bad}` fails to match the top of stack `{o3}` (expected `{_DYCK_PAIRS[o3]}`). Answer: {err_pos}"
        return _make_item(q, cot, ans, str(err_pos), "which_position_rank")

    # valid_or_invalid
    is_valid = rng.choice([True, False])
    o1, o2, o3 = rng.choices(opens, k=3)
    if is_valid:
        seq = [o1, o2, _DYCK_PAIRS[o2], o3, _DYCK_PAIRS[o3], _DYCK_PAIRS[o1]]
    else:
        c_bad = rng.choice([v for k, v in _DYCK_PAIRS.items() if k != o3])
        seq = [o1, o2, _DYCK_PAIRS[o2], o3, c_bad, _DYCK_PAIRS[o1]]
    ok, err_pos, rem_st = _sim_dyck(seq)
    actual_valid = (ok and len(rem_st) == 0)
    if actual_valid != is_valid:
        return None
    gold = "Yes" if actual_valid else "No"
    seq_str = " ".join(seq)
    tok_gloss = ", ".join(f"{i+1}:{_DYCK_NAMES[ch]}" for i, ch in enumerate(seq))
    cot = "\n".join([
        f"{t('given')} seq {seq_str!r} {t('sep')} {t('state')} stack {t('assign')} [] {t('sep')} {t('repeat')} check",
        f"{t('step')} {t('loop')} trace: {t('push')} {o1} {t('push')} {o2} {t('pop')} {_DYCK_PAIRS[o2]} {t('push')} {o3} {t('pop')} {seq[4]}",
        f"{t('check')} {t('error')} {t('eq')} {t('false') if actual_valid else t('true')} {t('and')} {t('state')} stack {t('eq')} {rem_st}",
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    q = f"{tag_hdr} — Does the delimiter sequence `{seq_str}` ({tok_gloss}) form a well-nested balanced Dyck string? Answer Yes or No."
    ans = (
        f"Every opening bracket is matched and the stack empties cleanly. Answer: Yes"
        if actual_valid
        else f"A bracket mismatch error occurs at token {err_pos}. Answer: No"
    )
    return _make_item(q, cot, ans, gold, "true_false_yes_no")


# 29. shuffle_tracking — track objects through swaps (object/swap/state/index/push)
def gen_shuffle_tracking(rng: random.Random) -> dict | None:
    n = rng.choice([5, 6])
    holders = rng.sample(M_PEOPLE, n)
    objs = rng.sample(M_SMALL_OBJECTS, n)
    state = list(objs)  # state[i] held by holders[i]
    init_nl = ", ".join(f"{holders[i]} holds the {objs[i]}" for i in range(n))
    n_swaps = rng.randint(4, 5)
    swaps_nl = []
    swaps_sym = []
    for s_i in range(n_swaps):
        u, v = rng.sample(range(n), 2)
        state[u], state[v] = state[v], state[u]
        swaps_nl.append(f"Step {s_i + 1}: {holders[u]} and {holders[v]} swap items.")
        swaps_sym.append(f"{t('swap')}({holders[u]},{holders[v]})->{t('state')}[{holders[u]}:{state[u]},{holders[v]}:{state[v]}]")

    # Verify permutation integrity
    if sorted(state) != sorted(objs):
        return None

    mode = rng.choices(["what_holds_mc", "who_holds_open", "full_order"], weights=[45, 35, 20])[0]
    q_idx = rng.randint(0, n - 1)
    q_holder = holders[q_idx]
    q_obj = state[q_idx]

    cot_base = [
        f"{t('given')} {n} {t('object')}s {t('sep')} {t('state')} S0 {t('assign')} [" + ",".join(f"{holders[i]}:{objs[i]}" for i in range(n)) + "]",
        f"{t('step')} " + f" {t('sep')} ".join(swaps_sym[:2]),
        f"{t('step')} " + f" {t('sep')} ".join(swaps_sym[2:]),
    ]

    if mode == "what_holds_mc":
        opts, mc_blk, letters, letter = _distinct_str_options(rng, q_obj, [o for o in objs if o != q_obj], n)
        if not opts:
            return None
        cot = "\n".join(cot_base + [
            f"{t('step')} {t('index')} S_final[{q_holder}] {t('eq')} {q_obj} {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = f"Initially, {init_nl}. Then the following swaps occur in order:\n" + " ".join(swaps_nl) + f"\nWhich object does {q_holder} hold at the end?\n{mc_blk}"
        ans = f"Tracking each swap leaves {q_holder} holding the {q_obj}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, _mc_format_tag(n), is_mc=True, mc_letters=letters)

    if mode == "who_holds_open":
        cot = "\n".join(cot_base + [
            f"{t('step')} {t('index')} holder({q_obj}) {t('eq')} {q_holder} {t('therefore')} {t('ans')} {q_holder} {t('qed')}",
        ])
        q = f"At the start, {init_nl}. Next:\n" + " ".join(swaps_nl) + f"\nWho holds the {q_obj} after all {n_swaps} swaps?"
        ans = f"After all {n_swaps} swaps, {q_holder} holds the {q_obj}. Answer: {q_holder}"
        return _make_item(q, cot, ans, q_holder, "which_position_rank")

    # full_order
    gold = ", ".join(state)
    cot = "\n".join(cot_base + [
        f"{t('step')} {t('push')} final {t('index')} [1..{n}] {t('eq')} [{gold}] {t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    q = (
        f"Initially, {init_nl}. After these swaps:\n" + " ".join(swaps_nl)
        + f"\nList the objects held by {', '.join(holders)} in that exact person order, separated by commas."
    )
    ans = f"In the order {', '.join(holders)}, the final objects are {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold, "ranking_output")


# 30. list_pipelines — filter/map/slice/concat/group-by (filter/map/slice/concat/partition/index/sort/reflect/push/pop/repeat)
def gen_list_pipelines(rng: random.Random) -> dict | None:
    sub = rng.choices(["filter_map_slice_reflect", "partition_mod_concat", "push_pop_sort_repeat"], weights=[40, 35, 25])[0]

    if sub == "filter_map_slice_reflect":
        xs = rng.sample(range(3, 28), 8)
        parity = rng.choice([0, 1])
        mult = rng.choice([2, 3])
        add_c = rng.randint(1, 7)
        s1 = [x for x in xs if x % 2 == parity]
        if len(s1) < 4:
            return None
        s2 = [x * mult + add_c for x in s1]
        s3 = sorted(s2)
        s4 = s3[1:4][::-1]
        ask_sum = rng.random() < 0.5
        gold = str(sum(s4)) if ask_sum else str(s4)
        p_word = "even" if parity == 0 else "odd"
        cot = "\n".join([
            f"{t('given')} {t('list')} xs {t('assign')} {xs}",
            f"{t('step')} s1 {t('assign')} {t('filter')} ({p_word}) xs {t('eq')} {s1} {t('sep')} s2 {t('assign')} {t('map')} ({mult}x+{add_c}) s1 {t('eq')} {s2}",
            f"{t('step')} s3 {t('assign')} {t('sort')} asc s2 {t('eq')} {s3} {t('sep')} s4 {t('assign')} {t('reflect')} ({t('slice')} s3[1:4]) {t('eq')} {s4}",
            f"{t('step')} {t('index')} s4[0]={s4[0]} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        if ask_sum:
            q = (
                f"Apply this pipeline to the list {xs}: (1) filter to keep only {p_word} integers, "
                f"(2) map each element x to {mult}x + {add_c}, (3) sort in ascending order, "
                f"(4) take the 0-indexed slice [1:4] and reverse it. What is the sum of the resulting 3-element list?"
            )
            ans = f"The pipeline produces {s1} -> {s2} -> {s3} -> {s4}, whose sum is {sum(s4)}. Answer: {sum(s4)}"
            return _make_item(q, cot, ans, gold, "open_numeric")
        q = (
            f"Given {xs}, (1) keep only {p_word} integers, (2) map each x to {mult}x + {add_c}, "
            f"(3) sort ascending, and (4) take the 0-indexed slice [1:4] and reverse it. Write the resulting list."
        )
        ans = f"Following filter -> map -> sort -> slice -> reverse yields {s4}. Answer: {s4}"
        return _make_item(q, cot, ans, gold, "set_list_grid")

    if sub == "partition_mod_concat":
        xs = rng.sample(range(4, 35), 7)
        m = 3
        g0 = sorted([x for x in xs if x % m == 0])
        g1 = sorted([x for x in xs if x % m == 1])
        g2 = sorted([x for x in xs if x % m == 2])
        if not g0 or not g1 or not g2:
            return None
        merged = g0 + g1 + g2
        q_i = rng.randint(0, len(merged) - 1)
        target = merged[q_i]
        cot = "\n".join([
            f"{t('given')} {t('list')} xs {t('assign')} {xs} {t('sep')} {t('partition')} by (x {t('mod')} 3)",
            f"{t('step')} G0 {t('assign')} {t('sort')} {t('filter')} (r=0) {t('eq')} {g0} {t('sep')} G1 {t('eq')} {g1} {t('sep')} G2 {t('eq')} {g2}",
            f"{t('step')} M {t('assign')} {t('concat')} (G0,G1,G2) {t('eq')} {merged}",
            f"{t('step')} {t('index')} M[{q_i}] {t('eq')} {target} {t('therefore')} {t('ans')} {target} {t('qed')}",
        ])
        q = (
            f"Partition the list {xs} into three buckets by remainder modulo 3 (r = 0, r = 1, r = 2), "
            f"sort each bucket in ascending order, and concatenate them as G_0 + G_1 + G_2. "
            f"What integer sits at 0-based index {q_i} of the concatenated list?"
        )
        ans = f"The buckets are G_0={g0}, G_1={g1}, G_2={g2}, concatenating to {merged}, where index {q_i} is {target}. Answer: {target}"
        return _make_item(q, cot, ans, str(target), "which_position_rank")

    # push_pop_sort_repeat
    xs = rng.sample(range(5, 25), 5)
    v_push = rng.randint(6, 24)
    st = sorted(xs)
    popped = st.pop()
    st.append(v_push)
    sub_sl = st[:2] * 2
    tot = sum(sub_sl)
    cot = "\n".join([
        f"{t('given')} {t('list')} xs {t('assign')} {xs}",
        f"{t('step')} s1 {t('assign')} {t('sort')} asc xs {t('eq')} {sorted(xs)}",
        f"{t('step')} {t('pop')} {popped} {t('sep')} {t('push')} {v_push} -> {st}",
        f"{t('step')} {t('repeat')} 2 ({t('slice')} [0:2]) {t('eq')} {sub_sl} {t('sep')} {t('sum')} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
    ])
    q = (
        f"Start with {xs}: (1) sort ascending, (2) pop the last element, (3) push {v_push} onto the end, "
        f"(4) take the first 2 elements (slice [0:2]) and repeat that 2-element slice twice. What is the sum of the resulting 4-element list?"
    )
    ans = f"After sorting, popping {popped}, and pushing {v_push}, the list is {st}; repeating the first 2 elements twice gives {sub_sl}, summing to {tot}. Answer: {tot}"
    return _make_item(q, cot, ans, str(tot), "open_numeric")


# ===========================================================================
# GROUP H: TABLES / ATTRIBUTES / COUNTING (Types 31-33)
# ===========================================================================

# 31. table_reasoning — lookup/filter/rank/extremum (attr/filter/sort/index/max/min/card)
def gen_table_reasoning(rng: random.Random) -> dict | None:
    dom = rng.choice(M_TABLE_DOMAINS)
    n_rows = rng.randint(6, 7)
    names = rng.sample(dom["names"], n_rows)
    cats = dom["cats"]
    # Ensure at least 3 rows share a target category
    target_cat = rng.choice(cats)
    other_cats = [c for c in cats if c != target_cat]
    row_cats = [target_cat] * 3 + [rng.choice(cats) for _ in range(n_rows - 3)]
    rng.shuffle(row_cats)
    v1s = rng.sample(range(dom["num1_range"][0], dom["num1_range"][1]), n_rows)
    v2s = rng.sample(range(dom["num2_range"][0], dom["num2_range"][1]), n_rows)

    rows = [
        {"name": names[i], "cat": row_cats[i], "v1": v1s[i], "v2": v2s[i]}
        for i in range(n_rows)
    ]
    header = f"| Name | {dom['cat_col']} | {dom['num1_col']} | {dom['num2_col']} |"
    sep_line = "|---|---|---|---|"
    body = "\n".join(f"| {r['name']} | {r['cat']} | {r['v1']} | {r['v2']} |" for r in rows)
    tbl_md = f"{header}\n{sep_line}\n{body}"

    sub = rng.choices(["filter_max_mc", "filter_count_thresh", "sort_kth_rank"], weights=[40, 30, 30])[0]
    matching = [r for r in rows if r["cat"] == target_cat]

    if sub == "filter_max_mc":
        use_max = rng.choice([True, False])
        best = max(matching, key=lambda r: r["v1"]) if use_max else min(matching, key=lambda r: r["v1"])
        op_tok = t("max") if use_max else t("min")
        op_word = "highest" if use_max else "lowest"
        opts, mc_blk, letters, letter = _distinct_str_options(rng, best["name"], [r["name"] for r in rows if r["name"] != best["name"]], n_rows)
        if not opts:
            return None
        m_str = ", ".join(f"{r['name']}:{r['v1']}" for r in matching)
        cot = "\n".join([
            f"{t('given')} table {t('card')} {n_rows} {t('sep')} {t('filter')} {t('attr')} {dom['cat_col']} {t('eq')} {target_cat}",
            f"{t('step')} sub {t('assign')} [{m_str}] ({t('card')} {len(matching)})",
            f"{t('step')} {op_tok} key {t('attr')} {dom['num1_key']} {t('eq')} {best['name']} ({best['v1']})",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"Refer to the table of {dom['title']}:\n{tbl_md}\n"
            f"Among the entries with {dom['cat_col']} = {target_cat}, which {dom['entity']} has the {op_word} {dom['num1_col']}?\n{mc_blk}"
        )
        ans = f"Filtering to {target_cat} gives [{m_str}], where {best['name']} has the {op_word} {dom['num1_col']} ({best['v1']}). Answer: ({letter})"
        return _make_item(q, cot, ans, letter, _mc_format_tag(n_rows), is_mc=True, mc_letters=letters)

    if sub == "filter_count_thresh":
        med_v2 = sorted(r["v2"] for r in rows)[n_rows // 2]
        hits = [r for r in matching if r["v2"] >= med_v2]
        cnt = len(hits)
        h_names = [r["name"] for r in hits]
        cot = "\n".join([
            f"{t('given')} table {t('card')} {n_rows}",
            f"{t('step')} f1 {t('assign')} {t('filter')} ({t('attr')} {dom['cat_col']} {t('eq')} {target_cat}) {t('eq')} {[r['name'] for r in matching]}",
            f"{t('step')} f2 {t('assign')} {t('filter')} ({t('attr')} {dom['num2_key']} {t('geq')} {med_v2}) f1 {t('eq')} {h_names}",
            f"{t('step')} {t('card')} f2 {t('eq')} {cnt} {t('therefore')} {t('ans')} {cnt} {t('qed')}",
        ])
        q = (
            f"Examine the table of {dom['title']}:\n{tbl_md}\n"
            f"How many entries have BOTH {dom['cat_col']} = {target_cat} AND {dom['num2_col']} >= {med_v2}?"
        )
        ans = f"The matching entries are {h_names}, giving a count of {cnt}. Answer: {cnt}"
        return _make_item(q, cot, ans, str(cnt), "how_many")

    # sort_kth_rank
    srt_rows = sorted(rows, key=lambda r: r["v1"], reverse=True)
    k_rank = rng.randint(2, n_rows - 1)
    target = srt_rows[k_rank - 1]
    s_str = ", ".join(f"{r['name']}:{r['v1']}" for r in srt_rows)
    cot = "\n".join([
        f"{t('given')} table {t('card')} {n_rows} {t('sep')} {t('sort')} desc key {t('attr')} {dom['num1_key']}",
        f"{t('step')} ord {t('assign')} [{s_str}]",
        f"{t('step')} {t('index')} ord[{k_rank}] {t('eq')} {target['name']} ({target['v1']})",
        f"{t('check')} {t('pos')} {t('eq')} {k_rank} {t('eq')} {t('true')} {t('therefore')} {t('ans')} {target['name']} {t('qed')}",
    ])
    q = (
        f"Refer to the table of {dom['title']}:\n{tbl_md}\n"
        f"If all {n_rows} rows are sorted by {dom['num1_col']} from highest to lowest, which {dom['entity']} ranks {ordinal(k_rank)}?"
    )
    ans = f"In descending order of {dom['num1_col']}, the {ordinal(k_rank)} entry is {target['name']} ({target['v1']}). Answer: {target['name']}"
    return _make_item(q, cot, ans, target["name"], "which_position_rank")


# 32. object_counting — filter by category, sum quantities (attr/filter/card/sum/object/partition/map)
def gen_object_counting(rng: random.Random) -> dict | None:
    cat_keys = rng.sample(list(M_ITEMS_CATS.keys()), 3)
    target_cat, dist_cat1, dist_cat2 = cat_keys[0], cat_keys[1], cat_keys[2]
    cat_labels = {
        "musical_instrument": "musical instruments",
        "kitchen_tool": "kitchen utensils",
        "lab_glassware": "pieces of lab glassware",
        "garden_plant": "garden plants",
        "hardware_part": "hardware fasteners",
        "stationery": "stationery items",
        "sports_gear": "pieces of sports equipment",
        "hand_tool": "workshop hand tools",
    }
    t_items = rng.sample(M_ITEMS_CATS[target_cat], rng.randint(3, 4))
    d_items1 = rng.sample(M_ITEMS_CATS[dist_cat1], 2)
    d_items2 = rng.sample(M_ITEMS_CATS[dist_cat2], 2)

    manifest = []
    for it in t_items:
        manifest.append((it, target_cat, rng.randint(2, 9)))
    for it in d_items1:
        manifest.append((it, dist_cat1, rng.randint(2, 9)))
    for it in d_items2:
        manifest.append((it, dist_cat2, rng.randint(2, 9)))
    rng.shuffle(manifest)

    kept = [(it, qv) for (it, c, qv) in manifest if c == target_cat]
    tot_qty = sum(qv for _, qv in kept)
    if sum(qv for (_, c, qv) in manifest if c == target_cat) != tot_qty:
        return None

    items_nl = ", ".join(f"{qv} {it}s" for (it, _, qv) in manifest)
    kept_sym = ", ".join(f"{it}:{qv}" for it, qv in kept)
    quants = [qv for _, qv in kept]
    cot = "\n".join([
        f"{t('given')} {t('card')} manifest {t('eq')} {len(manifest)} {t('object')} groups {t('sep')} {t('partition')} by {t('attr')} category",
        f"{t('step')} kept {t('assign')} {t('filter')} ({t('attr')} cat {t('eq')} {target_cat}) {t('eq')} [{kept_sym}]",
        f"{t('step')} qs {t('assign')} {t('map')} qty kept {t('eq')} {quants} ({t('card')} {len(kept)} types)",
        f"{t('step')} {t('sum')} qs {t('eq')} {tot_qty} {t('therefore')} {t('ans')} {tot_qty} {t('qed')}",
    ])
    person = rng.choice(M_PEOPLE)
    if rng.random() < 0.30:
        dists = [str(x) for x in _distinct_int_distractors(rng, tot_qty, k=4)]
        opts, mc_blk, letters, letter = _distinct_str_options(rng, str(tot_qty), dists, 4)
        if not opts:
            return None
        cot_mc = cot.replace(f"{t('ans')} {tot_qty}", f"{t('ans')} {letter}")
        q = f"{person}'s shipment log lists: {items_nl}. How many total {cat_labels[target_cat]} are in the shipment?\n{mc_blk}"
        ans = f"The {cat_labels[target_cat]} are [{kept_sym}], summing to {tot_qty}. Answer: ({letter})"
        return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
    q = f"An inventory crate contains: {items_nl}. Counting only the {cat_labels[target_cat]}, how many individual items of that category are there in total?"
    ans = f"Filtering for {cat_labels[target_cat]} keeps [{kept_sym}], which sum to {tot_qty}. Answer: {tot_qty}"
    return _make_item(q, cot, ans, str(tot_qty), "how_many")


# 33. colored_objects — attribute+position reasoning (attr/pos/filter/eq/object/partition/index)
def gen_colored_objects(rng: random.Random) -> dict | None:
    n = rng.choice([6, 7])
    objs = rng.sample(M_SMALL_OBJECTS, n)
    c_pool = rng.sample(M_COLORS, 3)
    t_col = c_pool[0]
    cols = [t_col, t_col] + [rng.choice(c_pool) for _ in range(n - 2)]
    rng.shuffle(cols)
    items = [(i + 1, cols[i], objs[i]) for i in range(n)]  # 1-based pos
    desc_nl = "; ".join(f"position {p} has a {c} {o}" for p, c, o in items)

    sub = rng.choices(["count_color_right_of", "relative_offset_lookup", "leftmost_color_object"], weights=[40, 35, 25])[0]

    if sub == "count_color_right_of":
        pivot_idx = rng.randint(1, n - 2)
        pivot_pos, pivot_col, pivot_obj = items[pivot_idx - 1]
        matches = [(p, o) for (p, c, o) in items if c == t_col and p > pivot_pos]
        cnt = len(matches)
        cot = "\n".join([
            f"{t('given')} {n} {t('object')}s {t('sep')} {t('pos')}({pivot_obj}) {t('eq')} {pivot_pos}",
            f"{t('step')} f_col {t('assign')} {t('filter')} ({t('attr')} color {t('eq')} {t_col}) {t('eq')} {[(p, o) for p, c, o in items if c == t_col]}",
            f"{t('step')} f_pos {t('assign')} {t('filter')} ({t('pos')} {t('gt')} {pivot_pos}) f_col {t('eq')} {matches}",
            f"{t('step')} {t('card')} f_pos {t('eq')} {cnt} {t('therefore')} {t('ans')} {cnt} {t('qed')}",
        ])
        q = (
            f"On a display workbench ordered from left (position 1) to right (position {n}): {desc_nl}. "
            f"How many {t_col} objects are located strictly to the right of the {pivot_obj}?"
        )
        ans = f"The {pivot_obj} is at position {pivot_pos}; the {t_col} objects to its right are {matches}, giving {cnt}. Answer: {cnt}"
        return _make_item(q, cot, ans, str(cnt), "how_many")

    if sub == "relative_offset_lookup":
        ref_i = rng.randint(0, n - 1)
        tgt_i = rng.choice([i for i in range(n) if i != ref_i])
        delta = tgt_i - ref_i
        dir_str = f"{abs(delta)} position(s) to the right of" if delta > 0 else f"{abs(delta)} position(s) to the left of"
        ref_p, ref_c, ref_o = items[ref_i]
        tgt_p, tgt_c, tgt_o = items[tgt_i]
        ask_color = rng.random() < 0.5
        gold = tgt_c if ask_color else tgt_o
        cot = "\n".join([
            f"{t('given')} {n} {t('object')}s {t('sep')} {t('pos')}({ref_o}) {t('eq')} {ref_p}",
            f"{t('step')} {t('pos')} target {t('assign')} {ref_p} {t('add')} ({delta}) {t('eq')} {tgt_p}",
            f"{t('step')} {t('index')} slot[{tgt_p}] {t('eq')} ({tgt_c},{tgt_o}) {t('sep')} {t('attr')} {'color' if ask_color else 'name'} {t('eq')} {gold}",
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        if ask_color:
            q = f"Along a row of {n} items ({desc_nl}), what is the color of the object located {dir_str} the {ref_o}?"
            ans = f"The {ref_o} is at position {ref_p}, so {dir_str} it is position {tgt_p} ({tgt_c} {tgt_o}). Answer: {tgt_c}"
            return _make_item(q, cot, ans, gold, "which_position_rank")
        opts, mc_blk, letters, letter = _distinct_str_options(rng, tgt_o, [o for o in objs if o != tgt_o], min(6, n))
        if not opts:
            return None
        cot_mc = cot.replace(f"{t('ans')} {gold}", f"{t('ans')} {letter}")
        q = f"Along a row of {n} items ({desc_nl}), which object sits {dir_str} the {ref_o}?\n{mc_blk}"
        ans = f"Position {ref_p} + ({delta}) = position {tgt_p}, which holds the {tgt_o}. Answer: ({letter})"
        return _make_item(q, cot_mc, ans, letter, _mc_format_tag(len(opts)), is_mc=True, mc_letters=letters)

    # leftmost_color_object
    c_hits = [(p, o) for (p, c, o) in items if c == t_col]
    first_p, first_o = c_hits[0]
    cot = "\n".join([
        f"{t('given')} {n} {t('object')}s {t('sep')} {t('partition')} by {t('attr')} color",
        f"{t('step')} {t('filter')} ({t('attr')} color {t('eq')} {t_col}) {t('eq')} {c_hits}",
        f"{t('step')} {t('min')} {t('pos')} {t('eq')} {first_p} {t('impl')} {t('index')} {first_o}",
        f"{t('therefore')} {t('ans')} {first_o} {t('qed')}",
    ])
    q = f"In the left-to-right display ({desc_nl}), which object is the leftmost {t_col} item?"
    ans = f"The {t_col} items are at {c_hits}, so the leftmost one is the {first_o} at position {first_p}. Answer: {first_o}"
    return _make_item(q, cot, ans, first_o, "which_position_rank")


# ===========================================================================
# GROUP I: GRID / ABSTRACT ARC-STYLE (Types 34-36)
# ===========================================================================

# 34. grid_transform — rotate/reflect/recolor/crop/tile (grid/rotate/reflect/subst/slice/repeat/scale/translate/area/object/concat)
def gen_grid_transform(rng: random.Random) -> dict | None:
    sub = rng.choices(["crop_subst_reflect", "tile_repeat_concat", "scale_or_translate_obj"], weights=[40, 35, 25])[0]

    if sub == "crop_subst_reflect":
        c1, c2, c3 = rng.sample(range(1, 9), 3)
        g = [[rng.choice([0, c1, c2]) for _ in range(3)] for _ in range(3)]
        g[0][0] = c1
        g[1][1] = c2
        # Slice top-left 2x2, recolor c1 -> c3, and reflect horizontally
        cropped = [row[:2] for row in g[:2]]
        recol = _recolor(cropped, c1, c3)
        out_g = _flip_h(recol)
        gold = _fmt_grid_inline(out_g)
        cot = "\n".join([
            f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)}",
            f"{t('step')} S {t('assign')} {t('slice')} G[0:2,0:2] {t('eq')} {_fmt_grid_inline(cropped)}",
            f"{t('step')} R {t('assign')} {t('subst')} ({c1}->{c3}) S {t('eq')} {_fmt_grid_inline(recol)}",
            f"{t('step')} out {t('assign')} {t('reflect')} horiz R {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"Start with the 3x3 grid G = {_fmt_grid_inline(g)}. "
            f"(1) Crop the top-left 2x2 subgrid (rows 0..1, cols 0..1), "
            f"(2) recolor every {c1} to {c3}, and "
            f"(3) reflect the 2x2 grid horizontally (left-right flip). Write the resulting 2x2 grid."
        )
        ans = f"Cropping gives {_fmt_grid_inline(cropped)}, recoloring {c1}->{c3} gives {_fmt_grid_inline(recol)}, and horizontal reflection gives {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "set_list_grid")

    if sub == "tile_repeat_concat":
        c1, c2 = rng.sample(range(1, 9), 2)
        g = [[c1, c2], [0, c1]]
        rot_g = _rot90_cw(g)
        # Concatenate g and rot_g horizontally (or repeat g 2x horizontally)
        use_repeat = rng.random() < 0.55
        if use_repeat:
            out_g = [row + row for row in g]
            recol_g = _recolor(out_g, c1, c2)
            gold = _fmt_grid_inline(recol_g)
            cot = "\n".join([
                f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)} ({t('area')} 4)",
                f"{t('step')} T {t('assign')} {t('repeat')} 2 horiz ({t('concat')} G,G) {t('eq')} {_fmt_grid_inline(out_g)}",
                f"{t('step')} out {t('assign')} {t('subst')} ({c1}->{c2}) T {t('eq')} {gold}",
                f"{t('check')} {t('area')} {t('eq')} 8 {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Given the 2x2 grid G = {_fmt_grid_inline(g)}, tile (repeat) G twice horizontally to form a 2x4 grid, "
                f"then recolor every cell of value {c1} to {c2}. What is the resulting 2x4 grid?"
            )
            ans = f"Tiling G horizontally gives {_fmt_grid_inline(out_g)}, and recoloring {c1}->{c2} yields {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold, "set_list_grid")
        else:
            out_g = [g[r] + rot_g[r] for r in range(2)]
            gold = _fmt_grid_inline(out_g)
            cot = "\n".join([
                f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)} ({t('area')} 4)",
                f"{t('step')} R {t('assign')} {t('rotate')} 90 cw G {t('eq')} {_fmt_grid_inline(rot_g)}",
                f"{t('step')} out {t('assign')} {t('concat')} horiz (G,R) {t('eq')} {gold}",
                f"{t('check')} {t('area')} {t('eq')} 8 {t('therefore')} {t('ans')} {gold} {t('qed')}",
            ])
            q = (
                f"Take the 2x2 grid G = {_fmt_grid_inline(g)}, create R by rotating G 90 degrees clockwise, "
                f"and concatenate G and R side-by-side horizontally [G | R]. What 2x4 grid results?"
            )
            ans = f"Rotating G 90 degrees CW gives {_fmt_grid_inline(rot_g)}, and horizontal concatenation gives {gold}. Answer: {gold}"
            return _make_item(q, cot, ans, gold, "set_list_grid")

    # scale_or_translate_obj
    c1, c2 = rng.sample(range(1, 9), 2)
    g = [[0, 0, 0], [c1, c1, 0], [0, c1, 0]]
    comps = _connected_components(g)
    if len(comps) != 1 or len(comps[0][1]) != 3:
        return None
    # Translate component by (-1, +1) and recolor to c2, or scale 2x and count area
    if rng.random() < 0.5:
        out_g = [[0, 0, 0] for _ in range(3)]
        for r, c in comps[0][1]:
            out_g[r - 1][c + 1] = c2
        gold = _fmt_grid_inline(out_g)
        cot = "\n".join([
            f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)} {t('sep')} {t('object')} cells={comps[0][1]} ({t('area')} 3)",
            f"{t('step')} {t('translate')} (-1,+1) cells {t('eq')} {[(r-1, c+1) for r, c in comps[0][1]]}",
            f"{t('step')} {t('subst')} ({c1}->{c2}) {t('impl')} {gold}",
            f"{t('check')} {t('area')} {t('eq')} 3 {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"In the 3x3 grid G = {_fmt_grid_inline(g)}, translate the non-zero object 1 row up (-1) and 1 column right (+1), "
            f"and recolor its cells from {c1} to {c2}. What is the resulting 3x3 grid?"
        )
        ans = f"Shifting the 3-cell object by (-1, +1) and recoloring to {c2} yields {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "set_list_grid")
    else:
        k_sc = rng.choice([2, 3])
        new_area = len(comps[0][1]) * (k_sc ** 2)
        cot = "\n".join([
            f"{t('given')} {t('grid')} G {t('assign')} {_fmt_grid_inline(g)} {t('sep')} {t('object')} color={c1}",
            f"{t('step')} {t('area')} A0 {t('assign')} {len(comps[0][1])} {t('sep')} {t('scale')} factor k {t('assign')} {k_sc}",
            f"{t('step')} {t('repeat')} {k_sc}x{k_sc} per_cell {t('impl')} {t('area')} A1 {t('assign')} {len(comps[0][1])} {t('mul')} {k_sc*k_sc} {t('eq')} {new_area}",
            f"{t('therefore')} {t('ans')} {new_area} {t('qed')}",
        ])
        q = (
            f"The 3x3 grid G = {_fmt_grid_inline(g)} contains a foreground object of color {c1}. "
            f"If the grid is upscaled by a factor of {k_sc} (replacing every cell with a {k_sc}x{k_sc} block), "
            f"how many cells of color {c1} appear in the scaled grid?"
        )
        ans = f"The object initially occupies 3 cells; scaling by {k_sc}x{k_sc} produces 3 * {k_sc**2} = {new_area} cells. Answer: {new_area}"
        return _make_item(q, cot, ans, str(new_area), "how_many")


# 35. rule_induction — infer rule from demo pairs, apply (induce/grid/map/check/subst/reflect/rotate/if)
def gen_rule_induction(rng: random.Random) -> dict | None:
    rule_id = rng.choice(["flip_h_recolor", "rot90_cw_add1", "cond_nonzero_map", "transpose_swap_colors"])
    c1, c2 = rng.sample(range(1, 7), 2)
    c3 = rng.choice([x for x in range(1, 9) if x not in (c1, c2)])

    def _rand_2x2() -> list[list[int]]:
        g = [[rng.choice([0, c1, c2]) for _ in range(2)] for _ in range(2)]
        g[0][0] = c1
        g[1][0] = c2
        g[0][1] = 0
        return g

    d1_in = _rand_2x2()
    d2_in = [[0, c1], [c2, c1]]
    test_in = [[c2, c1], [0, c2]]

    if rule_id == "flip_h_recolor":
        def _apply(g):
            return _recolor(_flip_h(g), c1, c3)
        rule_sym = f"{t('reflect')} horiz {t('sep')} {t('map')} {t('subst')} ({c1}->{c3})"
        rule_nl = f"reflect horizontally and recolor {c1} to {c3}"
    elif rule_id == "rot90_cw_add1":
        def _apply(g):
            r = _rot90_cw(g)
            return [[(v + 1 if v > 0 else 0) for v in row] for row in r]
        rule_sym = f"{t('rotate')} 90 cw {t('sep')} {t('map')} ({t('if')} v>0: v+1)"
        rule_nl = "rotate 90 degrees clockwise and increment every non-zero cell by 1"
    elif rule_id == "cond_nonzero_map":
        def _apply(g):
            return [[(c3 if v == c1 else (0 if v == c2 else v)) for v in row] for row in g]
        rule_sym = f"{t('map')} ({t('if')} v={c1}->{c3}; {t('if')} v={c2}->0)"
        rule_nl = f"replace {c1} with {c3} and clear {c2} to 0"
    else:
        def _apply(g):
            tr = _transpose(g)
            return [[(c2 if v == c1 else (c1 if v == c2 else v)) for v in row] for row in tr]
        rule_sym = f"{t('reflect')} diag {t('sep')} {t('map')} {t('subst')} ({c1}<->{c2})"
        rule_nl = f"transpose across the main diagonal and swap colors {c1} and {c2}"

    d1_out = _apply(d1_in)
    d2_out = _apply(d2_in)
    test_out = _apply(test_in)
    if d1_out == d1_in or test_out == test_in:
        return None
    gold = _fmt_grid_inline(test_out)
    cot = "\n".join([
        f"{t('given')} demos: D1:{_fmt_grid_inline(d1_in)}->{_fmt_grid_inline(d1_out)} {t('sep')} D2:{_fmt_grid_inline(d2_in)}->{_fmt_grid_inline(d2_out)}",
        f"{t('step')} {t('induce')} rule T: {rule_sym}",
        f"{t('step')} {t('check')} T(D1) {t('eq')} {_fmt_grid_inline(d1_out)} {t('and')} T(D2) {t('eq')} {_fmt_grid_inline(d2_out)}",
        f"{t('step')} apply T({t('grid')} {_fmt_grid_inline(test_in)}) {t('eq')} {gold} {t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    if rng.random() < 0.35:
        wrongs = [
            _fmt_grid_inline(_flip_v(test_out)),
            _fmt_grid_inline(_rot90_cw(test_in)),
            _fmt_grid_inline(_flip_h(test_in)),
            _fmt_grid_inline(_rot180(test_out)),
        ]
        opts, mc_blk, letters, letter = _distinct_str_options(rng, gold, wrongs, 4)
        if not opts:
            return None
        cot_mc = cot.replace(f"{t('ans')} {gold}", f"{t('ans')} {letter}")
        q = (
            f"Study the two demonstration grid pairs:\n"
            f"Demo 1: {_fmt_grid_inline(d1_in)} -> {_fmt_grid_inline(d1_out)}\n"
            f"Demo 2: {_fmt_grid_inline(d2_in)} -> {_fmt_grid_inline(d2_out)}\n"
            f"Induce the transformation rule and select the output for test input {_fmt_grid_inline(test_in)}:\n{mc_blk}"
        )
        ans = f"The induced rule ({rule_nl}) transforms {_fmt_grid_inline(test_in)} into {gold}. Answer: ({letter})"
        return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
    q = (
        f"From the two demonstration pairs below, induce the exact grid transformation rule:\n"
        f"Demo 1: {_fmt_grid_inline(d1_in)} -> {_fmt_grid_inline(d1_out)}\n"
        f"Demo 2: {_fmt_grid_inline(d2_in)} -> {_fmt_grid_inline(d2_out)}\n"
        f"Apply the same rule to the test input {_fmt_grid_inline(test_in)} and write the output grid."
    )
    ans = f"Inducing the rule ({rule_nl}) and applying it to {_fmt_grid_inline(test_in)} yields {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold, "set_list_grid")


# 36. pattern_completion — number/grid pattern continuation (induce/recur/index/next/repeat/grid)
def gen_pattern_completion(rng: random.Random) -> dict | None:
    sub = rng.choices(["alternating_diff_cycle", "quadratic_second_diff", "grid_row_shift_pattern"], weights=[40, 35, 25])[0]

    if sub == "alternating_diff_cycle":
        d1 = rng.randint(2, 8)
        d2 = rng.choice([x for x in range(-5, 11) if x != d1 and x != 0])
        a0 = rng.randint(4, 20)
        seq = [a0]
        for i in range(6):
            seq.append(seq[-1] + (d1 if i % 2 == 0 else d2))
        shown = seq[:5]
        nxt = seq[5]
        diffs = [shown[i + 1] - shown[i] for i in range(4)]
        if diffs != [d1, d2, d1, d2]:
            return None
        cot = "\n".join([
            f"{t('given')} seq {shown} {t('sep')} {t('find')} {t('next')} {t('index')} a_6",
            f"{t('step')} {t('induce')} diffs {diffs} {t('eq')} {t('repeat')} [{d1},{d2}]",
            f"{t('step')} {t('recur')} delta_5 {t('eq')} {d2} {t('sep')} {t('next')} a_6 {t('assign')} {shown[-1]} {t('add')} ({d2}) {t('eq')} {nxt}",
            f"{t('therefore')} {t('ans')} {nxt} {t('qed')}",
        ])
        q = f"Identify the alternating-difference pattern in the sequence {', '.join(str(x) for x in shown)} and find the next term."
        ans = f"Consecutive differences alternate as [{d1}, {d2}, {d1}, {d2}], so the next difference is {d2} and the 6th term is {shown[-1]} + ({d2}) = {nxt}. Answer: {nxt}"
        return _make_item(q, cot, ans, str(nxt), "next_item_prediction")

    if sub == "quadratic_second_diff":
        a0 = rng.randint(2, 12)
        v0 = rng.randint(2, 7)
        acc = rng.randint(2, 5)
        seq = [a0]
        cur_d = v0
        for _ in range(5):
            seq.append(seq[-1] + cur_d)
            cur_d += acc
        shown = seq[:5]
        nxt = seq[5]
        d1 = [shown[i + 1] - shown[i] for i in range(4)]
        d2 = [d1[i + 1] - d1[i] for i in range(3)]
        if d2 != [acc, acc, acc]:
            return None
        next_d1 = d1[-1] + acc
        if shown[-1] + next_d1 != nxt:
            return None
        cot = "\n".join([
            f"{t('given')} seq {shown} {t('sep')} {t('find')} {t('next')} {t('index')} a_6",
            f"{t('step')} {t('induce')} D1 {d1} {t('sep')} D2 {d2} (const {acc})",
            f"{t('step')} {t('recur')} next_D1 {t('assign')} {d1[-1]} {t('add')} {acc} {t('eq')} {next_d1}",
            f"{t('step')} {t('next')} a_6 {t('assign')} {shown[-1]} {t('add')} {next_d1} {t('eq')} {nxt} {t('therefore')} {t('ans')} {nxt} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, nxt, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(nxt), dists, 4)
            if not opts:
                return None
            cot_mc = cot.replace(f"{t('ans')} {nxt}", f"{t('ans')} {letter}")
            q = f"Find the 6th term continuing the quadratic number pattern: {', '.join(str(x) for x in shown)}, ...\n{mc_blk}"
            ans = f"First differences are {d1} (constant second difference {acc}), so the next difference is {next_d1} and a_6 = {nxt}. Answer: ({letter})"
            return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"Continue the second-order difference pattern {', '.join(str(x) for x in shown)}, ____ by predicting the 6th term."
        ans = f"First differences are {d1} with constant step +{acc}, so adding {next_d1} to {shown[-1]} gives {nxt}. Answer: {nxt}"
        return _make_item(q, cot, ans, str(nxt), "next_item_prediction")

    # grid_row_shift_pattern: 3 frames of 1x3 or 2x2 grid cyclic shift + increment
    a, b, c = rng.sample(range(1, 9), 3)
    step_inc = rng.randint(1, 3)
    g1 = [[a, b], [c, a]]
    g2 = [[c + step_inc, a + step_inc], [a + step_inc, b + step_inc]]
    g3 = [[a + 2 * step_inc, b + 2 * step_inc], [c + 2 * step_inc, a + 2 * step_inc]]
    g4 = [[c + 3 * step_inc, a + 3 * step_inc], [a + 3 * step_inc, b + 3 * step_inc]]
    gold = _fmt_grid_inline(g4)
    cot = "\n".join([
        f"{t('given')} {t('grid')} seq G1={_fmt_grid_inline(g1)}, G2={_fmt_grid_inline(g2)}, G3={_fmt_grid_inline(g3)}",
        f"{t('step')} {t('induce')} {t('recur')} G_{{k+1}} {t('assign')} {t('repeat')} swap_rows(G_k) + {step_inc}",
        f"{t('step')} {t('next')} {t('index')} G4 {t('assign')} swap_rows(G3) + {step_inc} {t('eq')} {gold}",
        f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
    ])
    q = (
        f"Observe the 2x2 grid sequence:\n"
        f"Frame 1: {_fmt_grid_inline(g1)}\n"
        f"Frame 2: {_fmt_grid_inline(g2)}\n"
        f"Frame 3: {_fmt_grid_inline(g3)}\n"
        f"Each step swaps the two rows and adds {step_inc} to every cell. What is Frame 4?"
    )
    ans = f"Swapping the two rows of Frame 3 and adding {step_inc} to each entry produces {gold}. Answer: {gold}"
    return _make_item(q, cot, ans, gold, "next_item_prediction")


# ===========================================================================
# GROUP J: CAUSAL / CODE / META (Types 37-40)
# ===========================================================================

# 37. causal_judgement — actual cause, but-for, intentionality (cause/counterfact/intent/cond)
def gen_causal_judgement(rng: random.Random) -> dict | None:
    sub = rng.choices(["conjunctive_vs_overdet", "threshold_but_for", "intent_side_effect_mc"], weights=[40, 35, 25])[0]
    p1, p2 = rng.sample(M_PEOPLE, 2)
    city = rng.choice(M_CITIES)

    if sub == "conjunctive_vs_overdet":
        is_conj = rng.choice([True, False])  # True => Y = A and B (but-for holds); False => Y = A or B with A=1, B=1 (overdetermined, strict but-for fails)
        if is_conj:
            # Y = A and B, A=1, B=1 -> without A, Y=0 -> A IS a but-for cause
            actual_y = True
            cf_y = False
            but_for = (actual_y and not cf_y)
            rule_nl = "BOTH switches (Switch A and Switch B) must be closed simultaneously for the floodgate to open."
            act_nl = f"{p1} intentionally closes Switch A, and {p2} intentionally closes Switch B. The floodgate opens."
            mech_sym = f"Y {t('iff')} (A {t('and')} B)"
        else:
            # Y = A or B, A=1, B=1 -> without A, Y is still 1 (since B=1) -> strict but-for is False
            actual_y = True
            cf_y = True
            but_for = (actual_y and not cf_y)
            rule_nl = "EITHER Signal A OR Signal B alone is sufficient to trip the emergency siren."
            act_nl = f"At 12:00, {p1} intentionally sends Signal A while {p2} simultaneously and independently sends Signal B. The siren trips."
            mech_sym = f"Y {t('iff')} (A {t('or')} B)"

        if but_for != is_conj:
            return None
        gold = "Yes" if but_for else "No"
        cot = "\n".join([
            f"{t('given')} {mech_sym} {t('sep')} {t('intent')} {p1}:A=1, {p2}:B=1 {t('impl')} Y=1",
            f"{t('step')} {t('counterfact')} {t('cond')} do(A=0) {t('sep') if False else t('sep')} B=1 {t('impl')} Y_cf {t('eq')} {1 if cf_y else 0}",
            f"{t('check')} but_for({t('cause')} A->Y) {t('iff')} (Y=1 {t('and')} Y_cf=0) {t('eq')} {t('true') if but_for else t('false')}",
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"At {city} station: {rule_nl} {act_nl} "
            f"Under the strict counterfactual 'but-for' test (would the outcome NOT have occurred if {p1} had not acted, holding {p2}'s action fixed?), "
            f"is {p1}'s action a strict but-for cause of the outcome? Answer Yes or No."
        )
        ans = (
            f"Without {p1}'s action (A=0, B=1), the conjunctive condition fails (Y_cf=0), so {p1}'s action is a but-for cause. Answer: Yes"
            if but_for
            else f"Because {p2}'s independent action (B=1) is already sufficient (Y_cf=1 even if A=0), the outcome is overdetermined and strict but-for causation is No. Answer: No"
        )
        return _make_item(q, cot, ans, gold, "true_false_yes_no")

    if sub == "threshold_but_for":
        # 3 generators/voters with weights w1, w2, w3 and threshold T; all 3 active (w1+w2+w3 >= T)
        w1 = rng.randint(30, 50)
        w2 = rng.randint(25, 45)
        w3 = rng.randint(10, 20)
        tot = w1 + w2 + w3
        # Pick T so that removing w1 drops below T (w2+w3 < T), while removing w3 stays >= T (w1+w2 >= T)
        T = w2 + w3 + rng.randint(3, min(12, w1 - 3))
        if not (w2 + w3 < T <= w1 + w2):
            return None
        query_p1 = rng.choice([True, False])  # True -> ask about p1 (w1, pivotal=Yes); False -> ask about backup (w3, pivotal=No)
        rem = (tot - w1) if query_p1 else (tot - w3)
        pivotal = (tot >= T) and (rem < T)
        if pivotal != query_p1:
            return None
        gold = "Yes" if pivotal else "No"
        target_name = f"Unit A ({w1} MW)" if query_p1 else f"Unit C ({w3} MW)"
        cot = "\n".join([
            f"{t('given')} trip {t('iff')} load {t('geq')} {T} {t('sep')} {t('intent')} active A={w1}, B={w2}, C={w3} (tot={tot})",
            f"{t('step')} {t('counterfact')} {t('cond')} remove({target_name.split()[1]}) {t('impl')} load_cf {t('assign')} {tot} {t('sub')} {w1 if query_p1 else w3} {t('eq')} {rem}",
            f"{t('check')} {rem} {t('lt')} {T} {t('eq')} {t('true') if pivotal else t('false')} {t('impl')} {t('cause')} {t('eq')} {t('true') if pivotal else t('false')}",
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = (
            f"A grid breaker trips whenever total load reaches at least {T} MW. Currently Unit A ({w1} MW), Unit B ({w2} MW), "
            f"and Unit C ({w3} MW) are all running (total {tot} MW), so the breaker trips. "
            f"Is {target_name} a counterfactual 'but-for' cause of the trip (i.e., would shutting off ONLY {target_name} prevent the trip)? Answer Yes or No."
        )
        ans = f"Without {target_name}, remaining load is {rem} MW ({'< ' + str(T) if pivotal else '>= ' + str(T)} MW), so but-for causation is {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "does_it_follow")

    # intent_side_effect_mc
    is_intended = rng.choice([True, False])
    if is_intended:
        story = (
            f"{p1} reroutes cooling water to Reactor 2 specifically in order to lower Reactor 2's core temperature. "
            f"Without the rerouting, Reactor 2's temperature would not drop."
        )
        gold_txt = "Both a but-for cause and an intended outcome"
    else:
        story = (
            f"{p1} turns on the high-output exhaust fan solely to clear soldering fumes from the workshop. "
            f"{p1} knows the fan noise will wake the night watchman next door, though {p1} has no desire to wake him. "
            f"Without the fan running, the watchman would have stayed asleep."
        )
        gold_txt = "A but-for cause, but a foreseen unintended side effect"
    wrongs = [
        "Neither a but-for cause nor a foreseen outcome",
        "An intended outcome that fails the counterfactual but-for test",
        "Both a but-for cause and an intended outcome" if not is_intended else "A but-for cause, but a foreseen unintended side effect",
    ]
    opts, mc_blk, letters, letter = _distinct_str_options(rng, gold_txt, wrongs, 4)
    if not opts:
        return None
    cot = "\n".join([
        f"{t('given')} action A by {p1} {t('sep')} outcome E",
        f"{t('step')} {t('counterfact')} {t('cond')} do(A=0) {t('impl')} E=0 {t('therefore')} {t('cause')}(A,E) {t('eq')} {t('true')}",
        f"{t('step')} goal_check: {t('intent')}(A,E) {t('eq')} {t('true') if is_intended else t('false')}",
        f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    q = f"Scenario: {story}\nHow does causal and intentionality analysis classify the outcome?\n{mc_blk}"
    ans = f"The action is a necessary but-for cause, and intentionality is {is_intended}, matching ({letter}). Answer: ({letter})"
    return _make_item(q, cot, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)


# 38. code_output — predict program output, control flow (if/loop/call/return/state/range/push/pop/floor/log/recur)
def gen_code_output(rng: random.Random) -> dict | None:
    sub = rng.choices(["helper_loop_branch", "stack_push_pop_loop", "while_halving_log_recur"], weights=[40, 35, 25])[0]

    if sub == "helper_loop_branch":
        m_mod = rng.choice([2, 3])
        c_mul = rng.randint(2, 4)
        c_add = rng.randint(1, 6)
        c_sub = rng.randint(1, 4)
        n_hi = rng.randint(4, 6)
        code_str = "\n".join([
            "def step_fn(x):",
            f"    if x % {m_mod} == 0:",
            f"        return x * {c_mul} + {c_add}",
            f"    return x - {c_sub}",
            "acc = 0",
            f"for k in range(1, {n_hi + 1}):",
            "    acc = acc + step_fn(k)",
            "print(acc)",
        ])
        out, err = _exec_program(code_str)
        if err is not None or out is None:
            return None
        vals = [(k * c_mul + c_add if k % m_mod == 0 else k - c_sub) for k in range(1, n_hi + 1)]
        tot = sum(vals)
        if str(tot) != out:
            return None
        cot = "\n".join([
            f"{t('given')} {t('func')} step_fn(x): {t('if')} x%{m_mod}==0 {t('return')} {c_mul}x+{c_add} else {t('return')} x-{c_sub}",
            f"{t('step')} {t('state')} acc {t('assign')} 0 {t('sep')} {t('loop')} k {t('in')} {t('range')} 1..{n_hi}",
            f"{t('step')} {t('call')} step_fn(1..{n_hi}) {t('return')} {vals}",
            f"{t('step')} {t('state')} acc {t('assign')} {t('sum')} {vals} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
        ])
        person = rng.choice(M_PEOPLE)
        city = rng.choice(M_CITIES)
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, tot, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(tot), dists, 4)
            if not opts:
                return None
            cot_mc = cot.replace(f"{t('ans')} {tot}", f"{t('ans')} {letter}")
            q = f"[{person} @ {city}] Which integer is written to stdout when {person}'s Python code runs?\n```python\n{code_str}\n```\n{mc_blk}"
            ans = f"The loop accumulates {vals}, printing {tot}. Answer: ({letter})"
            return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"[{person} @ {city}] Trace the control flow of the Python code block and give the printed integer:\n```python\n{code_str}\n```"
        ans = f"For k = 1..{n_hi}, step_fn(k) returns {vals}, whose sum is {tot}. Answer: {tot}"
        return _make_item(q, cot, ans, str(tot), "open_numeric")

    if sub == "stack_push_pop_loop":
        n_hi = rng.randint(5, 8)
        c_mul = rng.randint(2, 5)
        init_v = rng.randint(2, 7)
        code_str = "\n".join([
            "def run_stack(lim):",
            f"    buf = [{init_v}]",
            "    for idx in range(1, lim + 1):",
            "        if idx % 3 == 0 and len(buf) > 1:",
            "            top = buf.pop()",
            "            buf.append(top + idx)",
            "        else:",
            f"            buf.append(idx * {c_mul})",
            "    return sum(buf)",
            f"print(run_stack({n_hi}))",
        ])
        out, err = _exec_program(code_str)
        if err is not None or out is None:
            return None
        st = [init_v]
        for i in range(1, n_hi + 1):
            if i % 3 == 0 and len(st) > 1:
                top = st.pop()
                st.append(top + i)
            else:
                st.append(i * c_mul)
        tot = sum(st)
        if str(tot) != out:
            return None
        cot = "\n".join([
            f"{t('given')} {t('call')} run_stack({n_hi}) {t('sep')} {t('state')} buf {t('assign')} [{init_v}]",
            f"{t('step')} {t('loop')} idx {t('in')} {t('range')} 1..{n_hi}: {t('if')} idx%3==0 {t('pop')} top & {t('push')} (top+idx) else {t('push')} {c_mul}*idx",
            f"{t('step')} final {t('state')} buf {t('eq')} {st}",
            f"{t('step')} {t('return')} {t('sum')} buf {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
        ])
        person = rng.choice(M_PEOPLE)
        city = rng.choice(M_CITIES)
        q = f"[{person} @ {city}] Compute the integer output printed by the Python stack routine:\n```python\n{code_str}\n```"
        ans = f"At termination the stack is {st}, which sums to {tot}. Answer: {tot}"
        return _make_item(q, cot, ans, str(tot), "open_numeric")

    # while_halving_log_recur
    base = rng.choice([2, 3])
    n0 = rng.randint(25, 130)
    bias = rng.randint(1, 5)
    code_str = "\n".join([
        "def depth_sum(n):",
        "    if n < 1:",
        "        return 0",
        f"    return {bias} + depth_sum(n // {base})",
        f"print(depth_sum({n0}))",
    ])
    out, err = _exec_program(code_str)
    if err is not None or out is None:
        return None
    steps_cnt = _floor_log_exact(base, n0) + 1
    tot = steps_cnt * bias
    if str(tot) != out:
        return None
    cot = "\n".join([
        f"{t('given')} {t('recur')} {t('call')} depth_sum({n0}) {t('sep')} {t('if')} n<1 {t('return')} 0",
        f"{t('step')} {t('loop')} halving n {t('assign')} {t('floor')} (n/{base}) {t('in')} {t('range')} 1..{steps_cnt}",
        f"{t('step')} calls {t('assign')} {t('floor')} ({t('log')}_{base}({n0})) {t('add')} 1 {t('eq')} {steps_cnt}",
        f"{t('step')} {t('state')} {t('return')} {steps_cnt} {t('mul')} {bias} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
    ])
    person = rng.choice(M_PEOPLE)
    city = rng.choice(M_CITIES)
    q = f"[{person} @ {city}] What integer value does this recursive Python routine print?\n```python\n{code_str}\n```"
    ans = f"The recursion makes floor(log_{base}({n0})) + 1 = {steps_cnt} positive calls, returning {steps_cnt} * {bias} = {tot}. Answer: {tot}"
    return _make_item(q, cot, ans, str(tot), "open_numeric")


# 39. code_debugging — find/fix bug, counterfactual (error/cause/counterfact/subst/check/intent/loop/if/return/range/swap)
def gen_code_debugging(rng: random.Random) -> dict | None:
    sub = rng.choices(["off_by_one_index_err", "zero_div_guard_bug", "wrong_accum_init_or_swap"], weights=[35, 35, 30])[0]

    if sub == "off_by_one_index_err":
        arr = rng.sample(range(3, 22), 5)
        buggy_code = "\n".join([
            f"xs = {arr}",
            "total = 0",
            "for i in range(1, len(xs) + 1):  # BUG",
            "    if xs[i] > 0:",
            "        total += xs[i]",
            "print(total)",
        ])
        fixed_code = buggy_code.replace("range(1, len(xs) + 1):  # BUG", "range(0, len(xs)):")
        b_out, b_err = _exec_program(buggy_code)
        f_out, f_err = _exec_program(fixed_code)
        if b_err != "IndexError" or f_err is not None or f_out != str(sum(arr)):
            return None
        tot = sum(arr)
        cot = "\n".join([
            f"{t('given')} {t('intent')} sum(xs) {t('sep')} {t('loop')} i {t('in')} {t('range')} 1..{len(arr)}",
            f"{t('step')} i={len(arr)} {t('cause')} {t('error')} IndexError (len={len(arr)})",
            f"{t('step')} {t('counterfact')} {t('subst')} range(1,len(xs)+1) -> {t('range')} 0..{len(arr)-1}",
            f"{t('check')} {t('if')} fixed {t('return')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
        ])
        q = (
            f"The buggy Python snippet below crashes with an `IndexError` when summing `xs`:\n"
            f"```python\n{buggy_code}\n```\n"
            f"Counterfactually, once `range(1, len(xs) + 1)` is replaced by `range(0, len(xs))`, what integer is printed?"
        )
        ans = f"Fixing the off-by-one range avoids the IndexError at i={len(arr)} and sums all elements to {tot}. Answer: {tot}"
        return _make_item(q, cot, ans, str(tot), "open_numeric")

    if sub == "zero_div_guard_bug":
        k_val = rng.randint(2, 5)
        num = 60
        xs = [k_val - 1, k_val, k_val + 2, k_val + 3]
        rng.shuffle(xs)
        buggy_code = "\n".join([
            "def sum_ratios(xs):",
            "    s = 0",
            "    for x in xs:",
            f"        if x >= {k_val}:  # BUG: allows x == {k_val}",
            f"            s += {num} // (x - {k_val})",
            "    return s",
            f"print(sum_ratios({xs}))",
        ])
        fixed_code = buggy_code.replace(f"if x >= {k_val}:  # BUG: allows x == {k_val}", f"if x > {k_val}:")
        _, b_err = _exec_program(buggy_code)
        f_out, f_err = _exec_program(fixed_code)
        expected = sum(num // (x - k_val) for x in xs if x > k_val)
        if b_err != "ZeroDivisionError" or f_err is not None or f_out != str(expected):
            return None
        cot = "\n".join([
            f"{t('given')} {t('intent')} guard x>{k_val} {t('sep')} {t('loop')} x {t('in')} {xs}",
            f"{t('step')} {t('if')} x=={k_val} {t('cause')} {t('error')} ZeroDivisionError ({num}//0)",
            f"{t('step')} {t('counterfact')} {t('subst')} (x>={k_val}) -> (x>{k_val})",
            f"{t('check')} {t('return')} {expected} {t('therefore')} {t('ans')} {expected} {t('qed')}",
        ])
        if rng.random() < 0.35:
            dists = [str(x) for x in _distinct_int_distractors(rng, expected, k=4)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, str(expected), dists, 4)
            if not opts:
                return None
            cot_mc = cot.replace(f"{t('ans')} {expected}", f"{t('ans')} {letter}")
            q = (
                f"In the function below, `if x >= {k_val}:` causes a `ZeroDivisionError` when `x == {k_val}`:\n"
                f"```python\n{buggy_code}\n```\n"
                f"Counterfactually, if the guard is repaired to `if x > {k_val}:`, what value is printed?\n{mc_blk}"
            )
            ans = f"With `x > {k_val}`, `x == {k_val}` is skipped and the valid quotients sum to {expected}. Answer: ({letter})"
            return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = (
            f"The function below raises `ZeroDivisionError` because the guard `if x >= {k_val}:` lets `x == {k_val}` through:\n"
            f"```python\n{buggy_code}\n```\n"
            f"If we fix the guard to `if x > {k_val}:`, what integer does the script print?"
        )
        ans = f"Repairing the guard to `x > {k_val}` skips {k_val} and prints {expected}. Answer: {expected}"
        return _make_item(q, cot, ans, str(expected), "open_numeric")

    # wrong_accum_init_or_swap
    xs = rng.sample(range(2, 9), 3)
    buggy_code = "\n".join([
        "def prod_list(xs):",
        "    p = 0  # BUG: should be 1",
        "    for i in range(len(xs)):",
        "        p = p * xs[i]",
        "    return p",
        f"print(prod_list({xs}))",
    ])
    fixed_code = buggy_code.replace("p = 0  # BUG: should be 1", "p = 1")
    b_out, b_err = _exec_program(buggy_code)
    f_out, f_err = _exec_program(fixed_code)
    prod_v = math.prod(xs)
    if b_err is not None or b_out != "0" or f_err is not None or f_out != str(prod_v):
        return None
    cot = "\n".join([
        f"{t('given')} {t('intent')} product({xs}) {t('sep')} {t('loop')} i {t('in')} {t('range')} 0..2",
        f"{t('step')} p=0 {t('cause')} {t('error')} wrong_return 0",
        f"{t('step')} {t('counterfact')} {t('subst')} ({t('swap')} p=0 -> p=1) {t('impl')} {t('if')} init=1 {t('return')} {prod_v}",
        f"{t('check')} {prod_v} {t('neq')} 0 {t('therefore')} {t('ans')} {prod_v} {t('qed')}",
    ])
    q = (
        f"The function `prod_list` below is intended to return the product of all numbers in `xs = {xs}`, "
        f"but always prints `0` due to an initialization bug:\n```python\n{buggy_code}\n```\n"
        f"Counterfactually, when `p = 0` is fixed to `p = 1`, what integer is printed?"
    )
    ans = f"Initializing `p = 1` multiplies {xs} to return {prod_v}. Answer: {prod_v}"
    return _make_item(q, cot, ans, str(prod_v), "open_numeric")


# 40. meta_mc_elimination — recall formula, substitute, eliminate options (recall/subst/elim/attr/call/unit)
def gen_meta_mc_elimination(rng: random.Random) -> dict | None:
    sub = rng.choices(["physics_chem_formula_10mc", "catalog_multi_attr_elim", "geometry_finance_formula_mc"], weights=[45, 30, 25])[0]

    if sub == "physics_chem_formula_10mc":
        kind = rng.choice(["kinetic_energy", "electrical_power", "ideal_momentum", "spring_potential"])
        if kind == "kinetic_energy":
            m = rng.choice([2, 4, 6, 8, 10, 12])
            v = rng.randint(3, 11)
            val = (m * (v ** 2)) // 2
            unit_s = "J"
            formula_sym = "KE = (1/2)*m*v^2"
            given_nl = f"mass m = {m} kg and velocity v = {v} m/s"
            q_ask = "translational kinetic energy"
        elif kind == "electrical_power":
            i_cur = rng.randint(2, 9)
            r_res = rng.randint(3, 15)
            val = (i_cur ** 2) * r_res
            unit_s = "W"
            formula_sym = "P = I^2 * R"
            given_nl = f"current I = {i_cur} A and resistance R = {r_res} ohms"
            q_ask = "dissipated electrical power"
        elif kind == "ideal_momentum":
            m = rng.randint(4, 18)
            v = rng.randint(5, 22)
            val = m * v
            unit_s = "kg*m/s"
            formula_sym = "p = m * v"
            given_nl = f"mass m = {m} kg and speed v = {v} m/s"
            q_ask = "linear momentum magnitude"
        else:
            k_sp = rng.choice([10, 20, 40, 50, 80, 100])
            x_d = rng.randint(2, 8)
            val = (k_sp * (x_d ** 2)) // 2
            unit_s = "J"
            formula_sym = "U = (1/2)*k*x^2"
            given_nl = f"spring constant k = {k_sp} N/m and compression x = {x_d} m"
            q_ask = "elastic potential energy"

        n_opts = rng.choice([7, 8, 10])
        dists = [f"{d} {unit_s}" for d in _distinct_int_distractors(rng, val, k=n_opts + 2)]
        gold_s = f"{val} {unit_s}"
        opts, mc_blk, letters, letter = _distinct_str_options(rng, gold_s, dists, n_opts)
        if not opts:
            return None
        elims = [L for L in letters if L != letter][:4]
        cot = "\n".join([
            f"{t('given')} {t('attr')} ({given_nl}) {t('sep')} {t('unit')} {unit_s}",
            f"{t('step')} {t('recall')} {formula_sym}",
            f"{t('step')} {t('call')} eval {t('subst')} attrs {t('eq')} {val} {t('unit')} {unit_s}",
            f"{t('step')} {t('elim')} {','.join(elims)} {t('neq')} {val} {t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = f"An object or circuit has {given_nl}. Recall the governing physical law and determine its {q_ask}:\n{mc_blk}"
        ans = f"Applying {formula_sym} yields {gold_s}, eliminating all other options. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, _mc_format_tag(n_opts), is_mc=True, mc_letters=letters)

    if sub == "catalog_multi_attr_elim":
        n_opts = rng.choice([6, 7, 8])
        names = rng.sample(M_WORDS, n_opts)
        zones = ["alpha", "beta", "gamma"]
        grades = ["tier-1", "tier-2", "tier-3"]
        t_zone = rng.choice(zones)
        t_grade = rng.choice(grades)
        t_min_score = rng.randint(60, 80)

        # Candidate 0 satisfies all 3; every other candidate violates at least one
        cands = [(names[0], t_zone, t_grade, t_min_score + rng.randint(3, 18))]
        for i in range(1, n_opts):
            violation = i % 3
            z = t_zone if violation != 0 else rng.choice([x for x in zones if x != t_zone])
            g = t_grade if violation != 1 else rng.choice([x for x in grades if x != t_grade])
            sc = (t_min_score + rng.randint(2, 15)) if violation != 2 else (t_min_score - rng.randint(4, 20))
            cands.append((names[i], z, g, sc))

        valid_cands = [c for c in cands if c[1] == t_zone and c[2] == t_grade and c[3] >= t_min_score]
        if len(valid_cands) != 1 or valid_cands[0][0] != names[0]:
            return None
        spec_list = [f"{nm} (zone={z}, grade={g}, score={sc})" for (nm, z, g, sc) in cands]
        rng.shuffle(spec_list)
        opts, mc_blk, letters, letter = _distinct_str_options(rng, names[0], names[1:], n_opts)
        if not opts:
            return None
        elims = [L for L in letters if L != letter][:4]
        cot = "\n".join([
            f"{t('given')} {n_opts} candidates {t('sep')} {t('recall')} req: {t('attr')} zone={t_zone}, grade={t_grade}, score>={t_min_score}",
            f"{t('step')} {t('subst')} filter_zone {t('and')} filter_grade {t('and')} score>={t_min_score}",
            f"{t('step')} {t('elim')} {','.join(elims)} {t('sep')} survivor {t('eq')} {names[0]}",
            f"{t('therefore')} {t('ans')} {letter} {t('qed')}",
        ])
        q = (
            f"Candidate profiles: {'; '.join(spec_list)}.\n"
            f"Which candidate satisfies ALL THREE requirements: zone = {t_zone}, grade = {t_grade}, and score >= {t_min_score}?\n{mc_blk}"
        )
        ans = f"Eliminating candidates that fail zone, grade, or minimum score leaves only {names[0]}. Answer: ({letter})"
        return _make_item(q, cot, ans, letter, _mc_format_tag(n_opts), is_mc=True, mc_letters=letters)

    # geometry_finance_formula_mc
    b1 = rng.randint(4, 14)
    b2 = rng.randint(6, 16)
    h = rng.choice([2, 4, 6, 8, 10])
    area_v = ((b1 + b2) * h) // 2
    n_opts = rng.choice([5, 6, 8])
    dists = [f"{d} m^2" for d in _distinct_int_distractors(rng, area_v, k=n_opts + 2)]
    gold_s = f"{area_v} m^2"
    opts, mc_blk, letters, letter = _distinct_str_options(rng, gold_s, dists, n_opts)
    if not opts:
        return None
    elims = [L for L in letters if L != letter][:3]
    cot = "\n".join([
        f"{t('given')} trapezoid {t('attr')} b1={b1}, b2={b2}, h={h} {t('unit')} m",
        f"{t('step')} {t('recall')} Area = ((b1 + b2) * h) / 2",
        f"{t('step')} {t('call')} Area {t('subst')} (({b1}+{b2})*{h})/2 {t('eq')} {area_v} {t('unit')} m^2",
        f"{t('step')} {t('elim')} {','.join(elims)} {t('therefore')} {t('ans')} {letter} {t('qed')}",
    ])
    q = f"A trapezoid has parallel bases of lengths {b1} m and {b2} m and a perpendicular height of {h} m. What is its area?\n{mc_blk}"
    ans = f"Using Area = (b1 + b2) * h / 2 = ({b1} + {b2}) * {h} / 2 = {area_v} m^2. Answer: ({letter})"
    return _make_item(q, cot, ans, letter, _mc_format_tag(n_opts), is_mc=True, mc_letters=letters)


# ===========================================================================
# GROUP K: BRIDGE TYPES FOR FULL 142-OPERATOR & BENCHMARK COVERAGE (Types 41-43)
# ===========================================================================

# 41. date_understanding — datetime verified calendar & weekday arithmetic (time/unit/next/interval/recall)
def gen_date_understanding(rng: random.Random) -> dict | None:
    sub = rng.choices(["cross_month_date", "weekday_shift", "days_between_dates"], weights=[40, 35, 25])[0]

    if sub == "cross_month_date":
        yr = rng.choice([2025, 2026, 2027])
        mo = rng.choice([1, 3, 4, 5, 6, 7, 8, 9, 10])
        d0 = datetime.date(yr, mo, rng.randint(18, 27))
        delta = rng.randint(9, 25)
        d1 = d0 + datetime.timedelta(days=delta)
        dim = (datetime.date(yr, mo + 1, 1) - datetime.date(yr, mo, 1)).days
        gold = d1.isoformat()
        cot = "\n".join([
            f"{t('given')} {t('time')} t0 {t('assign')} {d0.isoformat()} {t('sep')} step +{delta} {t('unit')} days",
            f"{t('step')} {t('recall')} days_in({M_MONTHS[mo-1]}) {t('eq')} {dim} {t('sep')} {t('interval')} [{d0.isoformat()},{gold}]",
            f"{t('step')} {t('next')} +{delta} {t('unit')} days {t('eq')} {gold}",
            f"{t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        if rng.random() < 0.35:
            wrongs = [(d1 + datetime.timedelta(days=k)).isoformat() for k in (-2, -1, 1, 2, 3)]
            opts, mc_blk, letters, letter = _distinct_str_options(rng, gold, wrongs, 5)
            if not opts:
                return None
            cot_mc = cot.replace(f"{t('ans')} {gold}", f"{t('ans')} {letter}")
            q = f"A project milestone starts on {d0.isoformat()} and concludes exactly {delta} days later. What is the conclusion date (YYYY-MM-DD)?\n{mc_blk}"
            ans = f"Adding {delta} days across the {dim}-day month of {M_MONTHS[mo-1]} lands on {gold}. Answer: ({letter})"
            return _make_item(q, cot_mc, ans, letter, "mc_4_5", is_mc=True, mc_letters=letters)
        q = f"If an inspection is logged on {d0.isoformat()} and the follow-up is scheduled {delta} days later, what is the follow-up date in YYYY-MM-DD format?"
        ans = f"Advancing {delta} days from {d0.isoformat()} gives {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "open_numeric")

    if sub == "weekday_shift":
        w0 = rng.randint(0, 6)
        delta = rng.choice([-23, -19, -16, -12, -9, 11, 16, 18, 23, 25, 30, 37, 45])
        w1 = (w0 + delta) % 7
        rem = delta % 7
        gold = M_WEEKDAYS[w1]
        person = rng.choice(M_PEOPLE)
        city = rng.choice(M_CITIES)
        dir_nl = f"{delta} days after that day" if delta > 0 else f"{abs(delta)} days prior to that day"
        cot = "\n".join([
            f"{t('given')} {t('time')} today {t('assign')} {M_WEEKDAYS[w0]} {t('sep')} offset {delta} {t('unit')} days",
            f"{t('step')} {t('recall')} 1 week {t('eq')} 7 {t('unit')} days {t('sep')} {delta} {t('mod')} 7 {t('eq')} {rem}",
            f"{t('step')} {t('next')} {M_WEEKDAYS[w0]} +{rem} {t('eq')} {gold}",
            f"{t('check')} {t('interval')} mod_7 {t('eq')} {t('true')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = f"In {city}, {person}'s shift log falls on a {M_WEEKDAYS[w0]}. Which weekday falls {dir_nl}?"
        ans = f"Since {delta} mod 7 = {rem}, shifting {M_WEEKDAYS[w0]} by {rem} days gives {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "which_position_rank")

    # days_between_dates
    yr = rng.choice([2025, 2026, 2027])
    mo = rng.randint(2, 9)
    d0 = datetime.date(yr, mo, rng.randint(5, 18))
    span = rng.randint(14, 38)
    d1 = d0 + datetime.timedelta(days=span)
    if (d1 - d0).days != span:
        return None
    cot = "\n".join([
        f"{t('given')} {t('interval')} [{d0.isoformat()}, {d1.isoformat()}] {t('sep')} {t('time')} t0={d0.isoformat()}",
        f"{t('step')} {t('recall')} month lengths {t('sep')} {t('time')} t1 {t('sub')} t0",
        f"{t('step')} {t('next')} span {t('assign')} {span} {t('unit')} days",
        f"{t('check')} {span} {t('gt')} 0 {t('eq')} {t('true')} {t('therefore')} {t('ans')} {span} {t('qed')}",
    ])
    q = f"How many calendar days elapse between {d0.isoformat()} and {d1.isoformat()}?"
    ans = f"The interval from {d0.isoformat()} to {d1.isoformat()} spans {span} days. Answer: {span}"
    return _make_item(q, cot, ans, str(span), "how_many")


# 42. set_operations — exact set algebra & relations (all 16 set tokens!)
def gen_set_operations(rng: random.Random) -> dict | None:
    sub = rng.choices(["symdiff_compl", "subset_relations_tf", "powset_cart_card"], weights=[40, 30, 30])[0]
    u_pool = sorted(rng.sample(range(11, 45), 9))
    u_vals = set(u_pool)

    if sub == "symdiff_compl":
        A = set(rng.sample(u_pool, rng.randint(4, 5)))
        B = set(rng.sample(u_pool, rng.randint(4, 5)))
        if A == B:
            return None
        sym_d = A ^ B
        inter_ab = A & B
        union_ab = A | B
        comp_u = u_vals - union_ab
        ask_comp = rng.random() < 0.45 and len(comp_u) > 0
        target_set = comp_u if ask_comp else sym_d
        gold = fmt_set(target_set)
        cot = "\n".join([
            f"{t('given')} {t('univ')} U {t('assign')} {fmt_set(u_vals)} {t('sep')} {t('set')} A={fmt_set(A)} {t('sep')} B={fmt_set(B)}",
            f"{t('step')} A {t('union')} B {t('eq')} {fmt_set(union_ab)} {t('sep')} A {t('inter')} B {t('eq')} {fmt_set(inter_ab)}",
            f"{t('step')} A {t('diff')} B {t('eq')} {fmt_set(A - B)} {t('sep')} A {t('symdiff')} B {t('eq')} {fmt_set(sym_d)} {t('sep')} {t('compl')}(A {t('union')} B) {t('eq')} {fmt_set(comp_u)}",
            f"{t('check')} {t('card')} out {t('eq')} {len(target_set)} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        if ask_comp:
            q = f"In the universal set U = {fmt_set(u_vals)}, given A = {fmt_set(A)} and B = {fmt_set(B)}, compute the complement U \\ (A union B) as a sorted set literal."
            ans = f"A union B = {fmt_set(union_ab)}, so its complement in U is {gold}. Answer: {gold}"
        else:
            q = f"Given sets A = {fmt_set(A)} and B = {fmt_set(B)}, compute their symmetric difference A Δ B = (A \\ B) union (B \\ A) as a sorted set literal."
            ans = f"Removing common elements {fmt_set(inter_ab)} from A union B leaves {gold}. Answer: {gold}"
        return _make_item(q, cot, ans, gold, "set_list_grid")

    if sub == "subset_relations_tf":
        A = set(rng.sample(u_pool, 4))
        extra = set(rng.sample([x for x in u_pool if x not in A], 2))
        B = A | extra  # A is proper subset of B; B is proper superset of A
        is_true = rng.choice([True, False])
        if is_true:
            C = set(A)
            elem_in = min(A)
        else:
            C = (A - {min(A)}) | {99}
            elem_in = min(extra)
        actual = (C < B)
        if actual != is_true:
            return None
        gold = "True" if actual else "False"
        cot = "\n".join([
            f"{t('given')} {t('set')} C {t('assign')} {fmt_set(C)} {t('sep')} B {t('assign')} {fmt_set(B)} ({t('covers')} A)",
            f"{t('step')} {elem_in} {t('in')} B {t('sep')} 99 {t('notin')} B {t('sep')} C {t('diff')} B {t('eq')} {fmt_set(C - B)} ({t('disjoint')} B)",
            f"{t('step')} C {t('subset')} B {t('and')} C {t('psubset')} B {t('iff')} B {t('superset')} C {t('and')} B {t('psuperset')} C",
            f"{t('check')} C {t('psubset')} B {t('eq')} {t('true') if actual else t('false')} {t('therefore')} {t('ans')} {gold} {t('qed')}",
        ])
        q = f"Let C = {fmt_set(C)} and B = {fmt_set(B)}. Is C a strict (proper) subset of B? Answer True or False."
        ans = (
            f"Every element of C is in B and |C| < |B|, so C is a proper subset of B. Answer: True"
            if actual
            else f"The element 99 is in C but not in B, so C is not a subset of B. Answer: False"
        )
        return _make_item(q, cot, ans, gold, "true_false_yes_no")

    # powset_cart_card
    A = set(rng.sample(u_pool, rng.randint(3, 5)))
    B = set(rng.sample(u_pool, rng.randint(3, 5)))
    ca, cb = len(A), len(B)
    pow_a = 2 ** ca
    cart_ab = ca * cb
    tot = pow_a + cart_ab
    cot = "\n".join([
        f"{t('given')} {t('set')} A={fmt_set(A)} ({t('card')} {ca}) {t('sep')} B={fmt_set(B)} ({t('card')} {cb})",
        f"{t('step')} {t('card')} {t('powerset')}(A) {t('assign')} 2 {t('pow')} {ca} {t('eq')} {pow_a} ({t('choose')} sum)",
        f"{t('step')} {t('card')} (A {t('cartesian')} B) {t('assign')} {ca} {t('mul')} {cb} {t('eq')} {cart_ab}",
        f"{t('step')} out {t('assign')} {pow_a} {t('add')} {cart_ab} {t('eq')} {tot} {t('therefore')} {t('ans')} {tot} {t('qed')}",
    ])
    q = (
        f"For the finite sets A = {fmt_set(A)} and B = {fmt_set(B)}, compute |P(A)| + |A x B|, "
        f"where P(A) is the power set of A and A x B is the Cartesian product."
    )
    ans = f"|P(A)| = 2^{ca} = {pow_a} and |A x B| = {ca}*{cb} = {cart_ab}, summing to {tot}. Answer: {tot}"
    return _make_item(q, cot, ans, str(tot), "how_many")


# 43. graph_reasoning — Dijkstra/BFS verified shortest path & reachability (graph/node/edge/dist/chain/branch/merge)
def gen_graph_reasoning(rng: random.Random) -> dict | None:
    nodes = rng.sample(M_CITIES, 5)
    S, A, B, C, T = nodes[0], nodes[1], nodes[2], nodes[3], nodes[4]
    w_sa = rng.randint(3, 12)
    w_ab = rng.randint(3, 12)
    w_bt = rng.randint(3, 12)
    w_sc = rng.randint(4, 15)
    w_ct = rng.randint(4, 15)
    w_ac = rng.randint(2, 9)
    p1 = w_sa + w_ab + w_bt
    p2 = w_sc + w_ct
    p3 = w_sa + w_ac + w_ct
    if len({p1, p2, p3}) != 3:
        return None
    adj = {
        S: [(A, w_sa), (C, w_sc)],
        A: [(B, w_ab), (C, w_ac)],
        B: [(T, w_bt)],
        C: [(T, w_ct)],
        T: [],
    }
    d_map, _ = _dijkstra(adj, S)
    best = d_map[T]
    if best != min(p1, p2, p3):
        return None
    cot = "\n".join([
        f"{t('given')} {t('graph')} G: 5 {t('node')}s, 6 weighted {t('edge')}s {t('sep')} src={S}, dst={T}",
        f"{t('step')} {t('let')} P1: {t('chain')} {S}->{A}->{B}->{T} {t('end')} {t('dist')} {p1}",
        f"{t('step')} {t('let')} P2: {t('chain')} {S}->{C}->{T} {t('end')} {t('dist')} {p2} {t('sep')} P3: {S}->{A}->{C}->{T} {t('dist')} {p3}",
        f"{t('step')} {t('because')} {t('min')} ({p1},{p2},{p3}) {t('eq')} {best} {t('therefore')} {t('ans')} {best} {t('qed')}",
    ])
    q = (
        f"In a directed fiber network connecting five hubs ({', '.join(nodes)}), link latencies in ms are: "
        f"{S}->{A} ({w_sa}), {A}->{B} ({w_ab}), {B}->{T} ({w_bt}), {S}->{C} ({w_sc}), {C}->{T} ({w_ct}), and {A}->{C} ({w_ac}). "
        f"What is the minimum total latency (in ms) from {S} to {T}?"
    )
    ans = f"Comparing paths P1 ({p1} ms), P2 ({p2} ms), and P3 ({p3} ms), the shortest path latency is {best} ms. Answer: {best}"
    return _make_item(q, cot, ans, str(best), "open_numeric")


# ===========================================================================
# Master 43-Type Task Plan (15,000 traces @ scale=1.0)
# ===========================================================================

MEGA_TASK_PLAN: list[tuple[str, object, int, str]] = [
    # Group A: Deductive / propositional logic (6 types, 2,100)
    ("syllogism_chains", gen_syllogism_chains, 350, "logic"),
    ("formal_fallacies", gen_formal_fallacies, 350, "logic"),
    ("boolean_expressions", gen_boolean_expressions, 350, "logic"),
    ("web_of_lies", gen_web_of_lies, 350, "logic"),
    ("propositional_satisfiability", gen_propositional_satisfiability, 350, "logic"),
    ("contrapositive", gen_contrapositive, 350, "logic"),
    # Group B: Ordering / ranking / scheduling (3 types, 1,050)
    ("logical_deduction", gen_logical_deduction, 350, "ordering_sched"),
    ("comparison_ranking", gen_comparison_ranking, 350, "ordering_sched"),
    ("scheduling", gen_scheduling, 350, "ordering_sched"),
    # Group C: Quantitative arithmetic (5 types, 1,750)
    ("multistep_arithmetic", gen_multistep_arithmetic, 350, "quant_arith"),
    ("work_rate", gen_work_rate, 350, "quant_arith"),
    ("mixing_blend", gen_mixing_blend, 350, "quant_arith"),
    ("percent_discount", gen_percent_discount, 350, "quant_arith"),
    ("unit_conversion", gen_unit_conversion, 350, "quant_arith"),
    # Group D: Number theory / combinatorics / probability (4 types, 1,400)
    ("number_theory", gen_number_theory, 350, "nt_comb_prob"),
    ("counting_combinatorics", gen_counting_combinatorics, 350, "nt_comb_prob"),
    ("probability", gen_probability, 350, "nt_comb_prob"),
    ("conditional_expectation", gen_conditional_expectation, 350, "nt_comb_prob"),
    # Group E: Algebra / sequences (4 types, 1,400)
    ("equations_functions", gen_equations_functions, 350, "alg_seq"),
    ("sequences_series", gen_sequences_series, 350, "alg_seq"),
    ("recurrences", gen_recurrences, 350, "alg_seq"),
    ("floor_log_sums", gen_floor_log_sums, 350, "alg_seq"),
    # Group F: Geometry / spatial (4 types, 1,400)
    ("geometric_shapes", gen_geometric_shapes, 350, "geom_spatial"),
    ("coordinate_geometry", gen_coordinate_geometry, 350, "geom_spatial"),
    ("spatial_navigate", gen_spatial_navigate, 350, "geom_spatial"),
    ("mental_rotation", gen_mental_rotation, 350, "geom_spatial"),
    # Group G: Sequences / strings / stacks (4 types, 1,400)
    ("word_sorting", gen_word_sorting, 350, "seq_str_stack"),
    ("dyck_languages", gen_dyck_languages, 350, "seq_str_stack"),
    ("shuffle_tracking", gen_shuffle_tracking, 350, "seq_str_stack"),
    ("list_pipelines", gen_list_pipelines, 350, "seq_str_stack"),
    # Group H: Tables / attributes / counting (3 types, 1,050)
    ("table_reasoning", gen_table_reasoning, 350, "table_attr"),
    ("object_counting", gen_object_counting, 350, "table_attr"),
    ("colored_objects", gen_colored_objects, 350, "table_attr"),
    # Group I: Grid / abstract ARC-style (3 types, 1,050)
    ("grid_transform", gen_grid_transform, 350, "grid_arc"),
    ("rule_induction", gen_rule_induction, 350, "grid_arc"),
    ("pattern_completion", gen_pattern_completion, 350, "grid_arc"),
    # Group J: Causal / code / meta (4 types, 1,400)
    ("causal_judgement", gen_causal_judgement, 350, "causal_code_meta"),
    ("code_output", gen_code_output, 350, "causal_code_meta"),
    ("code_debugging", gen_code_debugging, 350, "causal_code_meta"),
    ("meta_mc_elimination", gen_meta_mc_elimination, 350, "causal_code_meta"),
    # Group K: Bridge types for full 142-operator & temporal/set/graph diversity (3 types, 1,000)
    ("date_understanding", gen_date_understanding, 350, "bridge_core"),
    ("set_operations", gen_set_operations, 350, "bridge_core"),
    ("graph_reasoning", gen_graph_reasoning, 300, "bridge_core"),
]


def classify_question_format(q: str, nl_ans: str, gold: str) -> str:
    """Classify a trace into one of the 11 structural question formats."""
    if re.search(r"Answer:\s*\([A-J]\)$", nl_ans):
        mc_opts = re.findall(r"(?:^|\n|\s\s)(?:\([A-J]\)|[A-J][\.\)])\s+", q)
        return "mc_6_10" if len(mc_opts) >= 6 else "mc_4_5"
    if "____" in q or "Fill in the blank" in q or "Complete the calculation" in q:
        return "fill_in_blank"
    if re.search(r"\b(Does it|Must it|deductively follow|Valid or Invalid|but-for cause)\b", q, re.I):
        return "does_it_follow"
    if gold in ("True", "False", "Yes", "No", "Satisfiable", "Contradiction", "Tautology", "Contingent"):
        return "true_false_yes_no"
    if re.search(r"\bHow many\b", q, re.I):
        return "how_many"
    if re.search(r"\b(predict the next|next term|6th term|5th term|Frame 4|closing brackets must be appended)\b", q, re.I):
        return "next_item_prediction"
    if re.search(r"\b(Rank all|List all|List the objects|sort the words .* and join|reverse the character order)\b", q, re.I):
        return "ranking_output"
    if gold.startswith("{") or gold.startswith("[") or (gold.startswith("(") and "," in gold):
        return "set_list_grid"
    if re.search(r"\b(Which |Who holds|What position|At which 1-based|what day of the week|What is the color)\b", q):
        return "which_position_rank"
    return "open_numeric"


# ===========================================================================
# Independent post-write disk audit (142 tokens + contamination + cross-batch dedup)
# ===========================================================================

def audit_mega_jsonl(path: str, bench_fps: set[str], existing_fps: set[str]) -> dict:
    checked = 0
    errors: list[str] = []
    seen_q: set[str] = set()
    seen_ids: set[str] = set()
    token_usage: Counter = Counter()
    token_fams: dict[str, set[str]] = defaultdict(set)
    fam_counts: Counter = Counter()
    q_formats: Counter = Counter()
    mc_count = 0
    meta_lengths: list[int] = []
    by_fam_meta: dict[str, list[int]] = defaultdict(list)

    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            checked += 1
            if set(rec.keys()) != {"id", "category", "messages", "meta"}:
                errors.append(f"L{line_no}: bad top keys {set(rec.keys())}")
                continue
            rid = rec["id"]
            if rid in seen_ids:
                errors.append(f"L{line_no}: duplicate id {rid}")
            seen_ids.add(rid)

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
            is_mc = bool(re.search(r"Answer:\s*\([A-J]\)$", nl_ans))
            if is_mc:
                mc_count += 1
            ok, reason = validate_trace_v2(q, cot, nl_ans, gold, is_mc=is_mc)
            if not ok:
                errors.append(f"L{line_no} ({rid}): {reason}")
            if is_contaminated(q, bench_fps):
                errors.append(f"L{line_no} ({rid}): BENCHMARK CONTAMINATED")
            if is_contaminated(q, existing_fps):
                errors.append(f"L{line_no} ({rid}): EXISTING BATCH OVERLAP")
            nq = norm(q)
            if nq in seen_q:
                errors.append(f"L{line_no} ({rid}): DUPLICATE QUESTION")
            seen_q.add(nq)

            fam = rec["category"]
            fam_counts[fam] += 1
            q_formats[classify_question_format(q, nl_ans, gold)] += 1

            toks = META_RE.findall(cot)
            mc_len = len(toks)
            meta_lengths.append(mc_len)
            by_fam_meta[fam].append(mc_len)
            for tok in toks:
                token_usage[tok] += 1
                token_fams[tok].add(fam)

    missing_tokens = sorted(META_SET_V2 - set(token_usage.keys()))
    new_below_300 = [
        (name, token_usage.get(TOK[name], 0), sorted(token_fams.get(TOK[name], set())))
        for name in NEW_V2_NAMES
        if token_usage.get(TOK[name], 0) < 300 or len(token_fams.get(TOK[name], set())) < 2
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
        "q_formats": q_formats,
        "meta_min": min(meta_lengths) if meta_lengths else 0,
        "meta_mean": statistics.mean(meta_lengths) if meta_lengths else 0.0,
        "meta_median": statistics.median(meta_lengths) if meta_lengths else 0.0,
        "meta_p90": sorted(meta_lengths)[int(0.9 * len(meta_lengths))] if meta_lengths else 0,
        "meta_max": max(meta_lengths) if meta_lengths else 0,
        "by_fam_meta": {
            f: {
                "min": min(v),
                "mean": statistics.mean(v),
                "median": statistics.median(v),
                "max": max(v),
            }
            for f, v in by_fam_meta.items()
        },
    }


# ===========================================================================
# Markdown Report Generator
# ===========================================================================

def write_mega_report(
    report_path: str,
    out_path: str,
    seed: int,
    stats: dict,
    fps_stats: dict,
    existing_stats: dict,
    audit: dict,
) -> None:
    total_kept = audit["checked"]
    total_attempts = stats["attempts"]
    drop_ver = stats["dropped_verification"]
    drop_fmt = stats["dropped_format"]
    drop_contam = stats["dropped_contaminated"]
    drop_ex = stats["dropped_existing_dup"]
    drop_dup = stats["dropped_duplicate"]
    total_dropped = drop_ver + drop_fmt + drop_contam + drop_ex + drop_dup
    pass_rate = 100.0 * total_kept / max(1, total_attempts)

    md: list[str] = []
    md.append("# LogiDense-FR Frontier Teacher Mode-1 Corpus Report — GEMINI v2 MEGA Batch")
    md.append("")
    rel_out = os.path.relpath(out_path, ROOT).replace("\\", "/")
    md.append(f"- **Batch**: `GEMINI-v2-MEGA` (seed `{seed}`)")
    md.append(f"- **Dictionary**: `metatoken_dict_v2.py` (**142 unique operators**: 96 v1 including `fact`→`factorial` fix + 46 new v2 operators in 8 groups)")
    md.append(f"- **Output JSONL**: `{rel_out}`")
    md.append(f"- **Generator script**: `build_teacher_mode1_v2_mega.py` (chunked 1,000 traces/chunk, flushed + fsynced, resumable by ID)")
    md.append(
        f"- **Final verified trace count**: **{total_kept:,}** spread evenly across **{len(MEGA_TASK_PLAN)} distinct reasoning task types** "
        f"({audit['mc_count']:,} multiple-choice = {100.0*audit['mc_count']/max(1,total_kept):.1f}% / "
        f"{audit['open_count']:,} open-ended = {100.0*audit['open_count']/max(1,total_kept):.1f}%)"
    )
    md.append(f"- **Total generator attempts**: {total_attempts:,}")
    md.append(
        f"- **Kept / Dropped breakdown**: kept **{total_kept:,}**, dropped **{total_dropped:,}** "
        f"(verification/construction: {drop_ver:,}, format/length: {drop_fmt:,}, "
        f"benchmark-contaminated: {drop_contam:,}, existing-batch overlap: {drop_ex:,}, within-batch duplicate: {drop_dup:,})"
    )
    md.append(
        f"- **End-to-end generation pass rate**: **{pass_rate:.1f}%** "
        f"(on-disk independent verification audit: **{audit['checked'] - len(audit['errors']):,}/{audit['checked']:,} = 100.0% valid**, 0 errors)"
    )
    md.append(
        f"- **Symbolic CoT meta-token length**: mean **{audit['meta_mean']:.1f}**, median **{audit['meta_median']:.0f}**, "
        f"p90 **{audit['meta_p90']}**, range **{audit['meta_min']}–{audit['meta_max']}** (strictly within `[15, 70]`)"
    )
    md.append(
        f"- **Benchmark contamination guard**: {fps_stats['total_fps']:,} fingerprints + 8-gram shingles "
        f"(`bbh`, `math_bench`, `mmlu_pro`, `code_creation`, `arc`, `disjunctive`); **{drop_contam} contaminated candidates dropped** (0 in corpus)"
    )
    ex_files_str = ", ".join(f"`{k}` ({v:,})" for k, v in sorted(existing_stats["per_file"].items()))
    md.append(
        f"- **Cross-batch deduplication guard**: {existing_stats['total_questions']:,} existing traces across {ex_files_str} "
        f"({existing_stats['total_fps']:,} prefix fingerprints + 8-gram shingles); **{drop_ex} overlaps dropped** (0 in corpus)"
    )
    md.append(
        f"- **Dictionary & operator coverage**: **{audit['unique_tokens_used']}/{audit['total_unique_dict_tokens']}** unique v2 operators used; "
        f"**{len(NEW_V2_NAMES) - len(audit['new_below_300'])}/{len(NEW_V2_NAMES)}** new v2 operators reach ≥ 300 occurrences across ≥ 2 task types."
    )
    if audit["new_below_300"]:
        md.append("  - Flagged below 300 or < 2 families: " + ", ".join(f"`{n}` ({c} in {len(fms)} types)" for n, c, fms in audit["new_below_300"]))
    else:
        md.append("  - **Zero operators flagged: every single new v2 operator (46/46) and `factorial` exceeds ≥ 300 occurrences across ≥ 2 task types.**")
    md.append("")

    md.append("## Per-Type Counts & Quality Breakdown (43 Reasoning Task Types)")
    md.append("")
    md.append("| # | Task Type | Group | Kept | Attempts | Drop (Verif) | Drop (Fmt) | Contam | Batch-Dup | Self-Dup | Pass % | Mean Meta-Toks | Median | Range |")
    md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for idx, (tname, _, _, grp) in enumerate(MEGA_TASK_PLAN, 1):
        fs = stats["by_fam"].get(tname, {})
        k_cnt = audit["fam_counts"].get(tname, 0)
        att = fs.get("attempts", k_cnt)
        dv = fs.get("dropped_verification", 0)
        df = fs.get("dropped_format", 0)
        dc = fs.get("dropped_contaminated", 0)
        de = fs.get("dropped_existing_dup", 0)
        dd = fs.get("dropped_duplicate", 0)
        pr = 100.0 * k_cnt / max(1, att)
        cm = audit["by_fam_meta"].get(tname, {"mean": 0.0, "median": 0.0, "min": 0, "max": 0})
        md.append(
            f"| {idx} | `{tname}` | `{grp}` | {k_cnt} | {att} | {dv} | {df} | {dc} | {de} | {dd} | "
            f"{pr:.1f}% | {cm['mean']:.1f} | {cm['median']:.0f} | {cm['min']}–{cm['max']} |"
        )
    md.append(
        f"| — | **Total ({len(MEGA_TASK_PLAN)} types)** | **all** | **{total_kept:,}** | **{total_attempts:,}** | "
        f"**{drop_ver:,}** | **{drop_fmt:,}** | **{drop_contam:,}** | **{drop_ex:,}** | **{drop_dup:,}** | "
        f"**{pass_rate:.1f}%** | **{audit['meta_mean']:.1f}** | **{audit['meta_median']:.0f}** | **{audit['meta_min']}–{audit['meta_max']}** |"
    )
    md.append("")

    md.append("## Question-Format Distribution")
    md.append("")
    md.append("| Question Format | Count | Share (%) | Description |")
    md.append("|---|---:|---:|---|")
    fmt_descs = {
        "open_numeric": "Exact integer or reduced rational answer (`Answer: <value>`)",
        "mc_4_5": "4- to 5-option multiple choice (`Answer: (A)`..`(E)`)",
        "mc_6_10": "6- to 10-option multiple choice (`Answer: (A)`..`(J)`)",
        "how_many": "Cardinality / count queries (`How many ...`)",
        "true_false_yes_no": "Boolean truth, validity, or satisfiability decision (`True`/`False`/`Yes`/`No`/`Satisfiable`/`Contradiction`)",
        "which_position_rank": "Entity / ordinal slot / rank / attribute identification",
        "set_list_grid": "Set literal `{...}`, list `[...]`, coordinate tuple `(x, y)`, or 2D grid `[[...]]`",
        "does_it_follow": "Deductive entailment, formal fallacy, or counterfactual necessity judgment",
        "next_item_prediction": "Sequence extrapolation, next grid frame, or Dyck stack completion suffix",
        "ranking_output": "Full ordered sequence or alphabetical/sorted listing",
        "fill_in_blank": "Cloze completion (`... = ____`)",
    }
    for fmt_key, cnt in sorted(audit["q_formats"].items(), key=lambda kv: (-kv[1], kv[0])):
        share = 100.0 * cnt / max(1, total_kept)
        md.append(f"| `{fmt_key}` | {cnt:,} | {share:.1f}% | {fmt_descs.get(fmt_key, '')} |")
    md.append("")

    md.append("## Per-Operator Occurrence Counts — All 46 New v2 Operators (+ `factorial` Fix)")
    md.append("")
    md.append("| Group | Operator | Token | Occurrences | # Task Types | Top Task Types | Status (≥300 & ≥2 types) |")
    md.append("|---|---|---|---:|---:|---|---|")
    for grp, names in V2_CATEGORIES.items():
        for name in names:
            tok = TOK[name]
            cnt = audit["token_usage"].get(tok, 0)
            fams = sorted(audit["token_fams"].get(tok, set()))
            ok_flag = (cnt >= 300 and len(fams) >= 2)
            status = "PASS" if ok_flag else f"FLAG ({cnt}, {len(fams)} types)"
            preview_fams = ", ".join(fams[:5]) + (f" (+{len(fams)-5} more)" if len(fams) > 5 else "")
            md.append(f"| `{grp}` | `{name}` | `{tok}` | {cnt:,} | {len(fams)} | {preview_fams} | {status} |")
    for fix_name, fix_grp in [("factorial", "arith (v1 fix)"), ("fact", "proof (v1)")]:
        tok = TOK[fix_name]
        cnt = audit["token_usage"].get(tok, 0)
        fams = sorted(audit["token_fams"].get(tok, set()))
        status = "PASS" if (cnt >= 300 and len(fams) >= 2) else f"FLAG ({cnt})"
        preview_fams = ", ".join(fams[:5]) + (f" (+{len(fams)-5} more)" if len(fams) > 5 else "")
        md.append(f"| `{fix_grp}` | `{fix_name}` | `{tok}` | {cnt:,} | {len(fams)} | {preview_fams} | {status} |")
    md.append("")

    md.append("## Per-Operator Occurrence Counts — Remaining v1 Operators (94)")
    md.append("")
    md.append("| Category | Operator Counts (`name: count`) |")
    md.append("|---|---|")
    for cat, names in CATEGORIES.items():
        if cat in V2_CATEGORIES:
            continue
        entries = [f"`{name}`:{audit['token_usage'].get(TOK[name], 0):,}" for name in names]
        md.append(f"| `{cat}` ({len(names)}) | " + ", ".join(entries) + " |")
    md.append("")

    # Load 8 diverse samples from disk across 8 different task types
    sample_types = [
        "formal_fallacies",
        "logical_deduction",
        "conditional_expectation",
        "equations_functions",
        "spatial_navigate",
        "dyck_languages",
        "rule_induction",
        "code_debugging",
    ]
    samples_by_type: dict[str, dict] = {}
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            cat = rec["category"]
            if cat in sample_types and cat not in samples_by_type:
                samples_by_type[cat] = rec
                if len(samples_by_type) == len(sample_types):
                    break

    md.append("## 8 Verified Sample Traces Across Diverse Reasoning Task Types")
    md.append("")
    for idx, stype in enumerate(sample_types, 1):
        rec = samples_by_type.get(stype)
        if not rec:
            continue
        asst = rec["messages"][2]["content"]
        cot_part = "\n".join(asst.split("\n")[:-1])
        mc_len = count_meta_tokens(cot_part)
        md.append(f"### Sample {idx} — `{stype}` (`{rec['id']}`, {mc_len} meta-tokens, gold=`{rec['meta']['gold']}`)")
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
# Resumable Chunked Runner (default seed 7779, chunk_size 1000, target 15,000)
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Build GEMINI v2 MEGA verified mode-1 corpus across 43 task types.")
    parser.add_argument("--seed", type=int, default=7779, help="Master deterministic RNG seed (default: 7779).")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale multiplier on the 15,000 target.")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Number of traces per disk flush chunk.")
    parser.add_argument("--max-chunks", type=int, default=0, help="Optional cap on chunks generated in this invocation (0 = run to completion).")
    parser.add_argument("--fresh", action="store_true", help="Ignore any existing output/checkpoint and regenerate from scratch.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output JSONL path.")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="Output Markdown report path.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ckpt_path = args.out + ".ckpt.json"

    print("Building benchmark contamination fingerprint set...", flush=True)
    bench_fps, fps_stats = build_extended_fps()
    print(f"  Benchmark guard: {fps_stats['total_fps']:,} fingerprints/shingles", flush=True)

    print("Building cross-batch (v1 + v2) deduplication fingerprint/shingle set...", flush=True)
    existing_fps, existing_stats = build_existing_dedup_fps(args.out)
    print(
        f"  Existing-batch guard: {existing_stats['total_questions']:,} questions across "
        f"{len(existing_stats['per_file'])} files -> {existing_stats['total_fps']:,} fingerprints/shingles",
        flush=True,
    )

    # Build deterministic interleaved schedule of all (task_type, gen_fn, grp, local_idx, rec_id)
    per_type_slots: list[list[tuple[str, object, str, int, str]]] = []
    for tname, gen_fn, base_target, grp in MEGA_TASK_PLAN:
        t_cnt = max(1, int(round(base_target * args.scale)))
        slots = [(tname, gen_fn, grp, i, f"{tname}-v2m-{i}") for i in range(t_cnt)]
        per_type_slots.append(slots)

    schedule: list[tuple[str, object, str, int, str]] = []
    max_len = max(len(s) for s in per_type_slots)
    for idx in range(max_len):
        for s in per_type_slots:
            if idx < len(s):
                schedule.append(s[idx])

    # Deterministically shuffle schedule inside each 1,000-trace window so chunks are well-mixed
    shuf_rng = random.Random(args.seed ^ 0x5A5A5A)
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
            for tname, _, _, _ in MEGA_TASK_PLAN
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
            for tname, _, _, _ in MEGA_TASK_PLAN:
                c_kept = sum(1 for wid in written_ids if wid.startswith(f"{tname}-v2m-"))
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
            while attempt < 80:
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
                raise RuntimeError(f"Failed to generate valid trace for {rec_id} after 80 attempts")

        # Flush and fsync chunk to disk immediately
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
            f"fmt_drop={stats['dropped_format']:,}, ex_dup={stats['dropped_existing_dup']:,}, "
            f"self_dup={stats['dropped_duplicate']:,}, {elapsed:.1f}s)",
            flush=True,
        )

        if args.max_chunks > 0 and chunks_done >= args.max_chunks and len(written_ids) < total_target:
            print(f"Reached --max-chunks={args.max_chunks}; progress saved. Re-run to resume.", flush=True)
            return

    if fmt_reasons:
        print("  Top format-drop reasons:", fmt_reasons.most_common(10), flush=True)

    print(f"\nRunning independent post-write disk audit on {args.out}...", flush=True)
    audit = audit_mega_jsonl(args.out, bench_fps, existing_fps)
    if audit["errors"]:
        print(f"AUDIT FAILED with {len(audit['errors'])} errors! First 10:", flush=True)
        for err in audit["errors"][:10]:
            print("  ", err, flush=True)
        sys.exit(1)

    write_mega_report(args.report, args.out, args.seed, stats, fps_stats, existing_stats, audit)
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
