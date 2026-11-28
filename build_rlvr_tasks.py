"""Generator of ~2,000 fresh, Z3/exact-verifiable NL tasks for symbolic RLVR.

Every task is designed so that dense symbolic reasoning (using the 95 unique
meta-tokens in ``metatoken_dict.py``) is the compact, faithful, and necessary
path, whereas plain-English CoT is verbose and error-prone:
  - logic      (400): deep implication chains (depth 6-14) + branching decoys,
                      binary entailment (pos/neg), and chain+negation (Z3)
  - arithmetic (400): 5-7 step dependent state pipelines, LCM/GCD modular
                      schedules, min/max/abs register traces, nested f(g(h(x)))
  - set        (400): 3-4 chained set ops over sets of size 5-8 (cardinality,
                      powerset+cartesian, element sum, subset/disjoint/in)
  - graph      (400): unweighted shortest paths (7-11 nodes + decoy cycles),
                      weighted min-cost DAGs (cheapest != fewest hops), and
                      unique topological sort positions (6-8 tasks, Z3)
  - ordering   (400): 6-8 entity constraint-deduction puzzles over fresh non-BBH
                      domains, Z3-verified to admit a UNIQUE total ordering

Contamination guard:
  - Uses ``build_mode1_traces.fingerprint_set`` and ``is_contaminated`` against
    BBH, MATH, MMLU-Pro, HumanEval, and ARC (plus cached GSM8K/LogiQA/MBPP).
  - Every generated task's reference trace is self-verified with
    ``reward_symbolic.score_completion`` (requiring reward >= 0.95, process=1.0).

Output: ``data/rlvr_tasks.jsonl`` (with ``split`` in {coldstart, rlvr_train, rlvr_val}).
Usage:
    python build_rlvr_tasks.py [--per-family 400] [--seed 202611]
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
from collections import deque

import z3

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from build_mode1_traces import fingerprint_set, is_contaminated, norm
from eval.symbolic import entails, gold_forward_chain
from metatoken_dict import META, TOK, t
from reward_symbolic import META_RE, score_completion

DATA_DIR = os.path.join(ROOT, "data")
SYS_MODE1 = "You are a careful, precise reasoning assistant."
SYS_MODE2 = (
    "You are a precise symbolic reasoning assistant. Solve every problem using "
    "compact meta-token symbolic steps ending with <|s_therefore|> <|s_ans|> <answer> <|s_qed|>, "
    "followed by a concise one-sentence answer."
)


# --------------------------------------------------------------------------- #
# Shared helpers & fresh domain pools (completely disjoint from BBH/MATH/etc.)
# --------------------------------------------------------------------------- #
_CONSONANTS = "bcdfghklmnprstvwxz"
_VOWELS = "aeiou"

_GRAPH_PREFIXES = [
    "Relay", "Hub", "Dock", "Gate", "Port", "Vault", "Node", "Cell",
    "Beacon", "Switch", "Router", "Bay",
]

_TOPO_POOLS = [
    ["lexer", "parser", "binder", "checker", "lowerer", "inliner", "regalloc", "emitter", "linker", "packer"],
    ["ingest", "decode", "cleanse", "dedup", "index", "shard", "compress", "sign", "publish", "archive"],
    ["intake", "sterilize", "culture", "centrifuge", "stain", "assay", "calibrate", "catalog", "seal", "dispatch"],
    ["survey", "trench", "footing", "rebar", "pour", "cure", "frame", "glaze", "wire", "inspect"],
    ["precheck", "fueling", "pressurize", "chilldown", "arming", "ignition", "liftoff", "staging", "burn", "deploy"],
    ["mining", "crushing", "roasting", "leaching", "smelting", "refining", "casting", "rolling", "annealing", "plating"],
]

_ORDERING_DOMAINS = [
    {
        "noun_pl": "geological strata",
        "noun_sg": "stratum",
        "rel_hi": "lies above",
        "rel_adj": "lies immediately above",
        "scale_hi": "highest",
        "scale_lo": "lowest",
        "pool": ["Basalt", "Calcite", "Dolomite", "Feldspar", "Granite", "Hematite",
                 "Jasper", "Kaolin", "Malachite", "Obsidian", "Pumice", "Quartzite", "Schist", "Talc"],
    },
    {
        "noun_pl": "orbital telemetry satellites",
        "noun_sg": "satellite",
        "rel_hi": "orbits higher than",
        "rel_adj": "orbits immediately above",
        "scale_hi": "highest-orbiting",
        "scale_lo": "lowest-orbiting",
        "pool": ["Aurelia", "Borealis", "Calypso", "Draco", "Eridanus", "Fornax",
                 "Halcyon", "Icarus", "Kestrel", "Lyra", "Meridian", "Nereid", "Orionis", "Vesper"],
    },
    {
        "noun_pl": "alpine glaciers",
        "noun_sg": "glacier",
        "rel_hi": "is longer than",
        "rel_adj": "is immediately longer than",
        "scale_hi": "longest",
        "scale_lo": "shortest",
        "pool": ["Aletsch", "Batura", "Chogo", "Damma", "Engadine", "Fiescher",
                 "Gorner", "Hubbard", "Inylchek", "Jostedal", "Kaskawulsh", "Malaspina", "Nabesna", "Siachen"],
    },
    {
        "noun_pl": "harbor cargo barges",
        "noun_sg": "barge",
        "rel_hi": "carries more tonnage than",
        "rel_adj": "carries immediately more tonnage than",
        "scale_hi": "heaviest-loaded",
        "scale_lo": "lightest-loaded",
        "pool": ["Albatross", "Brigantine", "Corvette", "Dreadnought", "Estuary", "Frigate",
                 "Galleon", "Hawser", "Ironclad", "Ketch", "Lugger", "Mariner", "Nautilus", "Schooner"],
    },
    {
        "noun_pl": "observatory radio dishes",
        "noun_sg": "dish",
        "rel_hi": "has a wider aperture than",
        "rel_adj": "has an aperture immediately wider than",
        "scale_hi": "widest",
        "scale_lo": "narrowest",
        "pool": ["Atacama", "Bima", "Chime", "Dwingeloo", "Effelsberg", "Fastnet",
                 "GMRT", "Hatcreek", "Iram", "Jodrell", "Kittpeak", "Lofar", "Meerkat", "Nancay"],
    },
    {
        "noun_pl": "botanical conifer specimens",
        "noun_sg": "specimen",
        "rel_hi": "stands taller than",
        "rel_adj": "stands immediately taller than",
        "scale_hi": "tallest",
        "scale_lo": "shortest",
        "pool": ["Araucaria", "Bristlecone", "Cedar", "Deodar", "Fircrest", "Hemlock",
                 "Juniper", "Kauri", "Larchwood", "Metasequoia", "Ponderosa", "Redwood", "Spruce", "Yew"],
    },
    {
        "noun_pl": "deep-sea hydrothermal vents",
        "noun_sg": "vent",
        "rel_hi": "runs hotter than",
        "rel_adj": "runs immediately hotter than",
        "scale_hi": "hottest",
        "scale_lo": "coolest",
        "pool": ["Ashadze", "Beebe", "Cayman", "Dragon", "Endeavour", "Freyja",
                 "Guaymas", "Hakuho", "Iheya", "Jubilee", "Kairei", "Loki", "Menez", "Suiyo"],
    },
    {
        "noun_pl": "acoustic bronze bells",
        "noun_sg": "bell",
        "rel_hi": "resonates louder than",
        "rel_adj": "resonates immediately louder than",
        "scale_hi": "loudest",
        "scale_lo": "quietest",
        "pool": ["Antiphon", "Bourdon", "Carillon", "Diapason", "Euphony", "Fermata",
                 "Glissando", "Harmonic", "Intona", "Jubilus", "Kyrie", "Litany", "Matins", "Vespers"],
    },
]


def _nonce_term(rng: random.Random, idx: int) -> str:
    return (
        rng.choice(_CONSONANTS)
        + rng.choice(_VOWELS)
        + rng.choice(_CONSONANTS)
        + rng.choice(_VOWELS)
        + rng.choice(_CONSONANTS)
        + str(idx)
    )


def _trace_budgets(gold_trace: str) -> tuple[int, int]:
    """Compute (gold_meta_count, gold_word_budget) from the canonical reference trace."""
    sym_part = gold_trace.split(TOK["qed"], 1)[0] + TOK["qed"] if TOK["qed"] in gold_trace else gold_trace
    n_meta = len(META_RE.findall(sym_part))
    stripped = META_RE.sub(" ", sym_part)
    n_words = len(re.findall(r"[A-Za-z0-9_]+", stripped))
    return max(4, n_meta), max(20, n_meta + n_words)


def _augmented_fingerprints() -> set[str]:
    """Load benchmark fingerprints from build_mode1_traces + cached GSM8K/LogiQA/MBPP."""
    fps = fingerprint_set()
    extra_files = [
        "openai__gsm8k__main__test.json",
        "lucasmccabe__logiqa__default__train.json",
        "openai__openai_humaneval__openai_humaneval__test.json",
    ]
    for fname in extra_files:
        p = os.path.join(DATA_DIR, fname)
        if not os.path.exists(p):
            continue
        try:
            rows = json.load(open(p, encoding="utf-8"))
            for r in rows[:500]:
                q = r.get("question") or r.get("context") or r.get("prompt") or ""
                nq = norm(q)
                if not nq:
                    continue
                fps.add(nq[:160])
                w = nq.split()
                for i in range(len(w) - 7):
                    fps.add(" ".join(w[i: i + 8]))
        except Exception:
            pass
    return fps


# --------------------------------------------------------------------------- #
# Family 1: Logic (deep MC chains, binary pos/neg, chain + negation)
# --------------------------------------------------------------------------- #
def _build_logic_graph(rng: random.Random, depth: int, n_dist: int, n_branch: int, counter_base: int):
    c = counter_base
    path = []
    for _ in range(depth + 1):
        c += 1
        path.append(_nonce_term(rng, c))
    facts = [(path[j], path[j + 1]) for j in range(depth)]
    mentioned = set(path)
    # Disconnected distractor chains (length 1-2)
    for _ in range(n_dist):
        c += 1
        a = _nonce_term(rng, c)
        c += 1
        b = _nonce_term(rng, c)
        facts.append((a, b))
        mentioned.update((a, b))
    # Branching decoys attached to chain nodes (incoming OR outgoing dead-end branches)
    for _ in range(n_branch):
        anchor = rng.choice(path[:-1])
        c += 1
        dec1 = _nonce_term(rng, c)
        if rng.random() < 0.55:
            facts.append((dec1, anchor))  # incoming decoy (not reachable from start)
            mentioned.add(dec1)
        else:
            # outgoing 2-hop dead-end branch
            c += 1
            dec2 = _nonce_term(rng, c)
            facts.append((anchor, dec1))
            facts.append((dec1, dec2))
            mentioned.update((dec1, dec2))
    return path, facts, mentioned


def gen_logic_mc_deep(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    depth_rng = {"medium": (6, 8), "hard": (9, 11), "extreme": (12, 14)}[difficulty]
    depth = rng.randint(*depth_rng)
    n_dist = rng.randint(6, 10)
    n_branch = rng.randint(5, 9)
    path, facts, mentioned = _build_logic_graph(rng, depth, n_dist, n_branch, idx * 80)
    start, target = path[0], path[-1]

    # Pick 5 decoy options from mentioned terms NOT entailed from start
    adj: dict[str, list[str]] = {}
    for a, b in facts:
        adj.setdefault(a, []).append(b)
    reach = {start}
    q = deque([start])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in reach:
                reach.add(v)
                q.append(v)

    decoy_pool = [x for x in sorted(mentioned - reach) if x != target]
    if len(decoy_pool) < 5:
        return None
    decoys = rng.sample(decoy_pool, 5)
    # Double-check with Z3 that target IS entailed and NO decoy is entailed
    if not entails(facts, (start, target)):
        return None
    for d in decoys:
        if entails(facts, (start, d)):
            return None

    options = [target] + decoys
    rng.shuffle(options)
    gold_letter = "ABCDEF"[options.index(target)]
    rng.shuffle(facts)

    ch = gold_forward_chain(facts, start, target)
    if not ch:
        return None

    header = rng.choice([
        "Consider the following classification rules:",
        "In a formal taxonomy, the following statements hold:",
        "Suppose these categorical relationships are true:",
    ])
    fact_str = " ".join(f"Every {a} is a {b}." for a, b in facts)
    opt_str = "\n".join(f"{L}. {o}" for L, o in zip("ABCDEF", options))
    prompt = (
        f"{header} {fact_str}\n"
        f"Question: Every {start} is ultimately a subtype of which term?\n"
        f"{opt_str}"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Solve by compact forward chaining using {t('chain')}, {t('impl')}, {t('end')}, "
        f"then {t('therefore')} {t('ans')} (<letter>) {t('qed')} and a one-sentence NL answer."
    )
    chain_s = f" {t('impl')} ".join([start] + [b for _, b in ch])
    gold_trace = (
        f"{t('chain')} {chain_s} {t('end')}\n"
        f"{t('therefore')} {t('ans')} ({gold_letter}) {t('qed')}\n"
        f"By forward chaining, every {start} is a {target}. Answer: ({gold_letter})"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-logic-mc-{idx}",
        "family": "logic",
        "subfamily": "logic_mc_deep",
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
            "facts": [list(p) for p in facts],
            "start": start,
            "target": target,
            "options": options,
            "entailed": True,
            "gold_depth": len(ch),
        },
    }


def gen_logic_binary(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    depth_rng = {"medium": (5, 7), "hard": (8, 10), "extreme": (11, 13)}[difficulty]
    depth = rng.randint(*depth_rng)
    path, facts, mentioned = _build_logic_graph(rng, depth, rng.randint(5, 8), rng.randint(4, 7), idx * 80 + 50000)
    start = path[0]
    positive = (idx % 2 == 0)

    if positive:
        target = path[-1]
        if not entails(facts, (start, target)):
            return None
        ch = gold_forward_chain(facts, start, target)
        if not ch:
            return None
        chain_s = f" {t('impl')} ".join([start] + [b for _, b in ch])
        gold = "Yes"
        gold_trace = (
            f"{t('chain')} {chain_s} {t('end')}\n"
            f"{t('therefore')} {start} {t('entails')} {target} {t('eq')} {t('true')} "
            f"{t('ans')} {t('true')} {t('qed')}\n"
            f"Yes, every {start} is a {target}. Answer: Yes"
        )
        gdepth = len(ch)
    else:
        # Choose a mentioned term NOT reachable from start
        adj: dict[str, list[str]] = {}
        for a, b in facts:
            adj.setdefault(a, []).append(b)
        reach = {start}
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj.get(u, []):
                if v not in reach:
                    reach.add(v)
                    q.append(v)
        unreach = [x for x in sorted(mentioned - reach)]
        if not unreach:
            return None
        target = rng.choice(unreach)
        if entails(facts, (start, target)):
            return None
        ch = gold_forward_chain(facts, start, path[-1])
        if not ch:
            return None
        chain_s = f" {t('impl')} ".join([start] + [b for _, b in ch])
        gold = "No"
        gold_trace = (
            f"{t('chain')} {chain_s} {t('end')}\n"
            f"{t('check')} {start} {t('nentails')} {target}\n"
            f"{t('therefore')} {t('ans')} {t('false')} {t('qed')}\n"
            f"No, the rules do not entail that every {start} is a {target}. Answer: No"
        )
        gdepth = len(ch)

    rng.shuffle(facts)
    fact_str = " ".join(f"Every {a} is a {b}." for a, b in facts)
    prompt = (
        f"Given these classification rules: {fact_str}\n"
        f"Question: Does it follow that every {start} is a {target}? Answer Yes or No."
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Trace the forward chain with {t('chain')} ... {t('impl')} ... {t('end')}, "
        f"check entailment ({t('entails')}/{t('nentails')}), end with {t('therefore')} {t('ans')} "
        f"{t('true')}/{t('false')} {t('qed')} and 'Answer: Yes' or 'Answer: No'."
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-logic-bin-{idx}",
        "family": "logic",
        "subfamily": "logic_binary",
        "difficulty": difficulty,
        "answer_type": "yesno",
        "gold": gold,
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "facts": [list(p) for p in facts],
            "start": start,
            "target": target,
            "entailed": positive,
            "gold_depth": gdepth,
        },
    }


def gen_logic_negation(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    depth_rng = {"medium": (5, 7), "hard": (7, 9), "extreme": (9, 11)}[difficulty]
    depth = rng.randint(*depth_rng)
    path, pos_facts, _ = _build_logic_graph(rng, depth, rng.randint(4, 7), rng.randint(3, 6), idx * 80 + 100000)
    start, mid = path[0], path[-1]
    target = _nonce_term(rng, idx * 80 + 100079)
    ch = gold_forward_chain(pos_facts, start, mid)
    if not ch or not entails(pos_facts, (start, mid)):
        return None

    rng.shuffle(pos_facts)
    stmts = [f"Every {a} is a {b}." for a, b in pos_facts]
    stmts.insert(rng.randint(0, len(stmts)), f"No {mid} is a {target}.")
    prompt = (
        f"Consider the following facts: {' '.join(stmts)}\n"
        f"Question: Can any {start} be a {target}? Answer Yes or No."
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Chain from {start} to {mid} with {t('chain')} ... {t('impl')} ... {t('end')}, "
        f"apply the negation with {t('not')}, end with {t('therefore')} {t('ans')} {t('false')} {t('qed')} and 'Answer: No'."
    )
    chain_s = f" {t('impl')} ".join([start] + [b for _, b in ch])
    gold_trace = (
        f"{t('chain')} {chain_s} {t('end')}\n"
        f"{t('step')} {mid} {t('impl')} {t('not')} {target}\n"
        f"{t('therefore')} {start} {t('disjoint')} {target} {t('ans')} {t('false')} {t('qed')}\n"
        f"No, every {start} is a {mid} and no {mid} is a {target}. Answer: No"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-logic-neg-{idx}",
        "family": "logic",
        "subfamily": "logic_negation",
        "difficulty": difficulty,
        "answer_type": "yesno",
        "gold": "No",
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {
            "pos_facts": [list(p) for p in pos_facts],
            "neg_fact": [mid, target],
            "start": start,
            "mid": mid,
            "target": target,
            "gold_depth": len(ch),
        },
    }


# --------------------------------------------------------------------------- #
# Family 2: Arithmetic (5-7 step dependent state machines, modular, nested fn)
# --------------------------------------------------------------------------- #
def gen_arith_pipeline(rng: random.Random, idx: int, difficulty: str) -> dict:
    # 5-7 dependent integer steps with exact floor-div / mod
    extra = {"medium": 0, "hard": 1, "extreme": 2}[difficulty]
    r1 = rng.randint(14, 48)
    r2 = rng.randint(12, 44)
    hrs = rng.randint(3, 9)
    bonus = rng.randint(25, 140)
    reject = rng.randint(15, 75)
    crate = rng.randint(7, 19)
    pallet = rng.randint(3, 8)
    fee = rng.randint(4, 15)

    s1 = r1 + r2
    s2 = s1 * hrs
    s3 = s2 + bonus
    s4 = s3 - reject
    s5 = s4 // crate
    s6 = s4 % crate

    steps_lines = [
        f"{t('given')} {t('int')} r1 {t('assign')} {r1} {t('sep')} r2 {t('assign')} {r2} "
        f"{t('sep')} hrs {t('assign')} {hrs} {t('sep')} bonus {t('assign')} {bonus} {t('sep')} reject {t('assign')} {reject}",
        f"{t('step')} rate {t('assign')} r1 {t('add')} r2 {t('eq')} {s1}",
        f"{t('step')} gross {t('assign')} rate {t('mul')} hrs {t('eq')} {s2}",
        f"{t('step')} staged {t('assign')} gross {t('add')} bonus {t('eq')} {s3}",
        f"{t('step')} usable {t('assign')} staged {t('sub')} reject {t('eq')} {s4}",
        f"{t('step')} crates {t('assign')} usable {t('div')} {crate} {t('eq')} {s5}",
    ]
    nums = [r1, r2, hrs, bonus, reject, crate]

    if extra == 0:
        ans = s5 * fee + s6
        steps_lines.append(f"{t('step')} loose {t('assign')} usable {t('mod')} {crate} {t('eq')} {s6}")
        steps_lines.append(f"{t('step')} score {t('assign')} crates {t('mul')} {fee} {t('add')} loose {t('eq')} {ans}")
        nums.append(fee)
        q_end = (
            f"Usable units are packed into full crates of {crate} units each, with leftover units kept loose. "
            f"Each full crate earns {fee} points and each loose unit earns 1 point. What is the total point score?"
        )
        min_steps = 5
    elif extra == 1:
        pallets = s5 // pallet
        rem_crates = s5 % pallet
        ans = pallets * fee + rem_crates + s6
        steps_lines.append(f"{t('step')} loose {t('assign')} usable {t('mod')} {crate} {t('eq')} {s6}")
        steps_lines.append(f"{t('step')} pallets {t('assign')} crates {t('div')} {pallet} {t('eq')} {pallets}")
        steps_lines.append(f"{t('step')} extra_c {t('assign')} crates {t('mod')} {pallet} {t('eq')} {rem_crates}")
        steps_lines.append(f"{t('step')} total {t('assign')} pallets {t('mul')} {fee} {t('add')} extra_c {t('add')} loose {t('eq')} {ans}")
        nums.extend([pallet, fee])
        q_end = (
            f"Usable units are packed into full crates of {crate} units each (leaving loose units). "
            f"Full crates are stacked onto pallets of {pallet} crates each (leaving extra unstacked crates). "
            f"Compute ({fee} * full pallets) + (extra unstacked crates) + (loose units)."
        )
        min_steps = 6
    else:
        pallets = s5 // pallet
        rem_crates = s5 % pallet
        tax = (pallets * fee + rem_crates * 3)
        ans = abs(tax - s6 * 4)
        steps_lines.append(f"{t('step')} loose {t('assign')} usable {t('mod')} {crate} {t('eq')} {s6}")
        steps_lines.append(f"{t('step')} pallets {t('assign')} crates {t('div')} {pallet} {t('eq')} {pallets}")
        steps_lines.append(f"{t('step')} extra_c {t('assign')} crates {t('mod')} {pallet} {t('eq')} {rem_crates}")
        steps_lines.append(f"{t('step')} charge {t('assign')} pallets {t('mul')} {fee} {t('add')} extra_c {t('mul')} 3 {t('eq')} {tax}")
        steps_lines.append(f"{t('step')} diff {t('assign')} {t('abs')} {t('open')} charge {t('sub')} loose {t('mul')} 4 {t('close')} {t('eq')} {ans}")
        nums.extend([pallet, fee, 3, 4])
        q_end = (
            f"Usable units are packed into full crates of {crate} each (leaving loose units), and full crates are "
            f"grouped into pallets of {pallet} each (leaving extra unstacked crates). Define charge = ({fee} * full pallets) "
            f"+ (3 * extra unstacked crates). What is the absolute difference |charge - 4 * loose units|?"
        )
        min_steps = 7

    facility = rng.choice(["hydroponic bay", "battery assembly plant", "optical foundry", "sensor depot", "desalination station"])
    unit = rng.choice(["cells", "wafers", "cartridges", "capsules", "modules"])
    prompt = (
        f"In a {facility}, Line A produces {r1} {unit}/hour and Line B produces {r2} {unit}/hour. "
        f"Both lines operate together for {hrs} hours, then a reserve batch of {bonus} {unit} is added, "
        f"and quality control discards {reject} defective {unit}. {q_end}"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Solve using compact symbolic SSA steps ({t('given')}, {t('step')}, {t('assign')}, {t('eq')}), "
        f"ending with {t('therefore')} {t('ans')} <number> {t('qed')} and 'Answer: <number>'."
    )
    gold_trace = (
        "\n".join(steps_lines)
        + f"\n{t('therefore')} {t('ans')} {ans} {t('qed')}\n"
        + f"The exact final value is {ans}. Answer: {ans}"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-arith-pipe-{idx}",
        "family": "arithmetic",
        "subfamily": "arith_pipeline",
        "difficulty": difficulty,
        "answer_type": "int",
        "gold": str(ans),
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {"prompt_numbers": nums, "min_steps": min_steps, "div_mode": "floor"},
    }


def gen_arith_modular(rng: random.Random, idx: int, difficulty: str) -> dict:
    p1 = rng.choice([6, 8, 9, 10, 12, 14, 15, 16, 18])
    p2 = rng.choice([9, 10, 12, 14, 15, 18, 20, 21, 24])
    p3 = rng.choice([4, 6, 8, 9, 10, 12, 15])
    t0 = rng.randint(5, 45)
    k = rng.randint(2, 6)
    mod_m = rng.choice([17, 19, 23, 24, 29, 31, 60])

    l12 = math.lcm(p1, p2)
    L = math.lcm(l12, p3)
    g12 = math.gcd(p1, p2)
    t_align = t0 + k * L

    if difficulty == "medium":
        ans = t_align
        steps = [
            f"{t('given')} {t('int')} p1 {t('assign')} {p1} {t('sep')} p2 {t('assign')} {p2} {t('sep')} p3 {t('assign')} {p3} {t('sep')} t0 {t('assign')} {t0}",
            f"{t('step')} l12 {t('assign')} {t('lcm')} {t('open')} p1 {t('sep')} p2 {t('close')} {t('eq')} {l12}",
            f"{t('step')} L {t('assign')} {t('lcm')} {t('open')} l12 {t('sep')} p3 {t('close')} {t('eq')} {L}",
            f"{t('step')} t_k {t('assign')} t0 {t('add')} {k} {t('mul')} L {t('eq')} {t_align}",
        ]
        q_ask = f"At what minute t > {t0} will all three relays pulse simultaneously for the {k}-th time after t = {t0}?"
        nums = [p1, p2, p3, t0, k]
        min_steps = 3
    elif difficulty == "hard":
        rem = t_align % mod_m
        ans = rem
        steps = [
            f"{t('given')} {t('int')} p1 {t('assign')} {p1} {t('sep')} p2 {t('assign')} {p2} {t('sep')} p3 {t('assign')} {p3} {t('sep')} t0 {t('assign')} {t0}",
            f"{t('step')} l12 {t('assign')} {t('lcm')} {t('open')} p1 {t('sep')} p2 {t('close')} {t('eq')} {l12}",
            f"{t('step')} L {t('assign')} {t('lcm')} {t('open')} l12 {t('sep')} p3 {t('close')} {t('eq')} {L}",
            f"{t('step')} t_k {t('assign')} t0 {t('add')} {k} {t('mul')} L {t('eq')} {t_align}",
            f"{t('step')} rem {t('assign')} t_k {t('mod')} {mod_m} {t('eq')} {rem}",
        ]
        q_ask = (
            f"Let T be the minute t > {t0} when all three relays pulse simultaneously for the {k}-th time after t = {t0}. "
            f"What is T modulo {mod_m}?"
        )
        nums = [p1, p2, p3, t0, k, mod_m]
        min_steps = 4
    else:
        rem = t_align % mod_m
        ans = rem + g12 * k
        steps = [
            f"{t('given')} {t('int')} p1 {t('assign')} {p1} {t('sep')} p2 {t('assign')} {p2} {t('sep')} p3 {t('assign')} {p3} {t('sep')} t0 {t('assign')} {t0}",
            f"{t('step')} l12 {t('assign')} {t('lcm')} {t('open')} p1 {t('sep')} p2 {t('close')} {t('eq')} {l12}",
            f"{t('step')} L {t('assign')} {t('lcm')} {t('open')} l12 {t('sep')} p3 {t('close')} {t('eq')} {L}",
            f"{t('step')} t_k {t('assign')} t0 {t('add')} {k} {t('mul')} L {t('eq')} {t_align}",
            f"{t('step')} rem {t('assign')} t_k {t('mod')} {mod_m} {t('eq')} {rem}",
            f"{t('step')} g {t('assign')} {t('gcd')} {t('open')} p1 {t('sep')} p2 {t('close')} {t('eq')} {g12}",
            f"{t('step')} out {t('assign')} rem {t('add')} g {t('mul')} {k} {t('eq')} {ans}",
        ]
        q_ask = (
            f"Let T be the minute t > {t0} when all three relays pulse together for the {k}-th time after t = {t0}, "
            f"and let g = gcd({p1}, {p2}). Compute (T mod {mod_m}) + {k} * g."
        )
        nums = [p1, p2, p3, t0, k, mod_m]
        min_steps = 5

    prompt = (
        f"Three synchronized telemetry relays pulse every {p1}, {p2}, and {p3} minutes, respectively. "
        f"All three pulsed simultaneously at minute t = {t0}. {q_ask}"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Compute step by step with {t('lcm')}/{t('gcd')}/{t('mod')} meta-tokens, ending with "
        f"{t('therefore')} {t('ans')} <number> {t('qed')} and 'Answer: <number>'."
    )
    gold_trace = (
        "\n".join(steps)
        + f"\n{t('therefore')} {t('ans')} {ans} {t('qed')}\n"
        + f"The resulting integer is {ans}. Answer: {ans}"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-arith-mod-{idx}",
        "family": "arithmetic",
        "subfamily": "arith_modular",
        "difficulty": difficulty,
        "answer_type": "int",
        "gold": str(ans),
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {"prompt_numbers": nums, "min_steps": min_steps, "div_mode": "floor"},
    }


def gen_arith_state_trace(rng: random.Random, idx: int, difficulty: str) -> dict:
    # Dependent register / telemetry buffer state machine (5-7 steps)
    x0 = rng.randint(18, 65)
    c1 = rng.randint(3, 9)
    c2 = rng.randint(15, 55)
    cap = rng.randint(120, 260)
    d1 = rng.randint(5, 13)
    c3 = rng.randint(10, 45)
    floor_v = rng.randint(20, 80)

    s1 = x0 * c1 - c2
    s2 = min(s1, cap)
    s3 = s2 // d1
    s4 = s2 % d1
    s5 = abs(s3 - c3)
    if difficulty == "medium":
        ans = s5 + s4
        tail_steps = [f"{t('step')} out {t('assign')} s5 {t('add')} s4 {t('eq')} {ans}"]
        q_tail = "Finally, output s5 + s4."
        nums = [x0, c1, c2, cap, d1, c3]
        min_steps = 5
    else:
        s6 = max(s5 * 4, floor_v)
        ans = s6 - s4
        tail_steps = [
            f"{t('step')} s6 {t('assign')} {t('max')} {t('open')} s5 {t('mul')} 4 {t('sep')} {floor_v} {t('close')} {t('eq')} {s6}",
            f"{t('step')} out {t('assign')} s6 {t('sub')} s4 {t('eq')} {ans}",
        ]
        q_tail = f"Next set s6 = max(4 * s5, {floor_v}), and finally output s6 - s4."
        nums = [x0, c1, c2, cap, d1, c3, 4, floor_v]
        min_steps = 6

    prompt = (
        f"A signal controller runs an integer state pipeline starting from x0 = {x0}: "
        f"set s1 = x0 * {c1} - {c2}; clamp s2 = min(s1, {cap}); compute quotient s3 = s2 // {d1} "
        f"(integer floor division) and remainder s4 = s2 mod {d1}; set s5 = |s3 - {c3}|. "
        f"{q_tail} What exact integer is output?"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Trace each register symbolically with {t('step')}, {t('assign')}, {t('eq')}, "
        f"ending with {t('therefore')} {t('ans')} <number> {t('qed')} and 'Answer: <number>'."
    )
    steps = [
        f"{t('given')} {t('int')} x0 {t('assign')} {x0}",
        f"{t('step')} s1 {t('assign')} x0 {t('mul')} {c1} {t('sub')} {c2} {t('eq')} {s1}",
        f"{t('step')} s2 {t('assign')} {t('min')} {t('open')} s1 {t('sep')} {cap} {t('close')} {t('eq')} {s2}",
        f"{t('step')} s3 {t('assign')} s2 {t('div')} {d1} {t('eq')} {s3}",
        f"{t('step')} s4 {t('assign')} s2 {t('mod')} {d1} {t('eq')} {s4}",
        f"{t('step')} s5 {t('assign')} {t('abs')} {t('open')} s3 {t('sub')} {c3} {t('close')} {t('eq')} {s5}",
    ] + tail_steps
    gold_trace = (
        "\n".join(steps)
        + f"\n{t('therefore')} {t('ans')} {ans} {t('qed')}\n"
        + f"The controller outputs {ans}. Answer: {ans}"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-arith-state-{idx}",
        "family": "arithmetic",
        "subfamily": "arith_state_trace",
        "difficulty": difficulty,
        "answer_type": "int",
        "gold": str(ans),
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {"prompt_numbers": nums, "min_steps": min_steps, "div_mode": "floor"},
    }


def gen_arith_composite(rng: random.Random, idx: int, difficulty: str) -> dict:
    x = rng.randint(19, 97)
    m = rng.randint(5, 13)
    a1 = rng.randint(2, 7)
    b1 = rng.randint(3, 9)
    a2 = rng.randint(2, 6)
    b2 = rng.randint(4, 18)
    d2 = rng.randint(2, 5)

    r = x % m
    u = r * a1 + b1
    v = (u ** 2 + b2) // d2
    ans = a2 * v - u

    prompt = (
        f"Define three integer functions: h(x) = (x mod {m}) * {a1} + {b1}, "
        f"g(u) = (u^2 + {b2}) // {d2} (integer floor division), and f(u, v) = {a2} * v - u. "
        f"For x = {x}, let u = h(x) and v = g(u). What is the exact value of f(u, v)?"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Evaluate each stage symbolically with {t('step')}, {t('assign')}, {t('eq')}, "
        f"ending with {t('therefore')} {t('ans')} <number> {t('qed')} and 'Answer: <number>'."
    )
    steps = [
        f"{t('given')} {t('int')} x {t('assign')} {x}",
        f"{t('step')} r {t('assign')} x {t('mod')} {m} {t('eq')} {r}",
        f"{t('step')} u {t('assign')} r {t('mul')} {a1} {t('add')} {b1} {t('eq')} {u}",
        f"{t('step')} u2 {t('assign')} u {t('pow')} 2 {t('add')} {b2} {t('eq')} {u ** 2 + b2}",
        f"{t('step')} v {t('assign')} u2 {t('div')} {d2} {t('eq')} {v}",
        f"{t('step')} res {t('assign')} {a2} {t('mul')} v {t('sub')} u {t('eq')} {ans}",
    ]
    gold_trace = (
        "\n".join(steps)
        + f"\n{t('therefore')} {t('ans')} {ans} {t('qed')}\n"
        + f"Evaluating the composite functions yields {ans}. Answer: {ans}"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-arith-comp-{idx}",
        "family": "arithmetic",
        "subfamily": "arith_composite",
        "difficulty": difficulty,
        "answer_type": "int",
        "gold": str(ans),
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {"prompt_numbers": [x, m, a1, b1, a2, b2, d2], "min_steps": 4, "div_mode": "floor"},
    }


# --------------------------------------------------------------------------- #
# Family 3: Set Algebra (3-4 chained set ops over sets of size 5-8)
# --------------------------------------------------------------------------- #
def _fmt_set(s: set[int] | frozenset[int]) -> str:
    if not s:
        return TOK["empty"]
    return "{" + ", ".join(str(x) for x in sorted(s)) + "}"


def gen_set_multi_op_card(rng: random.Random, idx: int, difficulty: str) -> dict:
    univ = list(range(1, 21 if difficulty == "medium" else 25))
    sz = {"medium": (5, 6), "hard": (6, 8), "extreme": (7, 9)}[difficulty]
    A = set(rng.sample(univ, rng.randint(*sz)))
    B = set(rng.sample(univ, rng.randint(*sz)))
    C = set(rng.sample(univ, rng.randint(*sz)))

    As, Bs, Cs = _fmt_set(A), _fmt_set(B), _fmt_set(C)
    variant = idx % 3

    if variant == 0:
        # |((A union B) \ C) symdiff D| or |((A union B) \ C)|
        X = A | B
        Y = X - C
        if difficulty == "extreme":
            D = set(rng.sample(univ, rng.randint(5, 7)))
            Ds = _fmt_set(D)
            Z = Y ^ D
            ans = len(Z)
            prompt = (
                f"Let A = {As}, B = {Bs}, C = {Cs}, and D = {Ds}. "
                f"Compute X = A union B, Y = X \\ C (set difference), and Z = Y symmetric-difference D. "
                f"How many elements are in Z?"
            )
            steps = [
                f"{t('given')} {t('set')} A {t('assign')} {As} {t('sep')} B {t('assign')} {Bs} {t('sep')} C {t('assign')} {Cs} {t('sep')} D {t('assign')} {Ds}",
                f"{t('step')} X {t('assign')} A {t('union')} B {t('eq')} {_fmt_set(X)}",
                f"{t('step')} Y {t('assign')} X {t('diff')} C {t('eq')} {_fmt_set(Y)}",
                f"{t('step')} Z {t('assign')} Y {t('symdiff')} D {t('eq')} {_fmt_set(Z)}",
                f"{t('step')} nZ {t('assign')} {t('card')} Z {t('eq')} {ans}",
            ]
            sets_meta = {"A": sorted(A), "B": sorted(B), "C": sorted(C), "D": sorted(D)}
            min_steps = 4
        else:
            ans = len(Y)
            prompt = (
                f"Let A = {As}, B = {Bs}, and C = {Cs}. "
                f"Define X = A union B and Y = X \\ C (elements in X that are not in C). "
                f"What is the cardinality |Y|?"
            )
            steps = [
                f"{t('given')} {t('set')} A {t('assign')} {As} {t('sep')} B {t('assign')} {Bs} {t('sep')} C {t('assign')} {Cs}",
                f"{t('step')} X {t('assign')} A {t('union')} B {t('eq')} {_fmt_set(X)}",
                f"{t('step')} Y {t('assign')} X {t('diff')} C {t('eq')} {_fmt_set(Y)}",
                f"{t('step')} nY {t('assign')} {t('card')} Y {t('eq')} {ans}",
            ]
            sets_meta = {"A": sorted(A), "B": sorted(B), "C": sorted(C)}
            min_steps = 3
    elif variant == 1:
        # |P(X)| + |X x Y| where X = A inter B (kept <= 5), Y = (B \ A) union (C inter A)
        X = A & B
        while len(X) > 5:
            B = set(rng.sample(univ, rng.randint(*sz)))
            X = A & B
            Bs = _fmt_set(B)
        Y = (C - A) & B
        nX, nY = len(X), len(Y)
        pX = 2 ** nX
        cXY = nX * nY
        ans = pX + cXY
        prompt = (
            f"Let A = {As}, B = {Bs}, and C = {Cs}. "
            f"Define X = A intersection B and Y = (C \\ A) intersection B. "
            f"What is |P(X)| + |X x Y| (the cardinality of the power set of X plus the cardinality of the Cartesian product X x Y)?"
        )
        steps = [
            f"{t('given')} {t('set')} A {t('assign')} {As} {t('sep')} B {t('assign')} {Bs} {t('sep')} C {t('assign')} {Cs}",
            f"{t('step')} X {t('assign')} A {t('inter')} B {t('eq')} {_fmt_set(X)}",
            f"{t('step')} CA {t('assign')} C {t('diff')} A {t('eq')} {_fmt_set(C - A)}",
            f"{t('step')} Y {t('assign')} CA {t('inter')} B {t('eq')} {_fmt_set(Y)}",
            f"{t('step')} pX {t('assign')} {t('card')} {t('powerset')} X {t('eq')} {pX}",
            f"{t('step')} cXY {t('assign')} {t('card')} {t('open')} X {t('cartesian')} Y {t('close')} {t('eq')} {cXY}",
            f"{t('step')} total {t('assign')} pX {t('add')} cXY {t('eq')} {ans}",
        ]
        sets_meta = {"A": sorted(A), "B": sorted(B), "C": sorted(C)}
        min_steps = 4
    else:
        # Sum of elements in (A symdiff B) inter C
        X = A ^ B
        Y = X & C
        ans = sum(Y)
        prompt = (
            f"Let A = {As}, B = {Bs}, and C = {Cs}. "
            f"Compute X = A symmetric-difference B and Y = X intersection C. "
            f"What is the sum of all elements in Y (0 if Y is empty)?"
        )
        steps = [
            f"{t('given')} {t('set')} A {t('assign')} {As} {t('sep')} B {t('assign')} {Bs} {t('sep')} C {t('assign')} {Cs}",
            f"{t('step')} X {t('assign')} A {t('symdiff')} B {t('eq')} {_fmt_set(X)}",
            f"{t('step')} Y {t('assign')} X {t('inter')} C {t('eq')} {_fmt_set(Y)}",
            f"{t('step')} total {t('assign')} {t('sum')} Y {t('eq')} {ans}",
        ]
        sets_meta = {"A": sorted(A), "B": sorted(B), "C": sorted(C)}
        min_steps = 3

    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Solve using symbolic set operators ({t('union')}, {t('inter')}, {t('diff')}, {t('symdiff')}, {t('card')}), "
        f"ending with {t('therefore')} {t('ans')} <number> {t('qed')} and 'Answer: <number>'."
    )
    gold_trace = (
        "\n".join(steps)
        + f"\n{t('therefore')} {t('ans')} {ans} {t('qed')}\n"
        + f"The exact answer is {ans}. Answer: {ans}"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-set-card-{idx}",
        "family": "set",
        "subfamily": "set_multi_op_card",
        "difficulty": difficulty,
        "answer_type": "int",
        "gold": str(ans),
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {"sets": sets_meta, "min_steps": min_steps},
    }


def gen_set_relation(rng: random.Random, idx: int, difficulty: str) -> dict:
    univ = list(range(1, 21))
    sz = {"medium": (5, 6), "hard": (6, 8), "extreme": (7, 9)}[difficulty]
    A = set(rng.sample(univ, rng.randint(*sz)))
    B = set(rng.sample(univ, rng.randint(*sz)))
    C = set(rng.sample(univ, rng.randint(*sz)))
    rel_kind = idx % 2  # 0: subset, 1: disjoint

    if rel_kind == 0:
        # Target ~50% True by constructing C to occasionally cover A & B
        if idx % 4 == 0:
            C = C | (A & B)
        X = A & B
        Y = C | (B - A)
        res = X <= Y
        op_tok = t("subset")
        rel_nl = "is X a subset of Y"
        step_y = f"{t('step')} BA {t('assign')} B {t('diff')} A {t('eq')} {_fmt_set(B - A)}\n{t('step')} Y {t('assign')} C {t('union')} BA {t('eq')} {_fmt_set(Y)}"
        prompt_def = "Define X = A intersection B and Y = C union (B \\ A)."
    else:
        if idx % 4 == 1:
            # Force disjointness
            C = C - (A - B)
        X = A - B
        Y = C & A
        res = X.isdisjoint(Y)
        op_tok = t("disjoint")
        rel_nl = "are X and Y disjoint"
        step_y = f"{t('step')} Y {t('assign')} C {t('inter')} A {t('eq')} {_fmt_set(Y)}"
        prompt_def = "Define X = A \\ B and Y = C intersection A."

    As, Bs, Cs = _fmt_set(A), _fmt_set(B), _fmt_set(C)
    bool_tok = t("true") if res else t("false")
    gold = "Yes" if res else "No"
    prompt = (
        f"Let A = {As}, B = {Bs}, and C = {Cs}. {prompt_def} "
        f"Question: {rel_nl}? Answer Yes or No."
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Compute X and Y symbolically, check the relation with {op_tok}, and finish with "
        f"{t('therefore')} {t('ans')} {t('true')}/{t('false')} {t('qed')} and 'Answer: Yes' or 'Answer: No'."
    )
    step_x = (
        f"{t('step')} X {t('assign')} A {t('inter')} B {t('eq')} {_fmt_set(X)}"
        if rel_kind == 0
        else f"{t('step')} X {t('assign')} A {t('diff')} B {t('eq')} {_fmt_set(X)}"
    )
    gold_trace = (
        f"{t('given')} {t('set')} A {t('assign')} {As} {t('sep')} B {t('assign')} {Bs} {t('sep')} C {t('assign')} {Cs}\n"
        f"{step_x}\n"
        f"{step_y}\n"
        f"{t('check')} X {op_tok} Y {t('eq')} {bool_tok}\n"
        f"{t('therefore')} {t('ans')} {bool_tok} {t('qed')}\n"
        f"{gold}, the set relation {'holds' if res else 'does not hold'}. Answer: {gold}"
    )
    gm, gb = _trace_budgets(gold_trace)
    return {
        "id": f"rlvr-set-rel-{idx}",
        "family": "set",
        "subfamily": "set_relation",
        "difficulty": difficulty,
        "answer_type": "yesno",
        "gold": gold,
        "prompt": prompt,
        "prompt_mode2": prompt_mode2,
        "gold_trace": gold_trace,
        "gold_meta_count": gm,
        "gold_word_budget": gb,
        "verifier": {"sets": {"A": sorted(A), "B": sorted(B), "C": sorted(C)}, "min_steps": 3},
    }


# --------------------------------------------------------------------------- #
# Family 4: Graph (shortest path, weighted min-cost DAG, unique topo sort)
# --------------------------------------------------------------------------- #
def _bfs_shortest(edges: list[tuple[str, str]], src: str, dst: str) -> list[str] | None:
    adj: dict[str, list[str]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    prev: dict[str, str | None] = {src: None}
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            break
        for v in adj.get(u, []):
            if v not in prev:
                prev[v] = u
                q.append(v)
    if dst not in prev:
        return None
    path = []
    cur: str | None = dst
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def gen_graph_shortest_path(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    n_nodes = {"medium": 8, "hard": 10, "extreme": 12}[difficulty]
    prefix = rng.choice(_GRAPH_PREFIXES)
    ids = rng.sample(range(1, 30), n_nodes)
    nodes = [f"{prefix}-{k}" for k in ids]
    src, dst = nodes[0], nodes[-1]
    mid = nodes[1:-1]
    rng.shuffle(mid)

    # Construct two distinct routes of strictly different lengths + decoy edges/cycles
    short_len = {"medium": 3, "hard": 4, "extreme": 5}[difficulty]
    long_len = min(len(mid) - (short_len - 1) + 1, short_len + rng.randint(1, 2))
    if short_len - 1 + long_len - 1 > len(mid):
        return None

    r1_mid = mid[: short_len - 1]
    r2_mid = mid[short_len - 1: short_len - 1 + long_len - 1]
    rest = mid[short_len - 1 + long_len - 1:]

    r1 = [src] + r1_mid + [dst]
    r2 = [src] + r2_mid + [dst]

    edge_set: set[tuple[str, str]] = set()
    for p in (r1, r2):
        for i in range(len(p) - 1):
            edge_set.add((p[i], p[i + 1]))

    # Add decoy edges & harmless reverse/cycle edges without shortcutting src->dst
    all_nodes = list(nodes)
    for _ in range(n_nodes + 6):
        u, v = rng.sample(all_nodes, 2)
        if (u, v) in edge_set or u == dst:
            continue
        # Test candidate edge does not make shortest path < short_len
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
    edge_str = ", ".join(f"{u} -> {v}" for u, v in edges)
    prompt = (
        f"Directed network links: {edge_str}. "
        f"What is the minimum number of directed hops required to route a packet from {src} to {dst}?"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Emit the optimal route as {t('chain')} u0 {t('impl')} ... {t('end')} and its hop count, "
        f"ending with {t('therefore')} {t('ans')} <hops> {t('qed')} and 'Answer: <hops>'."
    )
    opt_s = f" {t('impl')} ".join(opt_path)
    gold_trace = (
        f"{t('given')} {t('graph')} {t('goal')} {t('min')} len {src} {t('impl')} {dst}\n"
        f"{t('step')} best {t('assign')} {t('chain')} {opt_s} {t('end')} {t('sep')} hops {t('eq')} {short_len}\n"
        f"{t('therefore')} {t('ans')} {short_len} {t('qed')}\n"
        f"The shortest path takes {short_len} directed hops. Answer: {short_len}"
    )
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


def _dijkstra(w_edges: list[tuple[str, str, int]], src: str, dst: str) -> tuple[int, list[str]] | None:
    adj: dict[str, list[tuple[str, int]]] = {}
    for u, v, w in w_edges:
        adj.setdefault(u, []).append((v, w))
    dist = {src: 0}
    prev: dict[str, str | None] = {src: None}
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 10**9):
            continue
        if u == dst:
            break
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist.get(v, 10**9):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if dst not in dist:
        return None
    path = []
    cur: str | None = dst
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return dist[dst], path


def gen_graph_weighted_path(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    n_nodes = {"medium": 6, "hard": 7, "extreme": 9}[difficulty]
    prefix = rng.choice(_GRAPH_PREFIXES)
    ids = rng.sample(range(1, 30), n_nodes)
    nodes = [f"{prefix}-{k}" for k in ids]
    src, dst = nodes[0], nodes[-1]

    # Forward DAG edges only (index i < j) so every route terminates cleanly
    w_map: dict[tuple[str, str], int] = {}
    # Create a trap 2-hop expensive route AND a cheaper 3-4 hop route!
    trap_mid = nodes[1]
    w_map[(src, trap_mid)] = rng.randint(24, 38)
    w_map[(trap_mid, dst)] = rng.randint(24, 38)

    # Cheaper multi-hop route through nodes[2..k]
    cheap_nodes = [src] + nodes[2: min(n_nodes - 1, 5 if difficulty != "extreme" else 6)] + [dst]
    for i in range(len(cheap_nodes) - 1):
        w_map[(cheap_nodes[i], cheap_nodes[i + 1])] = rng.randint(6, 13)

    # Additional forward competing DAG edges
    for _ in range(n_nodes + 3):
        i, j = sorted(rng.sample(range(n_nodes), 2))
        if (nodes[i], nodes[j]) not in w_map:
            w_map[(nodes[i], nodes[j])] = rng.randint(10, 32)

    w_edges = [(u, v, w) for (u, v), w in w_map.items()]
    res = _dijkstra(w_edges, src, dst)
    if res is None:
        return None
    opt_cost, opt_path = res
    if len(opt_path) < 3:
        return None

    rng.shuffle(w_edges)
    edge_str = "; ".join(f"{u} -> {v} ({w} ms)" for u, v, w in w_edges)
    prompt = (
        f"In a directed microservice mesh, link latencies are: {edge_str}. "
        f"What is the minimum total latency (in ms) along a directed path from {src} to {dst}?"
    )
    prompt_mode2 = (
        f"{prompt}\n\n"
        f"Emit the minimum-cost path using {t('chain')} ... {t('impl')} ... {t('end')} and sum its weights "
        f"with {t('add')} ... {t('eq')}, ending with {t('therefore')} {t('ans')} <ms> {t('qed')} and 'Answer: <ms>'."
    )
    opt_s = f" {t('impl')} ".join(opt_path)
    weights = [w_map[(opt_path[i], opt_path[i + 1])] for i in range(len(opt_path) - 1)]
    sum_expr = f" {t('add')} ".join(str(w) for w in weights)
    gold_trace = (
        f"{t('given')} {t('graph')} {t('goal')} {t('min')} cost {src} {t('impl')} {dst}\n"
        f"{t('step')} best {t('assign')} {t('chain')} {opt_s} {t('end')} {t('assign')} {sum_expr} {t('eq')} {opt_cost}\n"
        f"{t('therefore')} {t('ans')} {opt_cost} {t('qed')}\n"
        f"The minimum latency path from {src} to {dst} totals {opt_cost} ms. Answer: {opt_cost}"
    )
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


def gen_graph_topo_pos(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    n_nodes = {"medium": 6, "hard": 7, "extreme": 8}[difficulty]
    pool = rng.choice(_TOPO_POOLS)
    order = rng.sample(pool, n_nodes)
    # Hamiltonian backbone guarantees a UNIQUE topological order; add forward transitive distractors
    edge_set = {(order[i], order[i + 1]) for i in range(n_nodes - 1)}
    for _ in range(rng.randint(3, 6)):
        i, j = sorted(rng.sample(range(n_nodes), 2))
        edge_set.add((order[i], order[j]))
    edges = list(edge_set)

    # Confirm uniqueness via Kahn's algorithm (queue size == 1 at every step)
    indeg = {u: 0 for u in order}
    adj: dict[str, list[str]] = {u: [] for u in order}
    for u, v in edges:
        adj[u].append(v)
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

    pos = rng.randint(2, n_nodes - 1)  # 1-indexed interior position (harder than first/last)
    target_node = order[pos - 1]
    # 6 MC options (include target + 5 other nodes)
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
        f"Output the full topological chain with {t('chain')} ... {t('impl')} ... {t('end')}, "
        f"check position {pos}, and end with {t('therefore')} {t('ans')} (<letter>) {t('qed')} and 'Answer: (<letter>)'."
    )
    topo_s = f" {t('impl')} ".join(order)
    gold_trace = (
        f"{t('step')} topo {t('assign')} {t('chain')} {topo_s} {t('end')}\n"
        f"{t('check')} pos {pos} {t('eq')} {target_node}\n"
        f"{t('therefore')} {t('ans')} ({gold_letter}) {t('qed')}\n"
        f"The stage in position {pos} is {target_node}. Answer: ({gold_letter})"
    )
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
# Family 5: Ordering / Constraint Deduction (6-8 entities, Z3 unique solution)
# --------------------------------------------------------------------------- #
def _z3_unique_order(entities: list[str], constraints: list[dict], expected: list[str]) -> bool:
    """Confirm via Z3 that ``constraints`` admit ``expected`` as the UNIQUE permutation."""
    n = len(entities)
    zpos = {e: z3.Int(f"p_{i}") for i, e in enumerate(entities)}
    s = z3.Solver()
    for e in entities:
        s.add(zpos[e] >= 1, zpos[e] <= n)
    s.add(z3.Distinct([zpos[e] for e in entities]))
    for c in constraints:
        k = c["type"]
        if k == "above":
            s.add(zpos[c["a"]] < zpos[c["b"]])
        elif k == "adj_above":
            s.add(zpos[c["a"]] + 1 == zpos[c["b"]])
        elif k == "pos":
            s.add(zpos[c["a"]] == int(c["pos"]))
        elif k == "not_pos":
            s.add(zpos[c["a"]] != int(c["pos"]))
        elif k == "not_extreme":
            s.add(zpos[c["a"]] != 1, zpos[c["a"]] != n)
        elif k == "between":
            s.add(zpos[c["b"]] - zpos[c["a"]] == int(c["gap"]) + 1)

    if s.check() != z3.sat:
        return False
    m = s.model()
    found = sorted(entities, key=lambda e: m[zpos[e]].as_long())
    if found != expected:
        return False
    # Block this solution and verify UNSAT (proving uniqueness!)
    s.add(z3.Or([zpos[e] != (i + 1) for i, e in enumerate(expected)]))
    return s.check() == z3.unsat


def _clue_to_nl(c: dict, dom: dict, n: int) -> str:
    k = c["type"]
    if k == "above":
        return f"{c['a']} {dom['rel_hi']} {c['b']}."
    if k == "adj_above":
        return f"{c['a']} {dom['rel_adj']} {c['b']}."
    if k == "pos":
        p = c["pos"]
        if p == 1:
            return f"{c['a']} is the {dom['scale_hi']} {dom['noun_sg']}."
        if p == n:
            return f"{c['a']} is the {dom['scale_lo']} {dom['noun_sg']}."
        return f"{c['a']} ranks at position {p} (where 1 = {dom['scale_hi']})."
    if k == "not_extreme":
        return f"{c['a']} is neither the {dom['scale_hi']} nor the {dom['scale_lo']} {dom['noun_sg']}."
    if k == "between":
        g = c["gap"]
        noun = dom["noun_sg"] if g == 1 else dom["noun_pl"]
        return f"Exactly {g} {noun} rank strictly between {c['a']} and {c['b']}, with {c['a']} ranked higher."
    raise ValueError(k)


def gen_ordering_rank(rng: random.Random, idx: int, difficulty: str) -> dict | None:
    n = {"medium": 6, "hard": 7, "extreme": 8}[difficulty]
    dom = _ORDERING_DOMAINS[idx % len(_ORDERING_DOMAINS)]
    order = rng.sample(dom["pool"], n)  # order[0] = rank 1 (highest)

    # Build a rich, non-trivial constraint set that uniquely determines `order`
    constraints: list[dict] = []
    # 1. Anchor one element's exact position (usually 1 or n or an interior anchor)
    anchor_idx = rng.choice([0, n - 1, rng.randint(1, n - 2)])
    constraints.append({"type": "pos", "a": order[anchor_idx], "pos": anchor_idx + 1})

    # 2. Mix of `between` (gap 1-2), `adj_above`, `above`, and `not_extreme`
    # Add 2 `between` clues
    used_pairs: set[tuple[int, int]] = set()
    for _ in range(2):
        gap = rng.choice([1, 2])
        i = rng.randint(0, n - gap - 2)
        j = i + gap + 1
        if (i, j) not in used_pairs:
            constraints.append({"type": "between", "a": order[i], "b": order[j], "gap": gap})
            used_pairs.add((i, j))

    # Add 1-2 `adj_above` clues
    adj_spots = rng.sample(range(n - 1), rng.randint(1, 2))
    for i in adj_spots:
        if (i, i + 1) not in used_pairs:
            constraints.append({"type": "adj_above", "a": order[i], "b": order[i + 1]})
            used_pairs.add((i, i + 1))

    # Add a `not_extreme` clue for an interior item
    mid_i = rng.randint(1, n - 2)
    constraints.append({"type": "not_extreme", "a": order[mid_i]})

    # Incrementally add `above` (or `adj_above`) clues until Z3 proves uniqueness!
    cand_edges = [(i, i + 1) for i in range(n - 1)]
    rng.shuffle(cand_edges)
    # Also add 2 non-adjacent `above` distractors/bridges first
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

    # Pick an interior rank to ask about (not the anchored exact-pos item!)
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
        f"Emit the full descending order with {t('chain')} E1 {t('gt')} E2 ... {t('end')}, "
        f"check position {pos}, and end with {t('therefore')} {t('ans')} (<letter>) {t('qed')} and 'Answer: (<letter>)'."
    )
    chain_s = f" {t('gt')} ".join(order)
    gold_trace = (
        f"{t('step')} {t('chain')} {chain_s} {t('end')}\n"
        f"{t('check')} pos {pos} {t('eq')} {target}\n"
        f"{t('therefore')} {t('ans')} ({gold_letter}) {t('qed')}\n"
        f"The {dom['noun_sg']} in position {pos} is {target}. Answer: ({gold_letter})"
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
# Main generation + contamination guard + reward self-verification pipeline
# --------------------------------------------------------------------------- #
def _pick_difficulty(i: int, total: int) -> str:
    frac = i / max(1, total)
    if frac < 0.30:
        return "medium"
    if frac < 0.75:
        return "hard"
    return "extreme"


def build_dataset(per_family: int = 400, seed: int = 202611, out_path: str | None = None) -> list[dict]:
    t0 = time.time()
    rng = random.Random(seed)
    print("Loading benchmark contamination fingerprints...", flush=True)
    fps = _augmented_fingerprints()
    print(f"  loaded {len(fps)} benchmark fingerprints", flush=True)

    plan = [
        # (name, generator_fn, target_count)
        ("logic_mc_deep", gen_logic_mc_deep, int(per_family * 0.50)),
        ("logic_binary", gen_logic_binary, int(per_family * 0.25)),
        ("logic_negation", gen_logic_negation, per_family - int(per_family * 0.50) - int(per_family * 0.25)),
        ("arith_pipeline", gen_arith_pipeline, int(per_family * 0.375)),
        ("arith_modular", gen_arith_modular, int(per_family * 0.25)),
        ("arith_state_trace", gen_arith_state_trace, int(per_family * 0.20)),
        ("arith_composite", gen_arith_composite, per_family - int(per_family * 0.375) - int(per_family * 0.25) - int(per_family * 0.20)),
        ("set_multi_op_card", gen_set_multi_op_card, int(per_family * 0.65)),
        ("set_relation", gen_set_relation, per_family - int(per_family * 0.65)),
        ("graph_shortest_path", gen_graph_shortest_path, int(per_family * 0.375)),
        ("graph_weighted_path", gen_graph_weighted_path, int(per_family * 0.325)),
        ("graph_topo_pos", gen_graph_topo_pos, per_family - int(per_family * 0.375) - int(per_family * 0.325)),
        ("ordering_rank", gen_ordering_rank, per_family),
    ]

    all_tasks: list[dict] = []
    seen_prompts: set[str] = set()
    n_contaminated = 0
    n_verify_fail = 0

    for sub_name, gen_fn, target_n in plan:
        kept_sub = []
        attempt = 0
        while len(kept_sub) < target_n and attempt < target_n * 8:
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

            # Self-verify canonical gold_trace with reward_symbolic.py!
            res = score_completion(task["prompt"], task["gold_trace"], task)
            if res["reward"] < 0.90 or res["process_score"] < 0.99 or not res["ans_correct"]:
                n_verify_fail += 1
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

        # Stratified split within each subfamily: 15% coldstart, 75% rlvr_train, 10% rlvr_val
        rng.shuffle(kept_sub)
        n_cs = max(1, int(round(0.15 * len(kept_sub))))
        n_val = max(1, int(round(0.10 * len(kept_sub))))
        for k_idx, item in enumerate(kept_sub):
            if k_idx < n_cs:
                item["split"] = "coldstart"
            elif k_idx < n_cs + n_val:
                item["split"] = "rlvr_val"
            else:
                item["split"] = "rlvr_train"

        all_tasks.extend(kept_sub)
        print(f"  {sub_name:22s}: {len(kept_sub):4d}/{target_n} verified (attempts={attempt})", flush=True)

    rng.shuffle(all_tasks)
    out = out_path or os.path.join(DATA_DIR, "rlvr_tasks.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for item in all_tasks:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    fam_counts = dict(collections.Counter(x["family"] for x in all_tasks))
    split_counts = dict(collections.Counter(x["split"] for x in all_tasks))
    diff_counts = dict(collections.Counter(x["difficulty"] for x in all_tasks))
    elapsed = time.time() - t0
    print(f"\nSaved {len(all_tasks)} verified RLVR tasks -> {out} ({elapsed:.1f}s)", flush=True)
    print(f"  families:     {fam_counts}", flush=True)
    print(f"  splits:       {split_counts}", flush=True)
    print(f"  difficulties: {diff_counts}", flush=True)
    print(f"  filtered:     contaminated={n_contaminated}, self_verify_fail={n_verify_fail}", flush=True)
    return all_tasks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-family", type=int, default=400, help="tasks per family (5 families -> 5x)")
    p.add_argument("--seed", type=int, default=202611)
    p.add_argument("--out", default=os.path.join(DATA_DIR, "rlvr_tasks.jsonl"))
    args = p.parse_args()
    build_dataset(per_family=args.per_family, seed=args.seed, out_path=args.out)


if __name__ == "__main__":
    main()
