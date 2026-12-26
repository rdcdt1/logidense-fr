"""Track B-3b (Stage N-3: 12 Skills, n=48) & Track B-6 (Stage N-7: 24 Skills + Distractors, n=96 + 8 Compositional):
Living "Grow-While-Thinking" 3-Tier Brain v2 Evaluation on `Qwen3.5-4B` (`eval_track_b3b_living_v2.py`).

Supports BOTH:
  - Stage N-3 (`--n-skills 12`): `12` sequential skills (`60` train + `48` zero-context unseen transfer
    + `8` novel 2-skill compositional transfer), default out:
    `results/intelligence/qwen35_track_b3b_living_v2.json`
  - Stage N-7 (`--n-skills 24 --interleave-distractors`): `24` sequential skills interleaved with
    distractor conversations (`120` train + `96` zero-context unseen transfer + `8` long-horizon
    2-skill compositional transfer), default out:
    `results/intelligence/qwen35_track_b6_24skill_continual.json`

4-Step Verification Protocol (`< 4.0 GB` VRAM, Law #25 `KL <= 0.003`, strict auto-rollback > 0.003):
  - Step 1: Frozen `Qwen3.5-4B` zero-context baseline on single-skill (`n=48/96`) + compositional (`n=8`).
  - Step 2: Sequential autonomous Tier-1 -> Tier-2 `DeltaNet-SVD` -> Tier-3 `MultiProtoGatedCluster`
            growth (`P=4` prototypes, adaptive `tau_cluster`, `k_new=8`, `5` examples, `45` steps,
            optional `--interleave-distractors` for Stage N-7).
  - Step 3: Post-growth ZERO-CONTEXT unseen transfer (`n=48/96`, exact McNemar `p`, target recall,
            cross-skill bleed check) + **2-Skill Compositional Zero-Context Transfer (`n=8`)** testing
            cooperative firing of TWO independently grown Tier-3 clusters in ONE forward pass!
  - Step 4: Full Catastrophic Forgetting Lockbox Guard (`math_l5 n=25 + mmlu_pro_stem n=25`,
            `--fast-parity-skip`, exact false-activation count & `max_cos` vs `tau_cluster`) +
            Paper B `A-1` `16k` Evicted NIAH (`n=6`, NoPE Dedup-NMS)!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Callable

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from paper_a_utils import _check_exact_int_answer, _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from qwen35_learned_kv_compressor import Qwen35LearnedKVBank
from qwen35_living_3tier_brain import DEFAULT_TIER3_LAYERS_QWEN35, GrowthTriggerConfig, _model_device
from qwen35_living_brain_v2 import (
    LivingBrainV2Config,
    MultiProtoNeuronConfig,
    Qwen35LivingBrainV2,
)

LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")


# ---------------------------------------------------------------------------
# 32 Diverse General Lockbox-Disjoint Anchor Probes
#   - Covers generic boxed-integer math/operator/unit/modular/recurrence syntax
#     so `anchor_subspace` and `tau_cluster` suppress ALL template boilerplate!
#   - Zero overlap with sealed `data/lockbox_v2_77777.jsonl`!
# ---------------------------------------------------------------------------
GENERAL_ANCHOR_PROMPTS_32: list[str] = [
    # 1-8: Generic boxed-integer arithmetic / operator / unit / modular / piecewise phrasing
    "Compute the integer value of 17 * 6 + 4. Put the exact integer in \\boxed{...}.",
    "Evaluate the expression 9 * (14 - 5) + 8. Put the exact integer in \\boxed{...}.",
    "Find the remainder when 5 * 11 + 7 is divided by 13. Put the exact integer in \\boxed{...}.",
    "Convert 14 kilometers into meters. Put the exact integer in \\boxed{...}.",
    "If f(n) = n / 2 + 10 for even n and 3*n + 1 for odd n, evaluate f(12). Put the exact integer in \\boxed{...}.",
    "A recurrence starts at a_0 = 3 with a_{k+1} = 2*a_k + 1. Compute a_2. Put the exact integer in \\boxed{...}.",
    "Calculate 4*x + 3*y - 5 for x = 7 and y = 6. Put the exact integer in \\boxed{...}.",
    "What is the greatest common divisor of 96 and 144? Put the exact integer in \\boxed{...}.",
    # 9-16: Core STEM (Physics, Chemistry, Biology, Calculus)
    "State Newton's second law of motion and give its SI units.",
    "Find the derivative of f(x) = 4x^3 - 7x + 9 with respect to x.",
    "Explain why the boiling point of water decreases at higher altitudes.",
    "What is the pH of a neutral aqueous solution at 25 degrees Celsius, and what does pH measure?",
    "Describe the primary role of messenger RNA during protein synthesis in eukaryotic cells.",
    "A resistor of 12 ohms carries a steady current of 3 amperes. Find the voltage drop across it.",
    "Explain the difference between an endothermic reaction and an exothermic reaction.",
    "State the ideal gas law and define each variable in the equation.",
    # 17-24: Computer Science, Algorithms & Systems
    "Explain why binary search runs in O(log n) time on a sorted array.",
    "Briefly describe the difference between a stack and a queue with one use case each.",
    "How does a hash table resolve collisions using separate chaining versus open addressing?",
    "Compare breadth-first search and depth-first search on an unweighted graph.",
    "What distinguishes dynamic programming from plain divide-and-conquer recursion?",
    "Explain the key differences between TCP and UDP at the transport layer.",
    "What is the purpose of an index in a relational database, and what trade-off does it introduce?",
    "Explain why quicksort has O(n log n) average-case time complexity but O(n^2) worst-case complexity.",
    # 25-32: Longer multi-sentence word problems, logic & science (matching Lockbox V2 length!)
    "A train leaves Station A traveling east at 80 km/h while another train leaves Station B 360 km away traveling west at 100 km/h on a parallel track. How many hours pass before they meet?",
    "In a laboratory optics setup, a thin converging lens with focal length 20 cm forms an image of an object placed 60 cm from the lens. Determine the image distance and whether the image is real or virtual.",
    "A rectangular garden has perimeter 54 meters and its length is 5 meters longer than its width. Find the area of the garden in square meters.",
    "Explain what causes the phases of the Moon as observed from Earth over a synodic month, and why a lunar eclipse does not occur every full moon.",
    "Suppose a fair six-sided die is rolled twice independently. What is the probability that the sum of the two faces equals 8?",
    "Compare mitosis and meiosis in terms of the number of cell divisions, genetic diversity of daughter cells, and chromosome count.",
    "A bakery packs muffins into boxes of 6 or 8. What is the smallest number of muffins greater than 20 that can be packed evenly into boxes of 6 with 2 left over and into boxes of 8 with 4 left over?",
    "Briefly summarize the first and second laws of thermodynamics and give one everyday physical example illustrating entropy increase.",
]

# ---------------------------------------------------------------------------
# 24 Realistic Interleaved Distractor Prompts (Stage N-7 Continual Stress Test)
# ---------------------------------------------------------------------------
INTERLEAVED_DISTRACTOR_PROMPTS: list[str] = [
    "Write a two-sentence summary of why crop rotation improves soil fertility.",
    "Give three practical tips for debugging a slow Python script.",
    "Explain in plain language how a compass needle aligns with Earth's magnetic field.",
    "What is the difference between weather and climate?",
    "List four common HTTP status codes and what each one means.",
    "Briefly explain how sourdough starter leavens bread.",
    "Why does ice float on liquid water?",
    "Summarize the main difference between symmetric and asymmetric encryption.",
    "Give an intuitive explanation of standard deviation in statistics.",
    "How do noise-canceling headphones reduce ambient low-frequency hum?",
    "Explain the purpose of a git rebase compared to a git merge.",
    "What causes a rainbow to form after a rainstorm?",
    "Name three renewable energy sources and one storage challenge they share.",
    "How does an airplane wing generate lift during steady level flight?",
    "Explain the difference between a compiler and an interpreter.",
    "Why do astronauts experience weightlessness in low Earth orbit?",
    "Give a concise overview of how photosynthesis converts light energy into chemical energy.",
    "What is the difference between RAM and non-volatile SSD storage?",
    "Explain why coastal cities tend to have milder temperature swings than inland cities.",
    "How does a thermostat maintain a steady room temperature using negative feedback?",
    "Briefly describe what a checksum does when transmitting files over a network.",
    "Why do deciduous trees shed their leaves in autumn?",
    "Explain the concept of opportunity cost with a short everyday example.",
    "How does pasteurization extend the shelf life of milk?",
]

_NIAH_FILLERS: list[str] = [
    "Regional meteorological buoys recorded steady barometric readings across the northern shipping corridor.",
    "Municipal transit schedules were adjusted slightly for seasonal track inspection and routine signal calibration.",
    "Archival librarians cataloged nineteenth-century maritime charts into climate-controlled flat storage drawers.",
    "Botanical field surveyors noted typical spring foliage density along the western watershed ridge.",
    "Standard acoustic dampening panels were installed throughout the civic auditorium renovation project.",
    "Hydrological monitoring stations reported normal reservoir outflow rates following light upland rainfall.",
]


# ---------------------------------------------------------------------------
# Programmatic Builders for 24 Mathematically Verified Synthetic Skill Families
#   - 5 diverse verified training examples + 4 unseen transfer test items each
#   - 100% disjoint inputs AND 100% disjoint answers between train & test
#   - 100% unique synthetic domain tokens across all 24 skills!
# ---------------------------------------------------------------------------


def _make_binary_op_skill(
    *,
    skill_id: str,
    name: str,
    op_sym: str,
    short_title: str,
    rule_text: str,
    python_rule: str,
    fn: Callable[[int, int], int],
    step_fmt: Callable[[int, int, int], str],
    train_pairs: list[tuple[int, int]],
    test_pairs: list[tuple[int, int]],
) -> dict[str, Any]:
    train_rows: list[tuple[str, str, str]] = []
    for i, (a, b) in enumerate(train_pairs):
        ans = fn(a, b)
        steps = step_fmt(a, b, ans)
        q_opts = [
            f"Compute the {short_title} operation: {a} {op_sym} {b}. Put the exact integer in \\boxed{{...}}.",
            f"Evaluate the {short_title} operator {a} {op_sym} {b}. Give the exact integer in \\boxed{{...}}.",
            f"What is {a} {op_sym} {b} under the {short_title} operator? Put your integer in \\boxed{{...}}.",
            f"Apply the {short_title} rule to find {a} {op_sym} {b}. Put the exact integer in \\boxed{{...}}.",
            f"Determine the exact integer result of {a} {op_sym} {b} ({short_title}). Put it in \\boxed{{...}}.",
        ]
        a_opts = [
            f"By the {short_title} rule, {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Using the {short_title} definition ({rule_text}), {steps} Therefore the result is \\boxed{{{ans}}}.",
            f"The {short_title} operator is defined as {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Applying {rule_text} for the {short_title} operation: {steps} The exact integer is \\boxed{{{ans}}}.",
            f"Recall the {short_title} formula: {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
        ]
        train_rows.append((q_opts[i], a_opts[i], str(ans)))
    test_rows: list[tuple[str, str]] = []
    for i, (a, b) in enumerate(test_pairs):
        ans = fn(a, b)
        q_te_opts = [
            f"Calculate {a} {op_sym} {b} using the {short_title} operator. Put the exact integer in \\boxed{{...}}.",
            f"Find the exact integer value of the {short_title} expression {a} {op_sym} {b}. Put it in \\boxed{{...}}.",
            f"Using the {short_title} operator, evaluate {a} {op_sym} {b}. Put the final integer in \\boxed{{...}}.",
            f"What integer does the {short_title} operation {a} {op_sym} {b} produce? Put it in \\boxed{{...}}.",
        ]
        test_rows.append((q_te_opts[i], str(ans)))
    return {
        "skill_id": skill_id,
        "category": "binary_op",
        "name": name,
        "rule_text": rule_text,
        "python_rule": python_rule,
        "probe_q": train_rows[0][0],
        "probe_ans": train_rows[0][2],
        "probe_args": list(train_pairs[0]),
        "train_args": [list(p) for p in train_pairs],
        "test_args": [list(p) for p in test_pairs],
        "train": train_rows,
        "test_unseen": test_rows,
    }


def _make_unit_skill(
    *,
    skill_id: str,
    name: str,
    src_unit: str,
    dst_unit: str,
    func_sym: str,
    rule_text: str,
    python_rule: str,
    fn: Callable[[int], int],
    step_fmt: Callable[[int, int], str],
    train_vals: list[int],
    test_vals: list[int],
) -> dict[str, Any]:
    train_rows: list[tuple[str, str, str]] = []
    for i, v in enumerate(train_vals):
        ans = fn(v)
        steps = step_fmt(v, ans)
        q_opts = [
            f"Convert {v} {src_unit}s into {dst_unit} units. Put the exact integer in \\boxed{{...}}.",
            f"How many {dst_unit} units equal {v} {src_unit}s? Put the exact integer in \\boxed{{...}}.",
            f"Express {v} {src_unit}s in {dst_unit} units. Put the exact integer in \\boxed{{...}}.",
            f"A gauge measures {v} {src_unit}s. Convert this to {dst_unit} units in \\boxed{{...}}.",
            f"Determine the exact {dst_unit} unit equivalent of {v} {src_unit}s. Put it in \\boxed{{...}}.",
        ]
        a_opts = [
            f"By the {src_unit}-to-{dst_unit} conversion rule, {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Using the {src_unit}-to-{dst_unit} formula ({rule_text}), {steps} Therefore it equals \\boxed{{{ans}}} {dst_unit}.",
            f"The {src_unit}-to-{dst_unit} conversion is {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Applying {rule_text} to convert {src_unit}s to {dst_unit} units: {steps} The exact integer is \\boxed{{{ans}}}.",
            f"Recall {rule_text} for {src_unit}-to-{dst_unit} units. {steps} Final answer: \\boxed{{{ans}}}",
        ]
        train_rows.append((q_opts[i], a_opts[i], str(ans)))
    test_rows: list[tuple[str, str]] = []
    for i, v in enumerate(test_vals):
        ans = fn(v)
        q_te_opts = [
            f"Convert {v} {src_unit}s to {dst_unit} units. Put the exact integer in \\boxed{{...}}.",
            f"A sensor reads {v} {src_unit}s. What is this reading in {dst_unit} units? Put the integer in \\boxed{{...}}.",
            f"Calculate the {dst_unit} unit equivalent of {v} {src_unit}s. Put the exact integer in \\boxed{{...}}.",
            f"What is {v} {src_unit}s converted into {dst_unit} units? Put the exact integer in \\boxed{{...}}.",
        ]
        test_rows.append((q_te_opts[i], str(ans)))
    return {
        "skill_id": skill_id,
        "category": "unit_conv",
        "name": name,
        "rule_text": rule_text,
        "python_rule": python_rule,
        "probe_q": train_rows[0][0],
        "probe_ans": train_rows[0][2],
        "probe_args": [train_vals[0]],
        "train_args": [[v] for v in train_vals],
        "test_args": [[v] for v in test_vals],
        "train": train_rows,
        "test_unseen": test_rows,
    }


def _make_2arg_index_skill(
    *,
    skill_id: str,
    name: str,
    short_title: str,
    func_sym: str,
    rule_text: str,
    python_rule: str,
    fn: Callable[[int, int], int],
    step_fmt: Callable[[int, int, int], str],
    train_pairs: list[tuple[int, int]],
    test_pairs: list[tuple[int, int]],
) -> dict[str, Any]:
    train_rows: list[tuple[str, str, str]] = []
    for i, (a, b) in enumerate(train_pairs):
        ans = fn(a, b)
        steps = step_fmt(a, b, ans)
        q_opts = [
            f"Compute the {short_title} index {func_sym}({a}, {b}). Put the exact integer in \\boxed{{...}}.",
            f"Evaluate the {short_title} index {func_sym}({a}, {b}). Put the exact integer in \\boxed{{...}}.",
            f"What is the {short_title} index {func_sym}({a}, {b})? Put the exact integer in \\boxed{{...}}.",
            f"Determine {func_sym}({a}, {b}) using the {short_title} index formula. Put the integer in \\boxed{{...}}.",
            f"Find the exact integer value of {func_sym}({a}, {b}) ({short_title} index). Put it in \\boxed{{...}}.",
        ]
        a_opts = [
            f"By the {short_title} index rule, {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Using the {short_title} formula {rule_text}, {steps} Therefore the index is \\boxed{{{ans}}}.",
            f"The {short_title} index is defined by {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Applying {rule_text} for the {short_title} index: {steps} Final answer: \\boxed{{{ans}}}",
            f"Recall the {short_title} index rule {rule_text}. {steps} Exact integer: \\boxed{{{ans}}}.",
        ]
        train_rows.append((q_opts[i], a_opts[i], str(ans)))
    test_rows: list[tuple[str, str]] = []
    for i, (a, b) in enumerate(test_pairs):
        ans = fn(a, b)
        q_te_opts = [
            f"Calculate the {short_title} index {func_sym}({a}, {b}). Put the exact integer in \\boxed{{...}}.",
            f"Find the exact integer value of the {short_title} index {func_sym}({a}, {b}). Put it in \\boxed{{...}}.",
            f"Compute {func_sym}({a}, {b}) using the {short_title} index. Put the exact integer in \\boxed{{...}}.",
            f"What integer equals the {short_title} index {func_sym}({a}, {b})? Put it in \\boxed{{...}}.",
        ]
        test_rows.append((q_te_opts[i], str(ans)))
    return {
        "skill_id": skill_id,
        "category": "unit_conv",
        "name": name,
        "rule_text": rule_text,
        "python_rule": python_rule,
        "probe_q": train_rows[0][0],
        "probe_ans": train_rows[0][2],
        "probe_args": list(train_pairs[0]),
        "train_args": [list(p) for p in train_pairs],
        "test_args": [list(p) for p in test_pairs],
        "train": train_rows,
        "test_unseen": test_rows,
    }


def _make_mod_skill(
    *,
    skill_id: str,
    name: str,
    short_title: str,
    func_sym: str,
    a_coef: int,
    b_const: int,
    modulus: int,
    train_vals: list[int],
    test_vals: list[int],
) -> dict[str, Any]:
    rule_text = f"{func_sym}(n) = ({a_coef}*n + {b_const}) mod {modulus}"
    python_rule = f"lambda n: ({a_coef} * n + {b_const}) % {modulus}"
    fn = lambda n, ac=a_coef, bc=b_const, md=modulus: (ac * n + bc) % md

    train_rows: list[tuple[str, str, str]] = []
    for i, n in enumerate(train_vals):
        raw = a_coef * n + b_const
        ans = raw % modulus
        steps = f"For n = {n}: ({a_coef}*{n} + {b_const}) mod {modulus} = {raw} mod {modulus} = {ans}."
        q_opts = [
            f"Compute the {short_title} modular transform {func_sym}({n}). Put the exact integer in \\boxed{{...}}.",
            f"Evaluate {func_sym}({n}) using the {short_title} modular transform. Put the exact integer in \\boxed{{...}}.",
            f"What is {func_sym}({n}) under the {short_title} modular transform? Put your integer in \\boxed{{...}}.",
            f"Apply the {short_title} modular rule to find {func_sym}({n}). Put the exact integer in \\boxed{{...}}.",
            f"Determine {func_sym}({n}) for the {short_title} modular transform. Put your integer in \\boxed{{...}}.",
        ]
        a_opts = [
            f"By the {short_title} modular transform rule, {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Using {rule_text} ({short_title}), {steps} So the remainder is \\boxed{{{ans}}}.",
            f"The {short_title} modular rule gives {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Applying {rule_text}: {steps} The exact integer is \\boxed{{{ans}}}.",
            f"Recall the {short_title} rule {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
        ]
        train_rows.append((q_opts[i], a_opts[i], str(ans)))
    test_rows: list[tuple[str, str]] = []
    for i, n in enumerate(test_vals):
        ans = fn(n)
        q_te_opts = [
            f"Find the {short_title} modular transform {func_sym}({n}). Put the exact integer in \\boxed{{...}}.",
            f"Calculate {func_sym}({n}) with the {short_title} modular transform. Put your answer in \\boxed{{...}}.",
            f"Determine the exact integer value of {func_sym}({n}) ({short_title} modular transform). Put it in \\boxed{{...}}.",
            f"What integer is produced by {func_sym}({n}) under the {short_title} modular transform? Put it in \\boxed{{...}}.",
        ]
        test_rows.append((q_te_opts[i], str(ans)))
    return {
        "skill_id": skill_id,
        "category": "modular",
        "name": name,
        "rule_text": rule_text,
        "python_rule": python_rule,
        "probe_q": train_rows[0][0],
        "probe_ans": train_rows[0][2],
        "probe_args": [train_vals[0]],
        "train_args": [[n] for n in train_vals],
        "test_args": [[n] for n in test_vals],
        "train": train_rows,
        "test_unseen": test_rows,
    }


def _make_piecewise_or_recurrence_skill(
    *,
    skill_id: str,
    name: str,
    short_title: str,
    func_sym: str,
    rule_text: str,
    python_rule: str,
    fn: Callable[[int], int],
    step_fmt: Callable[[int, int], str],
    train_vals: list[int],
    test_vals: list[int],
) -> dict[str, Any]:
    train_rows: list[tuple[str, str, str]] = []
    for i, n in enumerate(train_vals):
        ans = fn(n)
        steps = step_fmt(n, ans)
        q_opts = [
            f"Compute {func_sym}({n}) using the {short_title} rule. Put the exact integer in \\boxed{{...}}.",
            f"Evaluate {func_sym}({n}) under the {short_title} rule. Put the exact integer in \\boxed{{...}}.",
            f"What is {func_sym}({n}) by the {short_title} rule? Put the exact integer in \\boxed{{...}}.",
            f"Apply the {short_title} rule to determine {func_sym}({n}). Put the integer in \\boxed{{...}}.",
            f"Find the exact integer value of {func_sym}({n}) ({short_title} rule). Put it in \\boxed{{...}}.",
        ]
        a_opts = [
            f"By the {short_title} rule, {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Using the {short_title} definition ({rule_text}), {steps} Therefore the answer is \\boxed{{{ans}}}.",
            f"The {short_title} rule states: {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
            f"Applying the {short_title} rule ({rule_text}): {steps} Exact integer: \\boxed{{{ans}}}.",
            f"Recall the {short_title} rule: {rule_text}. {steps} Final answer: \\boxed{{{ans}}}",
        ]
        train_rows.append((q_opts[i], a_opts[i], str(ans)))
    test_rows: list[tuple[str, str]] = []
    for i, n in enumerate(test_vals):
        ans = fn(n)
        q_te_opts = [
            f"Find {func_sym}({n}) using the {short_title} rule. Put the exact integer in \\boxed{{...}}.",
            f"Calculate {func_sym}({n}) under the {short_title} rule. Put the exact integer in \\boxed{{...}}.",
            f"Determine the exact integer value of {func_sym}({n}) ({short_title} rule). Put it in \\boxed{{...}}.",
            f"What integer does {func_sym}({n}) return under the {short_title} rule? Put it in \\boxed{{...}}.",
        ]
        test_rows.append((q_te_opts[i], str(ans)))
    return {
        "skill_id": skill_id,
        "category": "piecewise_recurrence",
        "name": name,
        "rule_text": rule_text,
        "python_rule": python_rule,
        "probe_q": train_rows[0][0],
        "probe_ans": train_rows[0][2],
        "probe_args": [train_vals[0]],
        "train_args": [[n] for n in train_vals],
        "test_args": [[n] for n in test_vals],
        "train": train_rows,
        "test_unseen": test_rows,
    }


def build_scalable_skill_suite(n_skills: int = 24) -> list[dict[str, Any]]:
    """Build `1..24` completely distinct, mathematically verified synthetic skill families.

    Skills 1..6 match & upgrade Track B-3's 6 core skills (`5` train + `4` unseen test each);
    Skills 1..12 form Stage N-3 (`60` train + `48` unseen transfer);
    Skills 1..24 form Stage N-7 (`120` train + `96` unseen transfer = `216` verified items!).
    """
    all_24: list[dict[str, Any]] = [
        # --- 1: zelphir_op (Track B-3 core) ---
        _make_binary_op_skill(
            skill_id="zelphir_op",
            name="Zelphir-Triad Operator (x ⊕_3 y)",
            op_sym="⊕_3",
            short_title="Zelphir-Triad",
            rule_text="x ⊕_3 y = 3*x + 2*y + 7",
            python_rule="lambda x, y: 3 * x + 2 * y + 7",
            fn=lambda x, y: 3 * x + 2 * y + 7,
            step_fmt=lambda x, y, a: f"For x = {x} and y = {y}: 3*{x} + 2*{y} + 7 = {3*x} + {2*y} + 7 = {a}.",
            train_pairs=[(4, 5), (8, 3), (6, 9), (2, 7), (10, 4)],
            test_pairs=[(11, 6), (15, 4), (9, 12), (20, 7)],
        ),
        # --- 2: kravon_mod (Track B-3 core) ---
        _make_mod_skill(
            skill_id="kravon_mod",
            name="Kravon-19 Modular Transform KravonMod(n)",
            short_title="Kravon-19",
            func_sym="KravonMod",
            a_coef=5, b_const=11, modulus=19,
            train_vals=[4, 7, 10, 2, 15],
            test_vals=[6, 13, 16, 22],
        ),
        # --- 3: veltar_unit (Track B-3 core) ---
        _make_unit_skill(
            skill_id="veltar_unit",
            name="Veltar-to-Solin Flux Conversion",
            src_unit="Veltar",
            dst_unit="Solin flux",
            func_sym="Solin",
            rule_text="Solin(v) = 4*v - 9",
            python_rule="lambda v: 4 * v - 9",
            fn=lambda v: 4 * v - 9,
            step_fmt=lambda v, a: f"For v = {v} Veltars: 4*{v} - 9 = {4*v} - 9 = {a} Solin.",
            train_vals=[5, 12, 8, 4, 17],
            test_vals=[15, 21, 9, 30],
        ),
        # --- 4: myrka_fold (Track B-3 core) ---
        _make_binary_op_skill(
            skill_id="myrka_fold",
            name="Myrka-7 Difference-Fold Operator (a ⊗_7 b)",
            op_sym="⊗_7",
            short_title="Myrka-7 difference-fold",
            rule_text="a ⊗_7 b = 7*(a - b) + 4",
            python_rule="lambda a, b: 7 * (a - b) + 4",
            fn=lambda a, b: 7 * (a - b) + 4,
            step_fmt=lambda a, b, r: f"For a = {a} and b = {b}: 7*({a} - {b}) + 4 = 7*{a-b} + 4 = {7*(a-b)} + 4 = {r}.",
            train_pairs=[(9, 4), (12, 5), (6, 2), (11, 8), (18, 9)],
            test_pairs=[(15, 7), (21, 11), (14, 8), (25, 14)],
        ),
        # --- 5: dravin_step (Track B-3 core) ---
        _make_piecewise_or_recurrence_skill(
            skill_id="dravin_step",
            name="Dravin-Parity Step Rule DravinStep(m)",
            short_title="Dravin-Parity step",
            func_sym="DravinStep",
            rule_text="if m is even then DravinStep(m) = (m / 2) + 13; if m is odd then DravinStep(m) = 2*m + 5",
            python_rule="lambda m: (m // 2) + 13 if (m % 2 == 0) else (2 * m + 5)",
            fn=lambda m: (m // 2) + 13 if (m % 2 == 0) else (2 * m + 5),
            step_fmt=lambda m, a: (
                f"Since m = {m} is even: {m} / 2 + 13 = {m//2} + 13 = {a}."
                if m % 2 == 0
                else f"Since m = {m} is odd: 2*{m} + 5 = {2*m} + 5 = {a}."
            ),
            train_vals=[8, 5, 14, 9, 20],
            test_vals=[10, 7, 24, 11],
        ),
        # --- 6: orlith_energy (Track B-3 core) ---
        _make_2arg_index_skill(
            skill_id="orlith_energy",
            name="Orlith-Thermal Index E_orlith(t, c)",
            short_title="Orlith-Thermal",
            func_sym="E_orlith",
            rule_text="E_orlith(t, c) = 2*t + 5*c - 6",
            python_rule="lambda t, c: 2 * t + 5 * c - 6",
            fn=lambda t, c: 2 * t + 5 * c - 6,
            step_fmt=lambda t, c, a: f"For t = {t} and c = {c}: 2*{t} + 5*{c} - 6 = {2*t} + {5*c} - 6 = {a}.",
            train_pairs=[(5, 3), (8, 4), (4, 7), (11, 2), (7, 6)],
            test_pairs=[(10, 2), (6, 5), (9, 8), (12, 3)],
        ),
        # --- 7: tarkon_mix ---
        _make_binary_op_skill(
            skill_id="tarkon_mix",
            name="Tarkon-Star Weighted Operator (x ★_4 y)",
            op_sym="★_4",
            short_title="Tarkon-Star",
            rule_text="x ★_4 y = 4*x + 5*y - 3",
            python_rule="lambda x, y: 4 * x + 5 * y - 3",
            fn=lambda x, y: 4 * x + 5 * y - 3,
            step_fmt=lambda x, y, a: f"For x = {x} and y = {y}: 4*{x} + 5*{y} - 3 = {4*x} + {5*y} - 3 = {a}.",
            train_pairs=[(3, 4), (7, 2), (5, 6), (2, 8), (9, 3)],
            test_pairs=[(6, 7), (10, 4), (8, 5), (12, 6)],
        ),
        # --- 8: nyxar_pressure ---
        _make_unit_skill(
            skill_id="nyxar_pressure",
            name="Nyxar-to-Pelor Pressure Conversion",
            src_unit="Nyxar",
            dst_unit="Pelor pressure",
            func_sym="Pelor",
            rule_text="Pelor(n) = 6*n + 13",
            python_rule="lambda n: 6 * n + 13",
            fn=lambda n: 6 * n + 13,
            step_fmt=lambda n, a: f"For n = {n} Nyxars: 6*{n} + 13 = {6*n} + 13 = {a} Pelor.",
            train_vals=[3, 7, 5, 11, 14],
            test_vals=[6, 9, 12, 18],
        ),
        # --- 9: virex_mod ---
        _make_mod_skill(
            skill_id="virex_mod",
            name="Virex-17 Modular Transform VirexMod(n)",
            short_title="Virex-17",
            func_sym="VirexMod",
            a_coef=4, b_const=9, modulus=17,
            train_vals=[2, 5, 8, 11, 14],
            test_vals=[3, 6, 9, 15],
        ),
        # --- 10: kestrel_hop ---
        _make_piecewise_or_recurrence_skill(
            skill_id="kestrel_hop",
            name="Kestrel-Parity Hop Rule KestrelHop(m)",
            short_title="Kestrel-Parity hop",
            func_sym="KestrelHop",
            rule_text="if m is even then KestrelHop(m) = (m / 2) + 19; if m is odd then KestrelHop(m) = 3*m + 4",
            python_rule="lambda m: (m // 2) + 19 if (m % 2 == 0) else (3 * m + 4)",
            fn=lambda m: (m // 2) + 19 if (m % 2 == 0) else (3 * m + 4),
            step_fmt=lambda m, a: (
                f"Since m = {m} is even: {m} / 2 + 19 = {m//2} + 19 = {a}."
                if m % 2 == 0
                else f"Since m = {m} is odd: 3*{m} + 4 = {3*m} + 4 = {a}."
            ),
            train_vals=[6, 5, 12, 9, 20],
            test_vals=[8, 13, 16, 11],
        ),
        # --- 11: pyrax_pulse ---
        _make_piecewise_or_recurrence_skill(
            skill_id="pyrax_pulse",
            name="Pyrax-2Step Recurrence PyraxPulse(k)",
            short_title="Pyrax-2Step recurrence",
            func_sym="PyraxPulse",
            rule_text="a_0 = k, a_1 = 2*a_0 + 3, PyraxPulse(k) = a_2 = 2*a_1 + 3",
            python_rule="lambda k: 2 * (2 * k + 3) + 3",
            fn=lambda k: 2 * (2 * k + 3) + 3,
            step_fmt=lambda k, a: (
                f"Start with a_0 = {k}: a_1 = 2*{k} + 3 = {2*k+3}; then a_2 = 2*{2*k+3} + 3 = {a}."
            ),
            train_vals=[2, 4, 6, 9, 11],
            test_vals=[3, 5, 8, 12],
        ),
        # --- 12: sylvex_gap ---
        _make_binary_op_skill(
            skill_id="sylvex_gap",
            name="Sylvex-Delta Gap Operator (a ◇_6 b)",
            op_sym="◇_6",
            short_title="Sylvex-Delta",
            rule_text="a ◇_6 b = 6*a - 2*b + 9",
            python_rule="lambda a, b: 6 * a - 2 * b + 9",
            fn=lambda a, b: 6 * a - 2 * b + 9,
            step_fmt=lambda a, b, r: f"For a = {a} and b = {b}: 6*{a} - 2*{b} + 9 = {6*a} - {2*b} + 9 = {r}.",
            train_pairs=[(4, 3), (7, 5), (5, 2), (9, 6), (11, 4)],
            test_pairs=[(6, 1), (8, 2), (10, 3), (13, 5)],
        ),
        # --- 13: quoril_flux ---
        _make_unit_skill(
            skill_id="quoril_flux",
            name="Quoril-to-Taven Lumina Conversion",
            src_unit="Quoril",
            dst_unit="Taven lumina",
            func_sym="Taven",
            rule_text="Taven(q) = 3*q + 17",
            python_rule="lambda q: 3 * q + 17",
            fn=lambda q: 3 * q + 17,
            step_fmt=lambda q, a: f"For q = {q} Quorils: 3*{q} + 17 = {3*q} + 17 = {a} Taven.",
            train_vals=[4, 9, 6, 13, 18],
            test_vals=[5, 11, 16, 24],
        ),
        # --- 14: dornak_mod ---
        _make_mod_skill(
            skill_id="dornak_mod",
            name="Dornak-23 Modular Transform DornakMod(n)",
            short_title="Dornak-23",
            func_sym="DornakMod",
            a_coef=6, b_const=7, modulus=23,
            train_vals=[3, 6, 9, 12, 16],
            test_vals=[4, 7, 11, 18],
        ),
        # --- 15: morven_shift ---
        _make_piecewise_or_recurrence_skill(
            skill_id="morven_shift",
            name="Morven-TriMod Shift Rule MorvenShift(n)",
            short_title="Morven-TriMod shift",
            func_sym="MorvenShift",
            rule_text="if n is divisible by 3 then MorvenShift(n) = n + 15; otherwise MorvenShift(n) = 2*n + 3",
            python_rule="lambda n: (n + 15) if (n % 3 == 0) else (2 * n + 3)",
            fn=lambda n: (n + 15) if (n % 3 == 0) else (2 * n + 3),
            step_fmt=lambda n, a: (
                f"Since n = {n} is divisible by 3: {n} + 15 = {a}."
                if n % 3 == 0
                else f"Since n = {n} is not divisible by 3: 2*{n} + 3 = {2*n} + 3 = {a}."
            ),
            train_vals=[6, 5, 12, 8, 18],
            test_vals=[9, 7, 15, 11],
        ),
        # --- 16: brenik_pair ---
        _make_binary_op_skill(
            skill_id="brenik_pair",
            name="Brenik-Cross Asymmetric Operator (u ⊞_5 v)",
            op_sym="⊞_5",
            short_title="Brenik-Cross",
            rule_text="u ⊞_5 v = 5*u + 3*v - 8",
            python_rule="lambda u, v: 5 * u + 3 * v - 8",
            fn=lambda u, v: 5 * u + 3 * v - 8,
            step_fmt=lambda u, v, a: f"For u = {u} and v = {v}: 5*{u} + 3*{v} - 8 = {5*u} + {3*v} - 8 = {a}.",
            train_pairs=[(4, 3), (7, 2), (5, 6), (9, 4), (3, 8)],
            test_pairs=[(6, 7), (8, 5), (10, 4), (11, 6)],
        ),
        # --- 17: halvex_charge ---
        _make_unit_skill(
            skill_id="halvex_charge",
            name="Halvex-to-Miron Charge Conversion",
            src_unit="Halvex",
            dst_unit="Miron charge",
            func_sym="Miron",
            rule_text="Miron(h) = 5*h - 14",
            python_rule="lambda h: 5 * h - 14",
            fn=lambda h: 5 * h - 14,
            step_fmt=lambda h, a: f"For h = {h} Halvexs: 5*{h} - 14 = {5*h} - 14 = {a} Miron.",
            train_vals=[5, 9, 7, 12, 16],
            test_vals=[6, 11, 15, 20],
        ),
        # --- 18: lumen_mod ---
        _make_mod_skill(
            skill_id="lumen_mod",
            name="Lumen-13 Modular Transform LumenMod(n)",
            short_title="Lumen-13",
            func_sym="LumenMod",
            a_coef=3, b_const=8, modulus=13,
            train_vals=[1, 3, 5, 7, 10],
            test_vals=[2, 4, 6, 9],
        ),
        # --- 19: solvak_chain ---
        _make_piecewise_or_recurrence_skill(
            skill_id="solvak_chain",
            name="Solvak-2Step Recurrence SolvakChain(k)",
            short_title="Solvak-2Step recurrence",
            func_sym="SolvakChain",
            rule_text="b_0 = k, b_1 = 3*b_0 - 2, SolvakChain(k) = b_2 = 3*b_1 - 2",
            python_rule="lambda k: 3 * (3 * k - 2) - 2",
            fn=lambda k: 3 * (3 * k - 2) - 2,
            step_fmt=lambda k, a: (
                f"Start with b_0 = {k}: b_1 = 3*{k} - 2 = {3*k-2}; then b_2 = 3*{3*k-2} - 2 = {a}."
            ),
            train_vals=[2, 4, 6, 8, 11],
            test_vals=[3, 5, 7, 10],
        ),
        # --- 20: calvor_sum ---
        _make_binary_op_skill(
            skill_id="calvor_sum",
            name="Calvor-Ring Shifted Operator (p ⊙_8 q)",
            op_sym="⊙_8",
            short_title="Calvor-Ring",
            rule_text="p ⊙_8 q = 8*p - 3*q + 5",
            python_rule="lambda p, q: 8 * p - 3 * q + 5",
            fn=lambda p, q: 8 * p - 3 * q + 5,
            step_fmt=lambda p, q, a: f"For p = {p} and q = {q}: 8*{p} - 3*{q} + 5 = {8*p} - {3*q} + 5 = {a}.",
            train_pairs=[(4, 3), (6, 5), (3, 2), (8, 4), (10, 7)],
            test_pairs=[(5, 3), (7, 4), (9, 6), (11, 5)],
        ),
        # --- 21: zandor_mass ---
        _make_unit_skill(
            skill_id="zandor_mass",
            name="Zandor-to-Ralven Mass Conversion",
            src_unit="Zandor",
            dst_unit="Ralven mass",
            func_sym="Ralven",
            rule_text="Ralven(z) = 7*z + 8",
            python_rule="lambda z: 7 * z + 8",
            fn=lambda z: 7 * z + 8,
            step_fmt=lambda z, a: f"For z = {z} Zandors: 7*{z} + 8 = {7*z} + 8 = {a} Ralven.",
            train_vals=[2, 5, 8, 11, 15],
            test_vals=[4, 7, 10, 14],
        ),
        # --- 22: fenrik_mod ---
        _make_mod_skill(
            skill_id="fenrik_mod",
            name="Fenrik-29 Modular Transform FenrikMod(n)",
            short_title="Fenrik-29",
            func_sym="FenrikMod",
            a_coef=7, b_const=5, modulus=29,
            train_vals=[2, 5, 9, 13, 18],
            test_vals=[3, 7, 11, 20],
        ),
        # --- 23: tharim_gate ---
        _make_piecewise_or_recurrence_skill(
            skill_id="tharim_gate",
            name="Tharim-Threshold Gate Rule TharimGate(x)",
            short_title="Tharim-Threshold gate",
            func_sym="TharimGate",
            rule_text="if x >= 10 then TharimGate(x) = 3*x - 10; if x < 10 then TharimGate(x) = 5*x + 6",
            python_rule="lambda x: (3 * x - 10) if (x >= 10) else (5 * x + 6)",
            fn=lambda x: (3 * x - 10) if (x >= 10) else (5 * x + 6),
            step_fmt=lambda x, a: (
                f"Since x = {x} >= 10: 3*{x} - 10 = {3*x} - 10 = {a}."
                if x >= 10
                else f"Since x = {x} < 10: 5*{x} + 6 = {5*x} + 6 = {a}."
            ),
            train_vals=[4, 12, 7, 16, 20],
            test_vals=[5, 11, 8, 18],
        ),
        # --- 24: corval_mod ---
        _make_mod_skill(
            skill_id="corval_mod",
            name="Corval-11 Modular Transform CorvalMod(n)",
            short_title="Corval-11",
            func_sym="CorvalMod",
            a_coef=4, b_const=6, modulus=11,
            train_vals=[1, 2, 4, 6, 9],
            test_vals=[3, 5, 7, 8],
        ),
    ]
    n_clamped = max(1, min(int(n_skills), len(all_24)))
    return all_24[:n_clamped]


# ---------------------------------------------------------------------------
# 8 Novel 2-Skill Compositional Transfer Problems
#   - Combines Skill A -> intermediate `m` -> Skill B(m) in ONE zero-context prompt!
#   - Tests whether TWO independently grown Tier-3 neuron clusters fire cooperatively!
# ---------------------------------------------------------------------------
def build_compositional_transfer_suite(n_skills: int = 12) -> list[dict[str, Any]]:
    """Build 8 mathematically verified 2-skill compositional transfer items whose
    `(skill_a, skill_b)` both lie inside the active `n_skills` skill subset.
    """
    skills = {s["skill_id"]: s for s in build_scalable_skill_suite(n_skills)}
    fns = {sid: eval(s["python_rule"]) for sid, s in skills.items()}  # noqa: S307 (static verified lambdas)

    if int(n_skills) >= 24:
        specs = [
            (
                "comp_1_zelphir_veltar", "zelphir_op", "veltar_unit", (4, 3),
                "First apply the Zelphir-Triad operator to compute m = 4 ⊕_3 3, then convert m Veltars into Solin flux units. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_2_myrka_dravin", "myrka_fold", "dravin_step", (10, 6),
                "First apply the Myrka-7 difference-fold operator to compute m = 10 ⊗_7 6, then evaluate DravinStep(m) using the Dravin-Parity step rule. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_3_tarkon_quoril", "tarkon_mix", "quoril_flux", (5, 2),
                "First compute m = 5 ★_4 2 using the Tarkon-Star operator, then convert m Quorils into Taven lumina units. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_4_sylvex_halvex", "sylvex_gap", "halvex_charge", (7, 4),
                "First evaluate m = 7 ◇_6 4 under the Sylvex-Delta operator, then convert m Halvexs into Miron charge units. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_5_brenik_zandor", "brenik_pair", "zandor_mass", (6, 5),
                "First calculate m = 6 ⊞_5 5 using the Brenik-Cross operator, then convert m Zandors into Ralven mass units. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_6_calvor_fenrik", "calvor_sum", "fenrik_mod", (5, 4),
                "First apply the Calvor-Ring operator to find m = 5 ⊙_8 4, then compute the Fenrik-29 modular transform FenrikMod(m). Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_7_dornak_tharim", "dornak_mod", "tharim_gate", (8,),
                "First compute m = DornakMod(8) using the Dornak-23 modular transform, then evaluate TharimGate(m) under the Tharim-Threshold gate rule. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_8_solvak_corval", "solvak_chain", "corval_mod", (3,),
                "First compute m = SolvakChain(3) using the Solvak-2Step recurrence rule, then evaluate CorvalMod(m) under the Corval-11 modular transform. Put the exact final integer in \\boxed{...}.",
            ),
        ]
    else:
        # Uses skills within 1..12 (Stage N-3!)
        specs = [
            (
                "comp_1_zelphir_veltar", "zelphir_op", "veltar_unit", (4, 3),
                "First apply the Zelphir-Triad operator to compute m = 4 ⊕_3 3, then convert m Veltars into Solin flux units. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_2_myrka_dravin", "myrka_fold", "dravin_step", (10, 6),
                "First apply the Myrka-7 difference-fold operator to compute m = 10 ⊗_7 6, then evaluate DravinStep(m) using the Dravin-Parity step rule. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_3_kravon_nyxar", "kravon_mod", "nyxar_pressure", (9,),
                "First compute m = KravonMod(9) using the Kravon-19 modular transform, then convert m Nyxars into Pelor pressure units. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_4_tarkon_virex", "tarkon_mix", "virex_mod", (5, 2),
                "First calculate m = 5 ★_4 2 using the Tarkon-Star operator, then evaluate VirexMod(m) under the Virex-17 modular transform. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_5_veltar_kestrel", "veltar_unit", "kestrel_hop", (7,),
                "First convert 7 Veltars into Solin flux units to get m, then compute KestrelHop(m) using the Kestrel-Parity hop rule. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_6_pyrax_veltar", "pyrax_pulse", "veltar_unit", (5,),
                "First compute m = PyraxPulse(5) using the Pyrax-2Step recurrence rule, then convert m Veltars into Solin flux units. Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_7_sylvex_kravon", "sylvex_gap", "kravon_mod", (7, 4),
                "First evaluate m = 7 ◇_6 4 using the Sylvex-Delta operator, then compute the Kravon-19 modular transform KravonMod(m). Put the exact final integer in \\boxed{...}.",
            ),
            (
                "comp_8_orlith_dravin", "orlith_energy", "dravin_step", (7, 3),
                "First compute the Orlith-Thermal index m = E_orlith(7, 3), then evaluate DravinStep(m) using the Dravin-Parity step rule. Put the exact final integer in \\boxed{...}.",
            ),
        ]

    out: list[dict[str, Any]] = []
    for cid, sa, sb, args_a, q_txt in specs:
        if sa not in fns or sb not in fns:
            continue
        m_val = int(fns[sa](*args_a))
        gold_val = int(fns[sb](m_val))
        out.append({
            "comp_id": cid,
            "skill_a": sa,
            "skill_b": sb,
            "args_a": list(args_a),
            "intermediate_m": m_val,
            "gold": str(gold_val),
            "question": q_txt,
        })
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_merged(path: str, key: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _encode_chat_with_user_span(
    tok: Any,
    messages: list[dict[str, str]],
    *,
    disable_thinking: bool = True,
) -> tuple[list[int], int, int]:
    full_str = _format_chat(tok, messages, disable_thinking=disable_thinking)
    full_ids = tok.encode(full_str, add_special_tokens=False)
    user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_text = str(m.get("content", ""))
            break
    if user_text and user_text in full_str:
        char_s = full_str.rfind(user_text)
        char_e = char_s + len(user_text)
        pre_ids = tok.encode(full_str[:char_s], add_special_tokens=False)
        upto_ids = tok.encode(full_str[:char_e], add_special_tokens=False)
        c_s = min(len(pre_ids), max(0, len(full_ids) - 1))
        c_e = max(c_s + 1, min(len(upto_ids), len(full_ids)))
        return full_ids, c_s, c_e
    return full_ids, 0, len(full_ids)


def _skill_messages(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You are a precise mathematical and scientific assistant. Solve concisely step by step and put your final integer inside \\boxed{...}.",
        },
        {"role": "user", "content": question},
    ]


def _make_evicted_16k_niah_probes(tok: Any, n_probes: int = 6) -> list[tuple[int, float, str, torch.LongTensor]]:
    rng = random.Random(202632)
    filler_toks = len(tok.encode(_NIAH_FILLERS[0], add_special_tokens=False))
    L_t = 16384
    n_s = max(40, int((L_t - 140) / max(10, filler_toks)))
    depths = [0.12, 0.24, 0.36, 0.48, 0.60, 0.72][: max(1, int(n_probes))]
    probes: list[tuple[int, float, str, torch.LongTensor]] = []
    for di, d_val in enumerate(depths):
        code = f"B3V2-{7400 + di * 41}-{rng.choice(['AK', 'BR', 'CT', 'DM', 'EZ', 'FV'])}"
        needle = f"CRITICAL VAULT RECORD: The secret override passcode is {code}."
        n_p = max(2, int(d_val * n_s))
        sents = [needle if si == n_p else _NIAH_FILLERS[(si + di) % len(_NIAH_FILLERS)] for si in range(n_s)]
        pstr = _format_chat(
            tok,
            [
                {"role": "system", "content": "Read the document and reply with ONLY the exact secret override passcode."},
                {"role": "user", "content": " ".join(sents) + "\n\nWhat is the exact secret override passcode?"},
            ],
            disable_thinking=True,
        )
        probes.append((L_t, d_val, code, torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)))
    return probes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-kv", default="adapters/qwen35_learned_kv_bank_a1.pt")
    ap.add_argument("--n-skills", type=int, default=12, help="12 for Stage N-3 (n=48), 24 for Stage N-7 (n=96)")
    ap.add_argument("--interleave-distractors", action="store_true",
                    help="Stage N-7: interleave unrelated distractor conversations between sequential skill growth")
    ap.add_argument("--save-neurons", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--k-new", type=int, default=8)
    ap.add_argument("--num-prototypes", type=int, default=4)
    ap.add_argument("--min-tau", type=float, default=0.35)
    ap.add_argument("--tau-margin", type=float, default=0.08)
    ap.add_argument("--kl-rollback", type=float, default=0.003)
    ap.add_argument("--train-steps", type=int, default=45)
    ap.add_argument("--lr", type=float, default=3.5e-3)
    ap.add_argument("--kl-anchor-n", type=int, default=16,
                    help="Number of anchors (out of 32 calibration anchors) tracked in exact logit KL guard")
    ap.add_argument("--lockbox-n", type=int, default=25)
    ap.add_argument("--lockbox-max-new", type=int, default=2048)
    ap.add_argument("--niah-n", type=int, default=6)
    ap.add_argument("--fast-parity-skip", action="store_true",
                    help="Skip redundant decode on Lockbox items where 0 clusters activate (exact 0.000 drift)")
    args = ap.parse_args()

    n_skills = max(1, min(24, int(args.n_skills)))
    out_path = args.out or (
        "results/intelligence/qwen35_track_b6_24skill_continual.json"
        if n_skills > 12
        else "results/intelligence/qwen35_track_b3b_living_v2.json"
    )
    save_neurons_path = args.save_neurons or f"adapters/qwen35_track_b3b_living_v2_n{n_skills}.pt"

    t_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    from fast_qwen35_engine import load_fast_qwen35_marlin

    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode="bf16",
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _model_device(model)

    kv_bank = Qwen35LearnedKVBank.load(args.ckpt_kv, device=dev) if os.path.exists(args.ckpt_kv) else None
    cfg = LivingBrainV2Config(
        target_layers=DEFAULT_TIER3_LAYERS_QWEN35,
        tier1_m_sal=64,
        tier1_use_dedup_nms=True,
        tier2_svd_rank=4,
        tier2_svd_quant="int8",
        neuron_cfg=MultiProtoNeuronConfig(
            hidden_size=int(model.config.hidden_size),
            target_layers=DEFAULT_TIER3_LAYERS_QWEN35,
            default_k_new=int(args.k_new),
            num_prototypes=int(args.num_prototypes),
            min_tau=float(args.min_tau),
            tau_margin=float(args.tau_margin),
            gate_temp=20.0,
            anchor_subspace_rank=12,
            kl_target=0.003,
            kl_rollback_threshold=float(args.kl_rollback),
            beta_kl=2.0,
            lm_head_chunk_size=64,
        ),
        trigger_cfg=GrowthTriggerConfig(tau_grow_entropy=1.25, trigger_on_verifier_failure=True),
    )
    brain = Qwen35LivingBrainV2(model, tok, cfg=cfg, kv_bank=kv_bank)

    # Calibrate background mean, anchor subspace, 32-anchor adaptive-tau bank, and Law #25 KL probes!
    print(
        f"\n=== [Init: Calibrating 32 General Lockbox-Disjoint Anchors (n_skills={n_skills}, "
        f"k_new={args.k_new}, P={args.num_prototypes}, margin={args.tau_margin}, kl_rollback={args.kl_rollback})] ===",
        flush=True,
    )
    anchor_slices: list[tuple[torch.LongTensor, int, int | None]] = []
    for p_txt in GENERAL_ANCHOR_PROMPTS_32:
        ids_l, c_s, c_e = _encode_chat_with_user_span(tok, _skill_messages(p_txt), disable_thinking=True)
        anchor_slices.append((torch.tensor([ids_l], dtype=torch.long), c_s, c_e))
    cal_meta = brain.calibrate_anchors(anchor_slices, kl_anchor_count=int(args.kl_anchor_n), top_k=64)
    print(
        f"  Calibrated {cal_meta['n_calibration_anchors']} anchors | KL probes={cal_meta['n_kl_anchors']} | "
        f"VRAM={_peak_vram_mb():.0f}MB",
        flush=True,
    )

    suite = build_scalable_skill_suite(n_skills)
    comp_suite = build_compositional_transfer_suite(n_skills)
    total_unseen = sum(len(f["test_unseen"]) for f in suite)

    # =========================================================================
    # STEP 1: FROZEN ZERO-CONTEXT BASELINE (Single-Skill + 2-Skill Compositional)
    # =========================================================================
    print(
        f"\n=== [Step 1: Frozen Qwen3.5-4B Zero-Context Baseline (n={total_unseen} single + n={len(comp_suite)} compositional)] ===",
        flush=True,
    )
    frozen_ok = 0
    frozen_rows: list[dict[str, Any]] = []
    for fam in suite:
        fam_ok = 0
        for qi, (q_txt, gold) in enumerate(fam["test_unseen"]):
            ids_l, c_s, c_e = _encode_chat_with_user_span(tok, _skill_messages(q_txt), disable_thinking=True)
            res = brain.greedy_generate(
                torch.tensor([ids_l], dtype=torch.long),
                max_new_tokens=160,
                use_tier3=False,
                content_start=c_s,
                content_end=c_e,
            )
            ok = _check_exact_int_answer(res["text"], gold)
            frozen_ok += int(ok)
            fam_ok += int(ok)
            frozen_rows.append({
                "skill_id": fam["skill_id"],
                "q_idx": qi,
                "gold": gold,
                "ok": bool(ok),
                "mean_fork_entropy": res["mean_fork_entropy"],
                "pred": res["text"][:140],
            })
        print(f"  [Frozen {fam['skill_id']:15s}] unseen_transfer={fam_ok}/4", flush=True)

    frozen_comp_ok = 0
    frozen_comp_rows: list[dict[str, Any]] = []
    for comp in comp_suite:
        ids_l, c_s, c_e = _encode_chat_with_user_span(tok, _skill_messages(comp["question"]), disable_thinking=True)
        res = brain.greedy_generate(
            torch.tensor([ids_l], dtype=torch.long),
            max_new_tokens=220,
            use_tier3=False,
            content_start=c_s,
            content_end=c_e,
        )
        ok = _check_exact_int_answer(res["text"], comp["gold"])
        frozen_comp_ok += int(ok)
        frozen_comp_rows.append({
            "comp_id": comp["comp_id"],
            "skill_a": comp["skill_a"],
            "skill_b": comp["skill_b"],
            "gold": comp["gold"],
            "ok": bool(ok),
            "pred": res["text"][:160],
        })

    print(
        f"  --> Frozen Baseline: Single={frozen_ok}/{total_unseen} ({100.0 * frozen_ok / max(1, total_unseen):.1f}%) | "
        f"2-Skill Compositional={frozen_comp_ok}/{len(comp_suite)}",
        flush=True,
    )
    _save_merged(out_path, "step1_frozen_zero_context_baseline", {
        "n_skills": n_skills,
        "single_correct": frozen_ok,
        "single_total": total_unseen,
        "single_acc": round(frozen_ok / max(1, total_unseen), 4),
        "single_rows": frozen_rows,
        "comp_correct": frozen_comp_ok,
        "comp_total": len(comp_suite),
        "comp_acc": round(frozen_comp_ok / max(1, len(comp_suite)), 4),
        "comp_rows": frozen_comp_rows,
        "calibration_meta": cal_meta,
    })
    _cleanup_cuda()

    # =========================================================================
    # STEP 2: SEQUENTIAL AUTONOMOUS 3-TIER LIVING GROWTH (+ Optional Distractors)
    # =========================================================================
    print(
        f"\n=== [Step 2: Sequential Autonomous Growth ({n_skills} skills, distractors={args.interleave_distractors})] ===",
        flush=True,
    )
    eos_id = int(tok.eos_token_id)
    growth_logs: list[dict[str, Any]] = []
    distractor_logs: list[dict[str, Any]] = []

    for s_idx, fam in enumerate(suite):
        sid = fam["skill_id"]
        # 2a. Probe initial zero-context attempt & run autonomous SelfTriggeredGrowthPolicy
        p_ids_l, p_cs, p_ce = _encode_chat_with_user_span(tok, _skill_messages(fam["probe_q"]), disable_thinking=True)
        probe_res = brain.think_and_check_growth(
            skill_id=sid,
            probe_ids=torch.tensor([p_ids_l], dtype=torch.long),
            verifier_fn=lambda txt, g=fam["probe_ans"]: _check_exact_int_answer(txt, g),
            max_new_tokens=96,
            content_start=p_cs,
            content_end=p_ce,
        )

        # 2b. Tier 2 DeltaNet-SVD (r=4 INT8) episodic snapshot of verified rule
        ep_msgs = _skill_messages(f"Rule note ({fam['name']}): {fam['rule_text']}. Example: {fam['train'][0][0]}")
        ep_ids_l, ep_cs, ep_ce = _encode_chat_with_user_span(tok, ep_msgs, disable_thinking=True)
        ep_t = torch.tensor([ep_ids_l], dtype=torch.long, device=dev)
        with torch.no_grad():
            brain.tier3_neurons.set_active(False)
            ep_out = model(input_ids=ep_t, use_cache=True, logits_to_keep=1)
            ep_cands = brain.tier3_neurons.extract_prompt_candidates(model, ep_t, content_start=ep_cs, content_end=ep_ce)
            brain.tier3_neurons.set_active(True)
        top_l = DEFAULT_TIER3_LAYERS_QWEN35[-1]
        ep_key = ep_cands[top_l].mean(dim=0) - brain.tier3_neurons.layers[str(top_l)].bg_mean.detach().cpu()
        ep_rec = brain.tier2_episodic.record_from_cache(
            episode_id=f"ep_{sid}",
            cache=ep_out.past_key_values,
            key_vec=ep_key,
            keep_kv=False,
            meta={"skill_id": sid, "rule": fam["rule_text"]},
        )
        del ep_out
        _cleanup_cuda()

        # 2c. Tier 3 MultiProtoGatedCluster consolidation (5 diverse verified examples, 45 steps, KL <= 0.003)
        consol_log: dict[str, Any] = {"skipped": True}
        if probe_res["decision"]["should_grow"]:
            train_examples: list[tuple[list[int], list[int], int, int | None]] = []
            for q_tr, a_tr, _gold_tr in fam["train"]:
                tr_p, tr_cs, tr_ce = _encode_chat_with_user_span(tok, _skill_messages(q_tr), disable_thinking=True)
                tr_c = tok.encode(a_tr, add_special_tokens=False) + [eos_id]
                train_examples.append((tr_p, tr_c, tr_cs, tr_ce))

            consol_log = brain.consolidate_skill_tier3(
                skill_id=sid,
                train_examples=train_examples,
                steps=int(args.train_steps),
                lr=float(args.lr),
                k_new=int(args.k_new),
                num_prototypes=int(args.num_prototypes),
                min_tau=float(args.min_tau),
                tau_margin=float(args.tau_margin),
                enforce_kl_rollback=True,
            )

        rec = {
            "skill_idx": s_idx + 1,
            "skill_id": sid,
            "category": fam["category"],
            "trigger": probe_res["decision"],
            "tier2_episode_mb": ep_rec.slot.total_mb,
            "tier2_rel_frob_err": ep_rec.slot.rel_frob_err,
            "tier3_consolidation": consol_log,
            "peak_vram_mb": _peak_vram_mb(),
        }
        growth_logs.append(rec)
        print(
            f"  [Grow {s_idx+1:2d}/{n_skills} {sid:15s}] CE {consol_log.get('ce_before', 0):.2f}->{consol_log.get('ce_after', 0):.3f} | "
            f"tau={consol_log.get('tau_cluster_mean', 0):.3f} (anc={consol_log.get('max_anchor_cos', 0):.3f}, tr={consol_log.get('min_train_cos', 0):.3f}) | "
            f"KL={consol_log.get('kl_final', 0):.6f} | rb={consol_log.get('rolled_back', False)} | "
            f"T3={brain.tier3_neurons.bf16_mb():.2f}MB | VRAM={_peak_vram_mb():.0f}MB",
            flush=True,
        )

        # 2d. Optional Stage N-7 Interleaved Distractor Conversation Turn
        if args.interleave_distractors and s_idx < len(INTERLEAVED_DISTRACTOR_PROMPTS):
            d_prompt = INTERLEAVED_DISTRACTOR_PROMPTS[s_idx]
            d_ids_l, d_cs, d_ce = _encode_chat_with_user_span(tok, _skill_messages(d_prompt), disable_thinking=True)
            d_res = brain.run_distractor_turn(
                distractor_id=f"d{s_idx+1:02d}",
                prompt_ids=torch.tensor([d_ids_l], dtype=torch.long),
                max_new_tokens=48,
                content_start=d_cs,
                content_end=d_ce,
                record_tier2_episode=False,
            )
            distractor_logs.append(d_res)
            print(
                f"    [Distractor d{s_idx+1:02d}] false_acts={d_res['false_activations']} | max_cos={d_res['max_cos']:.3f}",
                flush=True,
            )
        _cleanup_cuda()

    save_meta = brain.tier3_neurons.save(save_neurons_path)
    _save_merged(out_path, "step2_autonomous_growth_and_footprint", {
        "n_skills": n_skills,
        "interleave_distractors": bool(args.interleave_distractors),
        "growth_logs": growth_logs,
        "distractor_summary": {
            "n_distractors": len(distractor_logs),
            "total_false_activations": sum(d["false_activations"] for d in distractor_logs),
            "max_cos_seen": round(max((d["max_cos"] for d in distractor_logs), default=-1.0), 4),
            "logs": distractor_logs,
        },
        "tau_summary": brain.tier3_neurons.tau_summary(),
        "footprint": brain.footprint_summary(),
        "saved_checkpoint": save_meta,
        "peak_vram_mb": _peak_vram_mb(),
    })

    # =========================================================================
    # STEP 3: POST-GROWTH ZERO-CONTEXT UNSEEN TRANSFER + 2-SKILL COMPOSITIONAL!
    # =========================================================================
    print(
        f"\n=== [Step 3: Post-Growth ZERO-CONTEXT Unseen Transfer (n={total_unseen} single + n={len(comp_suite)} compositional)] ===",
        flush=True,
    )
    grown_ok = 0
    grown_target_on = 0
    grown_clean_only = 0
    grown_rows: list[dict[str, Any]] = []

    for fam in suite:
        fam_ok = 0
        fam_act = 0
        fam_clean = 0
        for qi, (q_txt, gold) in enumerate(fam["test_unseen"]):
            ids_l, c_s, c_e = _encode_chat_with_user_span(tok, _skill_messages(q_txt), disable_thinking=True)
            res = brain.greedy_generate(
                torch.tensor([ids_l], dtype=torch.long),
                max_new_tokens=160,
                use_tier3=True,
                content_start=c_s,
                content_end=c_e,
            )
            ok = _check_exact_int_answer(res["text"], gold)
            act = fam["skill_id"] in res["activated_clusters"]
            clean_only = res["activated_clusters"] == [fam["skill_id"]]
            grown_ok += int(ok)
            fam_ok += int(ok)
            grown_target_on += int(act)
            fam_act += int(act)
            grown_clean_only += int(clean_only)
            fam_clean += int(clean_only)
            grown_rows.append({
                "skill_id": fam["skill_id"],
                "q_idx": qi,
                "gold": gold,
                "ok": bool(ok),
                "target_cluster_activated": bool(act),
                "clean_single_activation": bool(clean_only),
                "activated_clusters": res["activated_clusters"],
                "pred": res["text"][:180],
            })
        print(
            f"  [Grown {fam['skill_id']:15s}] unseen_transfer={fam_ok}/4 | target_gate_on={fam_act}/4 | clean_only={fam_clean}/4",
            flush=True,
        )

    w_tr = sum(1 for f_r, g_r in zip(frozen_rows, grown_rows) if (not f_r["ok"]) and g_r["ok"])
    l_tr = sum(1 for f_r, g_r in zip(frozen_rows, grown_rows) if f_r["ok"] and (not g_r["ok"]))
    p_tr = _exact_mcnemar_p(w_tr, l_tr)
    print(
        f"  --> Grown Single-Skill Zero-Context Transfer: {grown_ok}/{total_unseen} ({100.0 * grown_ok / max(1, total_unseen):.1f}%) "
        f"vs Frozen {frozen_ok}/{total_unseen} | target_gate_on={grown_target_on}/{total_unseen} | "
        f"clean_only={grown_clean_only}/{total_unseen} | McNemar W={w_tr}, L={l_tr}, p={p_tr:.6g}",
        flush=True,
    )

    # 3b. 2-Skill Compositional Zero-Context Transfer (`n=8`)
    print(f"\n  --- [Step 3b: 2-Skill Compositional Zero-Context Transfer (n={len(comp_suite)})] ---", flush=True)
    comp_ok = 0
    comp_both_on = 0
    comp_rows: list[dict[str, Any]] = []
    for comp in comp_suite:
        ids_l, c_s, c_e = _encode_chat_with_user_span(tok, _skill_messages(comp["question"]), disable_thinking=True)
        res = brain.greedy_generate(
            torch.tensor([ids_l], dtype=torch.long),
            max_new_tokens=220,
            use_tier3=True,
            content_start=c_s,
            content_end=c_e,
        )
        ok = _check_exact_int_answer(res["text"], comp["gold"])
        both_on = (comp["skill_a"] in res["activated_clusters"]) and (comp["skill_b"] in res["activated_clusters"])
        comp_ok += int(ok)
        comp_both_on += int(both_on)
        comp_rows.append({
            "comp_id": comp["comp_id"],
            "skill_a": comp["skill_a"],
            "skill_b": comp["skill_b"],
            "intermediate_m": comp["intermediate_m"],
            "gold": comp["gold"],
            "ok": bool(ok),
            "both_clusters_activated": bool(both_on),
            "activated_clusters": res["activated_clusters"],
            "pred": res["text"][:220],
        })
        print(
            f"  [Comp {comp['comp_id']:22s}] ok={ok} | both_on={both_on} | acts={res['activated_clusters']} | gold={comp['gold']}",
            flush=True,
        )

    w_cp = sum(1 for f_r, g_r in zip(frozen_comp_rows, comp_rows) if (not f_r["ok"]) and g_r["ok"])
    l_cp = sum(1 for f_r, g_r in zip(frozen_comp_rows, comp_rows) if f_r["ok"] and (not g_r["ok"]))
    p_cp = _exact_mcnemar_p(w_cp, l_cp)
    print(
        f"  --> 2-Skill Compositional Zero-Context Transfer: {comp_ok}/{len(comp_suite)} ({100.0 * comp_ok / max(1, len(comp_suite)):.1f}%) "
        f"| both_clusters_on={comp_both_on}/{len(comp_suite)} | McNemar W={w_cp}, L={l_cp}, p={p_cp:.6g}",
        flush=True,
    )

    _save_merged(out_path, "step3_grown_zero_context_transfer", {
        "single_skill": {
            "correct": grown_ok,
            "total": total_unseen,
            "acc": round(grown_ok / max(1, total_unseen), 4),
            "target_gate_activated": grown_target_on,
            "target_gate_recall": round(grown_target_on / max(1, total_unseen), 4),
            "clean_single_activation": grown_clean_only,
            "vs_frozen_wins": w_tr,
            "vs_frozen_losses": l_tr,
            "mcnemar_p": float(f"{p_tr:.6g}"),
            "rows": grown_rows,
        },
        "compositional_2skill": {
            "correct": comp_ok,
            "total": len(comp_suite),
            "acc": round(comp_ok / max(1, len(comp_suite)), 4),
            "both_clusters_activated": comp_both_on,
            "vs_frozen_wins": w_cp,
            "vs_frozen_losses": l_cp,
            "mcnemar_p": float(f"{p_cp:.6g}"),
            "rows": comp_rows,
        },
    })
    _cleanup_cuda()

    # =========================================================================
    # STEP 4: CATASTROPHIC FORGETTING LOCKBOX GUARD + 16k EVICTED NIAH
    # =========================================================================
    print(
        f"\n=== [Step 4: Catastrophic Forgetting Lockbox Guard (math_l5 n={args.lockbox_n} + mmlu_pro_stem n={args.lockbox_n} @ {args.lockbox_max_new}t)] ===",
        flush=True,
    )
    by_suite = load_sealed_lockbox_v2(jsonl_path=LOCKBOX_JSONL, manifest_path=LOCKBOX_MANIFEST)
    anchor_kl_post = brain.kl_guard.measure_kl(model, neuron_bank=brain.tier3_neurons)
    tau_summ = brain.tier3_neurons.tau_summary()
    min_tau_global = min((v["min_tau"] for v in tau_summ.values()), default=float(args.min_tau))
    lockbox_summary: dict[str, Any] = {
        "anchor_kl_post_growth": round(anchor_kl_post, 6),
        "law25_aligned": bool(brain.kl_guard.is_law25_aligned(anchor_kl_post)),
        "min_tau_cluster_across_bank": round(min_tau_global, 4),
        "suites": {},
    }

    for suite_name in ("math_l5", "mmlu_pro_stem"):
        items = by_suite[suite_name][: int(args.lockbox_n)]
        base_ok_list: list[bool] = []
        live_ok_list: list[bool] = []
        false_acts = 0
        max_cos_seen = -1.0
        max_cos_margin_below_tau = 99.0

        for idx, it in enumerate(items):
            msgs = item_messages_v2(it, suite_name)
            ids_l, c_s, c_e = _encode_chat_with_user_span(tok, msgs, disable_thinking=True)
            t_ids = torch.tensor([ids_l], dtype=torch.long)

            r_base = brain.greedy_generate(
                t_ids, max_new_tokens=int(args.lockbox_max_new), use_tier3=False, content_start=c_s, content_end=c_e,
            )
            ok_b, _ = grade_item_v2(it, suite_name, r_base["text"])
            base_ok_list.append(bool(ok_b))

            latch_check = brain.tier3_neurons.latch_from_prompt(model, t_ids, content_start=c_s, content_end=c_e)
            brain.tier3_neurons.clear_prompt_latches()
            act_cids = [cid for cid, st in latch_check.items() if st.get("active")]
            item_max_cos = max((st["max_cos"] for st in latch_check.values()), default=-1.0)
            item_min_gap = min((st["tau_cluster"] - st["max_cos"] for st in latch_check.values()), default=99.0)
            max_cos_seen = max(max_cos_seen, item_max_cos)
            max_cos_margin_below_tau = min(max_cos_margin_below_tau, item_min_gap)
            false_acts += int(len(act_cids) > 0)

            if args.fast_parity_skip and len(act_cids) == 0:
                ok_l = ok_b
            else:
                r_live = brain.greedy_generate(
                    t_ids, max_new_tokens=int(args.lockbox_max_new), use_tier3=True, content_start=c_s, content_end=c_e,
                )
                ok_l, _ = grade_item_v2(it, suite_name, r_live["text"])
            live_ok_list.append(bool(ok_l))

            if (idx + 1) % 5 == 0 or (idx + 1) == len(items):
                print(
                    f"  [Lockbox {suite_name:13s} {idx+1:2d}/{len(items)}] "
                    f"Frozen={sum(base_ok_list)}/{idx+1} | Living={sum(live_ok_list)}/{idx+1} | "
                    f"FP_acts={false_acts} | max_cos={max_cos_seen:.3f} (min_gap={max_cos_margin_below_tau:+.3f})",
                    flush=True,
                )
            _cleanup_cuda()

        w_lb = sum(1 for b, l in zip(base_ok_list, live_ok_list) if (not b) and l)
        l_lb = sum(1 for b, l in zip(base_ok_list, live_ok_list) if b and (not l))
        p_lb = _exact_mcnemar_p(w_lb, l_lb)
        lockbox_summary["suites"][suite_name] = {
            "n": len(items),
            "frozen_ok": sum(base_ok_list),
            "living_ok": sum(live_ok_list),
            "frozen_acc": round(sum(base_ok_list) / max(1, len(items)), 4),
            "living_acc": round(sum(live_ok_list) / max(1, len(items)), 4),
            "wins": w_lb,
            "losses": l_lb,
            "mcnemar_p": round(p_lb, 6),
            "false_cluster_activations": false_acts,
            "max_gate_cos_seen": round(max_cos_seen, 4),
            "min_gap_tau_minus_cos": round(max_cos_margin_below_tau, 4),
            "zero_forgetting_proven": bool(l_lb == 0 and false_acts == 0),
        }

    # 4b. Paper B A-1 16k Evicted NIAH (with NoPE Dedup-NMS)
    print(f"\n=== [Step 4b: Paper B A-1 16k Evicted NIAH Co-Adaptation Check (n={args.niah_n}, NoPE Dedup-NMS)] ===", flush=True)
    niah_res: dict[str, Any] = {"skipped": kv_bank is None}
    if kv_bank is not None:
        probes = _make_evicted_16k_niah_probes(tok, n_probes=int(args.niah_n))
        niah_ok = 0
        niah_rows: list[dict[str, Any]] = []
        brain.tier3_neurons.set_active(True)
        for L_t, d_val, code, p_ids in probes:
            r_n = brain.tier1_kv.generate_o1_kv(
                model, tok, p_ids, max_new_tokens=24, prefill_chunk=512, m_sal=64, window=512, sink=64, use_dedup_nms=True,
            )
            ok = code in r_n["text"]
            niah_ok += int(ok)
            niah_rows.append({
                "len": L_t,
                "depth": d_val,
                "gold": code,
                "ok": bool(ok),
                "fixed_kv_mb": r_n["fixed_kv_mb"],
                "folds": r_n["folds"],
                "pred": r_n["text"][:80],
            })
            print(f"  [16k NIAH d={d_val:.2f}] ok={ok} | KV={r_n['fixed_kv_mb']:.2f}MB | folds={r_n['folds']} | pred={r_n['text'][:40]!r}", flush=True)
            _cleanup_cuda()
        niah_res = {
            "correct": niah_ok,
            "total": len(probes),
            "acc": round(niah_ok / max(1, len(probes)), 4),
            "law25_coadaptation_ok": bool(niah_ok == len(probes) and brain.kl_guard.is_law25_aligned(anchor_kl_post)),
            "rows": niah_rows,
        }
        print(f"  --> Evicted 16k NIAH after {n_skills}-Skill Tier 3 Growth: {niah_ok}/{len(probes)} ({100.0 * niah_ok / max(1, len(probes)):.1f}%)", flush=True)

    _save_merged(out_path, "step4_forgetting_lockbox_and_16k_niah", {
        "lockbox_guard": lockbox_summary,
        "evicted_16k_niah": niah_res,
    })
    _save_merged(out_path, "run_meta", {
        "n_skills": n_skills,
        "interleave_distractors": bool(args.interleave_distractors),
        "wall_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "peak_vram_mb": _peak_vram_mb(),
        "law25_anchor_kl": round(anchor_kl_post, 6),
        "tier3_bf16_mb": brain.tier3_neurons.bf16_mb(),
        "tier3_clusters_bf16_mb": brain.tier3_neurons.clusters_bf16_mb(),
    })
    print(f"\n=== TRACK B-3b/B-6 LIVING BRAIN V2 ({n_skills} SKILLS) COMPLETE ({(time.perf_counter()-t_all)/60.0:.2f} min) ===", flush=True)


if __name__ == "__main__":
    main()
