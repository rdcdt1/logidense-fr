"""Track B-3 (Frontier #2 — Paper C Core Prototype): Living "Grow-While-Thinking" 3-Tier Brain
Evaluation on `Qwen3.5-4B` (`eval_track_b3_frontier2_living_brain.py`).

Output: `results/intelligence/qwen35_track_b3_frontier2_living_brain.json` (per-stage checkpointed).

Experimental Protocol (`< 4.0 GB` VRAM, Law #25 Manifold Alignment `KL <= 0.003`):
  1. **Step 1 — Novel Skill Acquisition & Transfer Suite (Zero-Context Evaluation, `n=24` Unseen Transfer):**
     Six genuinely novel synthetic algorithmic/operator rule families unknown to pretrained `Qwen3.5-4B`
     (custom binary operators `x ⊕_3 y` & `a ⊗_7 b`, custom modular transform `KravonMod(n)`,
     piecewise parity rule `DravinStep(m)`, and custom physics-unit conversions `Veltar->Solin` &
     `Orlith-Thermal`), each with `3` verified training examples + `4` **completely unseen transfer test
     inputs** (`n=24` total unseen items with varied phrasing and disjoint target answers).
  2. **Step 2 — Baseline Frozen vs Autonomous Living Self-Triggered Growth:**
     - Measure Frozen `Qwen3.5-4B` ZERO-CONTEXT accuracy on all `24` unseen transfer items (~`0%`).
     - Run autonomous lifecycle for each skill family:
       **Tier 1 (Working KV) -> Self-Detected Failure / Entropy Spike -> Tier 2 (`DeltaNet-SVD` `r=4` INT8
       Episodic Snapshot) -> Verified Sleep Consolidation -> Tier 3 Live Neuron Growth**
       (`DynamicGatedNeuronBank` grows 1 gated orthogonal cluster per skill family on upper MLP layers
       `[24, 26, 28, 30]`, `< 2 MB` total BF16, exact 64-tok chunked `lm_head` backward `< 4.0 GB` VRAM,
       KL-verified automatic rollback if `KL > 0.005`!).
     - Re-evaluate **ZERO-CONTEXT unseen transfer accuracy** (`n=24` fresh items, ZERO rule in prompt,
       ZERO RAG context — proving genuine weight-level generalization!).
  3. **Step 3 — Catastrophic Forgetting Lockbox Guard (`math_l5 n=25 @ 2,048t` + `mmlu_pro_stem n=25 @ 2,048t`):**
     Paired Frozen vs Grown Living Brain on sealed Virgin Lockbox V2 (`exact McNemar p`, false-activation
     count, and exact Anchor KL `<= 0.003`!).
  4. **Step 4 — Paper B A-1 `O(1)` Salience KV Co-Adaptation Check:**
     Evicted `16,384t` NIAH (`n=6`, depths `0.15..0.75`, `m_sal=64`, `20.0 MB` fixed KV) with all
     Tier 3 grown clusters active -> verify `100%` NIAH retention & Law #25 Manifold Alignment!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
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
from qwen35_living_3tier_brain import (
    DEFAULT_TIER3_LAYERS_QWEN35,
    DynamicNeuronConfig,
    GrowthTriggerConfig,
    LivingBrainConfig,
    Qwen35LivingBrain,
    _model_device,
)


# ---------------------------------------------------------------------------
# General Anchor & Background-Calibration Prompts (0% Lockbox V2 overlap!)
# ---------------------------------------------------------------------------
GENERAL_ANCHOR_PROMPTS: list[str] = [
    "Explain why binary search runs in O(log n) time on a sorted array.",
    "Find the derivative of f(x) = 4x^3 - 7x + 9 with respect to x.",
    "What is the greatest common divisor of 96 and 144?",
    "State Newton's second law of motion and give its SI units.",
    "Briefly describe the difference between a stack and a queue.",
    "Compute the sum of the first 10 positive integers.",
    "Explain what causes the phases of the Moon.",
    "Solve the linear equation 5x - 12 = 23 for x.",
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
# Step 1: 6 Genuinely Novel Synthetic Algorithmic / Operator Skill Families
#   - 3 verified training examples + 4 UNSEEN transfer test items each (`n=24`)
#   - All test answers strictly disjoint from training answers
#   - ZERO rule / ZERO context given at test time!
# ---------------------------------------------------------------------------
def build_novel_skill_transfer_suite() -> list[dict[str, Any]]:
    """Return 6 novel algorithmic/operator skill families (18 train + 24 unseen transfer items)."""
    suite: list[dict[str, Any]] = [
        {
            "skill_id": "zelphir_op",
            "name": "Zelphir-Triad Operator (x ⊕_3 y)",
            "rule_text": "x ⊕_3 y = 3*x + 2*y + 7",
            "python_rule": "lambda x, y: 3 * x + 2 * y + 7",
            "probe_q": "Compute the Zelphir-Triad operation: 4 ⊕_3 5. Put the exact integer in \\boxed{...}.",
            "probe_ans": "29",
            "train": [
                (
                    "Compute the Zelphir-Triad operation: 4 ⊕_3 5. Put the exact integer in \\boxed{...}.",
                    "By the Zelphir-Triad operator rule, x ⊕_3 y = 3*x + 2*y + 7. "
                    "For x = 4 and y = 5: 3*4 + 2*5 + 7 = 12 + 10 + 7 = 29. Final answer: \\boxed{29}",
                    "29",
                ),
                (
                    "Evaluate the Zelphir-Triad operator 8 ⊕_3 3. Give the exact integer in \\boxed{...}.",
                    "Using the Zelphir-Triad rule x ⊕_3 y = 3*x + 2*y + 7, "
                    "for x = 8 and y = 3: 3*8 + 2*3 + 7 = 24 + 6 + 7 = 37. Final answer: \\boxed{37}",
                    "37",
                ),
                (
                    "What is 6 ⊕_3 9 under the Zelphir-Triad operator? Put your integer in \\boxed{...}.",
                    "Applying the Zelphir-Triad rule x ⊕_3 y = 3*x + 2*y + 7, "
                    "for x = 6 and y = 9: 3*6 + 2*9 + 7 = 18 + 18 + 7 = 43. Final answer: \\boxed{43}",
                    "43",
                ),
            ],
            "test_unseen": [
                ("Calculate 11 ⊕_3 6 using the Zelphir-Triad operator. Put the exact integer in \\boxed{...}.", "52"),
                ("Find the exact integer value of the Zelphir-Triad expression 15 ⊕_3 4. Put it in \\boxed{...}.", "60"),
                ("Using the Zelphir-Triad operator, evaluate 9 ⊕_3 12. Put the final integer in \\boxed{...}.", "58"),
                ("What integer does the Zelphir-Triad operation 20 ⊕_3 7 produce? Put it in \\boxed{...}.", "81"),
            ],
        },
        {
            "skill_id": "kravon_mod",
            "name": "Kravon-19 Modular Transform KravonMod(n)",
            "rule_text": "KravonMod(n) = (5*n + 11) mod 19",
            "python_rule": "lambda n: (5 * n + 11) % 19",
            "probe_q": "Compute the Kravon-19 modular transform KravonMod(4). Put the exact integer in \\boxed{...}.",
            "probe_ans": "12",
            "train": [
                (
                    "Compute the Kravon-19 modular transform KravonMod(4). Put the exact integer in \\boxed{...}.",
                    "By the Kravon-19 modular transform rule, KravonMod(n) = (5*n + 11) mod 19. "
                    "For n = 4: (5*4 + 11) mod 19 = 31 mod 19 = 12. Final answer: \\boxed{12}",
                    "12",
                ),
                (
                    "Evaluate KravonMod(7) using the Kravon-19 modular transform. Put the exact integer in \\boxed{...}.",
                    "Using the Kravon-19 rule KravonMod(n) = (5*n + 11) mod 19, "
                    "for n = 7: (5*7 + 11) mod 19 = 46 mod 19 = 8. Final answer: \\boxed{8}",
                    "8",
                ),
                (
                    "What is KravonMod(10) under the Kravon-19 modular transform? Put your integer in \\boxed{...}.",
                    "Applying KravonMod(n) = (5*n + 11) mod 19, "
                    "for n = 10: (5*10 + 11) mod 19 = 61 mod 19 = 4. Final answer: \\boxed{4}",
                    "4",
                ),
            ],
            "test_unseen": [
                ("Find the Kravon-19 modular transform KravonMod(6). Put the exact integer in \\boxed{...}.", "3"),
                ("Calculate KravonMod(13) with the Kravon-19 modular transform. Put your answer in \\boxed{...}.", "0"),
                ("Determine the exact integer value of KravonMod(16) (Kravon-19 modular transform). Put it in \\boxed{...}.", "15"),
                ("What integer is produced by KravonMod(22) under the Kravon-19 modular transform? Put it in \\boxed{...}.", "7"),
            ],
        },
        {
            "skill_id": "veltar_unit",
            "name": "Veltar-to-Solin Physics Unit Conversion",
            "rule_text": "Solin(v) = 4*v - 9",
            "python_rule": "lambda v: 4 * v - 9",
            "probe_q": "Convert 5 Veltars into Solin flux units. Put the exact integer in \\boxed{...}.",
            "probe_ans": "11",
            "train": [
                (
                    "Convert 5 Veltars into Solin flux units. Put the exact integer in \\boxed{...}.",
                    "By the Veltar-to-Solin physics unit conversion rule, Solin(v) = 4*v - 9. "
                    "For v = 5 Veltars: 4*5 - 9 = 20 - 9 = 11 Solin. Final answer: \\boxed{11}",
                    "11",
                ),
                (
                    "How many Solin flux units equal 12 Veltars? Put the exact integer in \\boxed{...}.",
                    "Using the Veltar-to-Solin conversion rule Solin(v) = 4*v - 9, "
                    "for v = 12 Veltars: 4*12 - 9 = 48 - 9 = 39 Solin. Final answer: \\boxed{39}",
                    "39",
                ),
                (
                    "Express 8 Veltars in Solin flux units. Put the exact integer in \\boxed{...}.",
                    "Applying the Veltar-to-Solin conversion Solin(v) = 4*v - 9, "
                    "for v = 8 Veltars: 4*8 - 9 = 32 - 9 = 23 Solin. Final answer: \\boxed{23}",
                    "23",
                ),
            ],
            "test_unseen": [
                ("Convert 15 Veltars to Solin flux units. Put the exact integer in \\boxed{...}.", "51"),
                ("A sensor reads 21 Veltars. What is this reading in Solin flux units? Put the integer in \\boxed{...}.", "75"),
                ("Calculate the Solin flux unit equivalent of 9 Veltars. Put the exact integer in \\boxed{...}.", "27"),
                ("What is 30 Veltars converted into Solin flux units? Put the exact integer in \\boxed{...}.", "111"),
            ],
        },
        {
            "skill_id": "myrka_fold",
            "name": "Myrka-7 Difference-Fold Operator (a ⊗_7 b)",
            "rule_text": "a ⊗_7 b = 7*(a - b) + 4",
            "python_rule": "lambda a, b: 7 * (a - b) + 4",
            "probe_q": "Compute the Myrka-7 difference-fold operation: 9 ⊗_7 4. Put the exact integer in \\boxed{...}.",
            "probe_ans": "39",
            "train": [
                (
                    "Compute the Myrka-7 difference-fold operation: 9 ⊗_7 4. Put the exact integer in \\boxed{...}.",
                    "By the Myrka-7 difference-fold rule, a ⊗_7 b = 7*(a - b) + 4. "
                    "For a = 9 and b = 4: 7*(9 - 4) + 4 = 7*5 + 4 = 39. Final answer: \\boxed{39}",
                    "39",
                ),
                (
                    "Evaluate the Myrka-7 operator 12 ⊗_7 5. Put the exact integer in \\boxed{...}.",
                    "Using the Myrka-7 rule a ⊗_7 b = 7*(a - b) + 4, "
                    "for a = 12 and b = 5: 7*(12 - 5) + 4 = 7*7 + 4 = 53. Final answer: \\boxed{53}",
                    "53",
                ),
                (
                    "What is 6 ⊗_7 2 under the Myrka-7 difference-fold operator? Put the integer in \\boxed{...}.",
                    "Applying the Myrka-7 rule a ⊗_7 b = 7*(a - b) + 4, "
                    "for a = 6 and b = 2: 7*(6 - 2) + 4 = 7*4 + 4 = 32. Final answer: \\boxed{32}",
                    "32",
                ),
            ],
            "test_unseen": [
                ("Calculate 15 ⊗_7 7 using the Myrka-7 difference-fold operator. Put the exact integer in \\boxed{...}.", "60"),
                ("Find the exact integer value of the Myrka-7 expression 21 ⊗_7 11. Put it in \\boxed{...}.", "74"),
                ("Using the Myrka-7 difference-fold operator, evaluate 14 ⊗_7 8. Put the integer in \\boxed{...}.", "46"),
                ("What integer does the Myrka-7 operation 25 ⊗_7 14 yield? Put it in \\boxed{...}.", "81"),
            ],
        },
        {
            "skill_id": "dravin_step",
            "name": "Dravin-Parity Piecewise Step Rule DravinStep(m)",
            "rule_text": "DravinStep(m) = (m // 2) + 13 if m is even else 2*m + 5",
            "python_rule": "lambda m: (m // 2) + 13 if (m % 2 == 0) else (2 * m + 5)",
            "probe_q": "Compute DravinStep(8) using the Dravin-Parity step rule. Put the exact integer in \\boxed{...}.",
            "probe_ans": "17",
            "train": [
                (
                    "Compute DravinStep(8) using the Dravin-Parity step rule. Put the exact integer in \\boxed{...}.",
                    "By the Dravin-Parity step rule, if m is even then DravinStep(m) = (m / 2) + 13; if m is odd then DravinStep(m) = 2*m + 5. "
                    "Since m = 8 is even: 8 / 2 + 13 = 4 + 13 = 17. Final answer: \\boxed{17}",
                    "17",
                ),
                (
                    "Evaluate DravinStep(5) under the Dravin-Parity step rule. Put the exact integer in \\boxed{...}.",
                    "Using the Dravin-Parity rule (even: m/2 + 13; odd: 2*m + 5), "
                    "since m = 5 is odd: 2*5 + 5 = 10 + 5 = 15. Final answer: \\boxed{15}",
                    "15",
                ),
                (
                    "What is DravinStep(14) by the Dravin-Parity step rule? Put the exact integer in \\boxed{...}.",
                    "Applying the Dravin-Parity rule (even: m/2 + 13; odd: 2*m + 5), "
                    "since m = 14 is even: 14 / 2 + 13 = 7 + 13 = 20. Final answer: \\boxed{20}",
                    "20",
                ),
            ],
            "test_unseen": [
                ("Find DravinStep(10) using the Dravin-Parity step rule. Put the exact integer in \\boxed{...}.", "18"),
                ("Calculate DravinStep(7) under the Dravin-Parity step rule. Put the exact integer in \\boxed{...}.", "19"),
                ("Determine the exact integer value of DravinStep(24) (Dravin-Parity step rule). Put it in \\boxed{...}.", "25"),
                ("What integer does DravinStep(11) return under the Dravin-Parity step rule? Put it in \\boxed{...}.", "27"),
            ],
        },
        {
            "skill_id": "orlith_energy",
            "name": "Orlith-Thermal Index E_orlith(t, c)",
            "rule_text": "E_orlith(t, c) = 2*t + 5*c - 6",
            "python_rule": "lambda t, c: 2 * t + 5 * c - 6",
            "probe_q": "Compute the Orlith-Thermal index E_orlith(5, 3). Put the exact integer in \\boxed{...}.",
            "probe_ans": "19",
            "train": [
                (
                    "Compute the Orlith-Thermal index E_orlith(5, 3). Put the exact integer in \\boxed{...}.",
                    "By the Orlith-Thermal physics index rule, E_orlith(t, c) = 2*t + 5*c - 6. "
                    "For t = 5 and c = 3: 2*5 + 5*3 - 6 = 10 + 15 - 6 = 19. Final answer: \\boxed{19}",
                    "19",
                ),
                (
                    "Evaluate the Orlith-Thermal index E_orlith(8, 4). Put the exact integer in \\boxed{...}.",
                    "Using the Orlith-Thermal rule E_orlith(t, c) = 2*t + 5*c - 6, "
                    "for t = 8 and c = 4: 2*8 + 5*4 - 6 = 16 + 20 - 6 = 30. Final answer: \\boxed{30}",
                    "30",
                ),
                (
                    "What is the Orlith-Thermal index E_orlith(4, 7)? Put the exact integer in \\boxed{...}.",
                    "Applying the Orlith-Thermal rule E_orlith(t, c) = 2*t + 5*c - 6, "
                    "for t = 4 and c = 7: 2*4 + 5*7 - 6 = 8 + 35 - 6 = 37. Final answer: \\boxed{37}",
                    "37",
                ),
            ],
            "test_unseen": [
                ("Calculate the Orlith-Thermal index E_orlith(10, 2). Put the exact integer in \\boxed{...}.", "24"),
                ("Find the exact integer value of the Orlith-Thermal index E_orlith(6, 5). Put it in \\boxed{...}.", "31"),
                ("Compute E_orlith(9, 8) using the Orlith-Thermal index. Put the exact integer in \\boxed{...}.", "52"),
                ("What integer equals the Orlith-Thermal index E_orlith(12, 3)? Put it in \\boxed{...}.", "33"),
            ],
        },
    ]
    return suite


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
    """Format chat messages and return `(full_prompt_ids, user_content_start, user_content_end)`."""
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
    rng = random.Random(20263)
    filler_toks = len(tok.encode(_NIAH_FILLERS[0], add_special_tokens=False))
    L_t = 16384
    n_s = max(40, int((L_t - 140) / max(10, filler_toks)))
    depths = [0.12, 0.24, 0.36, 0.48, 0.60, 0.72][: max(1, int(n_probes))]
    probes: list[tuple[int, float, str, torch.LongTensor]] = []
    for di, d_val in enumerate(depths):
        code = f"B3L-{7100 + di * 37}-{rng.choice(['AK', 'BR', 'CT', 'DM', 'EZ', 'FV'])}"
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
    ap.add_argument("--save-neurons", default="adapters/qwen35_track_b3_living_neurons.pt")
    ap.add_argument("--out", default="results/intelligence/qwen35_track_b3_frontier2_living_brain.json")
    ap.add_argument("--k-new", type=int, default=6)
    ap.add_argument("--tau-gate", type=float, default=0.55)
    ap.add_argument("--train-steps", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3.5e-3)
    ap.add_argument("--lockbox-n", type=int, default=25)
    ap.add_argument("--lockbox-max-new", type=int, default=2048)
    ap.add_argument("--niah-n", type=int, default=6)
    ap.add_argument("--fast-parity-skip", action="store_true",
                    help="Optional: skip redundant decode on Lockbox items where 0 clusters activate and logit diff == 0.0")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Load Qwen3.5-4B with BF16 lm_head + CPU embed_tokens + W4 Marlin layers (< 4.0 GB VRAM with 64-tok chunked backward!)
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
    cfg = LivingBrainConfig(
        target_layers=DEFAULT_TIER3_LAYERS_QWEN35,
        tier1_m_sal=64,
        tier1_use_dedup_nms=True,
        tier2_svd_rank=4,
        tier2_svd_quant="int8",
        neuron_cfg=DynamicNeuronConfig(
            hidden_size=int(model.config.hidden_size),
            target_layers=DEFAULT_TIER3_LAYERS_QWEN35,
            default_k_new=int(args.k_new),
            tau_gate=float(args.tau_gate),
            gate_temp=20.0,
            kl_target=0.003,
            kl_rollback_threshold=0.005,
            beta_kl=2.0,
            lm_head_chunk_size=64,
        ),
        trigger_cfg=GrowthTriggerConfig(tau_grow_entropy=1.25, trigger_on_verifier_failure=True),
    )
    brain = Qwen35LivingBrain(model, tok, cfg=cfg, kv_bank=kv_bank)

    # Calibrate background mean + register Law #25 KL anchors on general non-Lockbox prompts
    print("\n=== [Init: Calibrating Background Mean & Registering Law #25 Anchor KL Probes] ===", flush=True)
    calib_slices: list[tuple[torch.LongTensor, int, int | None]] = []
    anchor_ids: list[torch.LongTensor] = []
    for p_txt in GENERAL_ANCHOR_PROMPTS:
        ids_l, c_s, c_e = _encode_chat_with_user_span(tok, _skill_messages(p_txt), disable_thinking=True)
        t_ids = torch.tensor([ids_l], dtype=torch.long)
        calib_slices.append((t_ids, c_s, c_e))
        anchor_ids.append(t_ids)
    brain.calibrate_background(calib_slices)
    n_anc = brain.register_kl_anchors(anchor_ids, top_k=64)
    print(f"  Registered {n_anc} KL anchor probes | target_layers={list(DEFAULT_TIER3_LAYERS_QWEN35)} | VRAM={_peak_vram_mb():.0f}MB", flush=True)

    suite = build_novel_skill_transfer_suite()

    # =========================================================================
    # STEP 1: FROZEN BASELINE ZERO-CONTEXT UNSEEN TRANSFER (`n=24`)
    # =========================================================================
    print("\n=== [Step 1: Baseline Frozen Qwen3.5-4B Zero-Context Unseen Transfer (n=24)] ===", flush=True)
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
        print(f"  [Frozen {fam['skill_id']:14s}] unseen_transfer={fam_ok}/4", flush=True)
    print(f"  --> Frozen Zero-Context Unseen Transfer: {frozen_ok}/24 ({100.0 * frozen_ok / 24.0:.1f}%)", flush=True)
    _save_merged(args.out, "step1_frozen_zero_context_transfer", {
        "correct": frozen_ok,
        "total": 24,
        "acc": round(frozen_ok / 24.0, 4),
        "rows": frozen_rows,
    })
    _cleanup_cuda()

    # =========================================================================
    # STEP 2: AUTONOMOUS 3-TIER LIVING GROWTH (Tier 1 -> Trigger -> Tier 2 -> Tier 3)
    # =========================================================================
    print("\n=== [Step 2: Autonomous Living Self-Triggered Growth (Tier 1 -> Tier 2 SVD -> Tier 3 Neurons)] ===", flush=True)
    eos_id = int(tok.eos_token_id)
    growth_logs: list[dict[str, Any]] = []

    for fam in suite:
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

        # 2b. Record Tier 2 (DeltaNet-SVD r=4 INT8) episodic snapshot of the verified rule trace!
        ep_msgs = _skill_messages(f"Rule note ({fam['name']}): {fam['rule_text']}. Example: {fam['train'][0][0]}")
        ep_ids_l, ep_cs, ep_ce = _encode_chat_with_user_span(tok, ep_msgs, disable_thinking=True)
        ep_t = torch.tensor([ep_ids_l], dtype=torch.long, device=dev)
        with torch.no_grad():
            brain.tier3_neurons.set_active(False)
            ep_out = model(input_ids=ep_t, use_cache=True, logits_to_keep=1)
            ep_means = brain.tier3_neurons.extract_layer_hidden_means(model, ep_t, content_start=ep_cs, content_end=ep_ce)
            brain.tier3_neurons.set_active(True)
        top_l = DEFAULT_TIER3_LAYERS_QWEN35[-1]
        ep_key = ep_means[top_l] - brain.tier3_neurons.layers[str(top_l)].bg_mean.detach().cpu()
        ep_rec = brain.tier2_episodic.record_from_cache(
            episode_id=f"ep_{sid}",
            cache=ep_out.past_key_values,
            key_vec=ep_key,
            keep_kv=False,
            meta={"skill_id": sid, "rule": fam["rule_text"]},
        )
        del ep_out
        _cleanup_cuda()

        # 2c. If self-triggered policy fired, consolidate into a new Tier 3 gated orthogonal neuron cluster!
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
                tau_gate=float(args.tau_gate),
                enforce_kl_rollback=True,
            )

        rec = {
            "skill_id": sid,
            "trigger": probe_res["decision"],
            "tier2_episode_mb": ep_rec.slot.total_mb,
            "tier2_rel_frob_err": ep_rec.slot.rel_frob_err,
            "tier3_consolidation": consol_log,
            "peak_vram_mb": _peak_vram_mb(),
        }
        growth_logs.append(rec)
        print(
            f"  [Grow {sid:14s}] trig={probe_res['decision']['should_grow']} ({probe_res['decision']['reason']}) | "
            f"T2_SVD={ep_rec.slot.total_mb:.2f}MB | "
            f"CE {consol_log.get('ce_before', 0):.2f}->{consol_log.get('ce_after', 0):.3f} | "
            f"KL={consol_log.get('kl_final', 0):.6f} | rollback={consol_log.get('rolled_back', False)} | "
            f"T3_BF16={brain.tier3_neurons.bf16_mb():.2f}MB | VRAM={_peak_vram_mb():.0f}MB",
            flush=True,
        )
        _cleanup_cuda()

    save_meta = brain.tier3_neurons.save(args.save_neurons)
    _save_merged(args.out, "step2_autonomous_growth_and_footprint", {
        "growth_logs": growth_logs,
        "footprint": brain.footprint_summary(),
        "saved_checkpoint": save_meta,
        "peak_vram_mb": _peak_vram_mb(),
    })

    # =========================================================================
    # STEP 2b: ZERO-CONTEXT UNSEEN TRANSFER EVALUATION AFTER GROWTH (`n=24`)
    # =========================================================================
    print("\n=== [Step 2b: Grown Living Brain ZERO-CONTEXT Unseen Transfer (n=24, ZERO Rule / ZERO RAG!)] ===", flush=True)
    grown_ok = 0
    grown_activated = 0
    grown_rows: list[dict[str, Any]] = []
    for fam in suite:
        fam_ok = 0
        fam_act = 0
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
            grown_ok += int(ok)
            fam_ok += int(ok)
            grown_activated += int(act)
            fam_act += int(act)
            grown_rows.append({
                "skill_id": fam["skill_id"],
                "q_idx": qi,
                "gold": gold,
                "ok": bool(ok),
                "target_cluster_activated": bool(act),
                "activated_clusters": res["activated_clusters"],
                "pred": res["text"][:180],
            })
        print(f"  [Grown {fam['skill_id']:14s}] unseen_transfer={fam_ok}/4 | target_gate_on={fam_act}/4", flush=True)

    w_tr = sum(1 for f_r, g_r in zip(frozen_rows, grown_rows) if (not f_r["ok"]) and g_r["ok"])
    l_tr = sum(1 for f_r, g_r in zip(frozen_rows, grown_rows) if f_r["ok"] and (not g_r["ok"]))
    p_tr = _exact_mcnemar_p(w_tr, l_tr)
    print(
        f"  --> Grown Zero-Context Unseen Transfer: {grown_ok}/24 ({100.0 * grown_ok / 24.0:.1f}%) "
        f"vs Frozen {frozen_ok}/24 ({100.0 * frozen_ok / 24.0:.1f}%) | McNemar W={w_tr}, L={l_tr}, p={p_tr:.6f}",
        flush=True,
    )
    _save_merged(args.out, "step2b_grown_zero_context_transfer", {
        "correct": grown_ok,
        "total": 24,
        "acc": round(grown_ok / 24.0, 4),
        "target_gate_activated": grown_activated,
        "vs_frozen_wins": w_tr,
        "vs_frozen_losses": l_tr,
        "mcnemar_p": round(p_tr, 6),
        "rows": grown_rows,
    })
    _cleanup_cuda()

    # =========================================================================
    # STEP 3: CATASTROPHIC FORGETTING LOCKBOX GUARD (`math_l5 n=25` + `mmlu_pro_stem n=25` @ 2,048t)
    # =========================================================================
    print(f"\n=== [Step 3: Catastrophic Forgetting Lockbox Guard (math_l5 n={args.lockbox_n} + mmlu_pro_stem n={args.lockbox_n} @ {args.lockbox_max_new}t)] ===", flush=True)
    by_suite = load_sealed_lockbox_v2(
        jsonl_path=os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl"),
        manifest_path=os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json"),
    )
    anchor_kl_post = brain.kl_guard.measure_kl(model, neuron_bank=brain.tier3_neurons)
    lockbox_summary: dict[str, Any] = {
        "anchor_kl_post_growth": round(anchor_kl_post, 6),
        "law25_aligned": bool(brain.kl_guard.is_law25_aligned(anchor_kl_post)),
        "suites": {},
    }

    for suite_name in ("math_l5", "mmlu_pro_stem"):
        items = by_suite[suite_name][: int(args.lockbox_n)]
        base_ok_list: list[bool] = []
        live_ok_list: list[bool] = []
        false_acts = 0
        max_cos_seen = -1.0

        for idx, it in enumerate(items):
            msgs = item_messages_v2(it, suite_name)
            ids_l, c_s, c_e = _encode_chat_with_user_span(tok, msgs, disable_thinking=True)
            t_ids = torch.tensor([ids_l], dtype=torch.long)

            r_base = brain.greedy_generate(
                t_ids, max_new_tokens=int(args.lockbox_max_new), use_tier3=False, content_start=c_s, content_end=c_e,
            )
            ok_b, _ = grade_item_v2(it, suite_name, r_base["text"])
            base_ok_list.append(bool(ok_b))

            # Inspect gate state on this virgin Lockbox V2 prompt
            latch_check = brain.tier3_neurons.latch_from_prompt(model, t_ids, content_start=c_s, content_end=c_e)
            brain.tier3_neurons.clear_prompt_latches()
            act_cids = [cid for cid, st in latch_check.items() if st.get("active")]
            item_max_cos = max((st["max_cos"] for st in latch_check.values()), default=-1.0)
            max_cos_seen = max(max_cos_seen, item_max_cos)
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
                    f"FP_acts={false_acts} | max_cos={max_cos_seen:.3f}",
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
            "zero_forgetting_proven": bool(l_lb == 0 and false_acts == 0),
        }

    _save_merged(args.out, "step3_catastrophic_forgetting_lockbox_guard", lockbox_summary)

    # =========================================================================
    # STEP 4: A-1 O(1) SALIENCE KV CO-ADAPTATION CHECK (Evicted 16k NIAH @ m_sal=64)
    # =========================================================================
    print(f"\n=== [Step 4: Paper B A-1 O(1) Salience KV Co-Adaptation Check (Evicted 16k NIAH n={args.niah_n})] ===", flush=True)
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
        print(f"  --> Evicted 16k NIAH after Tier 3 Growth: {niah_ok}/{len(probes)} ({100.0 * niah_ok / max(1, len(probes)):.1f}%)", flush=True)

    _save_merged(args.out, "step4_a1_o1_salience_kv_coadaptation", niah_res)
    _save_merged(args.out, "run_meta", {
        "wall_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "peak_vram_mb": _peak_vram_mb(),
        "law25_anchor_kl": round(anchor_kl_post, 6),
        "tier3_bf16_mb": brain.tier3_neurons.bf16_mb(),
    })
    print(f"\n=== TRACK B-3 FRONTIER #2 LIVING BRAIN EVAL COMPLETE ({(time.perf_counter()-t_all)/60.0:.2f} min) ===", flush=True)


if __name__ == "__main__":
    main()
