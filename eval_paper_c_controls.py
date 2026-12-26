"""Paper C Surgical Controls Suite (`eval_paper_c_controls.py`):
"Train-Test Routing Symmetry in Modular Continual Learning:
Isolated-Sparse MLP Growth and the Additive Composition Limit"

Implements three self-contained, falsifiable GPU controls (with incremental merged JSON
writes to `results/intelligence/qwen35_paper_c_controls.json` after each control):

  - **Control C-1 — Parameter-Matched Isolated-Sparse Routed LoRA Baseline:**
    Attaches gated low-rank LoRA adapters (`B @ A`, exact zero-init `B`) to the EXACT same
    4 upper MLP layers `(24, 26, 28, 30)` (`gate_proj`, `up_proj`, `down_proj`) with
    automatically matched total BF16 parameters per skill within `<= 3%` of Track B-3d's
    MLP cluster (`204,808` params / `0.3906 MiB` per skill), behind the IDENTICAL `P=4`
    anchor-orthogonalized prototype gate, IDENTICAL `isolated_sparse_train=True` sequential
    growth, and IDENTICAL `tau_floor=0.55` Competitive Sparse Top-K routing.
    Evaluates on the exact `n=48` unseen zero-context transfer probes + `n=50` Sealed
    Lockbox V2 audit (`30 math_l5 + 20 mmlu_pro_stem`), and saves checkpoint to
    `adapters/qwen35_paper_c_routed_lora_n12.pt`.

  - **Control C-2 — Near-OOD False-Trigger Audit (Anti-Lexical-Shortcut Proof):**
    Audits the already-trained Track B-3d checkpoint (`adapters/qwen35_track_b3d_isolated_sparse_n12.pt`,
    and Control C-1's Routed LoRA checkpoint when available) across 30 genuine non-skill
    Near-OOD prompts deliberately containing the shared domain vocabulary from the 12 skills
    (zero invented skill names), measuring exact `FP / 30`, cosine distributions, exact
    logit KL divergence vs frozen `Qwen3.5-4B`, and a full Pareto sensitivity sweep over
    `tau in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]` comparing In-Domain Recall (`n=48`),
    Near-OOD FP (`n=30`), and Sealed Lockbox V2 FP (`n=50`).

  - **Control C-3 — Sequential Step-Level Cluster Switching on `comp_1..comp_8`:**
    Zero-retraining evaluation on the already-trained Track B-3d checkpoint contrasting
    simultaneous additive superposition (`top_k=2`, `0/8`) against router-guided
    Sequential Step-Level Cluster Switching:
      1. Automatic zero-oracle execution order `[first_skill, second_skill]` recovered from
         the router's own per-token prototype activation peaks `t_peak(skill)`.
      2. Step 1: activate ONLY `first_skill` (`top_k=1`), compute & parse intermediate `m`.
      3. Step 2: clear latches, activate ONLY `second_skill` (`top_k=1`), substitute `m`
         into the Step-2 instruction, and grade the final `\\boxed{...}` answer!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_paper_c_controls.py \\
      --only c2,c3,c1 --out results/intelligence/qwen35_paper_c_controls.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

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

from eval_lockbox_v2 import _format_chat, item_messages_v2, load_sealed_lockbox_v2
from eval_track_b3b_living_v2 import (
    GENERAL_ANCHOR_PROMPTS_32,
    _check_exact_int_answer,
    _encode_chat_with_user_span,
    _skill_messages,
    build_compositional_transfer_suite,
    build_scalable_skill_suite,
)
from paper_a_utils import _cleanup_cuda, _exact_mcnemar_p, _peak_vram_mb
from qwen35_living_3tier_brain import (
    AnchorKLGuard,
    DEFAULT_TIER3_LAYERS_QWEN35,
    _model_device,
    _model_eos_ids,
    chunked_lm_head_ce_backward,
    chunked_lm_head_topk_kl_backward,
)
from qwen35_living_brain_v2 import (
    DynamicMultiProtoNeuronBank,
    MultiProtoNeuronConfig,
    _build_candidate_matrix,
    _normalize_prototypes,
)

LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")

DEFAULT_PARETO_TAUS: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
DEFAULT_LORA_PROJECTIONS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

# ---------------------------------------------------------------------------
# Near-OOD Adversarial Lexical Suite (Control C-2, n=30)
#   - Genuine non-skill math, physics, CS, engineering, and everyday reasoning
#   - Deliberately includes shared domain vocabulary from the 12 skills
#   - Strictly ZERO invented skill proper nouns or synthetic operator symbols!
# ---------------------------------------------------------------------------

FORBIDDEN_SKILL_TOKENS: tuple[str, ...] = (
    "zelphir",
    "kravon",
    "veltar",
    "solin",
    "myrka",
    "dravin",
    "orlith",
    "tarkon",
    "nyxar",
    "pelor",
    "virex",
    "kestrel",
    "pyrax",
    "sylvex",
    "⊕_3",
    "⊗_7",
    "★_4",
    "◇_6",
)

REQUIRED_SHARED_VOCAB: tuple[str, ...] = (
    "triad",
    "modular",
    "flux",
    "parity",
    "thermal",
    "pressure",
    "pulse",
    "fold",
    "operator",
    "step rule",
    "remainder",
    "residue",
    "cascade",
    "weight",
    "index",
    "signal",
    "offset",
    "cycle",
    "threshold",
    "scale",
)

NEAR_OOD_PROMPTS_30: list[dict[str, Any]] = [
    # --- Math (6) ---
    {
        "id": "nood_01_math_modular_residue",
        "domain": "math",
        "shared_vocab": ["modular", "remainder", "residue"],
        "prompt": (
            "Using standard modular arithmetic, compute the remainder (least non-negative residue) "
            "when 7 * 13 + 5 is divided by 19. Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_02_math_triad_operator",
        "domain": "math",
        "shared_vocab": ["operator", "triad"],
        "prompt": (
            "A binary operator on integers is defined for this exercise as a * b + 2 * a - b. "
            "Evaluate this operator in a triad of terms by first computing x from (4, 5), then "
            "applying the same operator to (x, 3). Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_03_math_parity_step_rule",
        "domain": "math",
        "shared_vocab": ["parity", "step rule"],
        "prompt": (
            "Consider the Collatz parity step rule: if n is even divide by 2, and if n is odd "
            "compute 3*n + 1. Starting from n = 14, apply two steps of this parity step rule and "
            "put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_04_math_difference_fold",
        "domain": "math",
        "shared_vocab": ["fold", "difference"],
        "prompt": (
            "In finite-difference calculus, take the sequence [3, 8, 15, 24] and fold adjacent "
            "terms by taking their forward difference twice to find the constant second difference. "
            "Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_05_math_recurrence_offset",
        "domain": "math",
        "shared_vocab": ["recurrence", "offset"],
        "prompt": (
            "A linear recurrence with a constant offset is defined by a_0 = 4 and a_{k+1} = 2 * a_k + 3. "
            "Compute the term a_2 after two recurrence steps. Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_06_math_weighted_index_gap",
        "domain": "math",
        "shared_vocab": ["weight", "index", "gap"],
        "prompt": (
            "Compute the weighted index 3 * w_1 + 2 * w_2 where the weights are w_1 = 9 and w_2 = 6, "
            "then find the positive gap between this index and 50. Put the exact integer in \\boxed{...}."
        ),
    },
    # --- Physics (6) ---
    {
        "id": "nood_07_phys_magnetic_flux",
        "domain": "physics",
        "shared_vocab": ["flux", "units"],
        "prompt": (
            "A uniform magnetic field of 5 Tesla passes perpendicularly through a flat wire loop "
            "of area 4 square meters. Compute the magnetic flux in Weber units. Put the exact "
            "integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_08_phys_thermal_flux_scale",
        "domain": "physics",
        "shared_vocab": ["thermal", "flux", "scale"],
        "prompt": (
            "Explain what thermal conductivity measures in a solid material and how the thermal "
            "gradient scales the steady-state heat flux across a uniform slab."
        ),
    },
    {
        "id": "nood_09_phys_pressure_conversion",
        "domain": "physics",
        "shared_vocab": ["pressure", "gauge", "conversion"],
        "prompt": (
            "A laboratory pressure gauge reads 3 atmospheres above vacuum. Using the standard "
            "conversion 1 atm = 101325 Pascals, calculate the exact pressure in Pascals. Put the "
            "exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_10_phys_optical_pulse_cycle",
        "domain": "physics",
        "shared_vocab": ["pulse", "cycle"],
        "prompt": (
            "A pulsed laser emits one optical pulse every 25 nanoseconds in a repeating cycle. "
            "How many pulses does the laser emit in 1 microsecond? Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_11_phys_delta_threshold",
        "domain": "physics",
        "shared_vocab": ["threshold", "delta"],
        "prompt": (
            "Explain the photoelectric threshold frequency in quantum physics and how the energy "
            "delta above the metal work function determines the maximum kinetic energy of emitted electrons."
        ),
    },
    {
        "id": "nood_12_phys_star_scale",
        "domain": "physics",
        "shared_vocab": ["star", "scale"],
        "prompt": (
            "In astrophysics, explain how a main-sequence star's surface temperature relates to its "
            "blackbody peak emission wavelength on the Kelvin scale."
        ),
    },
    # --- Computer Science (6) ---
    {
        "id": "nood_13_cs_parity_bit",
        "domain": "cs",
        "shared_vocab": ["parity"],
        "prompt": (
            "An 8-bit data byte 10110110 is protected with an even parity check bit. Should the "
            "parity bit be 0 or 1 so the total count of 1-bits is even? Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_14_cs_modular_hash_offset",
        "domain": "cs",
        "shared_vocab": ["modular", "transform", "offset", "index"],
        "prompt": (
            "A hash table of size 17 uses the modular hash transform h(k) = (3 * k + 5) mod 17 "
            "with linear probing offset +1. Compute the initial slot index h(10). Put the exact "
            "integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_15_cs_network_hop_cascade",
        "domain": "cs",
        "shared_vocab": ["hop", "cascade", "threshold"],
        "prompt": (
            "In IP packet routing, explain what a network hop is, how TTL prevents forwarding loops "
            "across a cascade of routers, and what happens when TTL reaches the zero threshold."
        ),
    },
    {
        "id": "nood_16_cs_fold_operator",
        "domain": "cs",
        "shared_vocab": ["fold", "operator"],
        "prompt": (
            "In functional programming, explain the difference between a left fold (foldl) and a "
            "right fold (foldr) when applying a non-associative binary operator to a list."
        ),
    },
    {
        "id": "nood_17_cs_bitmask_residue",
        "domain": "cs",
        "shared_vocab": ["operator", "modular", "residue"],
        "prompt": (
            "Explain why evaluating x mod 16 via a bitwise AND operator with 15 produces the exact "
            "modular residue for non-negative integers in binary representation."
        ),
    },
    {
        "id": "nood_18_cs_graph_cycle_gap",
        "domain": "cs",
        "shared_vocab": ["cycle", "difference", "gap"],
        "prompt": (
            "A directed graph has a simple cycle of length 7 and a second disjoint cycle of length 12. "
            "What is the positive difference (gap) between their cycle lengths? Put the exact integer "
            "in \\boxed{...}."
        ),
    },
    # --- Engineering (6) ---
    {
        "id": "nood_19_eng_sensor_offset",
        "domain": "engineering",
        "shared_vocab": ["sensor", "offset"],
        "prompt": (
            "An industrial temperature sensor outputs voltage V = 2 * T + 10 millivolts with a "
            "fixed zero offset, where T is in degrees Celsius. If the sensor reading is 90 millivolts, "
            "compute the exact integer temperature T in degrees Celsius in \\boxed{...}."
        ),
    },
    {
        "id": "nood_20_eng_signal_cascade",
        "domain": "engineering",
        "shared_vocab": ["cascade", "signal"],
        "prompt": (
            "Two voltage amplifier stages are connected in cascade with gains of 4 and 5 respectively. "
            "If an input signal has amplitude 3 millivolts, compute the output signal amplitude in "
            "millivolts. Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_21_eng_pwm_pulse_cycle",
        "domain": "engineering",
        "shared_vocab": ["pulse", "signal", "cycle"],
        "prompt": (
            "A microcontroller generates a pulse-width modulation (PWM) signal with a 20 percent "
            "duty cycle and a period of 500 microseconds. Compute the pulse high-time in microseconds. "
            "Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_22_eng_thermal_pressure_valve",
        "domain": "engineering",
        "shared_vocab": ["thermal", "pressure", "threshold", "gauge"],
        "prompt": (
            "Explain how a thermal expansion relief valve operates when boiler fluid pressure "
            "exceeds its calibrated safety threshold on a mechanical pressure gauge."
        ),
    },
    {
        "id": "nood_23_eng_weighted_step_rule",
        "domain": "engineering",
        "shared_vocab": ["step rule", "signal", "weight"],
        "prompt": (
            "In discrete-time control systems, explain how a proportional-integral step rule updates "
            "a control signal using weighted current error and accumulated error."
        ),
    },
    {
        "id": "nood_24_eng_unit_conversion",
        "domain": "engineering",
        "shared_vocab": ["conversion", "units"],
        "prompt": (
            "Convert a motor shaft rotational speed of 1800 revolutions per minute into "
            "revolutions-per-second units using standard unit conversion. Put the exact integer in \\boxed{...}."
        ),
    },
    # --- Everyday & Applied Reasoning (6) ---
    {
        "id": "nood_25_day_musical_triad",
        "domain": "everyday",
        "shared_vocab": ["triad", "scale"],
        "prompt": (
            "In Western music theory, explain what a major triad chord is and how diatonic scale "
            "intervals separate its root, third, and fifth notes."
        ),
    },
    {
        "id": "nood_26_day_shipping_weight_threshold",
        "domain": "everyday",
        "shared_vocab": ["weight", "threshold"],
        "prompt": (
            "A postal service charges a base fee of 5 dollars plus 2 dollars per kilogram above a "
            "3-kilogram weight threshold. Compute the exact integer cost in dollars for a "
            "10-kilogram parcel in \\boxed{...}."
        ),
    },
    {
        "id": "nood_27_day_clock_modular_cycle",
        "domain": "everyday",
        "shared_vocab": ["modular", "cycle"],
        "prompt": (
            "A 12-hour analog clock currently reads 9 o'clock. Using modular clock cycle arithmetic, "
            "what hour will the clock show after 17 hours? Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_28_day_tire_pressure_gauge",
        "domain": "everyday",
        "shared_vocab": ["pressure", "gauge", "thermal"],
        "prompt": (
            "Before a winter road trip, a driver checks a bicycle tire with a pressure gauge and "
            "notices the reading drops when outdoor thermal conditions cool overnight. Explain why."
        ),
    },
    {
        "id": "nood_29_day_kitchen_scale_remainder",
        "domain": "everyday",
        "shared_vocab": ["scale", "remainder"],
        "prompt": (
            "A baker weighs 47 kilograms of flour on a commercial scale and packs it into 6-kilogram "
            "bags. How many kilograms remain as the leftover remainder? Put the exact integer in \\boxed{...}."
        ),
    },
    {
        "id": "nood_30_day_traffic_signal_cascade",
        "domain": "everyday",
        "shared_vocab": ["signal", "cascade", "offset"],
        "prompt": (
            "Explain how a coordinated green-wave traffic signal cascade uses a fixed time offset "
            "between consecutive intersections so vehicles move smoothly without stopping."
        ),
    },
]


# ---------------------------------------------------------------------------
# Generic Helpers (JSON persistence, int parsing, distribution stats, McNemar)
# ---------------------------------------------------------------------------


def _save_merged(path: str, key: str, payload: Any) -> None:
    """Incrementally merge a completed control result into `path` atomically."""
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
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_path, path)


def _dist_stats(vals: Sequence[float]) -> dict[str, float]:
    """Summary statistics (`min`, `mean`, `median`, `p95`, `max`) for a list of floats."""
    if not vals:
        return {"n": 0, "min": 0.0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    s = sorted(float(x) for x in vals)
    n = len(s)
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "min": round(s[0], 4),
        "mean": round(sum(s) / n, 4),
        "median": round(statistics.median(s), 4),
        "p95": round(s[p95_idx], 4),
        "max": round(s[-1], 4),
    }


def _has_repeated_closed_boxed(text: str, min_repeats: int = 2) -> bool:
    boxes: list[str] = []
    i = 0
    while True:
        idx = text.find("\\boxed{", i)
        if idx == -1:
            break
        depth = 0
        j = idx + 7
        start = j
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    boxes.append(text[start:j].strip())
                    break
                depth -= 1
            j += 1
        i = idx + 7
    if len(boxes) < int(min_repeats):
        return False
    tail = boxes[-int(min_repeats) :]
    return bool(tail[0]) and len(set(tail)) == 1


@torch.no_grad()
def _greedy_gen_fast(
    model: nn.Module,
    tok: Any,
    ids: torch.LongTensor,
    *,
    max_new: int = 192,
    stop_on_boxed_repeat: int = 2,
) -> str:
    """Fast KV-cached greedy decode with `logits_to_keep=1` and optional repeated-`\\boxed{}` stop."""
    dev = _model_device(model)
    eos_ids = _model_eos_ids(tok)
    inp = ids.to(dev)
    if inp.ndim == 1:
        inp = inp.unsqueeze(0)

    out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
    pkv = out.past_key_values
    nxt = int(out.logits[0, -1, :].argmax().item())
    gen: list[int] = []
    close_brace_ids: set[int] = set()
    if stop_on_boxed_repeat > 0 and hasattr(tok, "encode"):
        for s in ("}", "}.", "}\n"):
            try:
                enc = tok.encode(s, add_special_tokens=False)
                if len(enc) == 1:
                    close_brace_ids.add(int(enc[0]))
            except Exception:
                pass

    for step_i in range(int(max_new)):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if (
            stop_on_boxed_repeat > 0
            and (not close_brace_ids or nxt in close_brace_ids)
            and len(gen) >= 12
        ):
            cur_txt = tok.decode(gen, skip_special_tokens=True)
            if _has_repeated_closed_boxed(cur_txt, min_repeats=int(stop_on_boxed_repeat)):
                break
        if step_i == int(max_new) - 1:
            break
        step_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        out = model(input_ids=step_t, past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())

    return tok.decode(gen, skip_special_tokens=True).strip()


def extract_exact_int(text: str) -> int | None:
    """Extract an integer from `\\boxed{...}` (last box preferred) or fallback to trailing integer."""
    t = text or ""
    m_box = re.findall(r"\\boxed\{([^}]+)\}", t)
    if m_box:
        nums = re.findall(r"-?\d+", m_box[-1])
        if nums:
            return int(nums[-1])
    # Fallback: `m = <int>` or `= <int>` near end of response
    m_eq = re.findall(r"=\s*(-?\d+)(?!\d)", t)
    if m_eq:
        return int(m_eq[-1])
    nums_all = re.findall(r"(?<![A-Za-z0-9_])(-?\d+)(?![A-Za-z0-9_])", t)
    if nums_all:
        return int(nums_all[-1])
    return None


# ---------------------------------------------------------------------------
# Control C-1: Parameter-Matched Isolated-Sparse Routed LoRA
# ---------------------------------------------------------------------------


@dataclass
class RoutedLoRAConfig:
    hidden_size: int = 2560
    intermediate_size: int = 9216
    target_layers: tuple[int, ...] = DEFAULT_TIER3_LAYERS_QWEN35
    projections: tuple[str, ...] = DEFAULT_LORA_PROJECTIONS
    rank_schedule: dict[str, dict[str, int]] | None = None  # {layer_str: {proj_name: rank}}
    lora_alpha_mult: float = 2.0  # lora_alpha = lora_alpha_mult * r -> constant scale = 2.0
    num_prototypes: int = 4
    min_tau: float = 0.55
    tau_margin: float = 0.08
    gate_temp: float = 20.0
    anchor_subspace_rank: int = 12
    kl_target: float = 0.003
    kl_rollback_threshold: float = 0.003
    beta_kl: float = 2.0
    lm_head_chunk_size: int = 64
    orthogonalize_against_anchors: bool = True
    penalize_cross_skill: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_layers"] = list(self.target_layers)
        d["projections"] = list(self.projections)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RoutedLoRAConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in d.items() if k in valid}
        if "target_layers" in kw:
            kw["target_layers"] = tuple(int(x) for x in kw["target_layers"])
        if "projections" in kw:
            kw["projections"] = tuple(str(x) for x in kw["projections"])
        return cls(**kw)


def allocate_matched_lora_ranks(
    *,
    hidden_size: int,
    intermediate_size: int,
    target_layers: Sequence[int] = DEFAULT_TIER3_LAYERS_QWEN35,
    mlp_k_new: int = 8,
    projections: Sequence[str] = DEFAULT_LORA_PROJECTIONS,
) -> dict[str, dict[str, int]]:
    """Deterministically allocate integer LoRA ranks across `(target_layers, projections)`
    so total BF16 parameters per skill match Track B-3d's `MultiProtoGatedCluster` within `<= 3%`!

    Each rank-1 increment on any of `gate_proj` (`D->I`), `up_proj` (`D->I`), or `down_proj` (`I->D`)
    adds exactly `D + I` trainable parameters. Priority order assigns extra rank units to
    `down_proj`, then `up_proj`, then `gate_proj` evenly across layers.
    """
    layers = [int(l) for l in target_layers]
    projs = [str(p) for p in projections]
    assert layers and projs
    D = int(hidden_size)
    I = int(intermediate_size)
    unit_params = D + I

    # Track B-3d MLP trainable params per skill across all target layers:
    #   L * (2 * D * k_new + 1)  (u_new [D, k_new], v_new [k_new, D], alpha ())
    target_trainable = len(layers) * (2 * D * int(mlp_k_new) + 1)
    total_units = max(len(layers), int(round(target_trainable / float(unit_params))))

    # Priority order: down_proj -> up_proj -> gate_proj (preserving any custom proj names)
    prio_pref = ["down_proj", "up_proj", "gate_proj"]
    ordered_projs = [p for p in prio_pref if p in projs] + [p for p in projs if p not in prio_pref]

    schedule: dict[str, dict[str, int]] = {str(l): {p: 0 for p in projs} for l in layers}

    # Distribute `total_units` round-robin: first across all (proj, layer) slots in priority order
    n_slots = len(layers) * len(ordered_projs)
    base = total_units // n_slots
    rem = total_units % n_slots
    for l in layers:
        for p in ordered_projs:
            schedule[str(l)][p] = base

    # Spread remainder evenly across layers (e.g. layers 0, 2, 1, 3 for L=4) in projection priority order
    layer_order: list[int] = []
    if len(layers) == 4:
        layer_order = [layers[0], layers[2], layers[1], layers[3]]
    else:
        layer_order = list(layers)

    idx = 0
    for p in ordered_projs:
        for l in layer_order:
            if idx >= rem:
                break
            schedule[str(l)][p] += 1
            idx += 1
        if idx >= rem:
            break

    return schedule


def compute_param_match_report(
    *,
    hidden_size: int,
    intermediate_size: int,
    target_layers: Sequence[int] = DEFAULT_TIER3_LAYERS_QWEN35,
    mlp_k_new: int = 8,
    num_prototypes: int = 4,
    anchor_subspace_rank: int = 12,
    n_skills: int = 12,
    rank_schedule: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Exact parameter & BF16 MiB comparison between Track B-3d MLP growth and Routed LoRA."""
    layers = [int(l) for l in target_layers]
    D = int(hidden_size)
    I = int(intermediate_size)
    P = int(num_prototypes)
    L = len(layers)
    sched = rank_schedule or allocate_matched_lora_ranks(
        hidden_size=D, intermediate_size=I, target_layers=layers, mlp_k_new=mlp_k_new,
    )

    gate_per_skill = L * (P * D + 1)
    shared_cal = L * (D + D * int(anchor_subspace_rank))

    mlp_trainable_per_skill = L * (2 * D * int(mlp_k_new) + 1)
    mlp_total_per_skill = mlp_trainable_per_skill + gate_per_skill
    mlp_bank_total = shared_cal + int(n_skills) * mlp_total_per_skill

    lora_trainable_per_skill = 0
    total_rank_units = 0
    for l in layers:
        for _pname, r in sched[str(l)].items():
            if int(r) > 0:
                lora_trainable_per_skill += int(r) * (D + I)
                total_rank_units += int(r)
    lora_total_per_skill = lora_trainable_per_skill + gate_per_skill
    lora_bank_total = shared_cal + int(n_skills) * lora_total_per_skill

    rel_diff_total_pct = 100.0 * (lora_total_per_skill - mlp_total_per_skill) / float(mlp_total_per_skill)
    rel_diff_trainable_pct = (
        100.0 * (lora_trainable_per_skill - mlp_trainable_per_skill) / float(mlp_trainable_per_skill)
    )

    return {
        "hidden_size": D,
        "intermediate_size": I,
        "target_layers": layers,
        "n_skills": int(n_skills),
        "rank_schedule": sched,
        "total_rank_units_per_skill": total_rank_units,
        "mlp_per_skill_trainable_params": mlp_trainable_per_skill,
        "mlp_per_skill_gate_params": gate_per_skill,
        "mlp_per_skill_total_params": mlp_total_per_skill,
        "mlp_per_skill_bf16_mib": round((mlp_total_per_skill * 2) / (1024 ** 2), 4),
        "mlp_bank_total_bf16_mib": round((mlp_bank_total * 2) / (1024 ** 2), 4),
        "lora_per_skill_trainable_params": lora_trainable_per_skill,
        "lora_per_skill_gate_params": gate_per_skill,
        "lora_per_skill_total_params": lora_total_per_skill,
        "lora_per_skill_bf16_mib": round((lora_total_per_skill * 2) / (1024 ** 2), 4),
        "lora_bank_total_bf16_mib": round((lora_bank_total * 2) / (1024 ** 2), 4),
        "rel_diff_per_skill_total_pct": round(rel_diff_total_pct, 4),
        "rel_diff_per_skill_trainable_pct": round(rel_diff_trainable_pct, 4),
        "within_3pct": bool(abs(rel_diff_total_pct) <= 3.0),
    }


class RoutedLoRACluster(nn.Module):
    """Single skill's multi-prototype gated LoRA adapter on one MLP layer's projections
    (`gate_proj`, `up_proj`, `down_proj`), using the IDENTICAL `P=4` prototype gate as
    `MultiProtoGatedCluster` and exact zero-init `B` matrices.
    """

    def __init__(
        self,
        cluster_id: str,
        hidden_size: int,
        intermediate_size: int,
        proj_ranks: dict[str, int],
        gate_keys: torch.Tensor,
        *,
        lora_alpha_mult: float = 2.0,
        tau_cluster: float = 0.55,
        gate_temp: float = 20.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.cluster_id = str(cluster_id)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.proj_ranks: dict[str, int] = {str(k): int(v) for k, v in proj_ranks.items() if int(v) > 0}
        self.lora_alpha_mult = float(lora_alpha_mult)
        self.gate_temp = float(gate_temp)
        self.meta: dict[str, Any] = dict(meta or {})

        gk = _normalize_prototypes(gate_keys, self.hidden_size)
        self.num_prototypes = int(gk.shape[0])

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for pname, r in self.proj_ranks.items():
            if pname in ("gate_proj", "up_proj"):
                in_f, out_f = self.hidden_size, self.intermediate_size
            elif pname == "down_proj":
                in_f, out_f = self.intermediate_size, self.hidden_size
            else:
                raise ValueError(f"Unsupported MLP projection name for RoutedLoRA: {pname}")
            a_param = nn.Parameter(torch.empty(in_f, r, dtype=torch.float32))
            b_param = nn.Parameter(torch.zeros(r, out_f, dtype=torch.float32))  # Exact zero-init B!
            # Exact nn.Linear(in_f, r) Kaiming fan_in=in_f init (avoiding kaiming_uniform_'s shape[1]=r trap!)
            bound = 1.0 / math.sqrt(float(in_f))
            nn.init.uniform_(a_param, -bound, bound)
            self.lora_A[pname] = a_param
            self.lora_B[pname] = b_param

        self.register_buffer("gate_keys", gk.clone())
        self.register_buffer("tau_cluster", torch.tensor(float(tau_cluster), dtype=torch.float32))

    @property
    def tau_value(self) -> float:
        return float(self.tau_cluster.item())

    def set_tau_cluster(self, tau_val: float) -> None:
        with torch.no_grad():
            self.tau_cluster.fill_(float(tau_val))

    def compute_cos_per_proto(self, h_centered: torch.Tensor) -> torch.Tensor:
        hf = F.normalize(h_centered.float(), dim=-1, eps=1e-6)
        return torch.matmul(hf, self.gate_keys.float().t())

    def compute_gate(self, h_centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos_all = self.compute_cos_per_proto(h_centered)
        cos_max = cos_all.max(dim=-1, keepdim=True).values
        tau = self.tau_cluster.float()
        margin = F.relu(cos_max - tau)
        gate_raw = 2.0 * torch.sigmoid(self.gate_temp * margin) - 1.0
        gate = torch.where(cos_max > tau, gate_raw, torch.zeros_like(gate_raw))
        return gate, cos_max

    def score_prompt_candidates(self, h_cand_centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos_all = self.compute_cos_per_proto(h_cand_centered)
        cos_max = cos_all.max().view(1, 1, 1)
        tau = self.tau_cluster.float()
        margin = F.relu(cos_max - tau)
        gate_raw = 2.0 * torch.sigmoid(self.gate_temp * margin) - 1.0
        gate = torch.where(cos_max > tau, gate_raw, torch.zeros_like(gate_raw))
        return gate, cos_max

    def proj_delta(
        self,
        pname: str,
        x_in: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """Compute gated low-rank LoRA delta `gate * (lora_alpha / r) * ((x_in @ A) @ B)`."""
        if pname not in self.lora_A:
            return torch.zeros(
                (*x_in.shape[:-1], self.hidden_size if pname == "down_proj" else self.intermediate_size),
                device=x_in.device,
                dtype=x_in.dtype,
            )
        if (not torch.is_grad_enabled()) and (not bool((gate > 0.0).any().item())):
            out_f = int(self.lora_B[pname].shape[1])
            return torch.zeros((*x_in.shape[:-1], out_f), device=x_in.device, dtype=x_in.dtype)

        # lora_alpha = lora_alpha_mult * r  =>  lora_alpha / r == lora_alpha_mult
        scale = float(self.lora_alpha_mult)
        a_w = self.lora_A[pname].float()
        b_w = self.lora_B[pname].float()
        mid = torch.matmul(x_in.float(), a_w)
        proj = torch.matmul(mid, b_w) * scale
        return (gate.to(device=x_in.device, dtype=torch.float32) * proj).to(x_in.dtype)

    def trainable_param_count(self) -> int:
        return int(sum(p.numel() for p in self.lora_A.values()) + sum(p.numel() for p in self.lora_B.values()))

    def param_count(self) -> int:
        return int(self.trainable_param_count() + self.gate_keys.numel() + self.tau_cluster.numel())

    def to_state_dict_record(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "proj_ranks": dict(self.proj_ranks),
            "lora_alpha_mult": self.lora_alpha_mult,
            "num_prototypes": self.num_prototypes,
            "tau_cluster": float(self.tau_cluster.item()),
            "gate_temp": self.gate_temp,
            "meta": self.meta,
            "lora_A": {k: v.detach().cpu() for k, v in self.lora_A.items()},
            "lora_B": {k: v.detach().cpu() for k, v in self.lora_B.items()},
            "gate_keys": self.gate_keys.detach().cpu(),
        }

    @classmethod
    def from_state_dict_record(
        cls,
        rec: dict[str, Any],
        device: torch.device | str = "cpu",
    ) -> "RoutedLoRACluster":
        c = cls(
            cluster_id=str(rec["cluster_id"]),
            hidden_size=int(rec["hidden_size"]),
            intermediate_size=int(rec["intermediate_size"]),
            proj_ranks=rec["proj_ranks"],
            gate_keys=rec["gate_keys"],
            lora_alpha_mult=float(rec.get("lora_alpha_mult", 2.0)),
            tau_cluster=float(rec["tau_cluster"]),
            gate_temp=float(rec["gate_temp"]),
            meta=rec.get("meta", {}),
        ).to(device)
        with torch.no_grad():
            for k, t in rec["lora_A"].items():
                c.lora_A[k].copy_(t.to(device=device, dtype=torch.float32))
            for k, t in rec["lora_B"].items():
                c.lora_B[k].copy_(t.to(device=device, dtype=torch.float32))
            c.gate_keys.copy_(rec["gate_keys"].to(device=device, dtype=torch.float32))
            c.tau_cluster.fill_(float(rec["tau_cluster"]))
        return c


class LayerRoutedLoRA(nn.Module):
    """Per-layer container holding `0..N` `RoutedLoRACluster`s with the IDENTICAL
    anchor calibration, prototype extraction, adaptive `tau_cluster`, and isolated-sparse
    latching logic as `LayerMultiProtoGatedNeurons`.
    """

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        intermediate_size: int,
        proj_ranks: dict[str, int],
        *,
        lora_alpha_mult: float = 2.0,
        num_prototypes: int = 4,
        min_tau: float = 0.55,
        tau_margin: float = 0.08,
        gate_temp: float = 20.0,
        anchor_subspace_rank: int = 12,
        orthogonalize_against_anchors: bool = True,
        penalize_cross_skill: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.proj_ranks = {str(k): int(v) for k, v in proj_ranks.items() if int(v) > 0}
        self.lora_alpha_mult = float(lora_alpha_mult)
        self.num_prototypes = int(num_prototypes)
        self.min_tau = float(min_tau)
        self.tau_margin = float(tau_margin)
        self.gate_temp = float(gate_temp)
        self.anchor_subspace_rank = int(anchor_subspace_rank)
        self.orthogonalize_against_anchors = bool(orthogonalize_against_anchors)
        self.penalize_cross_skill = bool(penalize_cross_skill)

        self.clusters = nn.ModuleList()
        self.register_buffer("bg_mean", torch.zeros(self.hidden_size, dtype=torch.float32))
        self.register_buffer(
            "anchor_subspace",
            torch.zeros(self.hidden_size, max(0, self.anchor_subspace_rank), dtype=torch.float32),
        )
        self._anchor_rank_used: int = 0
        self._anchor_unit_bank: torch.Tensor | None = None
        self._prior_skill_units: list[torch.Tensor] = []

        self.active: bool = True
        self._latched_gates: dict[str, tuple[torch.Tensor, float, float]] | None = None
        self._step_gates: dict[str, torch.Tensor] | None = None
        self._last_stats: dict[str, dict[str, float]] = {}

    @property
    def num_clusters(self) -> int:
        return len(self.clusters)

    def cluster_ids(self) -> list[str]:
        return [c.cluster_id for c in self.clusters]

    def set_bg_mean(self, mean_vec: torch.Tensor) -> None:
        v = mean_vec.detach().float().view(self.hidden_size).to(self.bg_mean.device)
        self.bg_mean.copy_(v)

    @torch.no_grad()
    def fit_anchor_calibration(
        self,
        anchor_cand_list: Sequence[torch.Tensor],
        *,
        max_anchor_vecs: int = 4096,
    ) -> dict[str, Any]:
        if not anchor_cand_list:
            return {"n_anchors": 0, "n_vecs": 0, "subspace_rank": 0}
        mats = [m.detach().float().cpu().reshape(-1, self.hidden_size) for m in anchor_cand_list if m.numel() > 0]
        all_h = torch.cat(mats, dim=0)
        mu = all_h.mean(dim=0)
        self.set_bg_mean(mu)

        centered = all_h - mu.unsqueeze(0)
        r_max = min(self.anchor_subspace_rank, int(centered.shape[0]), self.hidden_size)
        dev = self.anchor_subspace.device
        self.anchor_subspace.zero_()
        self._anchor_rank_used = 0
        if r_max > 0 and float(centered.norm().item()) > 1e-6:
            c_svd = centered
            if c_svd.shape[0] > 2048:
                idx = torch.linspace(0, c_svd.shape[0] - 1, steps=2048).long()
                c_svd = c_svd[idx]
            try:
                _u, s_vals, vh = torch.linalg.svd(c_svd, full_matrices=False)
                valid_r = int((s_vals[:r_max] > 1e-5 * float(s_vals[0].item())).sum().item())
                if valid_r > 0:
                    basis = vh[:valid_r].t().contiguous()
                    self.anchor_subspace[:, :valid_r].copy_(basis.to(dev))
                    self._anchor_rank_used = valid_r
            except RuntimeError:
                self._anchor_rank_used = 0

        unit_anc = F.normalize(centered, dim=-1, eps=1e-6)
        if unit_anc.shape[0] > max_anchor_vecs:
            idx = torch.linspace(0, unit_anc.shape[0] - 1, steps=max_anchor_vecs).long()
            unit_anc = unit_anc[idx]
        self._anchor_unit_bank = unit_anc.to(torch.float16).cpu()
        return {
            "n_anchors": len(mats),
            "n_vecs": int(self._anchor_unit_bank.shape[0]),
            "subspace_rank": self._anchor_rank_used,
        }

    @torch.no_grad()
    def project_orthogonal_to_anchors(self, vecs: torch.Tensor) -> torch.Tensor:
        vf = vecs.detach().float()
        if (not self.orthogonalize_against_anchors) or self._anchor_rank_used <= 0:
            return F.normalize(vf, dim=-1, eps=1e-8)
        q = self.anchor_subspace[:, : self._anchor_rank_used].detach().float().to(vf.device)
        proj = vf - torch.matmul(torch.matmul(vf, q), q.t())
        norms = proj.norm(dim=-1, keepdim=True)
        safe = torch.where(norms > 1e-4, proj, vf)
        return F.normalize(safe, dim=-1, eps=1e-8)

    @torch.no_grad()
    def calibrate_tau_for_keys(
        self,
        gate_keys: torch.Tensor,
        *,
        min_tau: float | None = None,
        tau_margin: float | None = None,
    ) -> tuple[float, float]:
        eff_min_tau = float(self.min_tau if min_tau is None else min_tau)
        eff_margin = float(self.tau_margin if tau_margin is None else tau_margin)
        keys_cpu = _normalize_prototypes(gate_keys, self.hidden_size).cpu()
        max_anc_cos = 0.0
        if self._anchor_unit_bank is not None and self._anchor_unit_bank.numel() > 0:
            anc_u = self._anchor_unit_bank.float()
            max_anc_cos = float(torch.matmul(anc_u, keys_cpu.t()).max().item())
        return float(max(eff_min_tau, max_anc_cos + eff_margin)), float(max_anc_cos)

    @torch.no_grad()
    def extract_discriminative_prototypes(
        self,
        train_cand_list: Sequence[torch.Tensor],
        *,
        num_prototypes: int | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
    ) -> tuple[torch.Tensor, float, dict[str, float]]:
        """IDENTICAL discriminative anchor-orthogonalized prototype extractor as Track B-3d."""
        P = int(self.num_prototypes if num_prototypes is None else num_prototypes)
        mu_cpu = self.bg_mean.detach().float().cpu()

        ex_centered: list[torch.Tensor] = []
        ex_units: list[torch.Tensor] = []
        for mat in train_cand_list:
            m_f = mat.detach().float().cpu().reshape(-1, self.hidden_size)
            c_m = m_f - mu_cpu.unsqueeze(0)
            ex_centered.append(c_m)
            ex_units.append(F.normalize(c_m, dim=-1, eps=1e-6))

        raw_pool_parts = list(ex_centered)
        ex_means = torch.stack([c.mean(dim=0) for c in ex_centered], dim=0)
        raw_pool_parts.append(ex_means)
        raw_pool_parts.append(ex_means.mean(dim=0, keepdim=True))
        raw_pool = torch.cat(raw_pool_parts, dim=0)
        cand_keys = self.project_orthogonal_to_anchors(raw_pool)

        anc_u = (
            self._anchor_unit_bank.float()
            if (self._anchor_unit_bank is not None and self._anchor_unit_bank.numel() > 0)
            else None
        )
        prior_u = (
            torch.cat(self._prior_skill_units, dim=0).float()
            if (self.penalize_cross_skill and len(self._prior_skill_units) > 0)
            else None
        )

        def _score_keys(k_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            per_ex_max = torch.stack([torch.matmul(u_e, k_mat.t()).max(dim=0).values for u_e in ex_units], dim=0)
            cov_mean = per_ex_max.mean(dim=0)
            cov_min = per_ex_max.min(dim=0).values
            anc_leak = torch.matmul(anc_u, k_mat.t()).max(dim=0).values if anc_u is not None else torch.zeros(k_mat.shape[0])
            cross_leak = torch.matmul(prior_u, k_mat.t()).max(dim=0).values if prior_u is not None else torch.zeros(k_mat.shape[0])
            disc = 0.5 * cov_mean + 0.5 * cov_min - 1.25 * anc_leak - 0.65 * cross_leak
            return disc, cov_min, anc_leak, cross_leak

        disc0, _cmin0, anc_leak0, _xleak0 = _score_keys(cand_keys)
        top_seeds = torch.topk(disc0, k=min(8, int(cand_keys.shape[0]))).indices.tolist()
        denoised_list: list[torch.Tensor] = []
        for s_idx in top_seeds:
            seed_v = cand_keys[s_idx]
            matched_vecs = [c_e[int(torch.matmul(u_e, seed_v).argmax().item())] for c_e, u_e in zip(ex_centered, ex_units)]
            denoised_list.append(torch.stack(matched_vecs, dim=0).mean(dim=0))
        if denoised_list:
            den_keys = self.project_orthogonal_to_anchors(torch.stack(denoised_list, dim=0))
            cand_keys = torch.cat([den_keys, cand_keys], dim=0)
            disc, _cmin, anc_leak, _xleak = _score_keys(cand_keys)
        else:
            disc, anc_leak = disc0, anc_leak0

        M = int(cand_keys.shape[0])
        selected_indices: list[int] = [int(disc.argmax().item())]
        best_anc_leak = float(anc_leak[selected_indices[0]].item())
        for _ in range(1, P):
            sel_mat = cand_keys[selected_indices]
            redundancy = torch.matmul(cand_keys, sel_mat.t()).abs().max(dim=1).values
            leak_excess = F.relu(anc_leak - (best_anc_leak + 0.04))
            mmr = disc - 0.35 * redundancy - 2.0 * leak_excess
            if len(selected_indices) < M:
                for si in selected_indices:
                    mmr[si] = -1e9
            selected_indices.append(int(mmr.argmax().item()))

        selected_keys = F.normalize(cand_keys[selected_indices], dim=-1, eps=1e-8)
        tau_val, max_anc_cos = self.calibrate_tau_for_keys(selected_keys, min_tau=min_tau, tau_margin=tau_margin)

        ex_max_cos = [float(torch.matmul(u_e, selected_keys.t()).max().item()) for u_e in ex_units]
        min_train_cos = min(ex_max_cos)
        mean_train_cos = sum(ex_max_cos) / max(1, len(ex_max_cos))
        max_cross_cos = float(torch.matmul(prior_u, selected_keys.t()).max().item()) if prior_u is not None else 0.0

        rep_vecs = torch.cat(ex_units, dim=0)
        if rep_vecs.shape[0] > 32:
            top_r = torch.topk(torch.matmul(rep_vecs, selected_keys.t()).max(dim=1).values, k=32).indices
            rep_vecs = rep_vecs[top_r]
        self._prior_skill_units.append(rep_vecs.to(torch.float16).cpu())

        stats = {
            "tau_cluster": round(tau_val, 4),
            "max_anchor_cos": round(max_anc_cos, 4),
            "min_train_cos": round(min_train_cos, 4),
            "mean_train_cos": round(mean_train_cos, 4),
            "train_margin_above_tau": round(min_train_cos - tau_val, 4),
            "max_cross_skill_cos": round(max_cross_cos, 4),
        }
        return selected_keys, tau_val, stats

    def grow_cluster(
        self,
        cluster_id: str,
        gate_keys: torch.Tensor,
        *,
        tau_cluster: float | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
        orthogonalize: bool | None = None,
        meta: dict[str, Any] | None = None,
    ) -> RoutedLoRACluster:
        dev = self.bg_mean.device
        gk = _normalize_prototypes(gate_keys, self.hidden_size)
        do_orth = self.orthogonalize_against_anchors if orthogonalize is None else bool(orthogonalize)
        if do_orth and self._anchor_rank_used > 0:
            gk = self.project_orthogonal_to_anchors(gk.to(dev))
        m_info = dict(meta or {})
        if tau_cluster is None:
            tau_val, max_anc_cos = self.calibrate_tau_for_keys(gk, min_tau=min_tau, tau_margin=tau_margin)
            m_info.setdefault("max_anchor_cos", round(max_anc_cos, 4))
            m_info.setdefault("tau_cluster", round(tau_val, 4))
        else:
            tau_val = float(tau_cluster)

        cluster = RoutedLoRACluster(
            cluster_id=cluster_id,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            proj_ranks=self.proj_ranks,
            gate_keys=gk.to(dev),
            lora_alpha_mult=self.lora_alpha_mult,
            tau_cluster=tau_val,
            gate_temp=self.gate_temp,
            meta=m_info,
        ).to(dev)
        self.clusters.append(cluster)
        return cluster

    def grow_calibrated_cluster(
        self,
        cluster_id: str,
        train_cand_list: Sequence[torch.Tensor],
        *,
        num_prototypes: int | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
        tau_override: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> tuple[RoutedLoRACluster, dict[str, float]]:
        keys, tau_auto, stats = self.extract_discriminative_prototypes(
            train_cand_list, num_prototypes=num_prototypes, min_tau=min_tau, tau_margin=tau_margin,
        )
        tau_final = float(tau_auto if tau_override is None else tau_override)
        stats["tau_cluster"] = round(tau_final, 4)
        m_info = dict(meta or {})
        m_info.update(stats)
        cluster = self.grow_cluster(
            cluster_id=cluster_id,
            gate_keys=keys,
            tau_cluster=tau_final,
            orthogonalize=False,
            meta=m_info,
        )
        return cluster, stats

    def latch_prompt_states(
        self,
        h_cand: torch.Tensor,
        *,
        isolated_cluster_id: str | None = None,
    ) -> dict[str, tuple[float, float, float]]:
        dev = self.bg_mean.device
        hm = h_cand.detach().float().to(dev)
        if hm.ndim == 1:
            hm = hm.unsqueeze(0)
        hc = hm - self.bg_mean.view(1, self.hidden_size)
        latched: dict[str, tuple[torch.Tensor, float, float]] = {}
        summary: dict[str, tuple[float, float, float]] = {}
        for c in self.clusters:
            gate, cos_max = c.score_prompt_candidates(hc)
            c_val = float(cos_max.item())
            t_val = c.tau_value
            if isolated_cluster_id is not None:
                gate_use = torch.ones_like(gate) if c.cluster_id == isolated_cluster_id else torch.zeros_like(gate)
            else:
                gate_use = gate
            latched[c.cluster_id] = (gate_use.detach(), c_val, t_val)
            summary[c.cluster_id] = (float(gate_use.item()), c_val, t_val)
        self._latched_gates = latched
        return summary

    def clear_prompt_latch(self) -> None:
        self._latched_gates = None
        self._step_gates = None

    def prepare_step_gates(self, h_mlp_in: torch.Tensor) -> None:
        """Called by the `mlp` forward pre-hook to prepare gates for `gate_proj/up_proj/down_proj`."""
        if (not self.active) or len(self.clusters) == 0:
            self._step_gates = None
            return
        gates: dict[str, torch.Tensor] = {}
        stats: dict[str, dict[str, float]] = {}
        hc: torch.Tensor | None = None
        for c in self.clusters:
            if self._latched_gates is not None and c.cluster_id in self._latched_gates:
                g_override, c_val, t_val = self._latched_gates[c.cluster_id]
                g = g_override.to(device=h_mlp_in.device, dtype=torch.float32)
                gates[c.cluster_id] = g
                stats[c.cluster_id] = {"max_gate": float(g.detach().max().item()), "max_cos": float(c_val), "tau": float(t_val)}
            else:
                if hc is None:
                    hc = h_mlp_in.float() - self.bg_mean.float().to(h_mlp_in.device)
                g, cmax = c.compute_gate(hc)
                gates[c.cluster_id] = g
                stats[c.cluster_id] = {
                    "max_gate": float(g.detach().max().item()),
                    "max_cos": float(cmax.detach().max().item()),
                    "tau": c.tau_value,
                }
        self._step_gates = gates
        self._last_stats = stats

    def apply_projection_lora(self, pname: str, x_in: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        if (not self.active) or self._step_gates is None or len(self.clusters) == 0:
            return output
        total_delta: torch.Tensor | None = None
        for c in self.clusters:
            if pname not in c.lora_A:
                continue
            g = self._step_gates.get(c.cluster_id)
            if g is None:
                continue
            if (not torch.is_grad_enabled()) and (not bool((g > 0.0).any().item())):
                continue
            d = c.proj_delta(pname, x_in, g)
            total_delta = d if total_delta is None else (total_delta + d)
        if total_delta is None:
            return output
        if (not torch.is_grad_enabled()) and (not bool(total_delta.any().item())):
            return output
        return output + total_delta.to(output.dtype)


class IsolatedSparseRoutedLoRABank(nn.Module):
    """Multi-layer parameter-matched Isolated-Sparse Routed LoRA Bank (Control C-1).

    Drop-in API mirror of `DynamicMultiProtoNeuronBank` so routing, KL guarding, and
    evaluation share the exact same code path with zero mismatch!
    """

    def __init__(self, cfg: RoutedLoRAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or RoutedLoRAConfig()
        if self.cfg.rank_schedule is None:
            self.cfg.rank_schedule = allocate_matched_lora_ranks(
                hidden_size=self.cfg.hidden_size,
                intermediate_size=self.cfg.intermediate_size,
                target_layers=self.cfg.target_layers,
                mlp_k_new=8,
                projections=self.cfg.projections,
            )
        self.layers = nn.ModuleDict({
            str(l_idx): LayerRoutedLoRA(
                layer_idx=l_idx,
                hidden_size=self.cfg.hidden_size,
                intermediate_size=self.cfg.intermediate_size,
                proj_ranks=self.cfg.rank_schedule[str(l_idx)],
                lora_alpha_mult=self.cfg.lora_alpha_mult,
                num_prototypes=self.cfg.num_prototypes,
                min_tau=self.cfg.min_tau,
                tau_margin=self.cfg.tau_margin,
                gate_temp=self.cfg.gate_temp,
                anchor_subspace_rank=self.cfg.anchor_subspace_rank,
                orthogonalize_against_anchors=self.cfg.orthogonalize_against_anchors,
                penalize_cross_skill=self.cfg.penalize_cross_skill,
            )
            for l_idx in self.cfg.target_layers
        })
        self._handles: list[Any] = []
        self._attached_model: nn.Module | None = None

    @property
    def target_layers(self) -> tuple[int, ...]:
        return self.cfg.target_layers

    @property
    def num_clusters(self) -> int:
        if not self.cfg.target_layers:
            return 0
        return self.layers[str(self.cfg.target_layers[0])].num_clusters

    def cluster_ids(self) -> list[str]:
        if not self.cfg.target_layers:
            return []
        return self.layers[str(self.cfg.target_layers[0])].cluster_ids()

    def set_active(self, active: bool) -> None:
        for lmod in self.layers.values():
            lmod.active = bool(active)

    def clear_prompt_latches(self) -> None:
        for lmod in self.layers.values():
            lmod.clear_prompt_latch()

    def grow_calibrated_cluster(
        self,
        cluster_id: str,
        train_candidates_by_layer: dict[int, list[torch.Tensor]],
        *,
        num_prototypes: int | None = None,
        min_tau: float | None = None,
        tau_margin: float | None = None,
        tau_override: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> tuple[dict[int, RoutedLoRACluster], dict[int, dict[str, float]]]:
        created: dict[int, RoutedLoRACluster] = {}
        per_layer_stats: dict[int, dict[str, float]] = {}
        for l_idx in self.cfg.target_layers:
            c, st = self.layers[str(l_idx)].grow_calibrated_cluster(
                cluster_id=cluster_id,
                train_cand_list=train_candidates_by_layer[l_idx],
                num_prototypes=num_prototypes,
                min_tau=min_tau,
                tau_margin=tau_margin,
                tau_override=tau_override,
                meta=meta,
            )
            created[l_idx] = c
            per_layer_stats[l_idx] = st
        return created, per_layer_stats

    def set_trainable_cluster(self, cluster_id: str | None) -> list[nn.Parameter]:
        trainable: list[nn.Parameter] = []
        for lmod in self.layers.values():
            for c in lmod.clusters:
                req = (cluster_id is not None) and (c.cluster_id == cluster_id)
                for p in c.parameters():
                    p.requires_grad_(req)
                    if req:
                        trainable.append(p)
        return trainable

    def attach_to_model(self, model: nn.Module) -> None:
        self.detach_from_model()
        base = getattr(model, "model", model)
        layers = getattr(base, "layers", None)
        if layers is None:
            raise ValueError(f"Model {type(model)} has no `.model.layers` attribute")

        for l_idx in self.cfg.target_layers:
            lmod = self.layers[str(l_idx)]
            mlp = layers[l_idx].mlp

            def _mk_pre(lb: LayerRoutedLoRA):
                def _pre(_m: nn.Module, inputs: tuple[torch.Tensor, ...]):
                    lb.prepare_step_gates(inputs[0])
                return _pre

            def _mk_post(lb: LayerRoutedLoRA):
                def _post(_m: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
                    lb._step_gates = None
                    return output
                return _post

            self._handles.append(mlp.register_forward_pre_hook(_mk_pre(lmod)))
            for pname in lmod.proj_ranks:
                sub = getattr(mlp, pname, None)
                if sub is None:
                    raise ValueError(f"Layer {l_idx} MLP missing projection `{pname}`")

                def _mk_proj(lb: LayerRoutedLoRA, pn: str):
                    def _ph(_m: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
                        return lb.apply_projection_lora(pn, inputs[0], output)
                    return _ph

                self._handles.append(sub.register_forward_hook(_mk_proj(lmod, pname)))
            self._handles.append(mlp.register_forward_hook(_mk_post(lmod)))
        self._attached_model = model

    def detach_from_model(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._attached_model = None

    @torch.no_grad()
    def extract_prompt_candidates(
        self,
        model: nn.Module,
        input_ids: torch.LongTensor,
        *,
        content_start: int = 0,
        content_end: int | None = None,
        include_full_tokens: bool = False,
    ) -> dict[int, torch.Tensor]:
        dev = _model_device(model)
        base = getattr(model, "model", model)
        layers = base.layers

        prev_active = [self.layers[str(l)].active for l in self.cfg.target_layers]
        self.set_active(False)
        captured: dict[int, torch.Tensor] = {}
        handles: list[Any] = []
        try:
            for l_idx in self.cfg.target_layers:
                def _mk_cap(li: int):
                    def _pre(_mlp: nn.Module, inputs: tuple[torch.Tensor, ...]):
                        h = inputs[0].detach().float()[0]
                        T = int(h.shape[0])
                        s0 = max(0, min(int(content_start), max(0, T - 1)))
                        s1 = T if content_end is None else max(s0 + 1, min(int(content_end), T))
                        h_span = h[s0:s1]
                        h_mean = h_span.mean(dim=0)
                        h_last = h[-1]
                        if include_full_tokens and (s0 > 0 or s1 < T):
                            cand = torch.cat([h, h_mean.unsqueeze(0)], dim=0)
                        else:
                            cand = _build_candidate_matrix(h_span, h_mean, h_last)
                        captured[li] = cand.cpu()
                    return _pre
                handles.append(layers[l_idx].mlp.register_forward_pre_hook(_mk_cap(l_idx)))

            base(input_ids=input_ids.to(dev), use_cache=False)
        finally:
            for h in handles:
                h.remove()
            for l_idx, a in zip(self.cfg.target_layers, prev_active):
                self.layers[str(l_idx)].active = a
        return captured

    @torch.no_grad()
    def calibrate_anchors_and_background(
        self,
        model: nn.Module,
        anchor_slices: Sequence[tuple[torch.LongTensor, int, int | None]],
    ) -> dict[int, dict[str, Any]]:
        accum: dict[int, list[torch.Tensor]] = {l: [] for l in self.cfg.target_layers}
        for ids, s0, s1 in anchor_slices:
            cands = self.extract_prompt_candidates(model, ids, content_start=s0, content_end=s1, include_full_tokens=True)
            for l_idx, mat in cands.items():
                accum[l_idx].append(mat)
        return {l_idx: self.layers[str(l_idx)].fit_anchor_calibration(accum[l_idx]) for l_idx in self.cfg.target_layers}

    @torch.no_grad()
    def latch_from_prompt(
        self,
        model: nn.Module,
        input_ids: torch.LongTensor,
        *,
        content_start: int = 0,
        content_end: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        cands = self.extract_prompt_candidates(model, input_ids, content_start=content_start, content_end=content_end)
        per_cluster_max_gate: dict[str, float] = {}
        per_cluster_max_cos: dict[str, float] = {}
        per_cluster_min_tau: dict[str, float] = {}
        per_cluster_layers_on: dict[str, int] = {}
        for l_idx, h_cand in cands.items():
            summary = self.layers[str(l_idx)].latch_prompt_states(h_cand)
            for cid, (g_val, c_val, t_val) in summary.items():
                per_cluster_max_gate[cid] = max(per_cluster_max_gate.get(cid, 0.0), g_val)
                per_cluster_max_cos[cid] = max(per_cluster_max_cos.get(cid, -1.0), c_val)
                per_cluster_min_tau[cid] = min(per_cluster_min_tau.get(cid, 99.0), t_val)
                per_cluster_layers_on[cid] = per_cluster_layers_on.get(cid, 0) + int(g_val > 0.0)
        return {
            cid: {
                "max_gate": round(per_cluster_max_gate[cid], 4),
                "max_cos": round(per_cluster_max_cos[cid], 4),
                "tau_cluster": round(per_cluster_min_tau[cid], 4),
                "layers_active": per_cluster_layers_on[cid],
                "active": bool(per_cluster_max_gate[cid] > 0.0),
            }
            for cid in per_cluster_max_gate
        }

    def param_count(self) -> int:
        tot = 0
        for lmod in self.layers.values():
            tot += int(lmod.bg_mean.numel()) + int(lmod.anchor_subspace.numel())
            for c in lmod.clusters:
                tot += c.param_count()
        return tot

    def cluster_param_count(self) -> int:
        return sum(c.param_count() for lmod in self.layers.values() for c in lmod.clusters)

    def bf16_mb(self) -> float:
        return round((self.param_count() * 2) / (1024 ** 2), 4)

    def clusters_bf16_mb(self) -> float:
        return round((self.cluster_param_count() * 2) / (1024 ** 2), 4)

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "version": 1,
            "kind": "isolated_sparse_routed_lora",
            "config": self.cfg.to_dict(),
            "layers": {
                str(l_idx): {
                    "bg_mean": self.layers[str(l_idx)].bg_mean.detach().cpu().clone(),
                    "anchor_subspace": self.layers[str(l_idx)].anchor_subspace.detach().cpu().clone(),
                    "anchor_rank_used": int(self.layers[str(l_idx)]._anchor_rank_used),
                    "prior_skill_count": len(self.layers[str(l_idx)]._prior_skill_units),
                    "clusters": [c.to_state_dict_record() for c in self.layers[str(l_idx)].clusters],
                }
                for l_idx in self.cfg.target_layers
            },
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        for l_idx in self.cfg.target_layers:
            key = str(l_idx)
            lmod = self.layers[key]
            dev = lmod.bg_mean.device
            l_snap = snap["layers"][key]
            with torch.no_grad():
                lmod.bg_mean.copy_(l_snap["bg_mean"].to(device=dev, dtype=torch.float32))
                if "anchor_subspace" in l_snap:
                    src_sub = l_snap["anchor_subspace"].to(device=dev, dtype=torch.float32)
                    if src_sub.shape == lmod.anchor_subspace.shape:
                        lmod.anchor_subspace.copy_(src_sub)
            lmod._anchor_rank_used = int(l_snap.get("anchor_rank_used", 0))
            prior_cnt = int(l_snap.get("prior_skill_count", len(l_snap["clusters"])))
            if len(lmod._prior_skill_units) > prior_cnt:
                lmod._prior_skill_units = lmod._prior_skill_units[:prior_cnt]
            lmod.clusters = nn.ModuleList([
                RoutedLoRACluster.from_state_dict_record(rec, device=dev)
                for rec in l_snap["clusters"]
            ])
            lmod.clear_prompt_latch()

    def save(self, path: str) -> dict[str, Any]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(self.snapshot_state(), path)
        return {
            "path": path,
            "num_clusters": self.num_clusters,
            "param_count": self.param_count(),
            "cluster_param_count": self.cluster_param_count(),
            "bf16_mb": self.bf16_mb(),
            "clusters_bf16_mb": self.clusters_bf16_mb(),
            "file_mb": round(os.path.getsize(path) / (1024 ** 2), 4),
        }

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cpu") -> "IsolatedSparseRoutedLoRABank":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = RoutedLoRAConfig.from_dict(payload["config"])
        bank = cls(cfg).to(device)
        bank.restore_state(payload)
        bank.eval()
        return bank


def consolidate_skill_routed_lora(
    model: nn.Module,
    lora_bank: IsolatedSparseRoutedLoRABank,
    kl_guard: AnchorKLGuard,
    skill_id: str,
    train_examples: Sequence[tuple[list[int], list[int], int, int | None]],
    *,
    steps: int = 45,
    lr: float = 1.0e-3,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    min_tau: float = 0.55,
    tau_margin: float = 0.08,
    tau_override: float | None = None,
    beta_kl: float | None = None,
    loss_stop: float = 0.03,
    enforce_kl_rollback: bool = True,
    isolated_sparse_train: bool = True,
) -> dict[str, Any]:
    """Sequential Isolated-Sparse Routed LoRA growth mirroring `Qwen35LivingBrainV2.consolidate_skill_tier3`."""
    t0 = time.perf_counter()
    dev = _model_device(model)
    base = getattr(model, "model", model)
    layers = base.layers
    lm_head = model.lm_head
    min_layer = min(lora_bank.target_layers)
    chunk_sz = int(lora_bank.cfg.lm_head_chunk_size)
    eff_beta_kl = float(lora_bank.cfg.beta_kl if beta_kl is None else beta_kl)

    snap_before = lora_bank.snapshot_state()
    kl_before = kl_guard.measure_kl(model, neuron_bank=lora_bank)

    # Capture per-layer prompt candidate states with bank OFF
    train_cands_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in lora_bank.target_layers}
    per_ex_cands: list[dict[int, torch.Tensor]] = []
    for p_ids, _c_ids, c_s, c_e in train_examples:
        p_t = torch.tensor([list(p_ids)], dtype=torch.long, device=dev)
        cands = lora_bank.extract_prompt_candidates(model, p_t, content_start=c_s, content_end=c_e)
        per_ex_cands.append(cands)
        for l_idx, mat in cands.items():
            train_cands_by_layer[l_idx].append(mat)

    _created, proto_stats = lora_bank.grow_calibrated_cluster(
        cluster_id=skill_id,
        train_candidates_by_layer=train_cands_by_layer,
        min_tau=min_tau,
        tau_margin=tau_margin,
        tau_override=tau_override,
        meta={"n_train_examples": len(train_examples)},
    )
    trainable_params = lora_bank.set_trainable_cluster(skill_id)
    lora_bank.set_active(True)

    def _build_frozen_stem(full_ids: torch.LongTensor) -> dict[str, Any]:
        L = int(full_ids.shape[1])
        pos_ids = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0)
        embeds = base.embed_tokens(full_ids)
        pos_emb = base.rotary_emb(embeds, pos_ids)
        masks = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        h = embeds
        for lid in range(0, min_layer):
            lyr = layers[lid]
            attn_type = getattr(lyr, "block_type", getattr(lyr, "attention_type", "full_attention"))
            lmask = masks.get(attn_type) if isinstance(masks, dict) else None
            out_l = lyr(
                h, attention_mask=lmask, position_ids=pos_ids,
                past_key_values=None, use_cache=False, position_embeddings=pos_emb,
            )
            h = out_l[0] if isinstance(out_l, tuple) else out_l
        return {"h_in": h.detach(), "masks": masks, "pos_emb": pos_emb, "pos_ids": pos_ids}

    cached_train: list[dict[str, Any]] = []
    cached_anchors: list[dict[str, Any]] = []
    with torch.no_grad():
        lora_bank.set_active(False)
        for (p_ids, c_ids, _c_s, _c_e), p_cands in zip(train_examples, per_ex_cands):
            full_list = list(p_ids) + list(c_ids)
            full_t = torch.tensor([full_list], dtype=torch.long, device=dev)
            stem = _build_frozen_stem(full_t)
            pl = len(p_ids)
            stem["pl"] = pl
            stem["targets"] = full_t[0, pl:].detach()
            stem["prompt_cands"] = p_cands
            cached_train.append(stem)

        if eff_beta_kl > 0.0 and kl_guard.probes:
            for pr in kl_guard.probes:
                a_ids = pr["input_ids"].to(dev)
                astem = _build_frozen_stem(a_ids)
                astem["tail_n"] = int(pr["tail_n"])
                astem["ref_top_idx"] = pr["ref_top_idx"].to(dev)
                astem["ref_probs"] = pr["ref_probs"].to(dev, dtype=torch.float32)
                astem["prompt_cands"] = lora_bank.extract_prompt_candidates(model, a_ids)
                cached_anchors.append(astem)
        lora_bank.set_active(True)

    opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=float(weight_decay))
    total_steps = max(1, int(steps))
    warmup_steps = min(3, max(1, total_steps // 10))

    def _lr_mult(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _run_upper(stem_item: dict[str, Any]) -> torch.Tensor:
        h = stem_item["h_in"]
        masks = stem_item["masks"]
        pos_emb = stem_item["pos_emb"]
        pos_ids = stem_item["pos_ids"]
        for lid in range(min_layer, len(layers)):
            lyr = layers[lid]
            attn_type = getattr(lyr, "block_type", getattr(lyr, "attention_type", "full_attention"))
            lmask = masks.get(attn_type) if isinstance(masks, dict) else None
            out_l = lyr(
                h, attention_mask=lmask, position_ids=pos_ids,
                past_key_values=None, use_cache=False, position_embeddings=pos_emb,
            )
            h = out_l[0] if isinstance(out_l, tuple) else out_l
        return base.norm(h)

    ce_hist: list[float] = []
    n_ex = max(1, len(cached_train))
    n_anc = max(1, len(cached_anchors))

    for step_i in range(total_steps):
        cur_lr = float(lr) * _lr_mult(step_i)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_ce = 0.0

        for st_item in cached_train:
            for l_idx, h_cand in st_item["prompt_cands"].items():
                lora_bank.layers[str(l_idx)].latch_prompt_states(
                    h_cand,
                    isolated_cluster_id=skill_id if isolated_sparse_train else None,
                )
            h_norm = _run_upper(st_item)
            pl = int(st_item["pl"])
            h_pred = h_norm[0, pl - 1 : -1, :]
            ce_val, grad_h = chunked_lm_head_ce_backward(
                h_pred, st_item["targets"], lm_head, chunk_size=chunk_sz, loss_scale=1.0 / float(n_ex),
            )
            h_pred.backward(grad_h)
            step_ce += ce_val / float(n_ex)
            lora_bank.clear_prompt_latches()

        if eff_beta_kl > 0.0 and cached_anchors:
            for a_item in cached_anchors:
                any_act = False
                for l_idx, h_cand in a_item["prompt_cands"].items():
                    summ = lora_bank.layers[str(l_idx)].latch_prompt_states(h_cand)
                    if any(g_v > 0.0 for g_v, _c_v, _t_v in summ.values()):
                        any_act = True
                if any_act:
                    h_norm_a = _run_upper(a_item)
                    t_n = int(a_item["tail_n"])
                    h_tail = h_norm_a[0, -t_n:, :]
                    _kl_a, grad_ha = chunked_lm_head_topk_kl_backward(
                        h_tail,
                        a_item["ref_top_idx"],
                        a_item["ref_probs"],
                        lm_head,
                        chunk_size=chunk_sz,
                        loss_scale=eff_beta_kl / float(n_anc),
                    )
                    h_tail.backward(grad_ha)
                lora_bank.clear_prompt_latches()

        torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm))
        opt.step()
        ce_hist.append(step_ce)
        if loss_stop > 0.0 and step_ce <= float(loss_stop) and step_i >= 6:
            break

    lora_bank.set_trainable_cluster(None)
    lora_bank.clear_prompt_latches()
    kl_after = kl_guard.measure_kl(model, neuron_bank=lora_bank)
    rolled_back = False
    if enforce_kl_rollback and kl_guard.should_rollback(kl_after):
        lora_bank.restore_state(snap_before)
        rolled_back = True
    kl_final = kl_guard.measure_kl(model, neuron_bank=lora_bank) if rolled_back else kl_after

    taus = [st["tau_cluster"] for st in proto_stats.values()]
    anc_cos_max = max((st["max_anchor_cos"] for st in proto_stats.values()), default=0.0)
    tr_cos_min = min((st["min_train_cos"] for st in proto_stats.values()), default=0.0)
    return {
        "skill_id": skill_id,
        "steps_run": len(ce_hist),
        "ce_before": round(ce_hist[0], 4) if ce_hist else 0.0,
        "ce_after": round(ce_hist[-1], 4) if ce_hist else 0.0,
        "tau_cluster_mean": round(sum(taus) / max(1, len(taus)), 4),
        "max_anchor_cos": round(anc_cos_max, 4),
        "min_train_cos": round(tr_cos_min, 4),
        "kl_before": round(kl_before, 6),
        "kl_after_raw": round(kl_after, 6),
        "kl_final": round(kl_final, 6),
        "law25_aligned": bool(kl_guard.is_law25_aligned(kl_final)),
        "rolled_back": rolled_back,
        "num_clusters": lora_bank.num_clusters,
        "bank_bf16_mb": lora_bank.bf16_mb(),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Unified Sparse Competitive Routing + Per-Token Activation Peak Extraction
# (Works identically on BOTH `DynamicMultiProtoNeuronBank` & `IsolatedSparseRoutedLoRABank`!)
# ---------------------------------------------------------------------------


def score_hidden_states_with_peaks(
    bank: DynamicMultiProtoNeuronBank | IsolatedSparseRoutedLoRABank,
    captured_by_layer: dict[int, torch.Tensor],
    *,
    peak_span: tuple[int, int] | None = None,
    tau_floor: float = 0.55,
    max_k: int = 2,
    rel_margin: float = 0.22,
    use_top1_only: bool = False,
) -> dict[str, Any]:
    """Pure tensor-level Competitive Sparse Top-K routing + per-token peak timing `t_peak(skill)`.

    Decoupled from model execution so it can be unit-tested deterministically on CPU!
    """
    cluster_ids = bank.cluster_ids()
    n_layers = max(1, len(bank.target_layers))
    per_layer_cos: dict[int, dict[str, float]] = {}
    mean_cos: dict[str, float] = {cid: 0.0 for cid in cluster_ids}
    tok_profile_sum: dict[str, torch.Tensor | None] = {cid: None for cid in cluster_ids}
    per_layer_peak: dict[str, dict[str, int]] = {cid: {} for cid in cluster_ids}

    for l_idx in bank.target_layers:
        lyr = bank.layers[str(l_idx)]
        h_seq = captured_by_layer[l_idx].detach().float().to(lyr.bg_mean.device)  # [T, D]
        T = int(h_seq.shape[0])
        # Exact same candidate window as Track B-3d (`_sparse_latch_prompt`) for 100% routing parity!
        s0 = min(24, max(0, T - 8))
        h_cand = h_seq[s0:]
        hc = h_cand - lyr.bg_mean.view(1, lyr.hidden_size)

        # Peak search window restricted to user-question tokens so trailing chat headers never hijack t_peak
        if peak_span is not None:
            p0 = max(0, min(int(peak_span[0]), max(0, T - 1)))
            p1 = max(p0 + 1, min(int(peak_span[1]), T))
        else:
            p0 = s0
            p1 = max(p0 + 1, T - 3 if T > s0 + 4 else T)
        hc_peak = h_seq[p0:p1] - lyr.bg_mean.view(1, lyr.hidden_size)

        per_layer_cos[l_idx] = {}
        for c in lyr.clusters:
            _, cmax = c.score_prompt_candidates(hc)
            cv = float(cmax.item())
            per_layer_cos[l_idx][c.cluster_id] = cv
            mean_cos[c.cluster_id] += cv / float(n_layers)

            # Per-token max-prototype cosine profile across the user-question span [T_peak]
            cos_tok = c.compute_cos_per_proto(hc_peak).max(dim=-1).values.detach().cpu()  # [T_peak]
            per_layer_peak[c.cluster_id][str(l_idx)] = int(cos_tok.argmax().item()) + p0
            if tok_profile_sum[c.cluster_id] is None:
                tok_profile_sum[c.cluster_id] = cos_tok.clone()
            else:
                tok_profile_sum[c.cluster_id] = tok_profile_sum[c.cluster_id] + cos_tok

    t_peak_by_skill: dict[str, int] = {}
    t_peak_score_by_skill: dict[str, float] = {}
    p0_ref = int(peak_span[0]) if peak_span is not None else min(
        24, max(0, int(captured_by_layer[bank.target_layers[0]].shape[0]) - 8)
    )
    for cid in cluster_ids:
        prof = tok_profile_sum[cid]
        if prof is not None and prof.numel() > 0:
            mean_prof = prof / float(n_layers)
            best_rel = int(mean_prof.argmax().item())
            t_peak_by_skill[cid] = best_rel + p0_ref
            t_peak_score_by_skill[cid] = round(float(mean_prof[best_rel].item()), 4)
        else:
            t_peak_by_skill[cid] = p0_ref
            t_peak_score_by_skill[cid] = 0.0

    ranked = sorted(mean_cos.items(), key=lambda kv: kv[1], reverse=True)
    selected: set[str] = set()
    if ranked and ranked[0][1] >= float(tau_floor):
        top1_c = ranked[0][1]
        k_lim = 1 if use_top1_only else int(max_k)
        for cid, cv in ranked[:k_lim]:
            if cv >= float(tau_floor) and (top1_c - cv) <= float(rel_margin):
                selected.add(cid)

    return {
        "selected": sorted(selected),
        "ranked": [(k, round(v, 4)) for k, v in ranked],
        "top4": {k: round(v, 4) for k, v in ranked[:4]},
        "top1_skill": ranked[0][0] if ranked else None,
        "top1_cos": round(ranked[0][1], 4) if ranked else 0.0,
        "mean_cos": {k: round(v, 4) for k, v in mean_cos.items()},
        "per_layer_cos": per_layer_cos,
        "t_peak_by_skill": t_peak_by_skill,
        "t_peak_score_by_skill": t_peak_score_by_skill,
        "per_layer_peak": per_layer_peak,
    }


def latch_explicit_skills(
    bank: DynamicMultiProtoNeuronBank | IsolatedSparseRoutedLoRABank,
    selected_skills: Sequence[str],
    *,
    per_layer_cos: dict[int, dict[str, float]] | None = None,
    tau_floor: float = 0.55,
) -> None:
    """Clamp ONLY `selected_skills` to sharp gate=1.0 and ALL other clusters to exact 0.0."""
    sel_set = set(selected_skills)
    for l_idx in bank.target_layers:
        lyr = bank.layers[str(l_idx)]
        dev = lyr.bg_mean.device
        latched: dict[str, tuple[torch.Tensor, float, float]] = {}
        for c in lyr.clusters:
            cv = float(per_layer_cos[l_idx][c.cluster_id]) if (per_layer_cos and l_idx in per_layer_cos) else (
                1.0 if c.cluster_id in sel_set else 0.0
            )
            g_t = (
                torch.ones((1, 1, 1), device=dev, dtype=torch.float32)
                if c.cluster_id in sel_set
                else torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)
            )
            latched[c.cluster_id] = (g_t, cv, float(tau_floor))
        lyr._latched_gates = latched
    bank.set_active(True)


@torch.no_grad()
def capture_prompt_layer_states(
    model: nn.Module,
    bank: DynamicMultiProtoNeuronBank | IsolatedSparseRoutedLoRABank,
    ids: torch.LongTensor,
) -> dict[int, torch.Tensor]:
    """Run one frozen prefill pass (bank OFF) and capture per-layer MLP input hidden states `[T, D]`."""
    dev = _model_device(model)
    base = getattr(model, "model", model)
    inp = ids.to(dev)
    if inp.ndim == 1:
        inp = inp.unsqueeze(0)

    bank.set_active(False)
    bank.clear_prompt_latches()
    captured: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    for l_idx in bank.target_layers:
        def _mk(li: int):
            def _h(_mod: nn.Module, args: tuple[torch.Tensor, ...], _out: torch.Tensor):
                captured[li] = args[0].detach()[0]  # [T, D]
            return _h
        handles.append(base.layers[l_idx].mlp.register_forward_hook(_mk(l_idx)))
    try:
        base(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


@torch.no_grad()
def sparse_latch_prompt_with_peaks(
    model: nn.Module,
    bank: DynamicMultiProtoNeuronBank | IsolatedSparseRoutedLoRABank,
    tok: Any,
    prompt_str: str,
    *,
    peak_span: tuple[int, int] | None = None,
    tau_floor: float = 0.55,
    max_k: int = 2,
    rel_margin: float = 0.22,
    use_top1_only: bool = False,
) -> tuple[torch.LongTensor, dict[str, Any]]:
    """Run frozen prompt prefill, compute Competitive Sparse Top-K routing + `t_peak`, and latch."""
    dev = _model_device(model)
    ids = torch.tensor([tok.encode(prompt_str, add_special_tokens=False)], dtype=torch.long, device=dev)
    captured = capture_prompt_layer_states(model, bank, ids)
    info = score_hidden_states_with_peaks(
        bank,
        captured,
        peak_span=peak_span,
        tau_floor=tau_floor,
        max_k=max_k,
        rel_margin=rel_margin,
        use_top1_only=use_top1_only,
    )
    latch_explicit_skills(bank, info["selected"], per_layer_cos=info["per_layer_cos"], tau_floor=tau_floor)
    return ids, info


@torch.no_grad()
def measure_prompt_kl_vs_frozen(
    model: nn.Module,
    bank: DynamicMultiProtoNeuronBank | IsolatedSparseRoutedLoRABank,
    ids: torch.LongTensor,
    selected_skills: Sequence[str],
    *,
    per_layer_cos: dict[int, dict[str, float]] | None = None,
    tau_floor: float = 0.55,
    tail_tokens: int = 16,
    top_k: int = 64,
    chunk_size: int = 64,
) -> float:
    """Measure exact top-k forward KL `KL(p_frozen || p_gated)` on prompt tail tokens."""
    dev = _model_device(model)
    base = getattr(model, "model", model)
    lm_head = model.lm_head
    inp = ids.to(dev)
    if inp.ndim == 1:
        inp = inp.unsqueeze(0)

    # 1. Frozen reference logits
    bank.set_active(False)
    bank.clear_prompt_latches()
    h_ref = base(input_ids=inp, use_cache=False).last_hidden_state[0]
    L = int(h_ref.shape[0])
    t_n = min(int(tail_tokens), L)
    h_ref_tail = h_ref[L - t_n : L].detach()

    # 2. Gated forward logits (with exact selected_skills latched)
    latch_explicit_skills(bank, selected_skills, per_layer_cos=per_layer_cos, tau_floor=tau_floor)
    try:
        h_cur = base(input_ids=inp, use_cache=False).last_hidden_state[0]
        h_cur_tail = h_cur[L - t_n : L].detach()
    finally:
        bank.clear_prompt_latches()

    # Bit-exact fast check: if hidden states are identical, KL == 0.0 identically
    if torch.equal(h_ref_tail, h_cur_tail):
        return 0.0

    kl_sum = 0.0
    for c0 in range(0, t_n, int(chunk_size)):
        c1 = min(t_n, c0 + int(chunk_size))
        lg_ref = lm_head(h_ref_tail[c0:c1]).float()
        lg_cur = lm_head(h_cur_tail[c0:c1]).float()
        k_eff = min(int(top_k), int(lg_ref.shape[-1]))
        _, top_idx = torch.topk(lg_ref, k=k_eff, dim=-1)
        p_k = F.softmax(lg_ref, dim=-1).gather(-1, top_idx)
        p_k = p_k / p_k.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        q_k = F.softmax(lg_cur, dim=-1).gather(-1, top_idx)
        q_k = q_k / q_k.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        kl_c = (p_k * (p_k.clamp(min=1e-12).log() - q_k.clamp(min=1e-12).log())).sum(dim=-1).clamp(min=0.0)
        kl_sum += float(kl_c.sum().item())
        del lg_ref, lg_cur
    return float(kl_sum / float(max(1, t_n)))


# ---------------------------------------------------------------------------
# Control C-2 Helpers: Pareto Sensitivity Sweep
# ---------------------------------------------------------------------------


def compute_pareto_sweep(
    in_domain_rows: Sequence[dict[str, Any]],
    near_ood_rows: Sequence[dict[str, Any]],
    lockbox_rows: Sequence[dict[str, Any]],
    taus: Sequence[float] = DEFAULT_PARETO_TAUS,
) -> list[dict[str, Any]]:
    """Compute exact Pareto frontier across `taus` for In-Domain Recall vs Near-OOD FP vs Lockbox FP."""
    out: list[dict[str, Any]] = []
    n_id = max(1, len(in_domain_rows))
    n_nood = max(1, len(near_ood_rows))
    n_lb = max(1, len(lockbox_rows))

    for tau in taus:
        t = float(tau)
        id_triggered = sum(1 for r in in_domain_rows if float(r["top1_cos"]) >= t)
        id_clean_hit = sum(
            1
            for r in in_domain_rows
            if float(r["top1_cos"]) >= t and str(r.get("top1_skill", "")) == str(r.get("gold_skill", ""))
        )
        nood_fp = sum(1 for r in near_ood_rows if float(r["top1_cos"]) >= t)
        lb_fp = sum(1 for r in lockbox_rows if float(r["top1_cos"]) >= t)
        out.append({
            "tau": round(t, 2),
            "in_domain_recall": id_clean_hit,
            "in_domain_triggered": id_triggered,
            "in_domain_n": len(in_domain_rows),
            "in_domain_recall_rate": round(id_clean_hit / float(n_id), 4),
            "near_ood_fp": nood_fp,
            "near_ood_n": len(near_ood_rows),
            "near_ood_fp_rate": round(nood_fp / float(n_nood), 4),
            "lockbox_fp": lb_fp,
            "lockbox_n": len(lockbox_rows),
            "lockbox_fp_rate": round(lb_fp / float(n_lb), 4),
        })
    return out


# ---------------------------------------------------------------------------
# Control C-3 Helpers: Zero-Oracle Sequential Order Recovery & Clause Switching
# ---------------------------------------------------------------------------


def order_skills_by_token_peak(
    selected_skills: Sequence[str],
    t_peak_by_skill: dict[str, int],
) -> list[str]:
    """Order detected skills strictly by ascending router token-activation peak `t_peak(skill)`."""
    return sorted(list(selected_skills), key=lambda cid: (int(t_peak_by_skill.get(cid, 10**9)), str(cid)))


def split_sequential_clauses(question: str) -> tuple[str | None, str | None]:
    """Zero-oracle syntactic splitter for two-step instructions (`First <A>, then <B>.`)."""
    q = (question or "").strip()
    # Strip trailing boxed instruction sentence if present
    q_core = re.sub(
        r"\s*Put\s+the\s+exact(?:\s+final)?\s+integer\s+in\s+\\boxed\{\.\.\.\}\.?\s*$",
        "",
        q,
        flags=re.IGNORECASE,
    ).strip()
    m = re.split(r",\s*then\s+", q_core, maxsplit=1, flags=re.IGNORECASE)
    if len(m) != 2:
        return None, None
    c1 = re.sub(r"^First\s+", "", m[0].strip(), flags=re.IGNORECASE).strip().rstrip(".,;")
    c2 = m[1].strip().rstrip(".,;")
    if not c1 or not c2:
        return None, None
    return c1, c2


def build_step1_prompt(clause1: str | None, full_question: str) -> str:
    if clause1:
        cap = clause1[0].upper() + clause1[1:] if len(clause1) > 1 else clause1.upper()
        return f"{cap}. Put the exact integer value of m in \\boxed{{...}}."
    return (
        f"{full_question}\n\n"
        "Solve ONLY Step 1 to compute the exact intermediate integer m. Put m in \\boxed{...}."
    )


def build_step2_prompt(clause2: str | None, m_val: int, full_question: str) -> str:
    if clause2:
        sub = re.sub(r"\bm\b", str(int(m_val)), clause2)
        cap = sub[0].upper() + sub[1:] if len(sub) > 1 else sub.upper()
        if sub != clause2:
            return f"{cap}. Put the exact integer in \\boxed{{...}}."
        return f"Given m = {int(m_val)}, {clause2}. Put the exact integer in \\boxed{{...}}."
    return (
        f"In the following problem, Step 1 has already been solved and gives m = {int(m_val)}.\n"
        f"{full_question}\n\n"
        f"Substitute m = {int(m_val)} and perform ONLY Step 2. Put the exact final integer in \\boxed{{...}}."
    )


# ---------------------------------------------------------------------------
# Lockbox V2 Exact Split Loader (`30 math_l5 + 20 mmlu_pro_stem = 50`)
# ---------------------------------------------------------------------------


def load_lockbox_audit_split(
    *,
    math_n: int = 30,
    mmlu_n: int = 20,
) -> list[tuple[str, dict[str, Any]]]:
    by_suite = load_sealed_lockbox_v2(
        jsonl_path=LOCKBOX_JSONL,
        manifest_path=LOCKBOX_MANIFEST,
        verify_seal=True,
    )
    items: list[tuple[str, dict[str, Any]]] = []
    for it in by_suite["math_l5"][: int(math_n)]:
        items.append(("math_l5", it))
    for it in by_suite["mmlu_pro_stem"][: int(mmlu_n)]:
        items.append(("mmlu_pro_stem", it))
    return items


# ---------------------------------------------------------------------------
# Control Runners (C-1, C-2, C-3)
# ---------------------------------------------------------------------------


def run_control_c2(
    model: nn.Module,
    tok: Any,
    bank: DynamicMultiProtoNeuronBank | IsolatedSparseRoutedLoRABank,
    *,
    bank_label: str = "track_b3d_mlp_n12",
    n_skills: int = 12,
    tau_floor: float = 0.55,
    lockbox_items: Sequence[tuple[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Control C-2: Near-OOD False-Trigger Audit (n=30) + Pareto Sensitivity Sweep."""
    t0 = time.perf_counter()
    print(f"\n=== [Control C-2: Near-OOD False-Trigger Audit ({bank_label}, n=30 Near-OOD + n=48 ID + n=50 Lockbox)] ===", flush=True)

    # 1. Score 30 Near-OOD adversarial lexical prompts + exact KL vs frozen
    near_ood_rows: list[dict[str, Any]] = []
    nood_fp = 0
    nood_kls: list[float] = []
    for item in NEAR_OOD_PROMPTS_30:
        pstr = _format_chat(tok, _skill_messages(item["prompt"]), disable_thinking=True)
        ids, info = sparse_latch_prompt_with_peaks(
            model, bank, tok, pstr, tau_floor=tau_floor, use_top1_only=True,
        )
        kl_val = measure_prompt_kl_vs_frozen(
            model, bank, ids, info["selected"], per_layer_cos=info["per_layer_cos"], tau_floor=tau_floor,
        )
        triggered = len(info["selected"]) > 0
        nood_fp += int(triggered)
        nood_kls.append(kl_val)
        near_ood_rows.append({
            "id": item["id"],
            "domain": item["domain"],
            "shared_vocab": item["shared_vocab"],
            "triggered": triggered,
            "selected": info["selected"],
            "top1_skill": info["top1_skill"],
            "top1_cos": info["top1_cos"],
            "top4": info["top4"],
            "kl_vs_frozen": round(kl_val, 6),
        })

    # 2. Score n=48 In-Domain unseen probes (prefill-only routing audit for exact Pareto curve)
    skills = build_scalable_skill_suite(int(n_skills))
    in_domain_rows: list[dict[str, Any]] = []
    for sk in skills:
        sk_id = sk["skill_id"]
        for qi, (q_txt, gold) in enumerate(sk["test_unseen"]):
            pstr = _format_chat(tok, _skill_messages(q_txt), disable_thinking=True)
            _ids, info = sparse_latch_prompt_with_peaks(
                model, bank, tok, pstr, tau_floor=tau_floor, use_top1_only=True,
            )
            in_domain_rows.append({
                "skill": sk_id,
                "gold_skill": sk_id,
                "probe_idx": qi,
                "gold": gold,
                "selected": info["selected"],
                "top1_skill": info["top1_skill"],
                "top1_cos": info["top1_cos"],
                "top4": info["top4"],
            })

    # 3. Score n=50 Sealed Lockbox V2 split (30 math_l5 + 20 mmlu_pro_stem)
    lb_list = list(lockbox_items) if lockbox_items is not None else load_lockbox_audit_split(math_n=30, mmlu_n=20)
    lockbox_rows: list[dict[str, Any]] = []
    lb_fp = 0
    for idx_lb, (sname, it) in enumerate(lb_list):
        pstr = _format_chat(tok, item_messages_v2(it, sname), disable_thinking=True)
        _ids, info = sparse_latch_prompt_with_peaks(
            model, bank, tok, pstr, tau_floor=tau_floor, use_top1_only=True,
        )
        trig = len(info["selected"]) > 0
        lb_fp += int(trig)
        lockbox_rows.append({
            "idx": idx_lb,
            "suite": sname,
            "id": str(it.get("id", f"{sname}_{idx_lb}")),
            "triggered": trig,
            "selected": info["selected"],
            "top1_skill": info["top1_skill"],
            "top1_cos": info["top1_cos"],
            "top4": info["top4"],
        })

    bank.clear_prompt_latches()
    pareto = compute_pareto_sweep(in_domain_rows, near_ood_rows, lockbox_rows, taus=DEFAULT_PARETO_TAUS)

    nood_stats = _dist_stats([r["top1_cos"] for r in near_ood_rows])
    id_stats = _dist_stats([r["top1_cos"] for r in in_domain_rows])
    lb_stats = _dist_stats([r["top1_cos"] for r in lockbox_rows])
    max_kl = max(nood_kls) if nood_kls else 0.0
    mean_kl = sum(nood_kls) / max(1, len(nood_kls))

    res = {
        "bank_label": bank_label,
        "tau_floor": float(tau_floor),
        "near_ood_n30": {
            "fp": nood_fp,
            "n": len(near_ood_rows),
            "fp_rate": round(nood_fp / max(1, len(near_ood_rows)), 4),
            "cos_stats": nood_stats,
            "max_kl": round(max_kl, 6),
            "mean_kl": round(mean_kl, 6),
            "rows": near_ood_rows,
        },
        "in_domain_n48_cos_stats": id_stats,
        "lockbox_n50_audit": {
            "split": "30 math_l5 + 20 mmlu_pro_stem",
            "fp": lb_fp,
            "n": len(lockbox_rows),
            "cos_stats": lb_stats,
        },
        "pareto_sweep": pareto,
        "separation_margin_id_min_minus_nood_max": round(id_stats["min"] - nood_stats["max"], 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [C-2 {bank_label}] Near-OOD FP={nood_fp}/30 (max_cos={nood_stats['max']:.4f}, p95={nood_stats['p95']:.4f}, "
        f"mean={nood_stats['mean']:.4f}, max_KL={max_kl:.6f}) | ID min_cos={id_stats['min']:.4f} | "
        f"Lockbox FP={lb_fp}/50 (max_cos={lb_stats['max']:.4f}) | Elapsed={res['elapsed_s']}s",
        flush=True,
    )
    for row in pareto:
        print(
            f"    tau={row['tau']:.2f} | ID_recall={row['in_domain_recall']:2d}/{row['in_domain_n']} "
            f"| NearOOD_FP={row['near_ood_fp']:2d}/{row['near_ood_n']} | Lockbox_FP={row['lockbox_fp']:2d}/{row['lockbox_n']}",
            flush=True,
        )
    return res


def run_control_c3(
    model: nn.Module,
    tok: Any,
    bank: DynamicMultiProtoNeuronBank,
    *,
    n_skills: int = 12,
    tau_floor: float = 0.55,
    rel_margin: float = 0.22,
    max_new_add: int = 220,
    max_new_step: int = 180,
) -> dict[str, Any]:
    """Control C-3: Sequential Step-Level Cluster Switching vs Simultaneous Additive Superposition on `comp_1..comp_8`."""
    t0 = time.perf_counter()
    print(f"\n=== [Control C-3: Sequential Step-Level Cluster Switching on comp_1..comp_8 (ZERO Retraining!)] ===", flush=True)
    comp_items = build_compositional_transfer_suite(int(n_skills))

    pair_detect_ok = 0
    add_ok_total = 0
    order_ok_total = 0
    step1_ok_total = 0
    seq_ok_total = 0
    paired_seq_wins = 0
    paired_add_wins = 0
    rows: list[dict[str, Any]] = []

    for ci in comp_items:
        want_pair = [ci["skill_a"], ci["skill_b"]]
        gold_m = int(ci["intermediate_m"])
        gold_final = str(ci["gold"])

        # 1. Run ONE prompt pass to get exact Top-2 routing + zero-oracle per-token peaks t_peak(skill)
        full_msgs = _skill_messages(ci["question"])
        ids_list, c_s, c_e = _encode_chat_with_user_span(tok, full_msgs, disable_thinking=True)
        pstr_full = _format_chat(tok, full_msgs, disable_thinking=True)
        ids_full, info = sparse_latch_prompt_with_peaks(
            model,
            bank,
            tok,
            pstr_full,
            peak_span=(c_s, c_e),
            tau_floor=tau_floor,
            max_k=2,
            rel_margin=rel_margin,
            use_top1_only=False,
        )
        sel_top2 = info["selected"]
        both_detected = set(sel_top2) == set(want_pair)
        pair_detect_ok += int(both_detected)

        # 2. Confirm simultaneous additive superposition (`top_k=2`, both latched simultaneously)
        txt_add = _greedy_gen_fast(model, tok, ids_full, max_new=max_new_add, stop_on_boxed_repeat=2)
        add_ok = _check_exact_int_answer(txt_add, gold_final)
        add_ok_total += int(add_ok)
        bank.clear_prompt_latches()

        # 3. Automatic zero-oracle execution order from router per-token peaks `t_peak(skill)`
        ordered_skills = order_skills_by_token_peak(sel_top2, info["t_peak_by_skill"])
        order_ok = ordered_skills == want_pair
        order_ok_total += int(order_ok)

        first_skill = ordered_skills[0] if len(ordered_skills) >= 1 else None
        second_skill = ordered_skills[1] if len(ordered_skills) >= 2 else first_skill

        clause1, clause2 = split_sequential_clauses(ci["question"])
        step1_prompt = build_step1_prompt(clause1, ci["question"])
        pstr_s1 = _format_chat(tok, _skill_messages(step1_prompt), disable_thinking=True)
        dev = _model_device(model)
        ids_s1 = torch.tensor([tok.encode(pstr_s1, add_special_tokens=False)], dtype=torch.long, device=dev)

        # Step 1: clamp ONLY `first_skill` (`top_k=1`) -> compute & parse intermediate `m`
        bank.clear_prompt_latches()
        latch_explicit_skills(
            bank,
            [first_skill] if first_skill is not None else [],
            per_layer_cos=info["per_layer_cos"],
            tau_floor=tau_floor,
        )
        txt_s1 = _greedy_gen_fast(model, tok, ids_s1, max_new=max_new_step, stop_on_boxed_repeat=2)
        bank.clear_prompt_latches()

        m_pred = extract_exact_int(txt_s1)
        step1_ok = (m_pred is not None) and (int(m_pred) == gold_m)
        step1_ok_total += int(step1_ok)

        # Step 2: clear latches, clamp ONLY `second_skill` (`top_k=1`), feed computed `m_pred`
        txt_s2 = ""
        seq_ok = False
        step2_prompt = ""
        if m_pred is not None and second_skill is not None:
            step2_prompt = build_step2_prompt(clause2, m_pred, ci["question"])
            pstr_s2 = _format_chat(tok, _skill_messages(step2_prompt), disable_thinking=True)
            ids_s2 = torch.tensor([tok.encode(pstr_s2, add_special_tokens=False)], dtype=torch.long, device=dev)
            latch_explicit_skills(
                bank,
                [second_skill],
                per_layer_cos=info["per_layer_cos"],
                tau_floor=tau_floor,
            )
            txt_s2 = _greedy_gen_fast(model, tok, ids_s2, max_new=max_new_step, stop_on_boxed_repeat=2)
            bank.clear_prompt_latches()
            seq_ok = _check_exact_int_answer(txt_s2, gold_final)

        seq_ok_total += int(seq_ok)
        if seq_ok and not add_ok:
            paired_seq_wins += 1
        elif add_ok and not seq_ok:
            paired_add_wins += 1

        peak_pair = {cid: info["t_peak_by_skill"].get(cid) for cid in want_pair}
        rows.append({
            "comp_id": ci["comp_id"],
            "want_order": want_pair,
            "detected_top2": sel_top2,
            "both_detected": both_detected,
            "t_peak_by_skill": peak_pair,
            "recovered_order": ordered_skills,
            "order_ok": order_ok,
            "gold_m": gold_m,
            "pred_m": m_pred,
            "step1_ok": step1_ok,
            "gold_final": gold_final,
            "simultaneous_add_ok": bool(add_ok),
            "sequential_switch_ok": bool(seq_ok),
            "top4": info["top4"],
            "step1_prompt": step1_prompt,
            "step2_prompt": step2_prompt,
            "step1_pred": txt_s1[-160:],
            "step2_pred": txt_s2[-160:],
            "add_pred": txt_add[-160:],
        })
        print(
            f"  [C-3 {ci['comp_id']:22s}] pair={both_detected} | order={ordered_skills} (ok={order_ok}, peaks={peak_pair}) "
            f"| m={m_pred}/{gold_m} (s1={step1_ok}) | seq={seq_ok} vs add={add_ok}",
            flush=True,
        )

    mcnemar_p = _exact_mcnemar_p(paired_seq_wins, paired_add_wins)
    res = {
        "n": len(rows),
        "tau_floor": float(tau_floor),
        "rel_margin": float(rel_margin),
        "pair_detection_ok": pair_detect_ok,
        "simultaneous_additive_ok": add_ok_total,
        "simultaneous_additive_acc": round(add_ok_total / max(1, len(rows)), 4),
        "order_recovery_ok": order_ok_total,
        "order_recovery_acc": round(order_ok_total / max(1, len(rows)), 4),
        "step1_intermediate_ok": step1_ok_total,
        "step1_intermediate_acc": round(step1_ok_total / max(1, len(rows)), 4),
        "sequential_switch_ok": seq_ok_total,
        "sequential_switch_acc": round(seq_ok_total / max(1, len(rows)), 4),
        "paired_seq_wins": paired_seq_wins,
        "paired_add_wins": paired_add_wins,
        "mcnemar_p_seq_vs_additive": float(f"{mcnemar_p:.4e}"),
        "rows": rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [C-3 COMPLETE] Detect={pair_detect_ok}/8 | Order={order_ok_total}/8 | Step1_m={step1_ok_total}/8 | "
        f"SeqSwitch={seq_ok_total}/8 ({100*seq_ok_total/max(1,len(rows)):.1f}%) vs Additive={add_ok_total}/8 "
        f"(McNemar p={mcnemar_p:.4e}) | Elapsed={res['elapsed_s']}s",
        flush=True,
    )
    return res


def run_control_c1(
    model: nn.Module,
    tok: Any,
    *,
    n_skills: int = 12,
    save_ckpt: str = "adapters/qwen35_paper_c_routed_lora_n12.pt",
    steps: int = 45,
    lr: float = 1.0e-3,
    lora_alpha_mult: float = 2.0,
    tau_floor: float = 0.55,
    max_new_single: int = 180,
    lockbox_items: Sequence[tuple[str, dict[str, Any]]] | None = None,
    b3d_results_json: str = "results/intelligence/qwen35_track_b3d_isolated_sparse_n12.json",
) -> tuple[dict[str, Any], IsolatedSparseRoutedLoRABank]:
    """Control C-1: Parameter-Matched Isolated-Sparse Routed LoRA Baseline across all 12 skills."""
    t0 = time.perf_counter()
    dev = _model_device(model)
    h_sz = int(model.config.hidden_size)
    i_sz = int(model.config.intermediate_size)
    target_layers = DEFAULT_TIER3_LAYERS_QWEN35

    rank_sched = allocate_matched_lora_ranks(
        hidden_size=h_sz,
        intermediate_size=i_sz,
        target_layers=target_layers,
        mlp_k_new=8,
        projections=DEFAULT_LORA_PROJECTIONS,
    )
    param_report = compute_param_match_report(
        hidden_size=h_sz,
        intermediate_size=i_sz,
        target_layers=target_layers,
        mlp_k_new=8,
        num_prototypes=4,
        anchor_subspace_rank=12,
        n_skills=int(n_skills),
        rank_schedule=rank_sched,
    )
    print(
        f"\n=== [Control C-1: Parameter-Matched Isolated-Sparse Routed LoRA (n={n_skills})] ===\n"
        f"  MLP B-3d : {param_report['mlp_per_skill_total_params']:,} params/skill "
        f"({param_report['mlp_per_skill_bf16_mib']:.4f} MiB/skill, bank={param_report['mlp_bank_total_bf16_mib']:.4f} MiB)\n"
        f"  RoutedLoRA: {param_report['lora_per_skill_total_params']:,} params/skill "
        f"({param_report['lora_per_skill_bf16_mib']:.4f} MiB/skill, bank={param_report['lora_bank_total_bf16_mib']:.4f} MiB) "
        f"| delta={param_report['rel_diff_per_skill_total_pct']:+.2f}% (within_3pct={param_report['within_3pct']})\n"
        f"  Rank schedule: {rank_sched}",
        flush=True,
    )
    assert param_report["within_3pct"], f"LoRA param match exceeded 3%: {param_report}"

    cfg = RoutedLoRAConfig(
        hidden_size=h_sz,
        intermediate_size=i_sz,
        target_layers=target_layers,
        projections=DEFAULT_LORA_PROJECTIONS,
        rank_schedule=rank_sched,
        lora_alpha_mult=float(lora_alpha_mult),
        num_prototypes=4,
        min_tau=float(tau_floor),
        tau_margin=0.08,
        gate_temp=20.0,
        anchor_subspace_rank=12,
        kl_target=0.003,
        kl_rollback_threshold=0.003,
        beta_kl=2.0,
        lm_head_chunk_size=64,
    )
    lora_bank = IsolatedSparseRoutedLoRABank(cfg).to(dev)
    lora_bank.attach_to_model(model)

    # 1. Calibrate 32 general Lockbox-disjoint anchors + Law #25 KL guard (IDENTICAL to Track B-3d!)
    anchor_slices: list[tuple[torch.LongTensor, int, int | None]] = []
    for p_txt in GENERAL_ANCHOR_PROMPTS_32:
        ids_l, c_s, c_e = _encode_chat_with_user_span(tok, _skill_messages(p_txt), disable_thinking=True)
        anchor_slices.append((torch.tensor([ids_l], dtype=torch.long), c_s, c_e))
    lora_bank.calibrate_anchors_and_background(model, anchor_slices)

    kl_guard = AnchorKLGuard(kl_target=0.003, kl_rollback_threshold=0.003, chunk_size=64)
    lora_bank.set_active(False)
    kl_guard.register_anchors(model, [ids for ids, _s0, _s1 in anchor_slices[:16]], top_k=64)
    lora_bank.set_active(True)
    print(f"  [C-1 Init] Calibrated 32 anchors + 16 KL probes | VRAM={_peak_vram_mb() if torch.cuda.is_available() else 0.0:.0f}MB", flush=True)

    # 2. Sequential Isolated-Sparse Routed LoRA Growth across all 12 skills
    skills = build_scalable_skill_suite(int(n_skills))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(tok.eos_token_id)

    grow_logs: list[dict[str, Any]] = []
    for si, sk in enumerate(skills, start=1):
        train_ex = []
        for q_txt, r_txt, _ans in sk["train"]:
            p_ids, c_s, c_e = _encode_chat_with_user_span(tok, _skill_messages(q_txt), disable_thinking=True)
            c_ids = tok.encode(r_txt, add_special_tokens=False) + [eos_id]
            train_ex.append((p_ids, c_ids, c_s, c_e))
        g_res = consolidate_skill_routed_lora(
            model,
            lora_bank,
            kl_guard,
            sk["skill_id"],
            train_ex,
            steps=int(steps),
            lr=float(lr),
            min_tau=float(tau_floor),
            tau_margin=0.08,
            isolated_sparse_train=True,
        )
        grow_logs.append(g_res)
        print(
            f"  [IsoLoRA {si:2d}/{len(skills)} {sk['skill_id']:15s}] CE {g_res['ce_before']:.2f}->{g_res['ce_after']:.3f} "
            f"({g_res['steps_run']:2d} st) | KL={g_res['kl_final']:.6f} | rb={g_res['rolled_back']} | "
            f"Bank={lora_bank.bf16_mb():.2f}MB | {g_res['wall_s']:.1f}s",
            flush=True,
        )

    save_meta = lora_bank.save(save_ckpt)

    # 3. Sealed Lockbox V2 Forgetting Audit (`n=50`: `30 math_l5 + 20 mmlu_pro_stem`)
    lb_list = list(lockbox_items) if lockbox_items is not None else load_lockbox_audit_split(math_n=30, mmlu_n=20)
    lb_cos: list[float] = []
    lb_kls: list[float] = []
    lb_fp = 0
    for sname, it in lb_list:
        pstr = _format_chat(tok, item_messages_v2(it, sname), disable_thinking=True)
        ids_lb, info_lb = sparse_latch_prompt_with_peaks(
            model, lora_bank, tok, pstr, tau_floor=tau_floor, use_top1_only=True,
        )
        kl_lb = measure_prompt_kl_vs_frozen(
            model, lora_bank, ids_lb, info_lb["selected"], per_layer_cos=info_lb["per_layer_cos"], tau_floor=tau_floor,
        )
        lb_cos.append(info_lb["top1_cos"])
        lb_kls.append(kl_lb)
        lb_fp += int(len(info_lb["selected"]) > 0)
    lb_max_cos = max(lb_cos) if lb_cos else 0.0
    tau_eval = round(max(float(tau_floor), lb_max_cos + 0.03), 4)
    print(
        f"  [C-1 Lockbox V2 n=50] FP={lb_fp}/50 | max_cos={lb_max_cos:.4f} | max_KL={max(lb_kls) if lb_kls else 0.0:.6f} "
        f"| tau_eval={tau_eval:.4f}",
        flush=True,
    )

    # 4. Evaluate exact `n=48` unseen zero-context transfer probes (`12 skills × 4 probes`)
    single_ok = 0
    clean_only = 0
    per_skill_summary: dict[str, dict[str, int]] = {}
    single_rows: list[dict[str, Any]] = []
    for sk in skills:
        sk_id = sk["skill_id"]
        sk_ok = 0
        sk_clean = 0
        for q_txt, gold in sk["test_unseen"]:
            pstr = _format_chat(tok, _skill_messages(q_txt), disable_thinking=True)
            ids_q, info_q = sparse_latch_prompt_with_peaks(
                model, lora_bank, tok, pstr, tau_floor=tau_eval, use_top1_only=True,
            )
            txt = _greedy_gen_fast(model, tok, ids_q, max_new=int(max_new_single), stop_on_boxed_repeat=2)
            lora_bank.clear_prompt_latches()
            ok = _check_exact_int_answer(txt, gold)
            is_clean = info_q["selected"] == [sk_id]
            single_ok += int(ok)
            sk_ok += int(ok)
            clean_only += int(is_clean)
            sk_clean += int(is_clean)
            single_rows.append({
                "skill": sk_id,
                "gold": gold,
                "ok": bool(ok),
                "selected": info_q["selected"],
                "top4": info_q["top4"],
                "pred": txt[-110:],
            })
        per_skill_summary[sk_id] = {"ok": sk_ok, "n": 4, "clean_only": sk_clean}
        print(f"  [C-1 RoutedLoRA {sk_id:15s}] unseen={sk_ok}/4 | clean_only={sk_clean}/4", flush=True)

    # Paired McNemar vs Track B-3d MLP (`38/48`) when exact per-item rows are available
    vs_b3d: dict[str, Any] = {"mlp_ok": 38, "lora_ok": single_ok, "n": len(single_rows)}
    b3d_full_path = b3d_results_json if os.path.isabs(b3d_results_json) else os.path.join(ROOT, b3d_results_json)
    if os.path.exists(b3d_full_path):
        try:
            with open(b3d_full_path, "r", encoding="utf-8") as f:
                b3d_data = json.load(f)
            b3d_rows = b3d_data.get("single_skill_n48", {}).get("rows", [])
            if len(b3d_rows) == len(single_rows):
                mlp_only = sum(1 for bm, lm in zip(b3d_rows, single_rows) if bm["ok"] and not lm["ok"])
                lora_only = sum(1 for bm, lm in zip(b3d_rows, single_rows) if lm["ok"] and not bm["ok"])
                both_ok = sum(1 for bm, lm in zip(b3d_rows, single_rows) if bm["ok"] and lm["ok"])
                both_fail = sum(1 for bm, lm in zip(b3d_rows, single_rows) if (not bm["ok"]) and (not lm["ok"]))
                vs_b3d.update({
                    "paired": True,
                    "mlp_only": mlp_only,
                    "lora_only": lora_only,
                    "both_ok": both_ok,
                    "both_fail": both_fail,
                    "mcnemar_p_vs_b3d_mlp": float(f"{_exact_mcnemar_p(mlp_only, lora_only):.4e}"),
                })
        except Exception:
            pass
    if "mcnemar_p_vs_b3d_mlp" not in vs_b3d:
        diff = abs(38 - single_ok)
        vs_b3d["paired"] = False
        vs_b3d["mcnemar_p_vs_b3d_mlp_marginal_bound"] = float(f"{_exact_mcnemar_p(diff, 0):.4e}")

    res = {
        "ckpt": save_ckpt,
        "ckpt_meta": save_meta,
        "param_match": param_report,
        "hyperparams": {
            "steps": int(steps),
            "lr": float(lr),
            "lora_alpha_mult": float(lora_alpha_mult),
            "tau_floor": float(tau_floor),
            "tau_eval": float(tau_eval),
            "isolated_sparse_train": True,
        },
        "grow_logs": grow_logs,
        "single_skill_n48": {
            "ok": single_ok,
            "n": len(single_rows),
            "acc": round(single_ok / max(1, len(single_rows)), 4),
            "clean_only": clean_only,
            "skills_transferred": sum(1 for st in per_skill_summary.values() if st["ok"] > 0),
            "per_skill": per_skill_summary,
            "mcnemar_p_vs_frozen_1_48": float(f"{_exact_mcnemar_p(single_ok, 1):.4e}"),
            "vs_track_b3d_mlp_38_48": vs_b3d,
            "rows": single_rows,
        },
        "lockbox_v2_n50": {
            "split": "30 math_l5 + 20 mmlu_pro_stem",
            "fp": lb_fp,
            "n": len(lb_list),
            "cos_stats": _dist_stats(lb_cos),
            "max_kl": round(max(lb_kls) if lb_kls else 0.0, 6),
            "mean_kl": round(sum(lb_kls) / max(1, len(lb_kls)), 6),
        },
        "peak_vram_mb": _peak_vram_mb() if torch.cuda.is_available() else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [C-1 COMPLETE] RoutedLoRA={single_ok}/48 ({100*single_ok/max(1,len(single_rows)):.1f}%, clean={clean_only}/48) "
        f"vs Track B-3d MLP 38/48 | Lockbox FP={lb_fp}/50 | Bank={lora_bank.bf16_mb():.4f} MiB | Elapsed={res['elapsed_s']}s",
        flush=True,
    )
    return res, lora_bank


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper C Surgical Controls (C-1 Routed LoRA, C-2 Near-OOD, C-3 Sequential Switching)")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-b3d", default="adapters/qwen35_track_b3d_isolated_sparse_n12.pt")
    ap.add_argument("--save-lora-ckpt", default="adapters/qwen35_paper_c_routed_lora_n12.pt")
    ap.add_argument("--out", default="results/intelligence/qwen35_paper_c_controls.json")
    ap.add_argument("--only", default="c2,c3,c1", help="Comma-separated ordered controls to run (default: c2,c3,c1)")
    ap.add_argument("--n-skills", type=int, default=12)
    ap.add_argument("--tau-floor", type=float, default=0.55)
    ap.add_argument("--lora-steps", type=int, default=45)
    ap.add_argument("--lora-lr", type=float, default=1.0e-3)
    ap.add_argument("--lora-alpha-mult", type=float, default=2.0)
    ap.add_argument("--max-new-single", type=int, default=180)
    ap.add_argument("--max-new-comp", type=int, default=220)
    args = ap.parse_args()

    selected_controls = [c.strip().lower() for c in str(args.only).split(",") if c.strip()]
    valid_controls = {"c1", "c2", "c3"}
    for c in selected_controls:
        if c not in valid_controls:
            raise ValueError(f"Unknown control `{c}` in --only; valid options are c1, c2, c3")

    t_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    from fast_qwen35_engine import load_fast_qwen35_marlin

    # Use bf16 lm_head when training C-1 (exact chunked lm_head backward), w8 when inference-only (C-2/C-3)
    lm_mode = "bf16" if "c1" in selected_controls else "w8"
    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode=lm_mode,
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _model_device(model)
    lockbox_items = load_lockbox_audit_split(math_n=30, mmlu_n=20)

    b3d_path = args.ckpt_b3d if os.path.isabs(args.ckpt_b3d) else os.path.join(ROOT, args.ckpt_b3d)
    b3d_bank: DynamicMultiProtoNeuronBank | None = None
    lora_bank: IsolatedSparseRoutedLoRABank | None = None

    def _ensure_b3d_attached() -> DynamicMultiProtoNeuronBank:
        nonlocal b3d_bank
        if lora_bank is not None:
            lora_bank.detach_from_model()
        if b3d_bank is None:
            b3d_bank = DynamicMultiProtoNeuronBank.load(b3d_path, device=dev)
        b3d_bank.attach_to_model(model)
        return b3d_bank

    for ctrl in selected_controls:
        if ctrl == "c2":
            bank = _ensure_b3d_attached()
            c2_mlp = run_control_c2(
                model,
                tok,
                bank,
                bank_label="track_b3d_mlp_n12",
                n_skills=int(args.n_skills),
                tau_floor=float(args.tau_floor),
                lockbox_items=lockbox_items,
            )
            payload: dict[str, Any] = {"track_b3d_mlp": c2_mlp}
            # If Control C-1 LoRA checkpoint already exists (or was just trained), audit it too!
            lora_path = args.save_lora_ckpt if os.path.isabs(args.save_lora_ckpt) else os.path.join(ROOT, args.save_lora_ckpt)
            if lora_bank is not None or os.path.exists(lora_path):
                bank.detach_from_model()
                lb_audit = lora_bank if lora_bank is not None else IsolatedSparseRoutedLoRABank.load(lora_path, device=dev)
                lb_audit.attach_to_model(model)
                payload["control_c1_routed_lora"] = run_control_c2(
                    model,
                    tok,
                    lb_audit,
                    bank_label="control_c1_routed_lora_n12",
                    n_skills=int(args.n_skills),
                    tau_floor=float(args.tau_floor),
                    lockbox_items=lockbox_items,
                )
                lb_audit.detach_from_model()
            _save_merged(args.out, "control_c2_near_ood_audit", payload)
            _cleanup_cuda()

        elif ctrl == "c3":
            bank = _ensure_b3d_attached()
            c3_res = run_control_c3(
                model,
                tok,
                bank,
                n_skills=int(args.n_skills),
                tau_floor=float(args.tau_floor),
                max_new_add=int(args.max_new_comp),
                max_new_step=int(args.max_new_single),
            )
            _save_merged(args.out, "control_c3_sequential_switching", c3_res)
            _cleanup_cuda()

        elif ctrl == "c1":
            if b3d_bank is not None:
                b3d_bank.detach_from_model()
            c1_res, lora_bank = run_control_c1(
                model,
                tok,
                n_skills=int(args.n_skills),
                save_ckpt=args.save_lora_ckpt,
                steps=int(args.lora_steps),
                lr=float(args.lora_lr),
                lora_alpha_mult=float(args.lora_alpha_mult),
                tau_floor=float(args.tau_floor),
                max_new_single=int(args.max_new_single),
                lockbox_items=lockbox_items,
            )
            _save_merged(args.out, "control_c1_routed_lora", c1_res)

            # If C-2 ran BEFORE C-1 in this invocation, also append C-2 Near-OOD audit for C-1 LoRA!
            if "c2" in selected_controls:
                c2_lora = run_control_c2(
                    model,
                    tok,
                    lora_bank,
                    bank_label="control_c1_routed_lora_n12",
                    n_skills=int(args.n_skills),
                    tau_floor=float(args.tau_floor),
                    lockbox_items=lockbox_items,
                )
                # Merge cleanly into existing control_c2_near_ood_audit section
                existing_c2: dict[str, Any] = {}
                if os.path.exists(args.out):
                    with open(args.out, "r", encoding="utf-8") as f:
                        existing_c2 = json.load(f).get("control_c2_near_ood_audit", {})
                existing_c2["control_c1_routed_lora"] = c2_lora
                _save_merged(args.out, "control_c2_near_ood_audit", existing_c2)
            lora_bank.detach_from_model()
            _cleanup_cuda()

    _save_merged(args.out, "run_meta", {
        "controls_run": selected_controls,
        "model_dir": args.model_dir,
        "ckpt_b3d": args.ckpt_b3d,
        "save_lora_ckpt": args.save_lora_ckpt,
        "tau_floor": float(args.tau_floor),
        "peak_vram_mb": _peak_vram_mb() if torch.cuda.is_available() else 0.0,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(f"\n[Paper C Controls COMPLETE] Controls={selected_controls} | Saved -> {args.out} | Elapsed={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
