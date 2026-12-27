"""Overnight Stage N-7 (`eval_track_b4c_budget_forced_think.py`):
Solving Stage N-6's `95.8%` `<think>` Truncation Wall on `Qwen3.5-4B` via
Batched Hard `</think>` Budget-Forcing + Concise-`<think>` Distillation + Tight-KL DPO/RLVR (`KL <= 0.005`).

Scientific Motivation (Stage N-6 -> Stage N-7):
  - Stage N-6 exposed a hard bottleneck on `Qwen3.5-4B`: with `enable_thinking=True` at `4,096t`,
    **95.8%** of rollouts truncated inside `<think>` (`math_l5 = 6/30 = 20.0%`, `aime_24_25 = 0/20 = 0.0%`),
    whereas Direct CoT (`enable_thinking=False @ 2,048t`) scored `20/30 (66.7%)` at `1,204.6t`.
  - Stage N-7 attacks the `<think>` truncation wall in three disciplined, zero-leakage parts (`< 5.0 GB` Peak VRAM,
    `~1.5-1.8h` total RTX 4070 runtime):
      1. **Part 1 (~15 min GPU) — Zero-Shot Hard `</think>` Budget Sweep:**
         - Sweeps `think_budget in {768, 1280, 1792}` with `answer_budget=512` on `n=20` strictly Lockbox-disjoint
           `v7/v8` competition math tasks (`bs=4`, greedy).
         - Selects `best_think_budget` with zero leakage into Sealed Lockbox V2, logging `pass@1`,
           `natural_close_rate`, `forced_close_rate`, `trunc_rate`, and `mean_tokens`.
      2. **Part 2 (~35 min GPU) — Concise-`<think>` Distillation + Tight-KL DPO/RLVR Training:**
         - Mines `K=2` budget-forced `<think>` rollouts (`think_budget=best_think_budget, answer_budget=512, T=0.6`)
           across `n=48` strictly Lockbox-disjoint `v7/v8` math/physics tasks (disjoint from Part 1 sweep!).
         - Builds cleaned concise `<think>` SFT distillation targets from verified winners + DPO preference pairs
           (`verified concise trace` vs `failed/longer/forced trace`).
         - Trains `7.83 MB` `UpperLoRA` (`layers 20..31, rank=8`) via `ChunkedCEKLLoss` (SFT+KL) + `ChunkedDPOKLLoss`
           (DPO+KL) with `KLGuard(kl_cap=0.005)`, verifying `verified_KL <= 0.005` on held-out prose AND math!
         - Saves adapter to `adapters/qwen35_budget_forced_think_b4c.pt`.
      3. **Part 3 (~55 min GPU) — Strict Paired Sealed Lockbox V2 Showdown (`math_l5 n=50`, `aime_24_25 n=20`,
         `olympiad_physics n=30`):**
         - Evaluates 3 arms paired on identical items (greedy, `bs=4`) with exact McNemar `p`:
             * `arm1_base_direct_2k`: Stock `Qwen3.5-4B` Direct CoT (`enable_thinking=False @ 2,048t`)
             * `arm2_base_budget_forced_think`: Stock `Qwen3.5-4B` Zero-Shot Budget-Forced `<think>`
             * `arm3_trained_concise_think_lora`: Trained `7.83 MB` Upper-LoRA (`KL <= 0.005`) + Budget-Forced `<think>`
         - Atomically checkpoints after EVERY part and EVERY Lockbox dataset (`--resume` supported!).

Usage:
  # 100% Pure CPU-only smoke test (0 GPU touch):
  CUDA_VISIBLE_DEVICES=-1 python -u eval_track_b4c_budget_forced_think.py --cpu-smoke

  # Live RTX 4070 run (with --resume support):
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_b4c_budget_forced_think.py \\
      --out results/intelligence/qwen35_track_b4c_budget_forced_think.json --resume
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")

# Fixed held-out general prose calibration passages (strictly non-math, non-Lockbox) for KL <= 0.005 audit
HELDOUT_PROSE_CALIB: list[tuple[str, str]] = [
    (
        "Explain briefly why ocean currents moderate coastal climates.",
        "Water has a much higher specific heat capacity than land, so oceans absorb solar energy slowly during "
        "summer and release it gradually during winter. Large-scale currents transport warm equatorial water "
        "poleward and cold polar water toward the equator, reducing seasonal temperature extremes along coastlines.",
    ),
    (
        "Summarize the difference between a compiler and an interpreter in software engineering.",
        "A compiler translates an entire source program into machine code or bytecode before execution, enabling "
        "ahead-of-time optimization and faster runtime speed. An interpreter reads and executes source instructions "
        "directly step by step, prioritizing rapid iteration and portability at the cost of higher runtime overhead.",
    ),
    (
        "Describe how vaccines train the adaptive immune system.",
        "Vaccines introduce a harmless antigen or genetic blueprint for an antigen so that B cells and T cells "
        "learn to recognize a pathogen without causing severe disease. After this initial exposure, memory cells "
        "persist and mount a rapid, targeted antibody response if the real pathogen is encountered later.",
    ),
    (
        "Why do suspension bridges use parabolic main cables?",
        "When a bridge deck applies a uniform horizontal load per unit length along the span, static equilibrium "
        "requires the tensioned main cables to adopt a parabolic curve. This geometry transfers the deck weight "
        "efficiently into compression along the towers and tension into the ground anchorages.",
    ),
]


# =============================================================================
# Shared Pure-CPU Safe Utilities & Atomic Checkpointing
# =============================================================================

def _model_device(model: Any) -> torch.device:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        bufs = list(lm_head.buffers())
        if bufs:
            return bufs[0].device
        params = list(lm_head.parameters())
        if params:
            return params[0].device
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers") and len(inner.layers) > 0:
        for b in inner.layers[0].buffers():
            return b.device
        for p in inner.layers[0].parameters():
            return p.device
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _cleanup_cuda_safe() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _peak_vram_mb_safe() -> float:
    if torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 1)
    return 0.0


def _exact_mcnemar_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial McNemar p-value (pure Python, zero external deps)."""
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def _norm_prefix(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())[:160]


def _load_json_safe(path: str) -> dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _save_atomic_json(path: str, obj: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + `os.replace` so interrupts never corrupt checkpoints."""
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, abs_path)


def _save_atomic_merged(path: str, key: str, payload: Any) -> dict[str, Any]:
    obj = _load_json_safe(path)
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_atomic_json(path, obj)
    return obj


def _load_lockbox_v2() -> dict[str, list[dict[str, Any]]]:
    from eval_lockbox_v2 import load_sealed_lockbox_v2

    return load_sealed_lockbox_v2(jsonl_path=LOCKBOX_JSONL, manifest_path=LOCKBOX_MANIFEST)


def _strip_think_for_grading(text: str) -> str:
    """Extract post-</think> answer segment when closed; otherwise fall back to full text."""
    if "</think>" in text:
        after = text.split("</think>")[-1].strip()
        if after:
            return after
    return text


def _has_repeated_closed_boxed_safe(text: str, min_repeats: int = 2) -> bool:
    """Zero-oracle Law #21 detector: True once the same closed `\\boxed{...}` repeats `min_repeats` times."""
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


def _grade_v7_v8_think_aware(it: dict[str, Any], text: str) -> bool:
    """Grade v7/v8 math/physics output cleanly whether `<think>...</think>` is present or not."""
    from train_eval_onpolicy_reflector_a2b import _grade_v7_v8_task

    post = _strip_think_for_grading(text)
    if _grade_v7_v8_task(it, post):
        return True
    if post != text:
        return _grade_v7_v8_task(it, text)
    return False


def _grade_suite_think_aware(it: dict[str, Any], suite: str, text: str) -> tuple[bool, str]:
    """Grade Lockbox V2 `math_l5` / `aime_24_25` / `olympiad_physics` cleanly with `<think>` stripping."""
    from eval_lockbox_v2 import grade_item_v2

    post = _strip_think_for_grading(text)
    if suite in ("math_l5", "aime_24_25"):
        from eval_qwen35_sampling_breakthrough_i14 import _grade_robust

        ok, ans = _grade_robust(it, suite, post)
        if ok or post == text:
            return ok, str(ans)
        ok2, ans2 = _grade_robust(it, suite, text)
        return ok2, str(ans2)
    ok, ans = grade_item_v2(it, suite, post)
    if ok or post == text:
        return ok, str(ans)
    ok2, ans2 = grade_item_v2(it, suite, text)
    return ok2, str(ans2)


def _load_disjoint_v7_v8_splits(
    *,
    n_sweep: int = 20,
    n_train: int = 48,
    n_kl_val: int = 8,
    seed: int = 20267,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load three mutually disjoint, Sealed-Lockbox-V2-disjoint `v7`/`v8` math/physics task splits.

    Returns `(sweep_tasks, train_tasks, kl_val_tasks)` with guaranteed zero overlap with Lockbox V2
    and zero overlap between splits!
    """
    lb_ids: set[str] = set()
    lb_prefs: set[str] = set()
    for items in _load_lockbox_v2().values():
        for it in items:
            lb_ids.add(str(it.get("id", "")))
            lb_prefs.add(_norm_prefix(it.get("question", it.get("prompt", ""))))

    pool: list[dict[str, Any]] = []
    seen_prefs: set[str] = set()
    for fn in ("data/v8_olympiad_math_physics_tasks.jsonl", "data/v7_math_physics_tasks.jsonl"):
        p = os.path.join(ROOT, fn)
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                iid = str(r.get("id", ""))
                q = str(r.get("prompt", r.get("question", ""))).strip()
                g = str(r.get("gold", r.get("answer", ""))).strip()
                pref = _norm_prefix(q)
                if not q or not g or iid in lb_ids or pref in lb_prefs or pref in seen_prefs:
                    continue
                seen_prefs.add(pref)
                pool.append({"id": iid, "domain": "math_physics_v7v8", "question": q, "gold": g, "source": fn})

    rng = random.Random(int(seed))
    rng.shuffle(pool)
    need = int(n_sweep) + int(n_train) + int(n_kl_val)
    if len(pool) < need:
        raise RuntimeError(f"Insufficient disjoint v7/v8 tasks: needed {need}, found {len(pool)}")
    s0 = int(n_sweep)
    s1 = s0 + int(n_train)
    s2 = s1 + int(n_kl_val)
    return pool[:s0], pool[s0:s1], pool[s1:s2]


def _format_chat_mode(tok: Any, messages: list[dict[str, str]], *, enable_thinking: bool) -> str:
    """Format chat prompt cleanly for both `enable_thinking=True` and `enable_thinking=False`."""
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=bool(enable_thinking)
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _direct_prompt_for_suite(tok: Any, it: dict[str, Any], suite: str) -> str:
    """Build Direct CoT (`enable_thinking=False`) prompt matching our Lockbox V2 baselines."""
    if suite == "aime_24_25":
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an expert AIME competition mathematician. Solve the problem step by step concisely "
                    "and put your exact integer answer (0 to 999) in \\boxed{...}."
                ),
            },
            {"role": "user", "content": str(it["question"])},
        ]
    elif suite == "olympiad_physics":
        from eval_lockbox_v2 import item_messages_v2

        msgs = item_messages_v2(it, "olympiad_physics")
    else:
        msgs = [
            {
                "role": "system",
                "content": (
                    "Solve the competition math problem step by step concisely "
                    "and put your final exact answer in \\boxed{...}."
                ),
            },
            {"role": "user", "content": str(it["question"])},
        ]
    return _format_chat_mode(tok, msgs, enable_thinking=False)


def _think_prompt_for_suite(tok: Any, it_or_q: Any, suite: str = "math") -> str:
    """Build `enable_thinking=True` prompt with concise `</think>` guidance."""
    if suite == "olympiad_physics" and isinstance(it_or_q, dict):
        from eval_lockbox_v2 import item_messages_v2

        base_msgs = [dict(m) for m in item_messages_v2(it_or_q, "olympiad_physics")]
        hint = " Think concisely inside <think>...</think> and close </think> promptly before giving your final answer."
        if base_msgs and base_msgs[0].get("role") == "system":
            base_msgs[0]["content"] = str(base_msgs[0]["content"]).rstrip() + hint
        else:
            base_msgs.insert(0, {"role": "system", "content": "You are an expert competition physicist." + hint})
        return _format_chat_mode(tok, base_msgs, enable_thinking=True)

    q = str(it_or_q["question"] if isinstance(it_or_q, dict) else it_or_q)
    if suite == "aime_24_25":
        sys_msg = (
            "You are an expert AIME competition mathematician. Think concisely inside <think>...</think>, "
            "close </think> promptly once you verify the solution, and put your exact integer answer (0 to 999) in \\boxed{...}."
        )
    else:
        sys_msg = (
            "You are an expert competition mathematician. Think concisely inside <think>...</think>, "
            "close </think> promptly once you verify the solution, and put your exact final answer in \\boxed{...}."
        )
    return _format_chat_mode(
        tok,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}],
        enable_thinking=True,
    )


# =============================================================================
# 1. Batched Hard `</think>` Budget-Forcing Generator (CUDA CUDAGraph + CPU Eager)
# =============================================================================

def resolve_think_close_tokens(
    tok: Any,
    *,
    think_end_token: str = "</think>",
    close_text: str = "\n</think>\n",
) -> tuple[int, list[int]]:
    """Resolve `(think_end_id, close_seq_ids)` cleanly from a tokenizer."""
    close_seq = [int(t) for t in tok.encode(close_text, add_special_tokens=False)]
    unk_id = getattr(tok, "unk_token_id", None)
    tid = tok.convert_tokens_to_ids(think_end_token) if hasattr(tok, "convert_tokens_to_ids") else None
    if isinstance(tid, int) and tid >= 0 and tid != unk_id:
        think_end_id = int(tid)
    else:
        enc = [int(t) for t in tok.encode(think_end_token, add_special_tokens=False)]
        if not enc:
            raise ValueError(f"Could not tokenize {think_end_token!r}")
        think_end_id = int(enc[-1])
    if think_end_id not in close_seq:
        # Fallback: construct explicit sequence containing `think_end_id`
        nl_ids = [int(t) for t in tok.encode("\n", add_special_tokens=False)]
        close_seq = nl_ids + [think_end_id] + nl_ids
    return think_end_id, close_seq


@torch.no_grad()
def _sample_next_token_local(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
    seen_gen: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.LongTensor:
    """Device-agnostic greedy/sampled token selector (`temperature<=0` -> exact greedy argmax)."""
    if float(presence_penalty) > 0.0 and seen_gen is not None:
        lg = logits.float() - float(presence_penalty) * seen_gen.float()
    else:
        lg = logits if float(temperature) <= 0.0 else logits.float()

    if float(temperature) <= 0.0:
        return lg.argmax(dim=-1)

    lg = lg / float(temperature)
    _, V = lg.shape
    if int(top_k) > 0 and int(top_k) < V:
        top_vals, top_idx = torch.topk(lg, int(top_k), dim=-1)
        if float(top_p) < 1.0:
            probs = torch.softmax(top_vals, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            remove = cum > float(top_p)
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            top_vals = top_vals.masked_fill(remove, float("-inf"))
        probs = torch.softmax(top_vals, dim=-1)
        picked = torch.multinomial(probs, num_samples=1, generator=generator)
        return top_idx.gather(-1, picked).squeeze(-1)

    if float(top_p) < 1.0:
        sorted_lg, sorted_idx = torch.sort(lg, descending=True, dim=-1)
        probs = torch.softmax(sorted_lg, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_lg = sorted_lg.masked_fill(remove, float("-inf"))
        probs = torch.softmax(sorted_lg, dim=-1)
        picked = torch.multinomial(probs, num_samples=1, generator=generator)
        return sorted_idx.gather(-1, picked).squeeze(-1)

    probs = torch.softmax(lg, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _is_qwen35_like_model(model: Any) -> bool:
    inner = getattr(model, "model", None)
    cfg = getattr(model, "config", None)
    return (
        inner is not None
        and cfg is not None
        and hasattr(inner, "embed_tokens")
        and hasattr(inner, "layers")
        and hasattr(inner, "norm")
        and hasattr(model, "lm_head")
    )


def _make_hybrid_cache_local(model: Any, *, max_cache_len: int) -> tuple[Any, bool]:
    """Create hybrid KV + GDN cache; returns `(cache, is_static)`."""
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * len(model.model.layers)))
    lin_indices = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
    if lin_indices:
        try:
            from transformers.cache_utils import StaticCache

            sc = StaticCache(config=model.config, max_cache_len=int(max_cache_len))
            if hasattr(sc, "layers") and len(sc.layers) > lin_indices[0]:
                lyr0 = sc.layers[lin_indices[0]]
                if hasattr(lyr0, "conv_states") or hasattr(lyr0, "recurrent_states"):
                    return sc, True
        except Exception:
            pass
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

        return Qwen3_5DynamicCache(config=model.config), False
    except Exception:
        from transformers.cache_utils import DynamicCache

        return DynamicCache(config=model.config), False


def _run_qwen35_layer_cached(
    dec: Any,
    ltype: str,
    h: torch.Tensor,
    pos_emb: Any,
    full_mask: torch.Tensor | None,
    lin_mask: torch.Tensor | None,
    pos_ids: torch.Tensor,
    cache: Any,
    cpos: torch.Tensor | None,
) -> torch.Tensor:
    amask = full_mask if ltype == "full_attention" else lin_mask
    kw: dict[str, Any] = {
        "attention_mask": amask,
        "position_ids": pos_ids,
        "past_key_values": cache,
        "use_cache": True,
    }
    if pos_emb is not None:
        kw["position_embeddings"] = pos_emb
    if cpos is not None:
        kw["cache_position"] = cpos
    out = dec(h, **kw)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def generate_budget_forced_think_tensors(
    model: nn.Module,
    input_ids: torch.LongTensor,
    *,
    attention_mask: torch.LongTensor | None = None,
    think_budget: int = 1280,
    answer_budget: int = 512,
    think_end_id: int,
    close_seq_ids: list[int],
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
    seed: int | None = None,
    use_cudagraph: bool = True,
    stop_on_boxed_repeat: int = 0,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Batched left-padded Hard `</think>` Budget-Forcing Generator (`B >= 1`, CUDA CUDAGraph or CPU eager).

    Exact per-element state machine for each batch item `b`:
      - Starts in `<think>` phase (`in_think[b] = True`, `think_steps[b] = 0`, `answer_steps[b] = 0`).
      - If element `b` naturally emits `think_end_id` BEFORE `think_budget`, it transitions cleanly to
        the answer phase (`closed_naturally[b] = True`) with ZERO token injection.
      - If element `b` is still in `<think>` when `think_steps[b] >= think_budget`, it queues the exact
        closing sequence `close_seq_ids` (`tok.encode("\\n</think>\\n", add_special_tokens=False)`) into
        `forced_queues[b]`, injects one token per decode step into the live KV/GDN cache, and then
        releases element `b` to generate up to `answer_budget` answer tokens until `eos`!
    """
    dev = _model_device(model)
    B, L0 = int(input_ids.shape[0]), int(input_ids.shape[1])
    think_budget = max(0, int(think_budget))
    answer_budget = max(1, int(answer_budget))
    close_seq = [int(t) for t in close_seq_ids]
    total_max_steps = think_budget + len(close_seq) + answer_budget
    max_cache_len = L0 + total_max_steps + 24

    eos_set = (
        {int(eos_token_id)}
        if isinstance(eos_token_id, int)
        else ({int(e) for e in eos_token_id} if eos_token_id else set())
    )

    if attention_mask is None:
        am_2d = torch.ones((B, L0), dtype=torch.long, device=dev)
        left_pad_lens: torch.LongTensor | None = None
        pos_pre = torch.arange(L0, dtype=torch.long, device=dev).unsqueeze(0).expand(B, -1)
    else:
        am_2d = attention_mask.to(dev)
        left_pad_lens = (am_2d == 0).sum(dim=1).to(dtype=torch.long, device=dev)
        pos_pre = (am_2d.cumsum(dim=1) - 1).clamp(min=0)

    # ------------------------------------------------------------------
    # Prefill & Decode Stepper Setup (CUDA CUDAGraph / Qwen3.5 Eager / Generic)
    # ------------------------------------------------------------------
    t_pre0 = time.perf_counter()
    cg_step = None
    backend = "generic"
    cache: Any = None
    is_static = False

    if dev.type == "cuda" and bool(use_cudagraph) and _is_qwen35_like_model(model):
        try:
            from transformers.cache_utils import StaticCache
            from fast_qwen35_engine import create_qwen35_cudagraph_decode_step

            sc = StaticCache(config=model.config, max_cache_len=max_cache_len)
            out0 = model(
                input_ids=input_ids.to(dev),
                attention_mask=am_2d,
                position_ids=pos_pre,
                past_key_values=sc,
                use_cache=True,
                cache_position=torch.arange(L0, dtype=torch.long, device=dev),
                logits_to_keep=1,
            )
            next_logits = out0.logits[:, -1, :]
            torch.cuda.synchronize()
            cg_step = create_qwen35_cudagraph_decode_step(
                model, sc, max_cache_len=max_cache_len, batch_size=B, dtype=next_logits.dtype
            )
            torch.cuda.synchronize()
            cache = sc
            is_static = True
            backend = "cudagraph"
        except Exception as exc:
            print(f"  [WARN] Budget-forced CUDAGraph capture failed -> falling back to eager: {exc}", flush=True)
            cg_step = None

    if backend != "cudagraph":
        if _is_qwen35_like_model(model):
            inner = model.model
            nl = len(inner.layers)
            layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
            dec_layers = inner.layers
            cache, is_static = _make_hybrid_cache_local(model, max_cache_len=max_cache_len)

            emb_w = inner.embed_tokens.weight
            h = inner.embed_tokens(input_ids.to(emb_w.device)).to(dev)
            pos_emb = None
            if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
                pos_emb = inner.rotary_emb(h, pos_pre.unsqueeze(0).expand(3, -1, -1))
            kv_len_pre = max_cache_len if is_static else L0
            q_idx = torch.arange(L0, device=dev).view(1, 1, L0, 1)
            k_idx = torch.arange(kv_len_pre, device=dev).view(1, 1, 1, kv_len_pre)
            if left_pad_lens is None:
                full_mask_pre = (k_idx <= q_idx).expand(B, 1, L0, kv_len_pre)
                lin_mask_pre = None
            else:
                lp = left_pad_lens.view(B, 1, 1, 1)
                full_mask_pre = (k_idx <= q_idx) & ((k_idx >= lp) | (q_idx < lp))
                lin_mask_pre = am_2d
            cpos_pre = torch.arange(L0, dtype=torch.long, device=dev) if is_static else None
            for lid in range(nl):
                h = _run_qwen35_layer_cached(
                    dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, cache, cpos_pre
                )
            next_logits = model.lm_head(inner.norm(h)[:, -1:, :])[:, -1, :]
            backend = "qwen35_eager"
        else:
            # Generic nn.Module / mock LM fallback (full-prefix forward)
            seq_buf = input_ids.to(dev)
            am_buf = am_2d
            sig = inspect.signature(model.forward)
            accepts_am = "attention_mask" in sig.parameters
            out0 = model(seq_buf, attention_mask=am_buf) if accepts_am else model(seq_buf)
            lg0 = out0.logits if hasattr(out0, "logits") else out0
            next_logits = lg0[:, -1, :]
            backend = "generic"

    if dev.type == "cuda":
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0

    # ------------------------------------------------------------------
    # Decode Loop with Per-Element Budget-Forcing State Machine
    # ------------------------------------------------------------------
    gen_rng: torch.Generator | None = None
    if seed is not None and float(temperature) > 0.0:
        gen_rng = torch.Generator(device=dev)
        gen_rng.manual_seed(int(seed))

    seen_gen: torch.Tensor | None = None
    if float(presence_penalty) > 0.0:
        seen_gen = torch.zeros((B, int(next_logits.shape[-1])), dtype=torch.bool, device=dev)

    in_think: list[bool] = [True] * B
    think_steps: list[int] = [0] * B
    answer_steps: list[int] = [0] * B
    forced_queues: list[list[int]] = [[] for _ in range(B)]
    was_forced: list[bool] = [False] * B
    closed_naturally: list[bool] = [False] * B
    finished_list: list[bool] = [False] * B
    finish_len: list[int] = [-1] * B
    hit_eos_list: list[bool] = [False] * B
    hit_answer_cap: list[bool] = [False] * B

    t_dec0 = time.perf_counter()
    cur_pos = pos_pre[:, -1:]
    cpos = L0
    gen_cols: list[torch.LongTensor] = []

    for step in range(total_max_steps):
        cand = _sample_next_token_local(
            next_logits,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            presence_penalty=float(presence_penalty),
            seen_gen=seen_gen,
            generator=gen_rng,
        )
        cand_cpu = cand.tolist()
        nxt_list = [int(pad_token_id)] * B
        injected_step = [False] * B

        for b in range(B):
            if finished_list[b]:
                nxt_list[b] = int(pad_token_id)
                continue

            # 1. Drain any pending force-injected `\n</think>\n` closing tokens (one per step)
            if forced_queues[b]:
                tok_b = int(forced_queues[b].pop(0))
                nxt_list[b] = tok_b
                injected_step[b] = True
                continue

            # 2. If still inside `<think>` and budget reached -> trigger hard `</think>` injection!
            if in_think[b] and think_steps[b] >= think_budget:
                in_think[b] = False
                was_forced[b] = True
                if close_seq:
                    forced_queues[b] = list(close_seq)
                    tok_b = int(forced_queues[b].pop(0))
                    nxt_list[b] = tok_b
                    injected_step[b] = True
                    continue

            # 3. Normal model-emitted token (pre-budget `<think>` OR post-`</think>` answer)
            tok_b = int(cand_cpu[b])
            nxt_list[b] = tok_b

            if tok_b in eos_set:
                finished_list[b] = True
                hit_eos_list[b] = True
                finish_len[b] = step  # exclude EOS from clean generated sequence
                continue

            if in_think[b]:
                if tok_b == int(think_end_id):
                    # Natural early `</think>` before `think_budget` -> ZERO injection!
                    in_think[b] = False
                    closed_naturally[b] = True
                else:
                    think_steps[b] += 1
            else:
                answer_steps[b] += 1
                if answer_steps[b] >= answer_budget:
                    finished_list[b] = True
                    hit_answer_cap[b] = True
                    finish_len[b] = step + 1

        nxt = torch.tensor(nxt_list, dtype=torch.long, device=dev)
        gen_cols.append(nxt)

        if seen_gen is not None:
            for b in range(B):
                if (not finished_list[b]) and (not injected_step[b]) and (nxt_list[b] not in eos_set):
                    seen_gen[b, nxt_list[b]] = True

        # Optional Law #21 repeated `\boxed{}` early-stop ONLY after `</think>` is closed & queue drained!
        if int(stop_on_boxed_repeat) > 0 and tokenizer is not None and (step + 1) % 32 == 0:
            tail_cols = torch.stack(gen_cols[-128:], dim=1).cpu()
            for b in range(B):
                if (not finished_list[b]) and (not in_think[b]) and (not forced_queues[b]):
                    tail_txt = tokenizer.decode(tail_cols[b].tolist(), skip_special_tokens=True)
                    if _has_repeated_closed_boxed_safe(tail_txt, min_repeats=int(stop_on_boxed_repeat)):
                        finished_list[b] = True
                        finish_len[b] = step + 1

        if all(finished_list) or step == total_max_steps - 1:
            break

        cur_pos = cur_pos + 1
        if backend == "cudagraph" and cg_step is not None:
            next_logits = cg_step(nxt.unsqueeze(1), cur_pos, cpos, left_pad_lens)
        elif backend == "qwen35_eager":
            inner = model.model
            nl = len(inner.layers)
            layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
            dec_layers = inner.layers
            emb_w = inner.embed_tokens.weight
            hs = inner.embed_tokens(nxt.unsqueeze(1).to(emb_w.device)).to(dev)
            pe = None
            if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
                pe = inner.rotary_emb(hs, cur_pos.unsqueeze(0).expand(3, -1, -1))
            kv_len_now = max_cache_len if is_static else (cpos + 1)
            kv_i = torch.arange(kv_len_now, device=dev).view(1, 1, 1, kv_len_now)
            if left_pad_lens is None:
                fm = (kv_i <= cpos).expand(B, 1, 1, kv_len_now)
            else:
                fm = (kv_i <= cpos) & (kv_i >= left_pad_lens.view(B, 1, 1, 1))
            cp_t = torch.tensor([cpos], dtype=torch.long, device=dev) if is_static else None
            for lid in range(nl):
                hs = _run_qwen35_layer_cached(
                    dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, cache, cp_t
                )
            next_logits = model.lm_head(inner.norm(hs)[:, -1:, :])[:, -1, :]
        else:
            seq_buf = torch.cat([seq_buf, nxt.unsqueeze(1)], dim=1)
            am_buf = torch.cat([am_buf, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
            out_s = model(seq_buf, attention_mask=am_buf) if accepts_am else model(seq_buf)
            lg_s = out_s.logits if hasattr(out_s, "logits") else out_s
            next_logits = lg_s[:, -1, :]
        cpos += 1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    decode_s = time.perf_counter() - t_dec0

    gen_mat = torch.stack(gen_cols, dim=1) if gen_cols else torch.empty((B, 0), dtype=torch.long, device=dev)
    gen_mat_cpu = gen_mat.cpu()
    n_steps_done = int(gen_mat_cpu.shape[1])

    per_item_ids: list[list[int]] = []
    n_active_total = 0
    for b in range(B):
        end_i = finish_len[b] if finish_len[b] >= 0 else n_steps_done
        ids_b = gen_mat_cpu[b, :end_i].tolist()
        per_item_ids.append(ids_b)
        n_active_total += len(ids_b)

    return {
        "sequences": torch.cat([input_ids.to(dev), gen_mat], dim=1),
        "per_item_gen_ids": per_item_ids,
        "think_steps": think_steps,
        "answer_steps": answer_steps,
        "closed_naturally": closed_naturally,
        "forced_close": was_forced,
        "hit_eos": hit_eos_list,
        "hit_answer_cap": hit_answer_cap,
        "still_in_think": in_think,
        "n_generated_total": n_active_total,
        "prefill_s": round(prefill_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(n_active_total / max(1e-6, decode_s), 2),
        "backend": backend,
    }


@torch.no_grad()
def generate_batch_budget_forced_think(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    *,
    think_budget: int = 1280,
    answer_budget: int = 512,
    bs: int = 4,
    eos_list: list[int] | None = None,
    label: str = "BudgetThink",
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
    seed: int = 42,
    use_cudagraph: bool = True,
    stop_on_boxed_repeat: int = 2,
    think_end_id: int | None = None,
    close_seq_ids: list[int] | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """High-level batched left-padded Hard `</think>` Budget-Forcing generator over text prompts."""
    if not prompts:
        return []

    if think_end_id is None or close_seq_ids is None:
        r_tid, r_cseq = resolve_think_close_tokens(tok)
        if think_end_id is None:
            think_end_id = r_tid
        if close_seq_ids is None:
            close_seq_ids = r_cseq

    pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0))
    if eos_list is None:
        eos_id = getattr(tok, "eos_token_id", None)
        eos_list = [int(eos_id)] if isinstance(eos_id, int) else []

    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out_map: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    done = 0

    for b_idx, s0 in enumerate(range(0, len(order), max(1, int(bs)))):
        idxs = order[s0 : s0 + max(1, int(bs))]
        b_prompts = [prompts[i] for i in idxs]
        enc = tok(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"]
        amask = enc["attention_mask"] if len(idxs) > 1 else None

        res = generate_budget_forced_think_tensors(
            model,
            inp,
            attention_mask=amask,
            think_budget=int(think_budget),
            answer_budget=int(answer_budget),
            think_end_id=int(think_end_id),
            close_seq_ids=list(close_seq_ids),
            eos_token_id=eos_list,
            pad_token_id=pad_id,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            presence_penalty=float(presence_penalty),
            seed=int(seed) + b_idx * 1009,
            use_cudagraph=bool(use_cudagraph),
            stop_on_boxed_repeat=int(stop_on_boxed_repeat),
            tokenizer=(tok if int(stop_on_boxed_repeat) > 0 else None),
        )
        spd = float(res["decode_tok_s"])
        dec_s = float(res["decode_s"])
        bk = str(res["backend"])

        for bi, orig_i in enumerate(idxs):
            gen_ids = list(res["per_item_gen_ids"][bi])
            txt = tok.decode(gen_ids, skip_special_tokens=False).strip()
            # Remove any stray special pad/eos tokens while keeping `</think>` visible for grading/cleaning
            for sp_tok in ("<|im_end|>", "<|endoftext|>"):
                txt = txt.replace(sp_tok, "").strip()
            cn = bool(res["closed_naturally"][bi])
            fc = bool(res["forced_close"][bi])
            he = bool(res["hit_eos"][bi])
            hc = bool(res["hit_answer_cap"][bi])
            in_th = bool(res["still_in_think"][bi])
            out_map[orig_i] = {
                "text": txt,
                "n_tokens": len(gen_ids),
                "think_tokens": int(res["think_steps"][bi]),
                "answer_tokens": int(res["answer_steps"][bi]),
                "closed_think": bool(cn or fc or ("</think>" in txt)),
                "closed_naturally": cn,
                "forced_close": fc,
                "hit_eos": he,
                "truncated": bool(hc or (in_th and not he)),
                "gen_ids": gen_ids,
            }
            done += 1

        del res
        _cleanup_cuda_safe()

        if verbose:
            el_m = (time.perf_counter() - t0) / 60.0
            print(
                f"  [{label:26s} ({bk:9s}) {done:2d}/{len(prompts)}] spd={spd:5.1f} tok/s ({dec_s:5.1f}s) | "
                f"el={el_m:.1f}m | vram={_peak_vram_mb_safe():.0f}MB",
                flush=True,
            )

    return [out_map[i] for i in range(len(prompts))]


@torch.no_grad()
def _batch_gen_direct(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    *,
    max_new: int = 2048,
    bs: int = 4,
    eos_list: list[int] | None = None,
    label: str = "Direct2k",
    seed: int = 42,
    stop_on_boxed_repeat: int = 2,
) -> list[dict[str, Any]]:
    """Batched Direct CoT (`enable_thinking=False`) greedy generator (CUDA CUDAGraph with eager fallback)."""
    dev = _model_device(model)
    if dev.type == "cuda":
        try:
            from eval_qwen35_sampling_breakthrough_i14 import _batch_gen_flex

            raw = _batch_gen_flex(
                model,
                tok,
                prompts,
                max_new=int(max_new),
                bs=int(bs),
                eos_list=eos_list or [],
                label=label,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                presence_penalty=0.0,
                seed=int(seed),
                stop_on_boxed_repeat=int(stop_on_boxed_repeat),
            )
            return [
                {
                    "text": txt,
                    "n_tokens": int(nt),
                    "think_tokens": 0,
                    "answer_tokens": int(nt),
                    "closed_think": False,
                    "closed_naturally": False,
                    "forced_close": False,
                    "hit_eos": bool(hit_eos),
                    "truncated": bool((not hit_eos) and int(nt) >= int(max_new) - 8),
                }
                for (txt, nt, hit_eos) in raw
            ]
        except Exception as exc:
            print(f"  [WARN] Direct CUDAGraph fallback to budget-gen engine: {exc}", flush=True)

    # Pure CPU / eager fallback: run with `think_budget=0, close_seq_ids=[]` so it generates `max_new` direct tokens!
    return generate_batch_budget_forced_think(
        model,
        tok,
        prompts,
        think_budget=0,
        answer_budget=int(max_new),
        bs=int(bs),
        eos_list=eos_list,
        label=label,
        temperature=0.0,
        seed=int(seed),
        use_cudagraph=False,
        stop_on_boxed_repeat=int(stop_on_boxed_repeat),
        think_end_id=-999999,
        close_seq_ids=[],
        verbose=True,
    )


# =============================================================================
# 2. Part 1: Zero-Shot Hard Budget Sweep (`think_budget in {768, 1280, 1792}`)
# =============================================================================

def select_best_think_budget(sweep_records: list[dict[str, Any]]) -> int:
    """Select optimal `best_think_budget`: highest `pass1`, tie-breaking by lower `trunc_rate`,
    higher `natural_close_rate`, and lower `mean_tokens`."""
    if not sweep_records:
        return 1280
    ranked = sorted(
        sweep_records,
        key=lambda r: (
            -float(r["pass1"]),
            float(r.get("trunc_rate", 1.0)),
            -float(r.get("natural_close_rate", 0.0)),
            float(r.get("mean_tokens", 1e9)),
        ),
    )
    return int(ranked[0]["think_budget"])


@torch.no_grad()
def run_part1_budget_sweep(
    model: nn.Module,
    tok: Any,
    sweep_tasks: list[dict[str, Any]],
    eos_list: list[int],
    *,
    budgets: tuple[int, ...] = (768, 1280, 1792),
    answer_budget: int = 512,
    bs: int = 4,
) -> dict[str, Any]:
    """Part 1: Zero-shot `think_budget` sweep on `n=20` disjoint `v7/v8` math tasks (zero Lockbox leakage!)."""
    t0 = time.perf_counter()
    prompts = [_think_prompt_for_suite(tok, it, suite="math") for it in sweep_tasks]
    print(
        f"\n=== [Part 1: Zero-Shot Budget-Forced `<think>` Sweep | budgets={list(budgets)}, "
        f"answer_budget={answer_budget}, n={len(sweep_tasks)} disjoint v7/v8, greedy, bs={bs}] ===",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    for tb in budgets:
        t_b = time.perf_counter()
        outs = generate_batch_budget_forced_think(
            model,
            tok,
            prompts,
            think_budget=int(tb),
            answer_budget=int(answer_budget),
            bs=int(bs),
            eos_list=eos_list,
            label=f"Sweep TB={tb}",
            temperature=0.0,
            seed=7001,
            stop_on_boxed_repeat=2,
        )
        n = max(1, len(sweep_tasks))
        passed = nat_close = frc_close = trunc = 0
        toks: list[int] = []
        th_toks: list[int] = []
        ans_toks: list[int] = []
        item_rows = []
        for it, o in zip(sweep_tasks, outs):
            ok = _grade_v7_v8_think_aware(it, o["text"])
            passed += int(ok)
            nat_close += int(o["closed_naturally"])
            frc_close += int(o["forced_close"])
            trunc += int(o["truncated"])
            toks.append(int(o["n_tokens"]))
            th_toks.append(int(o["think_tokens"]))
            ans_toks.append(int(o["answer_tokens"]))
            item_rows.append({
                "id": str(it["id"]),
                "ok": bool(ok),
                "n_tokens": int(o["n_tokens"]),
                "think_tokens": int(o["think_tokens"]),
                "answer_tokens": int(o["answer_tokens"]),
                "closed_naturally": bool(o["closed_naturally"]),
                "forced_close": bool(o["forced_close"]),
                "truncated": bool(o["truncated"]),
            })

        rec = {
            "think_budget": int(tb),
            "answer_budget": int(answer_budget),
            "n": len(sweep_tasks),
            "passed": passed,
            "pass1": round(passed / n, 4),
            "natural_close_rate": round(nat_close / n, 4),
            "forced_close_rate": round(frc_close / n, 4),
            "trunc_rate": round(trunc / n, 4),
            "mean_tokens": round(sum(toks) / n, 1),
            "mean_think_tokens": round(sum(th_toks) / n, 1),
            "mean_answer_tokens": round(sum(ans_toks) / n, 1),
            "elapsed_s": round(time.perf_counter() - t_b, 1),
            "rows": item_rows,
        }
        records.append(rec)
        print(
            f"  ==> [Sweep TB={tb:4d}] pass@1={passed}/{len(sweep_tasks)} ({100*rec['pass1']:.1f}%) | "
            f"natural_close={100*rec['natural_close_rate']:.1f}% | forced_close={100*rec['forced_close_rate']:.1f}% | "
            f"trunc={100*rec['trunc_rate']:.1f}% | mean_toks={rec['mean_tokens']}t "
            f"(think={rec['mean_think_tokens']}t, ans={rec['mean_answer_tokens']}t)",
            flush=True,
        )
        _cleanup_cuda_safe()

    best_tb = select_best_think_budget(records)
    print(f"  ==> [Part 1 Winner] best_think_budget = {best_tb} (elapsed={(time.perf_counter()-t0)/60:.1f}m)", flush=True)
    return {
        "n_tasks": len(sweep_tasks),
        "answer_budget": int(answer_budget),
        "budgets_tested": [int(b) for b in budgets],
        "best_think_budget": int(best_tb),
        "records": records,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }


# =============================================================================
# 3. Synthetic Concise-`<think>` Target Cleaner, Dataset Builder & Chunked Losses
# =============================================================================

def clean_concise_think_trace(text: str, *, forced_close: bool = False) -> str:
    """Clean a verified `<think>...</think><answer>` trace into a concise synthetic distillation target.

    - Preserves whether `<think>` was originally present (never spuriously prepends `<think>` if
      the chat template already opened `<think>\\n` in the prompt!).
    - Deduplicates repeated lines/paragraphs inside `<think>` (common right before forced truncation).
    - When `forced_close=True`, trims dangling incomplete trailing sentence fragments before `</think>`
      if >= 75% of the `<think>` body is preserved.
    - Strips Law #21 trailing repeated `\\boxed{...}` spam from the answer segment.
    """
    raw = str(text or "").strip()
    if "</think>" not in raw:
        return raw

    think_part, ans_part = raw.split("</think>", 1)
    has_open_tag = "<think>" in think_part
    prefix = ""
    body = think_part
    if has_open_tag:
        p0, body = think_part.split("<think>", 1)
        prefix = p0 + "<think>\n"

    # 1. Deduplicate repeated non-trivial reasoning lines inside `<think>`
    lines = body.splitlines()
    seen_norm: set[str] = set()
    kept_lines: list[str] = []
    for ln in lines:
        norm = re.sub(r"\s+", " ", ln.strip().lower())
        if len(norm) >= 24:
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
        kept_lines.append(ln)
    clean_think = "\n".join(kept_lines).strip()

    # 2. If force-cut mid-sentence, trim dangling tail after last sentence/display-math boundary
    if forced_close and len(clean_think) >= 80:
        last_cut = -1
        for m in re.finditer(r"(?:[.!?]|\$\$|\n)\s+", clean_think):
            last_cut = m.end()
        if last_cut > 0 and last_cut >= int(0.75 * len(clean_think)):
            trimmed = clean_think[:last_cut].rstrip()
            if trimmed:
                clean_think = trimmed

    # 3. Strip repeated `\\boxed{...}` loop spam in answer while preserving the first valid conclusion
    clean_ans = re.sub(r"(\\boxed\{[^{}]*\}\s*){2,}$", lambda m: m.group(1).strip(), ans_part.strip(), flags=re.DOTALL)
    clean_ans = clean_ans.strip()

    if has_open_tag:
        return f"{prefix}{clean_think}\n</think>\n{clean_ans}".strip()
    return f"{clean_think}\n</think>\n{clean_ans}".strip()


def build_b4c_sft_and_dpo_dataset(
    by_task_rollouts: list[list[dict[str, Any]]],
    *,
    min_longer_ratio: float = 1.20,
    min_len_gap: int = 48,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build (1) verified cleaned concise `<think>` SFT targets and (2) DPO preference pairs.

    For each task:
      - SFT target: best verified winner (preferring `closed_naturally=True`, then shortest `n_tokens`),
        cleaned via `clean_concise_think_trace`.
      - DPO pair: `(y_win = best verified concise trace, y_lose = failed/truncated rollout OR
        longer/forced rollout)`.
    """
    sft_targets: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []

    for rlist in by_task_rollouts:
        if not rlist:
            continue
        wins = sorted(
            [r for r in rlist if bool(r.get("correct", False)) and bool(r.get("closed_think", False))],
            key=lambda r: (
                int(not bool(r.get("closed_naturally", False))),
                int(r.get("n_tokens", 10**9)),
            ),
        )
        if not wins:
            continue

        best_w = wins[0]
        clean_text = clean_concise_think_trace(
            str(best_w["text"]), forced_close=bool(best_w.get("forced_close", False))
        )
        win_rec = {
            "task_id": best_w["task_id"],
            "prompt": best_w["prompt"],
            "text": clean_text,
            "raw_n_tokens": int(best_w["n_tokens"]),
            "closed_naturally": bool(best_w.get("closed_naturally", False)),
            "forced_close": bool(best_w.get("forced_close", False)),
        }
        sft_targets.append(win_rec)

        # Pair 1: verified concise winner vs failed/truncated loser (strongest signal)
        fails = sorted(
            [r for r in rlist if (not bool(r.get("correct", False))) or bool(r.get("truncated", False))],
            key=lambda r: (
                -int(bool(r.get("truncated", False))),
                -int(bool(r.get("forced_close", False))),
                -int(r.get("n_tokens", 0)),
            ),
        )
        if fails:
            r_l = fails[0]
            dpo_pairs.append({
                "task_id": best_w["task_id"],
                "prompt": best_w["prompt"],
                "win_text": clean_text,
                "lose_text": str(r_l["text"]).strip(),
                "pair_type": "verified_concise_vs_fail",
                "pair_weight": 1.25 if bool(r_l.get("truncated", False)) else 1.0,
                "raw_len_win": int(best_w["n_tokens"]),
                "raw_len_lose": int(r_l["n_tokens"]),
            })
            continue

        # Pair 2: all correct -> prefer naturally closed / significantly more concise winner
        lw = int(best_w["n_tokens"])
        longer = sorted(
            [
                r for r in wins[1:]
                if (
                    (bool(best_w.get("closed_naturally", False)) and bool(r.get("forced_close", False)))
                    or int(r["n_tokens"]) >= max(lw + int(min_len_gap), int(math.ceil(float(min_longer_ratio) * lw)))
                )
            ],
            key=lambda r: -int(r["n_tokens"]),
        )
        if longer:
            r_l = longer[0]
            ratio = int(r_l["n_tokens"]) / max(1, lw)
            dpo_pairs.append({
                "task_id": best_w["task_id"],
                "prompt": best_w["prompt"],
                "win_text": clean_text,
                "lose_text": str(r_l["text"]).strip(),
                "pair_type": "concise_vs_longer_or_forced",
                "pair_weight": round(max(0.75, min(1.3, 0.6 + 0.5 * max(0.0, ratio - 1.0))), 4),
                "raw_len_win": lw,
                "raw_len_lose": int(r_l["n_tokens"]),
            })

    return sft_targets, dpo_pairs


def _lm_head_logits_fp32_local(lm_head: nn.Module, h_chunk: torch.Tensor) -> torch.Tensor:
    w = getattr(lm_head, "weight", None)
    if isinstance(w, torch.Tensor) and h_chunk.dtype != w.dtype:
        return lm_head(h_chunk.to(w.dtype)).float()
    return lm_head(h_chunk).float()


class _ChunkedCEKLFunction(torch.autograd.Function):
    """Exact two-pass chunked `lm_head` Cross-Entropy + Reverse-KL autograd Function (`< 260 MB` peak logits!)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_cur: torch.Tensor,
        h_ref: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        lm_head: nn.Module,
        beta_kl: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = h_cur.shape
        dev = h_cur.device
        cs = max(1, int(chunk_size))
        cnt = mask.float().sum(dim=1).clamp(min=1.0)
        sum_ce = torch.zeros(B, device=dev, dtype=torch.float32)
        sum_kl = torch.zeros(B, device=dev, dtype=torch.float32)

        with torch.no_grad():
            for c0 in range(0, L, cs):
                c1 = min(L, c0 + cs)
                m_c = mask[:, c0:c1].float()
                if float(m_c.sum().item()) == 0.0:
                    continue
                t_c = targets[:, c0:c1].long()
                z_c = _lm_head_logits_fp32_local(lm_head, h_cur[:, c0:c1, :])
                z_ref_c = _lm_head_logits_fp32_local(lm_head, h_ref[:, c0:c1, :])
                logp = F.log_softmax(z_c, dim=-1)
                logp_ref = F.log_softmax(z_ref_c, dim=-1)
                p = logp.exp()
                tok_ce = -logp.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                tok_kl = (p * (logp - logp_ref)).sum(dim=-1)
                sum_ce = sum_ce + (tok_ce * m_c).sum(dim=1)
                sum_kl = sum_kl + (tok_kl * m_c).sum(dim=1)
                del z_c, z_ref_c, logp, logp_ref, p, tok_ce, tok_kl

            mean_ce = (sum_ce / cnt).mean()
            mean_kl = (sum_kl / cnt).mean()
            total_loss = mean_ce + float(beta_kl) * mean_kl
            ce_coef = torch.full((B,), 1.0 / float(B), device=dev) / cnt
            kl_coef = torch.full((B,), float(beta_kl) / float(B), device=dev) / cnt

        ctx.save_for_backward(h_cur.detach(), h_ref.detach(), targets, mask, ce_coef, kl_coef)
        ctx.lm_head = lm_head
        ctx.chunk_size = cs
        return total_loss, mean_ce, mean_kl

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, *_unused: Any) -> tuple[Any, ...]:  # type: ignore[override]
        h_cur, h_ref, targets, mask, ce_coef, kl_coef = ctx.saved_tensors
        lm_head: nn.Module = ctx.lm_head
        cs: int = ctx.chunk_size
        if not ctx.needs_input_grad[0]:
            return (None,) * 7

        g_scale = grad_total.float()
        grad_h = torch.zeros_like(h_cur)
        L = int(h_cur.shape[1])

        for c0 in range(0, L, cs):
            c1 = min(L, c0 + cs)
            m_c = mask[:, c0:c1].float()
            if float(m_c.sum().item()) == 0.0:
                continue
            t_c = targets[:, c0:c1].long()
            with torch.no_grad():
                z_ref_c = _lm_head_logits_fp32_local(lm_head, h_ref[:, c0:c1, :])
                logp_ref_c = F.log_softmax(z_ref_c, dim=-1)
            with torch.enable_grad():
                hc = h_cur[:, c0:c1, :].detach().requires_grad_(True)
                z_c = _lm_head_logits_fp32_local(lm_head, hc)
                logp_c = F.log_softmax(z_c, dim=-1)
                p_c = logp_c.exp()
                tok_ce = -logp_c.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                tok_kl = (p_c * (logp_c - logp_ref_c)).sum(dim=-1)
                surr = ((ce_coef[:, None] * m_c * tok_ce).sum() + (kl_coef[:, None] * m_c * tok_kl).sum()) * g_scale
                g_c = torch.autograd.grad(surr, hc, only_inputs=True)[0]
            grad_h[:, c0:c1, :] = g_c.to(h_cur.dtype)
            del z_ref_c, logp_ref_c, hc, z_c, logp_c, p_c, tok_ce, tok_kl, surr, g_c

        return (grad_h, None, None, None, None, None, None)


class ChunkedCEKLLoss(nn.Module):
    """Exact 64-token chunked `lm_head` Cross-Entropy + Reverse-KL Anchor Loss (VRAM `< 260 MB` logits)."""

    def __init__(self, *, beta_kl: float = 3.0, chunk_size: int = 64) -> None:
        super().__init__()
        self.beta_kl = float(beta_kl)
        self.chunk_size = max(1, int(chunk_size))

    def forward(
        self,
        h_cur: torch.Tensor,
        targets: torch.Tensor,
        h_ref: torch.Tensor,
        lm_head: nn.Module,
        *,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, L, _ = h_cur.shape
        if mask is None:
            mask = torch.ones((B, L), device=h_cur.device, dtype=torch.float32)
        total, ce, kl = _ChunkedCEKLFunction.apply(
            h_cur, h_ref, targets, mask, lm_head, self.beta_kl, self.chunk_size
        )
        return total, {
            "total_loss": float(total.detach().item()),
            "ce_loss": float(ce.detach().item()),
            "mean_kl": max(0.0, float(kl.detach().item())),
            "beta_kl": float(self.beta_kl),
        }


def _chunked_dpo_stats_nograd(
    h_cur: torch.Tensor,
    h_ref: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    lm_head: nn.Module,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, _ = h_cur.shape
    dev = h_cur.device
    sum_lp = torch.zeros(B, device=dev, dtype=torch.float32)
    sum_lp_ref = torch.zeros(B, device=dev, dtype=torch.float32)
    sum_kl = torch.zeros(B, device=dev, dtype=torch.float32)
    cnt = mask.float().sum(dim=1).clamp(min=1.0)
    cs = max(1, int(chunk_size))

    for c0 in range(0, L, cs):
        c1 = min(L, c0 + cs)
        m_c = mask[:, c0:c1].float()
        if float(m_c.sum().item()) == 0.0:
            continue
        t_c = targets[:, c0:c1].long()
        z_c = _lm_head_logits_fp32_local(lm_head, h_cur[:, c0:c1, :])
        z_ref_c = _lm_head_logits_fp32_local(lm_head, h_ref[:, c0:c1, :])
        logp = F.log_softmax(z_c, dim=-1)
        logp_ref = F.log_softmax(z_ref_c, dim=-1)
        p = logp.exp()
        tok_lp = logp.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
        tok_lp_ref = logp_ref.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
        tok_kl = (p * (logp - logp_ref)).sum(dim=-1)
        sum_lp = sum_lp + (tok_lp * m_c).sum(dim=1)
        sum_lp_ref = sum_lp_ref + (tok_lp_ref * m_c).sum(dim=1)
        sum_kl = sum_kl + (tok_kl * m_c).sum(dim=1)
        del z_c, z_ref_c, logp, logp_ref, p, tok_lp, tok_lp_ref, tok_kl

    return sum_lp, sum_lp_ref, sum_kl, cnt


class _ChunkedDPOKLFunction(torch.autograd.Function):
    """Exact two-pass chunked `lm_head` Length-Normalized DPO + SFT-NLL + Reverse-KL autograd Function."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_win: torch.Tensor,
        h_lose: torch.Tensor,
        h_ref_win: torch.Tensor,
        h_ref_lose: torch.Tensor,
        t_win: torch.Tensor,
        t_lose: torch.Tensor,
        mask_win: torch.Tensor,
        mask_lose: torch.Tensor,
        pair_weights: torch.Tensor,
        lm_head: nn.Module,
        beta_dpo: float,
        beta_kl: float,
        sft_nll_weight: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = int(h_win.shape[0])
        with torch.no_grad():
            slp_w, slpr_w, skl_w, cnt_w = _chunked_dpo_stats_nograd(h_win, h_ref_win, t_win, mask_win, lm_head, chunk_size)
            slp_l, slpr_l, skl_l, cnt_l = _chunked_dpo_stats_nograd(h_lose, h_ref_lose, t_lose, mask_lose, lm_head, chunk_size)
            mean_lp_w = slp_w / cnt_w
            mean_lp_l = slp_l / cnt_l
            delta_w = (slp_w - slpr_w) / cnt_w
            delta_l = (slp_l - slpr_l) / cnt_l
            margin = float(beta_dpo) * (delta_w - delta_l)
            pw = pair_weights.float()
            dpo_loss = (pw * F.softplus(-margin)).mean()
            mean_kl = 0.5 * ((skl_w / cnt_w).mean() + (skl_l / cnt_l).mean())
            nll_win = (-mean_lp_w).mean()
            total_loss = dpo_loss + float(beta_kl) * mean_kl + float(sft_nll_weight) * nll_win

            sig_neg = torch.sigmoid(-margin)
            d_mean_lp_w = -(pw / float(B)) * float(beta_dpo) * sig_neg - (float(sft_nll_weight) / float(B))
            d_mean_lp_l = +(pw / float(B)) * float(beta_dpo) * sig_neg
            tok_lp_w_coef = d_mean_lp_w / cnt_w
            tok_lp_l_coef = d_mean_lp_l / cnt_l
            tok_kl_w_coef = torch.full((B,), float(beta_kl) / (2.0 * float(B)), device=h_win.device) / cnt_w
            tok_kl_l_coef = torch.full((B,), float(beta_kl) / (2.0 * float(B)), device=h_lose.device) / cnt_l

        ctx.save_for_backward(
            h_win.detach(),
            h_lose.detach(),
            h_ref_win.detach(),
            h_ref_lose.detach(),
            t_win,
            t_lose,
            mask_win,
            mask_lose,
            tok_lp_w_coef,
            tok_lp_l_coef,
            tok_kl_w_coef,
            tok_kl_l_coef,
        )
        ctx.lm_head = lm_head
        ctx.chunk_size = max(1, int(chunk_size))
        return total_loss, dpo_loss, mean_kl, (delta_w - delta_l).mean()

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, *_unused: Any) -> tuple[Any, ...]:  # type: ignore[override]
        (
            h_win, h_lose, h_ref_win, h_ref_lose, t_win, t_lose,
            mask_win, mask_lose, tok_lp_w_coef, tok_lp_l_coef, tok_kl_w_coef, tok_kl_l_coef,
        ) = ctx.saved_tensors
        lm_head: nn.Module = ctx.lm_head
        cs: int = ctx.chunk_size
        g_scale = grad_total.float()

        def _chunk_grad(h_c, h_r, tgts, msk, lp_coef, kl_coef):
            grad_h = torch.zeros_like(h_c)
            L = int(h_c.shape[1])
            for c0 in range(0, L, cs):
                c1 = min(L, c0 + cs)
                m_c = msk[:, c0:c1].float()
                if float(m_c.sum().item()) == 0.0:
                    continue
                t_c = tgts[:, c0:c1].long()
                with torch.no_grad():
                    logp_ref_c = F.log_softmax(_lm_head_logits_fp32_local(lm_head, h_r[:, c0:c1, :]), dim=-1)
                with torch.enable_grad():
                    hc = h_c[:, c0:c1, :].detach().requires_grad_(True)
                    logp_c = F.log_softmax(_lm_head_logits_fp32_local(lm_head, hc), dim=-1)
                    p_c = logp_c.exp()
                    tok_lp = logp_c.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                    tok_kl = (p_c * (logp_c - logp_ref_c)).sum(dim=-1)
                    surr = ((lp_coef[:, None] * m_c * tok_lp).sum() + (kl_coef[:, None] * m_c * tok_kl).sum()) * g_scale
                    g_c = torch.autograd.grad(surr, hc, only_inputs=True)[0]
                grad_h[:, c0:c1, :] = g_c.to(h_c.dtype)
                del logp_ref_c, hc, logp_c, p_c, tok_lp, tok_kl, surr, g_c
            return grad_h

        gw = _chunk_grad(h_win, h_ref_win, t_win, mask_win, tok_lp_w_coef, tok_kl_w_coef) if ctx.needs_input_grad[0] else None
        gl = _chunk_grad(h_lose, h_ref_lose, t_lose, mask_lose, tok_lp_l_coef, tok_kl_l_coef) if ctx.needs_input_grad[1] else None
        return (gw, gl) + (None,) * 12


class ChunkedDPOKLLoss(nn.Module):
    """Exact 64-token chunked `lm_head` Reference-Anchored DPO + SFT-NLL + Reverse-KL Loss."""

    def __init__(
        self,
        *,
        beta_dpo: float = 2.0,
        beta_kl: float = 3.0,
        sft_nll_weight: float = 0.1,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.beta_dpo = float(beta_dpo)
        self.beta_kl = float(beta_kl)
        self.sft_nll_weight = float(sft_nll_weight)
        self.chunk_size = max(1, int(chunk_size))

    def forward(
        self,
        h_win: torch.Tensor,
        t_win: torch.Tensor,
        h_ref_win: torch.Tensor,
        h_lose: torch.Tensor,
        t_lose: torch.Tensor,
        h_ref_lose: torch.Tensor,
        lm_head: nn.Module,
        *,
        mask_win: torch.Tensor | None = None,
        mask_lose: torch.Tensor | None = None,
        pair_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B = int(h_win.shape[0])
        dev = h_win.device
        if mask_win is None:
            mask_win = torch.ones((B, int(h_win.shape[1])), device=dev, dtype=torch.float32)
        if mask_lose is None:
            mask_lose = torch.ones((B, int(h_lose.shape[1])), device=dev, dtype=torch.float32)
        if pair_weights is None:
            pair_weights = torch.ones((B,), device=dev, dtype=torch.float32)

        total, dpo_l, kl_l, delta = _ChunkedDPOKLFunction.apply(
            h_win, h_lose, h_ref_win, h_ref_lose, t_win, t_lose,
            mask_win, mask_lose, pair_weights, lm_head,
            self.beta_dpo, self.beta_kl, self.sft_nll_weight, self.chunk_size,
        )
        return total, {
            "total_loss": float(total.detach().item()),
            "dpo_loss": float(dpo_l.detach().item()),
            "mean_kl": max(0.0, float(kl_l.detach().item())),
            "reward_margin": float(delta.detach().item()),
            "reward_acc": float(1.0 if float(delta.detach().item()) > 0.0 else 0.0),
            "beta_kl": float(self.beta_kl),
        }


# =============================================================================
# 4. Part 2: Budget-Forced Rollout Mining + UpperLoRA SFT/DPO/Tight-KL Training
# =============================================================================

@torch.no_grad()
def _collect_part2_budget_forced_rollouts(
    model: nn.Module,
    tok: Any,
    train_tasks: list[dict[str, Any]],
    eos_list: list[int],
    *,
    think_budget: int,
    answer_budget: int = 512,
    k_rollouts: int = 2,
    bs: int = 4,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 1.0,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Mine `K=2` budget-forced `<think>` rollouts (`T=0.6`) across `n=48` disjoint `v7/v8` math/physics tasks."""
    t0 = time.perf_counter()
    prompts = [_think_prompt_for_suite(tok, it, suite="math") for it in train_tasks]
    print(
        f"\n=== [Part 2.1: Mining K={k_rollouts} Budget-Forced `<think>` Rollouts "
        f"(n={len(train_tasks)} disjoint v7/v8, TB={think_budget}, AB={answer_budget}, T={temperature}, bs={bs})] ===",
        flush=True,
    )

    by_task: list[list[dict[str, Any]]] = [[] for _ in range(len(train_tasks))]
    waves: list[dict[str, Any]] = []

    for w in range(int(k_rollouts)):
        outs = generate_batch_budget_forced_think(
            model,
            tok,
            prompts,
            think_budget=int(think_budget),
            answer_budget=int(answer_budget),
            bs=int(bs),
            eos_list=eos_list,
            label=f"P2 Mine K{w+1}/{k_rollouts}",
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            presence_penalty=float(presence_penalty),
            seed=7101 + w * 419,
            stop_on_boxed_repeat=2,
        )
        w_ok = w_nat = w_frc = w_tr = 0
        w_toks: list[int] = []
        for i, o in enumerate(outs):
            ok = _grade_v7_v8_think_aware(train_tasks[i], o["text"])
            w_ok += int(ok)
            w_nat += int(o["closed_naturally"])
            w_frc += int(o["forced_close"])
            w_tr += int(o["truncated"])
            w_toks.append(int(o["n_tokens"]))
            by_task[i].append({
                "task_id": str(train_tasks[i]["id"]),
                "prompt": prompts[i],
                "text": o["text"],
                "n_tokens": int(o["n_tokens"]),
                "think_tokens": int(o["think_tokens"]),
                "answer_tokens": int(o["answer_tokens"]),
                "closed_think": bool(o["closed_think"]),
                "closed_naturally": bool(o["closed_naturally"]),
                "forced_close": bool(o["forced_close"]),
                "truncated": bool(o["truncated"]),
                "correct": bool(ok),
            })
        n = max(1, len(train_tasks))
        wrec = {
            "wave": w + 1,
            "passed": w_ok,
            "total": len(train_tasks),
            "pass1": round(w_ok / n, 4),
            "natural_close_rate": round(w_nat / n, 4),
            "forced_close_rate": round(w_frc / n, 4),
            "trunc_rate": round(w_tr / n, 4),
            "mean_tokens": round(sum(w_toks) / n, 1),
        }
        waves.append(wrec)
        print(
            f"  [P2 Wave {w+1}/{k_rollouts}] pass={w_ok}/{len(train_tasks)} ({100*wrec['pass1']:.1f}%) | "
            f"nat_close={100*wrec['natural_close_rate']:.1f}% | forced={100*wrec['forced_close_rate']:.1f}% | "
            f"mean={wrec['mean_tokens']}t",
            flush=True,
        )

    sft_targets, dpo_pairs = build_b4c_sft_and_dpo_dataset(by_task)
    stats = {
        "n_tasks": len(train_tasks),
        "k_rollouts": int(k_rollouts),
        "think_budget": int(think_budget),
        "answer_budget": int(answer_budget),
        "waves": waves,
        "any_solved": sum(1 for rl in by_task if any(r["correct"] for r in rl)),
        "n_sft_targets": len(sft_targets),
        "n_dpo_pairs": len(dpo_pairs),
        "n_dpo_vs_fail": sum(1 for p in dpo_pairs if p["pair_type"] == "verified_concise_vs_fail"),
        "n_dpo_concise_cmp": sum(1 for p in dpo_pairs if p["pair_type"] == "concise_vs_longer_or_forced"),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }
    print(
        f"  ==> [Part 2.1 Complete] any_solved={stats['any_solved']}/{len(train_tasks)} | "
        f"sft_targets={len(sft_targets)} | dpo_pairs={len(dpo_pairs)} "
        f"(vs_fail={stats['n_dpo_vs_fail']}, concise_cmp={stats['n_dpo_concise_cmp']})",
        flush=True,
    )
    return by_task, stats


def _capture_base_layer_and_norm(
    model: Any,
    ids: torch.Tensor,
    start_layer: int,
    prompt_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen `model.model` (LoRA OFF) -> `(h_start [1, L, D], h_ref_ans [1, La, D], targets [1, La])`."""
    L = int(ids.shape[1])
    cap: list[torch.Tensor] = []

    def _hook(_mod: Any, args: tuple[Any, ...]) -> None:
        cap.append(args[0].detach())

    hh = model.model.layers[int(start_layer)].register_forward_pre_hook(_hook)
    try:
        out_base = model.model(input_ids=ids, use_cache=False)
    finally:
        hh.remove()
    h_start = cap[0]
    h_ref_ans = out_base.last_hidden_state[:, prompt_len - 1 : L - 1, :].detach()
    targets = ids[:, prompt_len:L]
    del out_base
    return h_start, h_ref_ans, targets


def _build_heldout_kl_calib_tensors(
    tok: Any,
    kl_val_tasks: list[dict[str, Any]],
    *,
    eos_id: int,
    max_seq_len: int = 512,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build held-out prose AND held-out math tokenized calibration items for exact `verified_KL <= 0.005` audit."""
    prose_items: list[dict[str, Any]] = []
    for idx, (q, a) in enumerate(HELDOUT_PROSE_CALIB):
        p_txt = _format_chat_mode(tok, [{"role": "user", "content": q}], enable_thinking=False)
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        a_ids = tok.encode(a, add_special_tokens=False) + [eos_id]
        a_ids = a_ids[: max(16, int(max_seq_len) - len(p_ids))]
        if len(p_ids) >= 4 and len(a_ids) >= 8:
            prose_items.append({
                "id": f"prose_{idx}",
                "prompt_len": len(p_ids),
                "ids": torch.tensor([p_ids + a_ids], dtype=torch.long),
            })

    math_items: list[dict[str, Any]] = []
    for it in kl_val_tasks[:6]:
        p_txt = _think_prompt_for_suite(tok, it, suite="math")
        a_txt = f"Let us identify the given quantities and compute the result step by step.\n</think>\nThe final answer is \\boxed{{{it['gold']}}}."
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        a_ids = tok.encode(a_txt, add_special_tokens=False) + [eos_id]
        a_ids = a_ids[: max(16, int(max_seq_len) - len(p_ids))]
        if len(p_ids) >= 4 and len(a_ids) >= 8:
            math_items.append({
                "id": str(it["id"]),
                "prompt_len": len(p_ids),
                "ids": torch.tensor([p_ids + a_ids], dtype=torch.long),
            })

    return prose_items, math_items


def _train_part2_concise_think_lora(
    model: nn.Module,
    tok: Any,
    loras: list[Any],
    sft_targets: list[dict[str, Any]],
    dpo_pairs: list[dict[str, Any]],
    *,
    prose_calib: list[dict[str, Any]],
    math_calib: list[dict[str, Any]],
    start_layer: int = 20,
    sft_epochs: int = 2,
    dpo_epochs: int = 2,
    lr_sft: float = 3.0e-5,
    lr_dpo: float = 2.0e-5,
    beta_dpo: float = 2.0,
    beta_kl: float = 3.0,
    kl_cap: float = 0.005,
    grad_accum: int = 4,
    lm_chunk: int = 64,
    max_seq_len: int = 2048,
) -> dict[str, Any]:
    """Train `UpperLoRA` (`20..31, rank=8`) with `ChunkedCEKLLoss` (SFT) + `ChunkedDPOKLLoss` (DPO) + `KLGuard <= 0.005`."""
    from qwen35_onpolicy_rlvr_pingpong import (
        KLGuard,
        forward_upper_h_norm,
        measure_exact_chunked_kl,
        set_loras_active,
    )

    dev = _model_device(model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>") if tok is not None and hasattr(tok, "convert_tokens_to_ids") else None
    eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(getattr(tok, "eos_token_id", 0) or 0)

    # Tokenize SFT targets (or accept pre-tokenized dicts for CPU smoke/unit tests)
    sft_tok: list[dict[str, Any]] = []
    for r in sft_targets:
        if "ids" in r and "prompt_len" in r:
            sft_tok.append(r)
            continue
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        a_ids = tok.encode(r["text"].strip(), add_special_tokens=False) + [eos_id]
        max_ans = max(32, int(max_seq_len) - len(p_ids))
        a_ids = a_ids[:max_ans]
        if len(p_ids) >= 8 and len(a_ids) >= 12:
            sft_tok.append({
                "task_id": r["task_id"],
                "prompt_len": len(p_ids),
                "ids": torch.tensor([p_ids + a_ids], dtype=torch.long),
            })

    # Tokenize DPO pairs
    dpo_tok: list[dict[str, Any]] = []
    for pr in dpo_pairs:
        if "win_ids" in pr and "lose_ids" in pr and "prompt_len" in pr:
            dpo_tok.append(pr)
            continue
        p_ids = tok.encode(pr["prompt"], add_special_tokens=False)
        w_ids = tok.encode(pr["win_text"].strip(), add_special_tokens=False) + [eos_id]
        l_ids = tok.encode(pr["lose_text"].strip(), add_special_tokens=False) + [eos_id]
        max_ans = max(32, int(max_seq_len) - len(p_ids))
        w_ids = w_ids[:max_ans]
        l_ids = l_ids[:max_ans]
        if len(p_ids) >= 8 and len(w_ids) >= 12 and len(l_ids) >= 12:
            dpo_tok.append({
                "task_id": pr["task_id"],
                "pair_weight": float(pr.get("pair_weight", 1.0)),
                "prompt_len": len(p_ids),
                "win_ids": torch.tensor([p_ids + w_ids], dtype=torch.long),
                "lose_ids": torch.tensor([p_ids + l_ids], dtype=torch.long),
            })

    if not sft_tok and not dpo_tok:
        return {
            "skipped": True,
            "reason": "no_training_examples",
            "verified_kl_prose": 0.0,
            "verified_kl_math": 0.0,
            "verified_mean_kl": 0.0,
            "kl_guard_passed": True,
        }

    t0 = time.perf_counter()
    params = [p for w in loras for p in (w.lora_a, w.lora_b)]
    kl_guard = KLGuard(kl_cap=float(kl_cap), beta_kl_init=float(beta_kl), max_consecutive_breaches=4)
    ce_crit = ChunkedCEKLLoss(beta_kl=float(beta_kl), chunk_size=int(lm_chunk))
    dpo_crit = ChunkedDPOKLLoss(beta_dpo=float(beta_dpo), beta_kl=float(beta_kl), sft_nll_weight=0.1, chunk_size=int(lm_chunk))

    rng = random.Random(20267)
    sft_logs: list[dict[str, Any]] = []
    dpo_logs: list[dict[str, Any]] = []
    opt_steps = 0
    hard_stopped = False

    # ------------------------------------------------------------------
    # Phase 2a: Concise-`<think>` SFT Distillation via `ChunkedCEKLLoss`
    # ------------------------------------------------------------------
    if sft_tok and int(sft_epochs) > 0:
        opt_sft = torch.optim.AdamW(params, lr=float(lr_sft), weight_decay=1e-3)
        for ep in range(1, int(sft_epochs) + 1):
            if hard_stopped:
                break
            order = list(range(len(sft_tok)))
            rng.shuffle(order)
            opt_sft.zero_grad()
            accum_kls: list[float] = []
            ep_ce = ep_kl = 0.0
            n_done = 0

            for step_i, idx in enumerate(order, start=1):
                sm = sft_tok[idx]
                p_len = int(sm["prompt_len"])
                ids = sm["ids"].to(dev)

                set_loras_active(loras, False)
                with torch.no_grad():
                    h_st, h_ref, tgts = _capture_base_layer_and_norm(model, ids, start_layer, p_len)

                set_loras_active(loras, True)
                pos = torch.arange(int(ids.shape[1]), device=dev, dtype=torch.long).unsqueeze(0)
                h_cur = forward_upper_h_norm(model, h_st.requires_grad_(True), start_layer, pos)[:, p_len - 1 : -1, :]

                loss, metrics = ce_crit(h_cur, tgts, h_ref, model.lm_head)
                (loss / float(grad_accum)).backward()

                accum_kls.append(metrics["mean_kl"])
                ep_ce += metrics["ce_loss"]
                ep_kl += metrics["mean_kl"]
                n_done += 1
                del ids, h_st, h_ref, h_cur, tgts, loss

                if step_i % int(grad_accum) == 0 or step_i == len(order):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt_sft.step()
                    opt_sft.zero_grad()
                    opt_steps += 1
                    b_kl = sum(accum_kls) / max(1, len(accum_kls))
                    accum_kls.clear()
                    gd = kl_guard.step(b_kl, optimizer=opt_sft, loras=loras, loss_module=None)
                    ce_crit.beta_kl = kl_guard.current_beta_kl
                    dpo_crit.beta_kl = kl_guard.current_beta_kl
                    if gd["action"] in ("scale_down", "hard_stop"):
                        print(
                            f"  [P2a SFT KLGuard {gd['action'].upper()}] kl={gd['mean_kl']:.5f} > {kl_cap} -> "
                            f"scale={gd['scale_factor']:.4f}, beta_kl={gd['beta_kl']:.2f}",
                            flush=True,
                        )
                    if gd["should_stop"]:
                        hard_stopped = True
                        break

            rec = {
                "epoch": ep,
                "n_samples": n_done,
                "mean_ce_loss": round(ep_ce / max(1, n_done), 4),
                "mean_train_kl": round(ep_kl / max(1, n_done), 6),
                "opt_steps": opt_steps,
            }
            sft_logs.append(rec)
            print(
                f"  [P2a Concise-SFT Ep {ep}/{sft_epochs}] ce={rec['mean_ce_loss']:.4f} | "
                f"train_KL={rec['mean_train_kl']:.5f} | vram={_peak_vram_mb_safe():.0f}MB",
                flush=True,
            )
            _cleanup_cuda_safe()

    # ------------------------------------------------------------------
    # Phase 2b: Tight-KL DPO/RLVR via `ChunkedDPOKLLoss`
    # ------------------------------------------------------------------
    if dpo_tok and int(dpo_epochs) > 0 and not hard_stopped:
        opt_dpo = torch.optim.AdamW(params, lr=float(lr_dpo), weight_decay=1e-3)
        for ep in range(1, int(dpo_epochs) + 1):
            if hard_stopped:
                break
            order = list(range(len(dpo_tok)))
            rng.shuffle(order)
            opt_dpo.zero_grad()
            accum_kls = []
            ep_dpo = ep_kl = ep_acc = 0.0
            n_done = 0

            for step_i, idx in enumerate(order, start=1):
                pr = dpo_tok[idx]
                p_len = int(pr["prompt_len"])
                w_ids = pr["win_ids"].to(dev)
                l_ids = pr["lose_ids"].to(dev)
                pw = torch.tensor([float(pr.get("pair_weight", 1.0))], device=dev, dtype=torch.float32)

                set_loras_active(loras, False)
                with torch.no_grad():
                    h_st_w, h_ref_w, t_w = _capture_base_layer_and_norm(model, w_ids, start_layer, p_len)
                    h_st_l, h_ref_l, t_l = _capture_base_layer_and_norm(model, l_ids, start_layer, p_len)

                set_loras_active(loras, True)
                pos_w = torch.arange(int(w_ids.shape[1]), device=dev, dtype=torch.long).unsqueeze(0)
                pos_l = torch.arange(int(l_ids.shape[1]), device=dev, dtype=torch.long).unsqueeze(0)
                h_cur_w = forward_upper_h_norm(model, h_st_w.requires_grad_(True), start_layer, pos_w)[:, p_len - 1 : -1, :]
                h_cur_l = forward_upper_h_norm(model, h_st_l.requires_grad_(True), start_layer, pos_l)[:, p_len - 1 : -1, :]

                loss, metrics = dpo_crit(h_cur_w, t_w, h_ref_w, h_cur_l, t_l, h_ref_l, model.lm_head, pair_weights=pw)
                (loss / float(grad_accum)).backward()

                accum_kls.append(metrics["mean_kl"])
                ep_dpo += metrics["dpo_loss"]
                ep_kl += metrics["mean_kl"]
                ep_acc += metrics["reward_acc"]
                n_done += 1
                del w_ids, l_ids, h_st_w, h_st_l, h_ref_w, h_ref_l, h_cur_w, h_cur_l, loss

                if step_i % int(grad_accum) == 0 or step_i == len(order):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt_dpo.step()
                    opt_dpo.zero_grad()
                    opt_steps += 1
                    b_kl = sum(accum_kls) / max(1, len(accum_kls))
                    accum_kls.clear()
                    gd = kl_guard.step(b_kl, optimizer=opt_dpo, loras=loras, loss_module=None)
                    dpo_crit.beta_kl = kl_guard.current_beta_kl
                    if gd["action"] in ("scale_down", "hard_stop"):
                        print(
                            f"  [P2b DPO KLGuard {gd['action'].upper()}] kl={gd['mean_kl']:.5f} > {kl_cap} -> "
                            f"scale={gd['scale_factor']:.4f}, beta_kl={gd['beta_kl']:.2f}",
                            flush=True,
                        )
                    if gd["should_stop"]:
                        hard_stopped = True
                        break

            rec = {
                "epoch": ep,
                "n_pairs": n_done,
                "mean_dpo_loss": round(ep_dpo / max(1, n_done), 4),
                "mean_train_kl": round(ep_kl / max(1, n_done), 6),
                "pair_reward_acc": round(ep_acc / max(1, n_done), 4),
                "opt_steps": opt_steps,
            }
            dpo_logs.append(rec)
            print(
                f"  [P2b Tight-KL DPO Ep {ep}/{dpo_epochs}] dpo={rec['mean_dpo_loss']:.4f} | "
                f"train_KL={rec['mean_train_kl']:.5f} | pair_acc={100*rec['pair_reward_acc']:.1f}% | "
                f"vram={_peak_vram_mb_safe():.0f}MB",
                flush=True,
            )
            _cleanup_cuda_safe()

    # ------------------------------------------------------------------
    # Exact Post-Training Held-Out Prose + Math KL Audit (`<= kl_cap = 0.005`!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _audit_list_kl(items: list[dict[str, Any]]) -> float:
        if not items:
            return 0.0
        vals: list[float] = []
        for it in items:
            p_len = int(it["prompt_len"])
            ids = it["ids"].to(dev)
            set_loras_active(loras, False)
            h_st, h_ref, _ = _capture_base_layer_and_norm(model, ids, start_layer, p_len)
            set_loras_active(loras, True)
            pos = torch.arange(int(ids.shape[1]), device=dev, dtype=torch.long).unsqueeze(0)
            h_cur = forward_upper_h_norm(model, h_st, start_layer, pos, use_checkpoint=False)[:, p_len - 1 : -1, :]
            vals.append(measure_exact_chunked_kl(h_cur, h_ref, model.lm_head, chunk_size=int(lm_chunk)))
            del ids, h_st, h_ref, h_cur
        return sum(vals) / max(1, len(vals))

    kl_prose = _audit_list_kl(prose_calib)
    kl_math = _audit_list_kl(math_calib)
    kl_worst = max(kl_prose, kl_math)
    post_scales = 0
    while kl_worst > float(kl_cap) and post_scales < 5:
        gd = kl_guard.step(kl_worst, loras=loras)
        post_scales += 1
        kl_prose = _audit_list_kl(prose_calib)
        kl_math = _audit_list_kl(math_calib)
        kl_worst = max(kl_prose, kl_math)
        print(
            f"  [P2 Post-Train KLGuard Scale #{post_scales}] scale={gd['scale_factor']:.4f} -> "
            f"prose_KL={kl_prose:.6f}, math_KL={kl_math:.6f}",
            flush=True,
        )

    verified_mean_kl = 0.5 * (kl_prose + kl_math) if (prose_calib and math_calib) else kl_worst
    set_loras_active(loras, True)
    return {
        "n_sft_samples": len(sft_tok),
        "n_dpo_pairs": len(dpo_tok),
        "sft_epochs": sft_logs,
        "dpo_epochs": dpo_logs,
        "opt_steps": opt_steps,
        "verified_kl_prose": round(kl_prose, 6),
        "verified_kl_math": round(kl_math, 6),
        "verified_mean_kl": round(verified_mean_kl, 6),
        "verified_max_kl": round(kl_worst, 6),
        "kl_cap": float(kl_cap),
        "kl_guard_passed": bool(kl_worst <= float(kl_cap)),
        "post_train_scales": post_scales,
        "kl_guard_summary": kl_guard.summary(),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 5. Part 3: Strict Paired Sealed Lockbox V2 Showdown (3 Arms x 3 Suites)
# =============================================================================

def _summarize_arm_metrics(items: list[dict[str, Any]], suite: str, outs: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n = max(1, len(items))
    ok_cnt = nat_cnt = frc_cnt = trunc_cnt = 0
    toks: list[int] = []
    th_toks: list[int] = []
    ans_toks: list[int] = []
    per_item: list[dict[str, Any]] = []
    for it, o in zip(items, outs):
        ok, pred = _grade_suite_think_aware(it, suite, o["text"])
        ok_cnt += int(ok)
        nat_cnt += int(o.get("closed_naturally", False))
        frc_cnt += int(o.get("forced_close", False))
        trunc_cnt += int(o.get("truncated", False))
        toks.append(int(o.get("n_tokens", 0)))
        th_toks.append(int(o.get("think_tokens", 0)))
        ans_toks.append(int(o.get("answer_tokens", 0)))
        per_item.append({
            "ok": bool(ok),
            "pred": str(pred)[:48],
            "n_tokens": int(o.get("n_tokens", 0)),
            "think_tokens": int(o.get("think_tokens", 0)),
            "answer_tokens": int(o.get("answer_tokens", 0)),
            "closed_naturally": bool(o.get("closed_naturally", False)),
            "forced_close": bool(o.get("forced_close", False)),
            "truncated": bool(o.get("truncated", False)),
        })
    summary = {
        "n": len(items),
        "ok": ok_cnt,
        "pass1": round(ok_cnt / n, 4),
        "mean_tokens": round(sum(toks) / n, 1),
        "mean_think_tokens": round(sum(th_toks) / n, 1),
        "mean_answer_tokens": round(sum(ans_toks) / n, 1),
        "natural_close_rate": round(nat_cnt / n, 4),
        "forced_close_rate": round(frc_cnt / n, 4),
        "trunc_rate": round(trunc_cnt / n, 4),
    }
    return summary, per_item


def _paired_comparison(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired McNemar test of arm B vs arm A (`wins` = B ok & A wrong, `losses` = A ok & B wrong)."""
    wins = sum(1 for a, b in zip(rows_a, rows_b) if b["ok"] and not a["ok"])
    losses = sum(1 for a, b in zip(rows_a, rows_b) if a["ok"] and not b["ok"])
    return {"wins": wins, "losses": losses, "mcnemar_p": round(_exact_mcnemar_p(wins, losses), 4)}


@torch.no_grad()
def run_part3_paired_lockbox_eval(
    model: nn.Module,
    tok: Any,
    loras: list[Any],
    by_suite: dict[str, list[dict[str, Any]]],
    eos_list: list[int],
    *,
    think_budget: int,
    answer_budget: int = 512,
    direct_max_new: int = 2048,
    n_math: int = 50,
    n_aime: int = 20,
    n_phys: int = 30,
    bs: int = 4,
    out_path: str,
    existing_part3: dict[str, Any] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Evaluate all 3 paired arms on `math_l5 (n=50)`, `aime_24_25 (n=20)`, `olympiad_physics (n=30)` with atomic saves."""
    from qwen35_onpolicy_rlvr_pingpong import set_loras_active

    part3: dict[str, Any] = dict(existing_part3 or {})
    part3["config"] = {
        "think_budget": int(think_budget),
        "answer_budget": int(answer_budget),
        "direct_max_new": int(direct_max_new),
        "decoding": "greedy (T=0.0)",
        "bs": int(bs),
    }

    suite_specs = [
        ("math_l5", by_suite["math_l5"][: int(n_math)]),
        ("aime_24_25", by_suite["aime_24_25"][: int(n_aime)]),
        ("olympiad_physics", by_suite["olympiad_physics"][: int(n_phys)]),
    ]

    for suite, items in suite_specs:
        if (
            resume
            and suite in part3
            and isinstance(part3[suite], dict)
            and all(
                k in part3[suite]
                for k in ("arm1_base_direct_2k", "arm2_base_budget_forced_think", "arm3_trained_concise_think_lora")
            )
        ):
            print(f"  [RESUME] Skipping completed Part 3 suite `{suite}` (n={len(items)})", flush=True)
            continue

        print(
            f"\n=== [Part 3: Paired Sealed Lockbox V2 — {suite} (n={len(items)}, TB={think_budget}, AB={answer_budget}, bs={bs})] ===",
            flush=True,
        )
        direct_prompts = [_direct_prompt_for_suite(tok, it, suite) for it in items]
        think_prompts = [_think_prompt_for_suite(tok, it, suite) for it in items]

        # Arm 1: Stock Qwen3.5-4B Direct CoT (`enable_thinking=False @ 2,048t`)
        set_loras_active(loras, False)
        t_a1 = time.perf_counter()
        out_a1 = _batch_gen_direct(
            model, tok, direct_prompts,
            max_new=int(direct_max_new), bs=int(bs), eos_list=eos_list,
            label=f"Arm1 Direct {suite}", seed=8101, stop_on_boxed_repeat=2,
        )
        sum_a1, rows_a1 = _summarize_arm_metrics(items, suite, out_a1)
        sum_a1["elapsed_s"] = round(time.perf_counter() - t_a1, 1)
        _cleanup_cuda_safe()

        # Arm 2: Stock Qwen3.5-4B Zero-Shot Budget-Forced `<think>`
        set_loras_active(loras, False)
        t_a2 = time.perf_counter()
        out_a2 = generate_batch_budget_forced_think(
            model, tok, think_prompts,
            think_budget=int(think_budget), answer_budget=int(answer_budget),
            bs=int(bs), eos_list=eos_list, label=f"Arm2 BaseBF {suite}",
            temperature=0.0, seed=8201, stop_on_boxed_repeat=2,
        )
        sum_a2, rows_a2 = _summarize_arm_metrics(items, suite, out_a2)
        sum_a2["elapsed_s"] = round(time.perf_counter() - t_a2, 1)
        _cleanup_cuda_safe()

        # Arm 3: Trained 7.83 MB Concise-`<think>` Upper-LoRA (`KL <= 0.005`) + Budget-Forced `<think>`
        set_loras_active(loras, True)
        t_a3 = time.perf_counter()
        out_a3 = generate_batch_budget_forced_think(
            model, tok, think_prompts,
            think_budget=int(think_budget), answer_budget=int(answer_budget),
            bs=int(bs), eos_list=eos_list, label=f"Arm3 LoRABF {suite}",
            temperature=0.0, seed=8301, stop_on_boxed_repeat=2,
        )
        sum_a3, rows_a3 = _summarize_arm_metrics(items, suite, out_a3)
        sum_a3["elapsed_s"] = round(time.perf_counter() - t_a3, 1)
        _cleanup_cuda_safe()

        paired_rows = []
        for it, r1, r2, r3 in zip(items, rows_a1, rows_a2, rows_a3):
            paired_rows.append({
                "id": str(it["id"]),
                "arm1_ok": r1["ok"], "arm2_ok": r2["ok"], "arm3_ok": r3["ok"],
                "arm1_pred": r1["pred"], "arm2_pred": r2["pred"], "arm3_pred": r3["pred"],
                "arm1_toks": r1["n_tokens"], "arm2_toks": r2["n_tokens"], "arm3_toks": r3["n_tokens"],
                "arm2_nat_close": r2["closed_naturally"], "arm3_nat_close": r3["closed_naturally"],
                "arm2_forced": r2["forced_close"], "arm3_forced": r3["forced_close"],
            })

        srec = {
            "n": len(items),
            "arm1_base_direct_2k": sum_a1,
            "arm2_base_budget_forced_think": sum_a2,
            "arm3_trained_concise_think_lora": sum_a3,
            "arm2_vs_arm1": _paired_comparison(rows_a1, rows_a2),
            "arm3_vs_arm1": _paired_comparison(rows_a1, rows_a3),
            "arm3_vs_arm2": _paired_comparison(rows_a2, rows_a3),
            "rows": paired_rows,
        }
        part3[suite] = srec
        _save_atomic_merged(out_path, "part3_eval", part3)

        print(
            f"  ==> [Part 3 {suite}] Arm1 Direct={sum_a1['ok']}/{len(items)} ({100*sum_a1['pass1']:.1f}%, {sum_a1['mean_tokens']}t) | "
            f"Arm2 BaseBF={sum_a2['ok']}/{len(items)} ({100*sum_a2['pass1']:.1f}%, {sum_a2['mean_tokens']}t, "
            f"nat={100*sum_a2['natural_close_rate']:.1f}%) | "
            f"Arm3 LoRABF={sum_a3['ok']}/{len(items)} ({100*sum_a3['pass1']:.1f}%, {sum_a3['mean_tokens']}t, "
            f"nat={100*sum_a3['natural_close_rate']:.1f}%) | "
            f"A2vA1=+{srec['arm2_vs_arm1']['wins']}/-{srec['arm2_vs_arm1']['losses']}(p={srec['arm2_vs_arm1']['mcnemar_p']}) | "
            f"A3vA1=+{srec['arm3_vs_arm1']['wins']}/-{srec['arm3_vs_arm1']['losses']}(p={srec['arm3_vs_arm1']['mcnemar_p']}) | "
            f"A3vA2=+{srec['arm3_vs_arm2']['wins']}/-{srec['arm3_vs_arm2']['losses']}(p={srec['arm3_vs_arm2']['mcnemar_p']})",
            flush=True,
        )

    # Aggregate 100-item overall paired statistics across all completed suites
    all_r1 = [{"ok": r["arm1_ok"]} for sw, _ in suite_specs if sw in part3 for r in part3[sw].get("rows", [])]
    all_r2 = [{"ok": r["arm2_ok"]} for sw, _ in suite_specs if sw in part3 for r in part3[sw].get("rows", [])]
    all_r3 = [{"ok": r["arm3_ok"]} for sw, _ in suite_specs if sw in part3 for r in part3[sw].get("rows", [])]
    n_tot = max(1, len(all_r1))
    part3["overall_paired"] = {
        "n_total": len(all_r1),
        "arm1_ok": sum(int(r["ok"]) for r in all_r1),
        "arm1_pass1": round(sum(int(r["ok"]) for r in all_r1) / n_tot, 4),
        "arm2_ok": sum(int(r["ok"]) for r in all_r2),
        "arm2_pass1": round(sum(int(r["ok"]) for r in all_r2) / n_tot, 4),
        "arm3_ok": sum(int(r["ok"]) for r in all_r3),
        "arm3_pass1": round(sum(int(r["ok"]) for r in all_r3) / n_tot, 4),
        "arm2_vs_arm1": _paired_comparison(all_r1, all_r2),
        "arm3_vs_arm1": _paired_comparison(all_r1, all_r3),
        "arm3_vs_arm2": _paired_comparison(all_r2, all_r3),
    }
    _save_atomic_merged(out_path, "part3_eval", part3)
    return part3


# =============================================================================
# 6. 100% Pure CPU-Only Deterministic Smoke Test (`--cpu-smoke`)
# =============================================================================

class _DeterministicScriptedLM(nn.Module):
    """Minimal CPU-only deterministic LM whose next token depends ONLY on non-pad sequence content.

    Used by `--cpu-smoke` and unit tests to deterministically test:
      (a) natural early `</think>` emission BEFORE `think_budget`,
      (b) forced `\n</think>\n` injection AT `think_budget` + up to `answer_budget` tokens afterward,
      (c) exact `B=2` left-padded == `B=1` unpadded parity!
    """

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        pad_id: int = 0,
        eos_id: int = 2,
        think_end_id: int = 101,
        early_trigger_tok: int = 7,
        early_close_after: int = 3,
        answer_eos_after: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.eos_id = int(eos_id)
        self.think_end_id = int(think_end_id)
        self.early_trigger_tok = int(early_trigger_tok)
        self.early_close_after = int(early_close_after)
        self.answer_eos_after = int(answer_eos_after)
        self.register_buffer("_dummy", torch.zeros(1))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L = input_ids.shape
        logits = torch.full((B, L, self.vocab_size), -10.0, device=input_ids.device)
        for b in range(B):
            if attention_mask is not None:
                seq = [int(t) for t, m in zip(input_ids[b].tolist(), attention_mask[b].tolist()) if int(m) == 1]
            else:
                seq = [int(t) for t in input_ids[b].tolist() if int(t) != self.pad_id]
            has_closed = self.think_end_id in seq
            if has_closed:
                after_idx = len(seq) - 1 - seq[::-1].index(self.think_end_id)
                post = seq[after_idx + 1 :]
                # Ignore leading newline token `100` right after `</think>` when counting answer tokens
                ans_body = [t for t in post if t != 100]
                if self.early_trigger_tok in seq and len(ans_body) >= self.answer_eos_after:
                    nxt = self.eos_id
                else:
                    nxt = 50 + (len(ans_body) % 10)
            else:
                # Count how many think tokens generated (tokens >= 10)
                n_gen = sum(1 for t in seq if t >= 10)
                if self.early_trigger_tok in seq and n_gen >= self.early_close_after:
                    nxt = self.think_end_id
                else:
                    nxt = 20 + (n_gen % 10)
            logits[b, -1, nxt] = 10.0
        return logits


def run_cpu_smoke_test() -> None:
    """100% Pure CPU-Only Verification (`--cpu-smoke`, zero GPU touch!)."""
    print("=== [Stage N-7 (Track B-4c) Pure CPU-Only Smoke Test] ===", flush=True)
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"), (
        "Run --cpu-smoke with CUDA_VISIBLE_DEVICES=-1 on Windows / '' on Linux!"
    )

    # 1. Verify Sealed Lockbox V2 SHA-256 & Disjoint v7/v8 3-way splits
    by_suite = _load_lockbox_v2()
    assert len(by_suite["math_l5"]) >= 50
    assert len(by_suite["aime_24_25"]) >= 20
    assert len(by_suite["olympiad_physics"]) >= 30
    sweep_t, train_t, kl_t = _load_disjoint_v7_v8_splits(n_sweep=20, n_train=48, n_kl_val=8, seed=20267)
    s_ids, tr_ids, kl_ids = ({x["id"] for x in sp} for sp in (sweep_t, train_t, kl_t))
    assert len(s_ids) == 20 and len(tr_ids) == 48 and len(kl_ids) == 8
    assert s_ids.isdisjoint(tr_ids) and s_ids.isdisjoint(kl_ids) and tr_ids.isdisjoint(kl_ids)
    print(
        f"[PASS] Lockbox V2 SHA-256 & 3-way disjoint v7/v8 splits: sweep={len(sweep_t)}, "
        f"train={len(train_t)}, kl_val={len(kl_t)}",
        flush=True,
    )

    # 2. Deterministic Budget-Forcing State Machine Parity Checks: (a) early natural close, (b) forced close + answer_budget, (c) B=2 left-pad == B=1
    close_seq = [100, 101, 100]  # [\n, </think>, \n]
    scripted = _DeterministicScriptedLM(
        vocab_size=128, pad_id=0, eos_id=2, think_end_id=101, early_trigger_tok=7, early_close_after=3, answer_eos_after=2
    )
    p_early = torch.tensor([[5, 7, 6]], dtype=torch.long)     # naturally emits `101` after 3 think toks, then 2 ans toks + EOS
    p_force = torch.tensor([[5, 8, 6, 9, 4]], dtype=torch.long)  # never emits `101`, hits think_budget=5 -> injects [100,101,100] -> 4 ans toks

    # (a) Natural early `</think>` NOT disrupted
    r_early = generate_budget_forced_think_tensors(
        scripted, p_early, think_budget=5, answer_budget=4, think_end_id=101, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert r_early["closed_naturally"][0] is True and r_early["forced_close"][0] is False
    assert r_early["per_item_gen_ids"][0] == [20, 21, 22, 101, 50, 51], f"Unexpected early seq: {r_early['per_item_gen_ids'][0]}"

    # (b) Hitting `think_budget=5` injects EXACT `[100, 101, 100]` and allows `answer_budget=4` tokens afterward
    r_force = generate_budget_forced_think_tensors(
        scripted, p_force, think_budget=5, answer_budget=4, think_end_id=101, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert r_force["forced_close"][0] is True and r_force["closed_naturally"][0] is False
    assert r_force["think_steps"][0] == 5 and r_force["answer_steps"][0] == 4
    assert r_force["per_item_gen_ids"][0] == [20, 21, 22, 23, 24, 100, 101, 100, 50, 51, 52, 53], (
        f"Unexpected forced seq: {r_force['per_item_gen_ids'][0]}"
    )

    # (c) Mixed `B=2` left-padded batch matches BOTH `B=1` runs token-for-token!
    b2_ids = torch.tensor([[0, 0, 5, 7, 6], [5, 8, 6, 9, 4]], dtype=torch.long)
    b2_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
    r_b2 = generate_budget_forced_think_tensors(
        scripted, b2_ids, attention_mask=b2_mask, think_budget=5, answer_budget=4, think_end_id=101, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert r_b2["per_item_gen_ids"][0] == r_early["per_item_gen_ids"][0], "B=2 row 0 mismatch vs B=1!"
    assert r_b2["per_item_gen_ids"][1] == r_force["per_item_gen_ids"][0], "B=2 row 1 mismatch vs B=1!"
    print("[PASS] Deterministic state machine: (a) natural early </think>, (b) forced \\n</think>\\n + answer_budget, (c) B=2==B=1 EXACT!", flush=True)

    # 3. Real tiny `Qwen3_5ForCausalLM` (GDN + Full Attn hybrid) `B=2` left-padded budget-forced parity on CPU!
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from qwen35_onpolicy_rlvr_pingpong import attach_upper_loras, lora_param_stats

    tcfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
    )
    torch.manual_seed(20267)
    tiny_m = Qwen3_5ForCausalLM(tcfg).eval()
    for p in tiny_m.parameters():
        p.requires_grad_(False)

    q_a = torch.randint(3, 90, (1, 10))
    q_b = torch.randint(3, 90, (1, 14))
    g_a1 = generate_budget_forced_think_tensors(
        tiny_m, q_a, think_budget=4, answer_budget=3, think_end_id=101, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    g_b1 = generate_budget_forced_think_tensors(
        tiny_m, q_b, think_budget=4, answer_budget=3, think_end_id=101, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    q_b2 = torch.cat([torch.cat([torch.zeros((1, 4), dtype=torch.long), q_a], dim=1), q_b], dim=0)
    m_b2 = torch.ones((2, 14), dtype=torch.long)
    m_b2[0, :4] = 0
    g_b2 = generate_budget_forced_think_tensors(
        tiny_m, q_b2, attention_mask=m_b2, think_budget=4, answer_budget=3, think_end_id=101, close_seq_ids=close_seq,
        eos_token_id=2, pad_token_id=0, use_cudagraph=False,
    )
    assert g_b2["per_item_gen_ids"][0] == g_a1["per_item_gen_ids"][0], "Tiny Qwen3.5 B=2 row 0 != B=1!"
    assert g_b2["per_item_gen_ids"][1] == g_b1["per_item_gen_ids"][0], "Tiny Qwen3.5 B=2 row 1 != B=1!"
    print("[PASS] Real Qwen3_5ForCausalLM (GDN+FullAttn) CPU B=2 left-padded budget-forced == B=1 EXACT!", flush=True)

    # 4. Verify `UpperLoRA` + `ChunkedCEKLLoss` + `ChunkedDPOKLLoss` + `KLGuard <= 0.005` end-to-end on CPU!
    loras = attach_upper_loras(tiny_m, start_layer=4, rank=4, alpha=8.0, lora_dtype=torch.float32)
    lstats = lora_param_stats(loras)
    fake_sft = [{"task_id": f"s{i}", "prompt_len": 8, "ids": torch.randint(3, 120, (1, 22))} for i in range(4)]
    fake_dpo = [
        {
            "task_id": f"d{i}",
            "pair_weight": 1.0,
            "prompt_len": 8,
            "win_ids": torch.randint(3, 120, (1, 20)),
            "lose_ids": torch.randint(3, 120, (1, 24)),
        }
        for i in range(4)
    ]
    fake_prose = [{"id": "p0", "prompt_len": 6, "ids": torch.randint(3, 120, (1, 18))}]
    fake_math = [{"id": "m0", "prompt_len": 6, "ids": torch.randint(3, 120, (1, 18))}]
    tr_info = _train_part2_concise_think_lora(
        tiny_m, None, loras, fake_sft, fake_dpo,
        prose_calib=fake_prose, math_calib=fake_math,
        start_layer=4, sft_epochs=1, dpo_epochs=1, kl_cap=0.005, grad_accum=2, lm_chunk=16,
    )
    assert tr_info["kl_guard_passed"] and tr_info["verified_max_kl"] <= 0.005
    print(
        f"[PASS] UpperLoRA SFT+DPO+Tight-KL CPU E2E: mods={lstats['num_modules']} | "
        f"prose_KL={tr_info['verified_kl_prose']:.6f} | math_KL={tr_info['verified_kl_math']:.6f} (<=0.005)",
        flush=True,
    )
    print("\nALL STAGE N-7 (TRACK B-4c) PURE CPU-ONLY SMOKE CHECKS PASSED!", flush=True)


# =============================================================================
# 7. Main Live GPU Pipeline (Stage N-7)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-smoke", action="store_true", help="Run 100% pure CPU-only verification smoke test and exit.")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--lora-ckpt", default="adapters/qwen35_budget_forced_think_b4c.pt")
    ap.add_argument("--sweep-budgets", default="768,1280,1792")
    ap.add_argument("--answer-budget", type=int, default=512)
    ap.add_argument("--direct-max-new", type=int, default=2048)
    ap.add_argument("--n-sweep-tasks", type=int, default=20)
    ap.add_argument("--n-train-tasks", type=int, default=48)
    ap.add_argument("--k-rollouts", type=int, default=2)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--dpo-epochs", type=int, default=2)
    ap.add_argument("--kl-cap", type=float, default=0.005)
    ap.add_argument("--n-math-eval", type=int, default=50)
    ap.add_argument("--n-aime-eval", type=int, default=20)
    ap.add_argument("--n-phys-eval", type=int, default=30)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20267)
    ap.add_argument("--out", default="results/intelligence/qwen35_track_b4c_budget_forced_think.json")
    ap.add_argument("--resume", action="store_true", help="Resume from existing atomic checkpoint JSON at --out.")
    args = ap.parse_args()

    if args.cpu_smoke:
        run_cpu_smoke_test()
        return

    t_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Lazy GPU/engine imports (never loaded during `--cpu-smoke`!)
    from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_onpolicy_rlvr_pingpong import (
        attach_upper_loras,
        load_upper_loras,
        lora_param_stats,
        save_upper_loras,
        set_loras_active,
    )

    ckpt_data = _load_json_safe(args.out) if args.resume else {}
    sweep_budgets = tuple(int(x.strip()) for x in str(args.sweep_budgets).split(",") if x.strip())

    # Load W4 Marlin Qwen3.5-4B + BF16 lm_head + CPU embed_tokens (< 5.0 GB peak VRAM!)
    model, tok = load_fast_qwen35_marlin(
        args.model_dir, lm_head_mode="bf16", cpu_embed_tokens=True, group_size=64, dtype=torch.bfloat16, device="cuda"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    eos_list = _get_eos_list(tok)
    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs_gen = int(args.bs) if left_pad_ok else 1
    think_end_id, close_seq = resolve_think_close_tokens(tok)
    print(
        f"[Stage N-7 Init] bs_gen={bs_gen} (left_pad_ok={left_pad_ok}) | "
        f"think_end_id={think_end_id} | close_seq={close_seq} ({tok.decode(close_seq)!r})",
        flush=True,
    )

    by_suite = _load_lockbox_v2()
    sweep_tasks, train_tasks, kl_val_tasks = _load_disjoint_v7_v8_splits(
        n_sweep=int(args.n_sweep_tasks), n_train=int(args.n_train_tasks), n_kl_val=8, seed=int(args.seed)
    )

    # =========================================================================
    # PART 1: Zero-Shot Hard Budget Sweep (`{768, 1280, 1792}`, `n=20` disjoint v7/v8)
    # =========================================================================
    if args.resume and isinstance(ckpt_data.get("part1_budget_sweep"), dict) and "best_think_budget" in ckpt_data["part1_budget_sweep"]:
        part1 = ckpt_data["part1_budget_sweep"]
        best_tb = int(part1["best_think_budget"])
        print(f"[RESUME] Reusing Part 1 sweep result: best_think_budget={best_tb}", flush=True)
    else:
        part1 = run_part1_budget_sweep(
            model, tok, sweep_tasks, eos_list,
            budgets=sweep_budgets, answer_budget=int(args.answer_budget), bs=bs_gen,
        )
        best_tb = int(part1["best_think_budget"])
        _save_atomic_merged(args.out, "part1_budget_sweep", part1)
    _cleanup_cuda_safe()

    # =========================================================================
    # PART 2: Concise-`<think>` Rollout Mining + UpperLoRA SFT/DPO/Tight-KL Training
    # =========================================================================
    loras = attach_upper_loras(model, start_layer=20, rank=8, alpha=16.0, lora_dtype=torch.bfloat16)
    l_stats = lora_param_stats(loras)
    print(f"\n[Part 2 Upper-LoRA Attached] layers=20..31, rank=8 | {l_stats}", flush=True)

    if (
        args.resume
        and isinstance(ckpt_data.get("part2_train"), dict)
        and os.path.exists(args.lora_ckpt)
    ):
        load_upper_loras(loras, args.lora_ckpt)
        part2_train = ckpt_data["part2_train"]
        part2_roll = ckpt_data.get("part2_rollouts", {})
        print(f"[RESUME] Loaded trained Upper-LoRA from {args.lora_ckpt} (skipping Part 2!)", flush=True)
    else:
        set_loras_active(loras, False)
        rollouts_cache_path = os.path.splitext(args.out)[0] + "_p2_rollouts_cache.json"
        if args.resume and os.path.exists(rollouts_cache_path) and isinstance(ckpt_data.get("part2_rollouts"), dict):
            by_task = _load_json_safe(rollouts_cache_path).get("by_task", [])
            part2_roll = ckpt_data["part2_rollouts"]
            print(f"[RESUME] Loaded Part 2 mined rollouts cache ({len(by_task)} tasks)", flush=True)
        else:
            by_task, part2_roll = _collect_part2_budget_forced_rollouts(
                model, tok, train_tasks, eos_list,
                think_budget=best_tb, answer_budget=int(args.answer_budget),
                k_rollouts=int(args.k_rollouts), bs=bs_gen, temperature=0.6, top_p=0.95,
            )
            _save_atomic_json(rollouts_cache_path, {"by_task": by_task})
            _save_atomic_merged(args.out, "part2_rollouts", part2_roll)
            _cleanup_cuda_safe()

        sft_targets, dpo_pairs = build_b4c_sft_and_dpo_dataset(by_task)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(tok.eos_token_id)
        prose_calib, math_calib = _build_heldout_kl_calib_tensors(tok, kl_val_tasks, eos_id=eos_id)

        print(
            f"\n=== [Part 2.2: Training 7.83 MB Upper-LoRA (SFT={len(sft_targets)} + DPO={len(dpo_pairs)}, "
            f"KL <= {args.kl_cap})] ===",
            flush=True,
        )
        train_res = _train_part2_concise_think_lora(
            model, tok, loras, sft_targets, dpo_pairs,
            prose_calib=prose_calib, math_calib=math_calib,
            start_layer=20, sft_epochs=int(args.sft_epochs), dpo_epochs=int(args.dpo_epochs),
            kl_cap=float(args.kl_cap), grad_accum=4, lm_chunk=64, max_seq_len=2048,
        )
        save_upper_loras(
            loras,
            args.lora_ckpt,
            {
                "start_layer": 20,
                "rank": 8,
                "alpha": 16.0,
                "best_think_budget": best_tb,
                "answer_budget": int(args.answer_budget),
                "lora_stats": l_stats,
                "train_info": train_res,
            },
        )
        part2_train = {"lora_ckpt": args.lora_ckpt, "lora_stats": l_stats, "training": train_res}
        _save_atomic_merged(args.out, "part2_train", part2_train)
        print(
            f"  ==> [Part 2.2 Complete] Saved -> {args.lora_ckpt} | "
            f"prose_KL={train_res['verified_kl_prose']:.6f} | math_KL={train_res['verified_kl_math']:.6f} | "
            f"passed={train_res['kl_guard_passed']}",
            flush=True,
        )
    _cleanup_cuda_safe()

    # =========================================================================
    # PART 3: Strict Paired Sealed Lockbox V2 Showdown (3 Arms x 3 Suites)
    # =========================================================================
    part3 = run_part3_paired_lockbox_eval(
        model, tok, loras, by_suite, eos_list,
        think_budget=best_tb,
        answer_budget=int(args.answer_budget),
        direct_max_new=int(args.direct_max_new),
        n_math=int(args.n_math_eval),
        n_aime=int(args.n_aime_eval),
        n_phys=int(args.n_phys_eval),
        bs=bs_gen,
        out_path=args.out,
        existing_part3=ckpt_data.get("part3_eval") if args.resume else None,
        resume=bool(args.resume),
    )

    tr_info = part2_train.get("training", {})
    summary = {
        "benchmark": "Stage N-7 (Track B-4c): Hard </think> Budget-Forcing + Concise-<think> Upper-LoRA (KL<=0.005)",
        "best_think_budget": best_tb,
        "answer_budget": int(args.answer_budget),
        "lora_ckpt": args.lora_ckpt,
        "lora_bf16_mb": l_stats.get("bf16_equiv_mb", 7.83),
        "verified_kl_prose": tr_info.get("verified_kl_prose", 0.0),
        "verified_kl_math": tr_info.get("verified_kl_math", 0.0),
        "verified_mean_kl": tr_info.get("verified_mean_kl", 0.0),
        "kl_guard_passed": tr_info.get("kl_guard_passed", False),
        "overall_paired": part3.get("overall_paired", {}),
        "per_suite": {
            sw: {
                "arm1_base_direct_2k": f"{part3[sw]['arm1_base_direct_2k']['ok']}/{part3[sw]['n']}",
                "arm2_base_budget_forced": f"{part3[sw]['arm2_base_budget_forced_think']['ok']}/{part3[sw]['n']}",
                "arm3_trained_lora": f"{part3[sw]['arm3_trained_concise_think_lora']['ok']}/{part3[sw]['n']}",
                "arm2_vs_arm1": part3[sw]["arm2_vs_arm1"],
                "arm3_vs_arm1": part3[sw]["arm3_vs_arm1"],
                "arm3_vs_arm2": part3[sw]["arm3_vs_arm2"],
            }
            for sw in ("math_l5", "aime_24_25", "olympiad_physics")
            if sw in part3
        },
        "peak_vram_mb": _peak_vram_mb_safe(),
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    _save_atomic_merged(args.out, "summary", summary)
    print(
        f"\n[Stage N-7 (Track B-4c)] COMPLETE! Peak VRAM={summary['peak_vram_mb']:.0f}MB | "
        f"Elapsed={summary['elapsed_min']:.1f}m | Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
