"""Zero-Leakage Latent World-Model Co-Pilot Evaluator on Sealed Lockbox `math_l5` (`eval_world_model_copilot_math.py`).

Evaluates a `< 1.5M`-param `LatentWorldModelCopilot` sitting alongside 100% frozen
`Qwen3-4B` + `CoDA PingPong` (`adapters/coda_pingpong_rlvr_v1/final`) on competition math:

  1. **Strict Zero-Leakage Disjoint Split:**
       - Train (`--n-train`, default `50`): deterministically sampled clean verifiable problems
         from `data/authentic_math.jsonl`, explicitly verified for ZERO normalized-string overlap
         AND `< 0.25` word 6-gram Jaccard similarity against `data/lockbox_v2_77777.jsonl`.
       - Test (`--n-test`, default `50`): cryptographically sealed `math_l5` split from
         `data/lockbox_v2_77777.jsonl` via `load_sealed_lockbox_v2`.
  2. **VRAM-Safe Batched Harvesting & Incremental Caching (RTX 4070 8 GB, peak < 6.0 GB):**
       - Generates `K=4` sampled rollouts (`T=0.65, top_p=0.95`) + `K=1` greedy test baseline
         in batches (`--gen-bs 8`, OOM auto-fallback).
       - Extracts chunked 64-token middle-core frozen stem hidden states (`fwd_states[6]` / layer 17)
         via `compute_stem(..., return_ref_logits=False, return_ref_hidden=True)` at `B=4` plus
         chunked-`lm_head` per-prefix length-normalized token logprobs (`@128t..@512t, full`).
       - Caches harvested trajectories & hidden chunks to `--cache-dir` (`.pt` + `.jsonl`).
  3. **Head-to-Head Critic & Early-Prefix Pruning Showdown (`@128t, @192t, @256t, @384t, @512t, full`):**
       - `K=1 Greedy`
       - `Random-of-4`
       - `Logprob-of-4`
       - `Static-Probe-of-4` (matched-parameter control, NO world model)
       - `WorldModel-NoSIGReg-of-4` (`sigreg_weight=0.0`)
       - `WorldModel-SIGReg-of-4` (`sigreg_weight=0.20`, 3-step autonomous lookahead + surprise)
       - Plus `Oracle Pass@4`, early-prefix outcome AUROC, exact McNemar p-values, latent
         effective rank (`SIGReg` vs `NoSIGReg`), exact compute-savings multiplier, and
         surprise/value-gated early-abort Pareto routing curve!

Usage:
  # 0-GPU CPU smoke verification (< 15s):
  CUDA_VISIBLE_DEVICES="" python -u eval_world_model_copilot_math.py --tiny-smoke --out /tmp/wm_copilot_smoke.json

  # Full RTX 4070 8 GB evaluation on sealed Lockbox math_l5 (n=50):
  python -u eval_world_model_copilot_math.py --n-train 50 --n-test 50 --k-samples 4 --max-new-tokens 1280
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from eval.datasets import _extract_boxed
from eval.score import _norm_math
from eval_frontier_hard import _format_chat
from eval_lockbox_v2 import grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3, wrap_with_pingpong_adapter
from step_jepa import latent_effective_rank
from world_model_copilot import (
    LatentWorldModelCopilot,
    StaticPrefixCritic,
    WorldModelCopilotConfig,
    count_parameters,
)

PREFIX_CUTOFFS: list[tuple[str, int | None]] = [
    ("@128t", 128),
    ("@192t", 192),
    ("@256t", 256),
    ("@384t", 384),
    ("@512t", 512),
    ("full", None),
]

SELECTOR_ARMS: tuple[str, ...] = (
    "K=1 Greedy",
    "Random-of-4",
    "Logprob-of-4",
    "Static-Probe-of-4",
    "WorldModel-NoSIGReg-of-4",
    "WorldModel-SIGReg-of-4",
)


# --------------------------------------------------------------------------- #
# Strict Zero-Leakage Overlap Guard & Disjoint Dataset Loaders
# --------------------------------------------------------------------------- #
def normalize_question_text(text: str) -> str:
    """Canonical lowercase alphanumeric string for exact-overlap checks."""
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def word_ngrams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    """Extract lowercase word n-grams for near-duplicate overlap checks."""
    toks = re.findall(r"[a-z0-9]+", str(text or "").lower())
    if not toks:
        return set()
    if len(toks) < n:
        return {tuple(toks)}
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard_6gram(q1: str, q2: str) -> float:
    """Word 6-gram Jaccard similarity between two question texts."""
    s1 = word_ngrams(q1, n=6)
    s2 = word_ngrams(q2, n=6)
    if not s1 or not s2:
        return 0.0
    inter = len(s1 & s2)
    if inter == 0:
        return 0.0
    return float(inter) / float(len(s1 | s2))


def assert_zero_overlap(
    train_items: list[dict[str, Any]],
    test_items: list[dict[str, Any]],
    *,
    max_jaccard_threshold: float = 0.25,
) -> dict[str, Any]:
    """Verify ZERO normalized-string overlap AND `< max_jaccard_threshold` 6-gram Jaccard."""
    test_norms = [normalize_question_text(it["question"]) for it in test_items]
    test_norm_set = set(test_norms)
    test_grams = [word_ngrams(it["question"], n=6) for it in test_items]

    exact_matches = 0
    max_j = 0.0
    worst_pair: tuple[str, str] | None = None

    for tr in train_items:
        q_tr = str(tr["question"])
        n_tr = normalize_question_text(q_tr)
        if n_tr in test_norm_set:
            exact_matches += 1
            raise AssertionError(f"Zero-leakage violation: exact question overlap for train id={tr.get('id')}")
        g_tr = word_ngrams(q_tr, n=6)
        if not g_tr:
            continue
        for te, g_te in zip(test_items, test_grams):
            if not g_te:
                continue
            inter = len(g_tr & g_te)
            if inter > 0:
                j = float(inter) / float(len(g_tr | g_te))
                if j > max_j:
                    max_j = j
                    worst_pair = (str(tr.get("id")), str(te.get("id")))
                if j >= max_jaccard_threshold:
                    raise AssertionError(
                        f"Zero-leakage violation: 6-gram Jaccard={j:.3f} >= {max_jaccard_threshold} "
                        f"between train={tr.get('id')} and test={te.get('id')}"
                    )

    return {
        "exact_matches": exact_matches,
        "max_6gram_jaccard": round(max_j, 5),
        "threshold_6gram_jaccard": float(max_jaccard_threshold),
        "worst_pair": list(worst_pair) if worst_pair else None,
        "n_train": len(train_items),
        "n_test_checked": len(test_items),
        "pairs_checked": len(train_items) * len(test_items),
    }


def _strip_authmath_suffix(user_text: str) -> str:
    """Strip trailing CoT instruction from `authentic_math.jsonl` so `item_messages_v2` doesn't duplicate it."""
    s = str(user_text or "").strip()
    s = re.sub(
        r"\s*Think step by step,\s*then give the final answer in \\boxed\{\}\.?\s*$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    return s.strip()


def _is_clean_verifiable_gold(gold: str) -> bool:
    """Filter for crisp numeric/symbolic boxed answers matching MATH-L5 grading."""
    g = str(gold or "").strip()
    if not g or len(g) > 24 or "\n" in g:
        return False
    if "http" in g or "\\text{" in g:
        return False
    norm = _norm_math(g)
    if not norm or len(norm) > 22:
        return False
    if len(g.split()) > 3:
        return False
    # Require a digit, standard math expression, or single uppercase choice letter
    if re.search(r"[0-9]|\\frac|\\sqrt|\\pi", g) or re.fullmatch(r"[A-E]", norm):
        return True
    return False


def load_sealed_math_l5_test(n_test: int = 50) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load exact sealed Lockbox V2 `math_l5` test split + full Lockbox math bank for leakage checks."""
    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    math_l5 = list(by_suite["math_l5"])
    all_lockbox_math = list(by_suite["math_l5"]) + list(by_suite.get("aime_24_25", []))
    return math_l5[: min(n_test, len(math_l5))], all_lockbox_math


def load_disjoint_authentic_math_train(
    n_train: int = 50,
    lockbox_check_items: list[dict[str, Any]] | None = None,
    *,
    seed: int = 2026,
    jsonl_path: str | None = None,
    max_jaccard_threshold: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically sample `n_train` clean math problems from `authentic_math.jsonl` with 0 overlap."""
    path = jsonl_path or os.path.join(ROOT, "data", "authentic_math.jsonl")
    check_items = lockbox_check_items if lockbox_check_items is not None else load_sealed_math_l5_test(50)[1]
    check_norms = {normalize_question_text(it["question"]) for it in check_items}
    check_grams = [word_ngrams(it["question"], n=6) for it in check_items]

    candidates: list[dict[str, Any]] = []
    seen_train_norms: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            msgs = r.get("messages") or []
            if len(msgs) < 3:
                continue
            user_raw = str(msgs[1].get("content", ""))
            asst_raw = str(msgs[2].get("content", ""))
            if "http" in user_raw or "http" in asst_raw or "![" in user_raw or "![" in asst_raw:
                continue
            meta = r.get("meta") or {}
            if int(meta.get("verified", 0)) < 2:
                continue
            q = _strip_authmath_suffix(user_raw)
            if not (40 <= len(q) <= 700):
                continue
            gold = _extract_boxed(asst_raw)
            if not gold or not _is_clean_verifiable_gold(gold):
                continue
            nq = normalize_question_text(q)
            if not nq or nq in seen_train_norms or nq in check_norms:
                continue
            gq = word_ngrams(q, n=6)
            if any(
                (len(gq & cg) / float(len(gq | cg))) >= max_jaccard_threshold
                for cg in check_grams
                if gq and cg
            ):
                continue
            seen_train_norms.add(nq)
            candidates.append({
                "id": str(r.get("id", f"authmath-{len(candidates)}")),
                "category": "math_bench",
                "suite": "math_l5",
                "question": q,
                "gold": gold.strip(),
                "meta": {
                    "source": meta.get("source", "authentic_math"),
                    "problem_type": meta.get("problem_type", "unknown"),
                    "verified": meta.get("verified", 2),
                },
            })

    if len(candidates) < n_train:
        raise RuntimeError(f"Only found {len(candidates)} clean disjoint authentic_math items, need {n_train}")

    rng = random.Random(int(seed))
    rng.shuffle(candidates)
    picked = candidates[:n_train]
    audit = assert_zero_overlap(picked, check_items, max_jaccard_threshold=max_jaccard_threshold)
    return picked, audit


# --------------------------------------------------------------------------- #
# Pure-NumPy Metrics: AUROC & Exact Two-Sided McNemar Test
# --------------------------------------------------------------------------- #
def compute_auroc(y_true: np.ndarray | list[int], y_score: np.ndarray | list[float]) -> float:
    """Rank-based AUROC with exact tie handling (returns NaN if single-class)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s[order[j]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = ranks[y == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def mcnemar_exact_p(a_correct: list[int], b_correct: list[int]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test comparing paired binary outcomes A vs B."""
    assert len(a_correct) == len(b_correct)
    b_only_a = sum(1 for a, b in zip(a_correct, b_correct) if a == 1 and b == 0)
    c_only_b = sum(1 for a, b in zip(a_correct, b_correct) if a == 0 and b == 1)
    n_disc = b_only_a + c_only_b
    if n_disc == 0:
        return {"a_wins": 0, "b_wins": 0, "discordant": 0, "p_value": 1.0}
    k = min(b_only_a, c_only_b)
    # Two-sided exact binomial tail P(X <= k) + P(X >= n - k) with p = 0.5
    tail = sum(math.comb(n_disc, j) for j in range(k + 1)) * (0.5 ** n_disc)
    p_val = min(1.0, 2.0 * tail)
    return {
        "a_wins": int(b_only_a),
        "b_wins": int(c_only_b),
        "discordant": int(n_disc),
        "p_value": round(float(p_val), 6),
    }


# --------------------------------------------------------------------------- #
# Frozen Model Loader (Real Qwen3-4B + CoDA PingPong OR 0-GPU Tiny Smoke)
# --------------------------------------------------------------------------- #
def _load_frozen_llm(args: argparse.Namespace) -> tuple[Any, Any, bool, int, str]:
    """Load frozen LLM + tokenizer. Returns `(model, tok, is_looped, hidden_size, model_tag)`."""
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        tok_dir = os.path.join(ROOT, "adapters", "native_mg_v2_final")
        tok = AutoTokenizer.from_pretrained(tok_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        torch.manual_seed(int(args.seed))
        base_m = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(tok),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=2048,
            )
        ).eval()
        pp_cfg = PingPongConfig(
            core_start=1,
            core_end=3,
            num_passes=3,
            max_passes=5,
            t_max=5,
            entry_rank=4,
            mixer_rank=4,
            rev_mixer_rank=4,
            lora_rank=4,
            coda_lora_rank=4,
            coda_lora_layers=1,
            coda_feedback=True,
            coda_fb_rank=4,
        )
        model = PingPongLoopedQwen3(base_m, cfg=pp_cfg).eval()
        for p in model.parameters():
            p.requires_grad = False
        return model, tok, True, 32, "tiny_smoke_pp4"

    from looped_qwen3 import load_raw_4bit_base, wrap_with_loop_adapter
    from train_native_rlvr import load_native_model
    from win_nommap_loader import windows_nommap_safetensors

    adapter_arg = None if (not args.adapter or str(args.adapter).lower() == "none") else args.adapter
    loop_arg = None if (not args.loop_adapter or str(args.loop_adapter).lower() == "none") else args.loop_adapter

    with windows_nommap_safetensors():
        if adapter_arg is None:
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
        else:
            base_m, tok = load_native_model(args.base_model, adapter_dir=adapter_arg, lora_r=16, load_in_4bit=True)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    is_looped = bool(loop_arg)
    if is_looped:
        cfg_p = os.path.join(loop_arg, "loop_config.json")
        arch_str = json.load(open(cfg_p, encoding="utf-8")).get("arch", "") if os.path.exists(cfg_p) else ""
        if arch_str == "pingpong_looped_qwen3":
            model: Any = wrap_with_pingpong_adapter(
                base_m,
                loop_adapter_dir=loop_arg,
                num_passes=int(args.num_passes),
                loop_cd_omega=float(args.loop_cd_omega),
            )
        else:
            model = wrap_with_loop_adapter(
                base_m,
                loop_adapter_dir=loop_arg,
                num_passes=int(args.num_passes),
                loop_cd_omega=float(args.loop_cd_omega),
            )
        hidden_size = int(model.hidden_size)
    else:
        model = base_m
        hidden_size = int(model.config.hidden_size)

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    tag_src = f"{args.base_model}|{adapter_arg}|{loop_arg}|T={args.num_passes}|w={args.loop_cd_omega}"
    tag_hash = hashlib.sha1(tag_src.encode("utf-8")).hexdigest()[:8]
    short_loop = os.path.basename(os.path.dirname(loop_arg)) if loop_arg and os.path.basename(loop_arg) == "final" else (os.path.basename(loop_arg) if loop_arg else "base")
    return model, tok, is_looped, hidden_size, f"{short_loop}_T{args.num_passes}_{tag_hash}"


# --------------------------------------------------------------------------- #
# VRAM-Safe Batched On-Policy Rollout Harvesting + Frozen Stem Chunking
# --------------------------------------------------------------------------- #
def _generate_batch_safe(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    is_looped: bool,
    num_passes: int,
    omega: float,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    gen_bs: int,
) -> list[tuple[list[int], list[int], str]]:
    """Generate completions in OOM-safe batches. Returns `(prompt_ids, comp_ids, text)` per prompt."""
    dev = next(model.workspace_entry.parameters()).device if is_looped else next(model.parameters()).device
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id)

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    prompt_tok_lens = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    results: list[tuple[list[int], list[int], str] | None] = [None] * len(prompts)
    cur_bs = max(1, int(gen_bs))
    pos = 0
    t0 = time.time()

    while pos < len(order):
        # Length-adaptive VRAM cap: prevents Windows WDDM Shared-GPU PCIe thrashing (>6.8 GiB) on long math_l5 prompts!
        lead_len = prompt_tok_lens[order[pos]]
        if dev.type == "cuda":
            if lead_len > 320:
                eff_bs = 1
            elif lead_len > 180:
                eff_bs = min(cur_bs, 2)
            else:
                eff_bs = min(cur_bs, 4)
        else:
            eff_bs = cur_bs
        # Also avoid mixing a very long prompt into a bs=4 batch
        idxs = order[pos : pos + eff_bs]
        if dev.type == "cuda" and len(idxs) > 1:
            max_in_b = max(prompt_tok_lens[i] for i in idxs)
            if max_in_b > 320:
                idxs = idxs[:1]
            elif max_in_b > 180 and len(idxs) > 2:
                idxs = idxs[:2]
        tb = time.time()
        try:
            enc = tok(
                [prompts[i] for i in idxs],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
                add_special_tokens=False,
            ).to(dev)
            in_len = int(enc["input_ids"].shape[1])

            with torch.no_grad():
                if is_looped:
                    out_ids = model.generate(
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_new_tokens=int(max_new_tokens),
                        num_passes=int(num_passes),
                        loop_cd_omega=float(omega),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        eos_token_id=eos_id,
                        pad_token_id=pad_id,
                        use_cudagraph=(dev.type == "cuda" and len(idxs) == 1),
                    )
                else:
                    do_sample = temperature > 0.0
                    gen_kw: dict[str, Any] = {
                        "input_ids": enc["input_ids"],
                        "attention_mask": enc["attention_mask"],
                        "max_new_tokens": int(max_new_tokens),
                        "do_sample": do_sample,
                        "use_cache": True,
                        "eos_token_id": eos_id,
                        "pad_token_id": pad_id,
                    }
                    if do_sample:
                        gen_kw["temperature"] = float(temperature)
                        gen_kw["top_p"] = float(top_p)
                    out_ids = model.generate(**gen_kw)

            batch_toks = 0
            for r_i, orig_i in enumerate(idxs):
                mask_row = enc["attention_mask"][r_i]
                p_ids = enc["input_ids"][r_i][mask_row == 1].detach().cpu().tolist()
                raw_new = out_ids[r_i, in_len:].detach().cpu().tolist()
                # Trim trailing pad tokens (preserve up to and including first EOS if generated)
                c_ids: list[int] = []
                for tid in raw_new:
                    if tid == pad_id and pad_id != eos_id:
                        break
                    c_ids.append(int(tid))
                    if tid == eos_id:
                        break
                if not c_ids:
                    c_ids = [eos_id]
                batch_toks += len(c_ids)
                text = tok.decode(c_ids, skip_special_tokens=True).strip()
                results[orig_i] = (p_ids, c_ids, text)

            pos += len(idxs)
            vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
            b_dt = max(1e-3, time.time() - tb)
            print(
                f"  [gen] {pos:3d}/{len(order)} | bs={len(idxs)} in={in_len:3d}t | "
                f"{batch_toks:4d}t in {b_dt:5.1f}s ({batch_toks/b_dt:5.1f} tok/s) | peak_vram={vram_mb:.0f} MB",
                flush=True,
            )
            del enc, out_ids
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"  [harvest] CUDA OOM -> reducing gen_bs to {cur_bs}", flush=True)

    dt = max(1e-3, time.time() - t0)
    tot_toks = sum(len(r[1]) for r in results if r is not None)
    print(f"  [harvest-gen] {len(prompts)} rollouts ({tot_toks} tok in {dt:.1f}s = {tot_toks/dt:.1f} tok/s)", flush=True)
    return [r for r in results if r is not None]


@torch.no_grad()
def _extract_stem_chunks_and_logprobs(
    model: Any,
    sequences: list[tuple[list[int], list[int]]],
    *,
    is_looped: bool,
    pad_id: int,
    chunk_tokens: int = 64,
    hidden_layer_idx: int = 6,
    ext_bs: int = 4,
    lm_head_chunk: int = 128,
) -> list[dict[str, Any]]:
    """Extract frozen stem chunked hidden states (`fwd_states[6]`) + per-cutoff logprobs at `B=4`.

    Zero VRAM blowup: calls `compute_stem(..., return_ref_logits=False, return_ref_hidden=True)`
    and evaluates `lm_head` only in tiny `lm_head_chunk=128` slices over completion positions!
    """
    dev = next(model.workspace_entry.parameters()).device if is_looped else next(model.parameters()).device
    lm_head = model.causallm.lm_head if is_looped else model.lm_head

    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i][0]) + len(sequences[i][1]))
    extracted: list[dict[str, Any] | None] = [None] * len(sequences)
    cur_bs = max(1, int(ext_bs))
    pos = 0

    while pos < len(order):
        idxs = order[pos : pos + cur_bs]
        try:
            full_seqs = [sequences[i][0] + sequences[i][1] for i in idxs]
            max_len = max(len(s) for s in full_seqs)
            B = len(idxs)
            input_ids = torch.full((B, max_len), int(pad_id), dtype=torch.long, device=dev)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            for r_i, s in enumerate(full_seqs):
                L = len(s)
                input_ids[r_i, :L] = torch.tensor(s, dtype=torch.long, device=dev)
                attn_mask[r_i, :L] = 1

            if is_looped:
                stem = model.compute_stem(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    return_ref_logits=False,
                    return_ref_hidden=True,
                )
                fwd_states = stem.get("fwd_states")
                if fwd_states:
                    l_idx = min(int(hidden_layer_idx), len(fwd_states) - 1)
                    h_mid = fwd_states[l_idx]
                else:
                    h_mid = stem["s0"]
                h_final = stem["ref_hidden"]
            else:
                out = model.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                hs = out.hidden_states
                mid_i = min(len(hs) - 1, max(1, len(hs) // 2))
                h_mid = hs[mid_i]
                h_final = out.last_hidden_state

            for r_i, orig_i in enumerate(idxs):
                p_ids, c_ids = sequences[orig_i]
                lp = len(p_ids)
                lc = len(c_ids)

                # Prompt vector h_q: mean-pooled middle-core hidden state over prompt tokens
                h_q = h_mid[r_i, :lp, :].float().mean(dim=0).to(torch.float16).cpu()  # [H]

                # Step chunk vectors H_steps: mean-pooled every `chunk_tokens` completion tokens
                comp_h = h_mid[r_i, lp : lp + lc, :].float()  # [lc, H]
                chunks: list[torch.Tensor] = []
                chunk_end_toks: list[int] = []
                for c0 in range(0, lc, max(1, int(chunk_tokens))):
                    c1 = min(lc, c0 + max(1, int(chunk_tokens)))
                    chunks.append(comp_h[c0:c1].mean(dim=0))
                    chunk_end_toks.append(int(c1))
                h_steps = torch.stack(chunks, dim=0).to(torch.float16).cpu()  # [S, H]

                # Exact per-token logprobs over completion tokens via tiny chunked lm_head
                # Position `lp + j - 1` predicts completion token `c_ids[j]`
                pred_h = h_final[r_i, lp - 1 : lp + lc - 1, :]  # [lc, H]
                tgt_ids = input_ids[r_i, lp : lp + lc]          # [lc]
                tok_lps_parts: list[torch.Tensor] = []
                for t0 in range(0, lc, max(1, int(lm_head_chunk))):
                    t1 = min(lc, t0 + max(1, int(lm_head_chunk)))
                    logits_sl = lm_head(pred_h[t0:t1]).float()  # [chunk, V]
                    logp_sl = F.log_softmax(logits_sl, dim=-1)
                    gathered = logp_sl.gather(-1, tgt_ids[t0:t1].unsqueeze(-1)).squeeze(-1)
                    tok_lps_parts.append(gathered.cpu())
                    del logits_sl, logp_sl
                tok_lps = torch.cat(tok_lps_parts, dim=0)  # [lc]

                logprob_by_cutoff: dict[str, float] = {}
                for cname, ctok in PREFIX_CUTOFFS:
                    n_use = lc if ctok is None else max(1, min(lc, int(ctok)))
                    logprob_by_cutoff[cname] = float(tok_lps[:n_use].mean().item())

                extracted[orig_i] = {
                    "h_q": h_q,
                    "h_steps": h_steps,
                    "chunk_end_toks": chunk_end_toks,
                    "n_tokens": int(lc),
                    "logprob_by_cutoff": logprob_by_cutoff,
                }

            pos += len(idxs)
            del input_ids, attn_mask, h_mid, h_final
            if is_looped:
                del stem
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"  [extract] CUDA OOM -> reducing ext_bs to {cur_bs}", flush=True)

    return [e for e in extracted if e is not None]


def _inject_smoke_labels_if_degenerate(records: list[dict[str, Any]], seed: int = 2026) -> bool:
    """For `--tiny-smoke` ONLY: if random 4-layer Qwen3 gets 0% on all rollouts, assign deterministic
    latent-correlated binary labels so critic training & AUROC verification remain non-degenerate."""
    vals = [int(r["correct"]) for r in records]
    if 0 < sum(vals) < len(vals):
        return False
    # Deterministic linear hyperplane on chunk hidden states so WorldModel + StaticProbe see real signal
    h_dim = int(records[0]["h_steps"].shape[-1])
    gen = torch.Generator().manual_seed(int(seed) + 77)
    w = torch.randn(h_dim, generator=gen)
    scores: list[float] = []
    for r in records:
        hs = r["h_steps"].float()
        # Correlate outcome with late-step latent direction (testing multi-step lookahead!)
        tail = hs[-1] if hs.shape[0] > 0 else r["h_q"].float()
        scores.append(float((tail @ w).item()))
    med = float(np.median(scores))
    for r, sc in zip(records, scores):
        r["correct"] = bool(sc > med)
    # Ensure at least one positive and one negative
    if all(r["correct"] for r in records) or not any(r["correct"] for r in records):
        for idx, r in enumerate(records):
            r["correct"] = bool(idx % 2 == 0)
    return True


def harvest_or_load_split(
    split_name: str,
    items: list[dict[str, Any]],
    *,
    model: Any,
    tok: Any,
    is_looped: bool,
    args: argparse.Namespace,
    model_tag: str,
    include_greedy: bool,
) -> dict[str, Any]:
    """Harvest rollouts + frozen stem chunks + logprobs, with incremental `.pt` + `.jsonl` caching."""
    os.makedirs(args.cache_dir, exist_ok=True)
    cache_key = (
        f"{split_name}_{model_tag}_n{len(items)}_K{args.k_samples}"
        f"_max{args.max_new_tokens}_ch{args.chunk_tokens}_s{args.seed}"
    )
    pt_path = os.path.join(args.cache_dir, f"{cache_key}.pt")
    jsonl_path = os.path.join(args.cache_dir, f"{cache_key}.jsonl")

    if (not args.no_cache) and os.path.exists(pt_path):
        print(f"[cache] Loaded {split_name} harvest from {pt_path}", flush=True)
        return torch.load(pt_path, map_location="cpu", weights_only=False)

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    prompt_strs = [_format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False) for it in items]

    # 1. Optional K=1 greedy baseline (on test split)
    greedy_records: list[dict[str, Any]] = []
    if include_greedy:
        print(f"[harvest:{split_name}] Generating K=1 greedy baseline ({len(items)} items)...", flush=True)
        g_gen = _generate_batch_safe(
            model, tok, prompt_strs,
            is_looped=is_looped,
            num_passes=int(args.num_passes),
            omega=float(args.loop_cd_omega),
            max_new_tokens=int(args.max_new_tokens),
            temperature=0.0,
            top_p=1.0,
            gen_bs=int(args.gen_bs),
        )
        for idx, (it, (p_ids, c_ids, txt)) in enumerate(zip(items, g_gen)):
            ok, ak = grade_item_v2(it, "math_l5", txt)
            greedy_records.append({
                "item_idx": idx,
                "id": it["id"],
                "correct": bool(ok),
                "ans_key": ak,
                "n_tokens": len(c_ids),
                "response": txt,
            })

    # 2. K diverse sampled rollouts per problem
    K = int(args.k_samples)
    flat_prompts: list[str] = []
    flat_meta: list[tuple[int, int]] = []
    for idx, p_str in enumerate(prompt_strs):
        for k_i in range(K):
            flat_prompts.append(p_str)
            flat_meta.append((idx, k_i))

    print(
        f"[harvest:{split_name}] Generating K={K} sampled rollouts ({len(flat_prompts)} total, "
        f"temp={args.temperature}, top_p={args.top_p}, max_new={args.max_new_tokens})...",
        flush=True,
    )
    torch.manual_seed(int(args.seed) + (101 if split_name == "train" else 202))
    sampled_gen = _generate_batch_safe(
        model, tok, flat_prompts,
        is_looped=is_looped,
        num_passes=int(args.num_passes),
        omega=float(args.loop_cd_omega),
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        gen_bs=int(args.gen_bs),
    )

    print(f"[extract:{split_name}] Extracting frozen stem fwd_states[{args.hidden_layer_idx}] chunks & logprobs...", flush=True)
    ext_list = _extract_stem_chunks_and_logprobs(
        model,
        [(p_ids, c_ids) for (p_ids, c_ids, _) in sampled_gen],
        is_looped=is_looped,
        pad_id=pad_id,
        chunk_tokens=int(args.chunk_tokens),
        hidden_layer_idx=int(args.hidden_layer_idx),
        ext_bs=int(args.ext_bs),
    )

    sampled_records: list[dict[str, Any]] = []
    for (idx, k_i), (_, _, txt), ext in zip(flat_meta, sampled_gen, ext_list):
        it = items[idx]
        ok, ak = grade_item_v2(it, "math_l5", txt)
        sampled_records.append({
            "item_idx": int(idx),
            "sample_idx": int(k_i),
            "id": it["id"],
            "correct": bool(ok),
            "ans_key": ak,
            "n_tokens": int(ext["n_tokens"]),
            "chunk_end_toks": ext["chunk_end_toks"],
            "logprob_by_cutoff": ext["logprob_by_cutoff"],
            "h_q": ext["h_q"],
            "h_steps": ext["h_steps"],
            "response": txt,
        })

    synthetic_labels = False
    if args.tiny_smoke:
        synthetic_labels = _inject_smoke_labels_if_degenerate(sampled_records, seed=int(args.seed))
        if include_greedy and synthetic_labels:
            # Make greedy match sample 0's synthetic correctness for consistent smoke comparison
            for idx, gr in enumerate(greedy_records):
                gr["correct"] = bool(sampled_records[idx * K]["correct"])

    payload = {
        "split": split_name,
        "model_tag": model_tag,
        "n_items": len(items),
        "k_samples": K,
        "chunk_tokens": int(args.chunk_tokens),
        "max_new_tokens": int(args.max_new_tokens),
        "synthetic_smoke_labels": bool(synthetic_labels),
        "items": [{"id": it["id"], "gold": it["gold"], "question": it["question"]} for it in items],
        "greedy": greedy_records,
        "sampled": sampled_records,
    }
    torch.save(payload, pt_path)
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for r in sampled_records:
            jf.write(json.dumps({
                "item_idx": r["item_idx"],
                "sample_idx": r["sample_idx"],
                "id": r["id"],
                "correct": r["correct"],
                "ans_key": r["ans_key"],
                "n_tokens": r["n_tokens"],
                "n_chunks": int(r["h_steps"].shape[0]),
                "logprob_by_cutoff": r["logprob_by_cutoff"],
                "response": r["response"][:500],
            }, ensure_ascii=False) + "\n")
    print(f"[cache] Saved {split_name} harvest -> {pt_path} & {jsonl_path}", flush=True)
    return payload


# --------------------------------------------------------------------------- #
# Critic Training (Disjoint Train / 10% Problem-Disjoint Internal Val Split)
# --------------------------------------------------------------------------- #
def _collate_trajectories(
    recs: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.LongTensor, torch.Tensor]:
    B = len(recs)
    H = int(recs[0]["h_q"].shape[-1])
    lengths = [int(r["h_steps"].shape[0]) for r in recs]
    S_max = max(1, max(lengths))
    h_q = torch.stack([r["h_q"].float() for r in recs], dim=0).to(device)
    h_steps = torch.zeros((B, S_max, H), dtype=torch.float32, device=device)
    for i, r in enumerate(recs):
        L = lengths[i]
        h_steps[i, :L, :] = r["h_steps"].float().to(device)
    len_t = torch.tensor(lengths, dtype=torch.long, device=device)
    y_t = torch.tensor([1.0 if r["correct"] else 0.0 for r in recs], dtype=torch.float32, device=device)
    return h_q, h_steps, len_t, y_t


def train_critic(
    name: str,
    model: LatentWorldModelCopilot | StaticPrefixCritic,
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train a critic strictly on disjoint `authentic_math` trajectories with val early stopping."""
    t0 = time.time()
    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.1)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    last_train_metrics: dict[str, float] = {}

    for ep in range(1, int(epochs) + 1):
        model.train()
        order = list(range(len(train_recs)))
        rng.shuffle(order)
        ep_tot, ep_jepa, ep_sig, ep_val, n_steps = 0.0, 0.0, 0.0, 0.0, 0

        for b0 in range(0, len(order), max(1, int(batch_size))):
            batch = [train_recs[i] for i in order[b0 : b0 + max(1, int(batch_size))]]
            hq, hs, lens, ys = _collate_trajectories(batch, device)
            opt.zero_grad(set_to_none=True)
            out = model.compute_loss(hq, hs, lens, ys)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_tot += float(loss.item())
            ep_jepa += float(out["l_jepa"].item())
            ep_sig += float(out["l_sigreg"].item())
            ep_val += float(out["l_val"].item())
            n_steps += 1
        sched.step()

        last_train_metrics = {
            "loss": round(ep_tot / max(1, n_steps), 4),
            "l_jepa": round(ep_jepa / max(1, n_steps), 4),
            "l_sigreg": round(ep_sig / max(1, n_steps), 4),
            "l_val": round(ep_val / max(1, n_steps), 4),
        }

        # Validation early-stopping check
        model.eval()
        with torch.no_grad():
            hq_v, hs_v, lens_v, ys_v = _collate_trajectories(val_recs, device)
            v_out = model.compute_loss(hq_v, hs_v, lens_v, ys_v)
            val_loss = float(v_out["l_val"].item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    elapsed = round(time.time() - t0, 2)
    print(
        f"  [train:{name:22s}] params={count_parameters(model):,} best_ep={best_epoch}/{epochs} "
        f"best_val_bce={best_val_loss:.4f} train={last_train_metrics} ({elapsed}s)",
        flush=True,
    )
    return {
        "name": name,
        "params": count_parameters(model),
        "best_epoch": int(best_epoch),
        "best_val_bce": round(best_val_loss, 4),
        "final_train": last_train_metrics,
        "elapsed_s": elapsed,
    }


# --------------------------------------------------------------------------- #
# Multi-Cutoff Evaluation, Effective Rank Audit, & Early-Abort Pareto Routing
# --------------------------------------------------------------------------- #
def _prefix_chunk_count(rec: dict[str, Any], cutoff_toks: int | None) -> int:
    """Number of completed step chunks available at token budget `cutoff_toks`."""
    total_chunks = int(rec["h_steps"].shape[0])
    if cutoff_toks is None:
        return total_chunks
    end_toks: list[int] = rec["chunk_end_toks"]
    cnt = sum(1 for et in end_toks if et <= cutoff_toks)
    return max(1, min(total_chunks, cnt))


def _compute_pruning_cost(
    groups: list[list[dict[str, Any]]],
    picked_indices: list[int],
    greedy_lens: list[int],
    cutoff_toks: int | None,
) -> dict[str, float]:
    """Compute exact token budget & compute-savings multiplier for early-prefix pruning."""
    tot_pruned = 0
    tot_full_bo4 = 0
    for grp, pick_k in zip(groups, picked_indices):
        lens = [int(r["n_tokens"]) for r in grp]
        tot_full_bo4 += sum(lens)
        if cutoff_toks is None:
            tot_pruned += sum(lens)
        else:
            c = int(cutoff_toks)
            # Pay min(c, len_k) for all K branches, plus remaining max(0, len_{k*} - c) ONLY for winner!
            tot_pruned += sum(min(c, l) for l in lens) + max(0, lens[pick_k] - c)

    n = max(1, len(groups))
    avg_pruned = tot_pruned / n
    avg_bo4 = tot_full_bo4 / n
    avg_k1 = (sum(greedy_lens) / len(greedy_lens)) if greedy_lens else (avg_bo4 / max(1, len(groups[0])))
    avg_k1 = max(1.0, avg_k1)
    return {
        "avg_tokens_pruned": round(avg_pruned, 1),
        "avg_tokens_full_bo4": round(avg_bo4, 1),
        "avg_tokens_k1": round(avg_k1, 1),
        "cost_vs_k1": round(avg_pruned / avg_k1, 3),
        "savings_multiplier_vs_bo4": round(avg_bo4 / max(1.0, avg_pruned), 3),
    }


@torch.no_grad()
def evaluate_all_critics(
    test_payload: dict[str, Any],
    critics: dict[str, LatentWorldModelCopilot | StaticPrefixCritic],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate all 6 selector arms at every prefix cutoff + effective rank + early-abort routing."""
    n_items = int(test_payload["n_items"])
    K = int(test_payload["k_samples"])
    greedy_recs = test_payload["greedy"]
    sampled_recs = test_payload["sampled"]

    groups: list[list[dict[str, Any]]] = [[] for _ in range(n_items)]
    for r in sampled_recs:
        groups[int(r["item_idx"])].append(r)
    for grp in groups:
        grp.sort(key=lambda x: int(x["sample_idx"]))

    greedy_correct = [int(bool(g["correct"])) for g in greedy_recs]
    greedy_lens = [int(g["n_tokens"]) for g in greedy_recs]
    k1_acc = sum(greedy_correct) / max(1, n_items)
    random_acc = sum(sum(int(bool(r["correct"])) for r in grp) / max(1, len(grp)) for grp in groups) / max(1, n_items)
    oracle_flags = [int(any(r["correct"] for r in grp)) for grp in groups]
    oracle_acc = sum(oracle_flags) / max(1, n_items)

    # Pre-score every (cutoff, critic_name, item, k)
    cutoff_results: dict[str, Any] = {}
    cached_scores_for_routing: dict[str, dict[str, list[list[float]]]] = {}

    for cname, ctok in PREFIX_CUTOFFS:
        # Collect per-item scores for Logprob + all 3 trained critics
        scores_by_arm: dict[str, list[list[float]]] = {
            "Logprob-of-4": [],
            "Static-Probe-of-4": [],
            "WorldModel-NoSIGReg-of-4": [],
            "WorldModel-SIGReg-of-4": [],
        }
        surprise_wm_sig: list[float] = []
        y_flat: list[int] = []

        critic_arm_map = [
            ("Static-Probe-of-4", critics["Static-Probe"]),
            ("WorldModel-NoSIGReg-of-4", critics["WorldModel-NoSIGReg"]),
            ("WorldModel-SIGReg-of-4", critics["WorldModel-SIGReg"]),
        ]

        for grp in groups:
            lp_row: list[float] = []
            arm_rows: dict[str, list[float]] = {a: [] for a, _ in critic_arm_map}
            for r in grp:
                y_flat.append(int(bool(r["correct"])))
                lp_row.append(float(r["logprob_by_cutoff"][cname]))
                n_ch = _prefix_chunk_count(r, ctok)
                hq = r["h_q"].float().to(device)
                hs = r["h_steps"][:n_ch].float().to(device)
                for arm_label, crit in critic_arm_map:
                    sc = crit.score_prefix(hq, hs)
                    arm_rows[arm_label].append(float(sc["combined_score"]))
                    if arm_label == "WorldModel-SIGReg-of-4":
                        surprise_wm_sig.append(float(sc["mean_surprise"]))
            scores_by_arm["Logprob-of-4"].append(lp_row)
            for arm_label, _ in critic_arm_map:
                scores_by_arm[arm_label].append(arm_rows[arm_label])

        if cname in ("@192t", "@256t"):
            cached_scores_for_routing[cname] = scores_by_arm

        # Compute accuracy, AUROC, picked indices, and paired binary outcomes per arm
        arm_accuracy: dict[str, float] = {
            "K=1 Greedy": round(k1_acc, 4),
            "Random-of-4": round(random_acc, 4),
        }
        arm_auroc: dict[str, float | None] = {}
        arm_outcomes: dict[str, list[int]] = {"K=1 Greedy": greedy_correct}
        arm_picks: dict[str, list[int]] = {}

        for arm_label, rows in scores_by_arm.items():
            flat_scores = [s for row in rows for s in row]
            auroc_val = compute_auroc(y_flat, flat_scores)
            arm_auroc[arm_label] = None if math.isnan(auroc_val) else round(auroc_val, 4)
            picks = [int(np.argmax(row)) for row in rows]
            outs = [int(bool(grp[pk]["correct"])) for grp, pk in zip(groups, picks)]
            arm_picks[arm_label] = picks
            arm_outcomes[arm_label] = outs
            arm_accuracy[arm_label] = round(sum(outs) / max(1, n_items), 4)

        wm_sig_out = arm_outcomes["WorldModel-SIGReg-of-4"]
        mcnemar = {
            "wm_sigreg_vs_k1_greedy": mcnemar_exact_p(wm_sig_out, greedy_correct),
            "wm_sigreg_vs_logprob": mcnemar_exact_p(wm_sig_out, arm_outcomes["Logprob-of-4"]),
            "wm_sigreg_vs_static_probe": mcnemar_exact_p(wm_sig_out, arm_outcomes["Static-Probe-of-4"]),
            "wm_sigreg_vs_wm_nosigreg": mcnemar_exact_p(wm_sig_out, arm_outcomes["WorldModel-NoSIGReg-of-4"]),
        }

        compute_savings = _compute_pruning_cost(
            groups, arm_picks["WorldModel-SIGReg-of-4"], greedy_lens, ctok
        )
        # Surprise separation diagnostic (mean surprise on wrong vs right trajectories)
        surp_pos = [s for s, y in zip(surprise_wm_sig, y_flat) if y == 1]
        surp_neg = [s for s, y in zip(surprise_wm_sig, y_flat) if y == 0]

        cutoff_results[cname] = {
            "cutoff_tokens": ctok,
            "selector_accuracy": arm_accuracy,
            "oracle_pass_at_k": round(oracle_acc, 4),
            "auroc": arm_auroc,
            "mcnemar": mcnemar,
            "compute_savings": compute_savings,
            "wm_sigreg_mean_surprise_correct": round(float(np.mean(surp_pos)), 4) if surp_pos else None,
            "wm_sigreg_mean_surprise_wrong": round(float(np.mean(surp_neg)), 4) if surp_neg else None,
        }

    # Latent Effective Rank Audit on sealed test trajectories (`SIGReg` vs `NoSIGReg` vs `Static`)
    rank_audit: dict[str, Any] = {}
    for crit_key, crit in critics.items():
        z_enc_list: list[torch.Tensor] = []
        z_roll_list: list[torch.Tensor] = []
        for r in sampled_recs:
            hq = r["h_q"].float().to(device)
            hs = r["h_steps"].float().to(device)
            out = crit.score_prefix(hq, hs, return_latents=True)
            z_enc_list.append(out["z_steps"].reshape(-1, crit.cfg.latent_dim).cpu())
            if "z_rollout" in out:
                z_roll_list.append(out["z_rollout"].reshape(-1, crit.cfg.latent_dim).cpu())
        z_enc_all = torch.cat(z_enc_list, dim=0)
        entry: dict[str, Any] = {"encoded_z": latent_effective_rank(z_enc_all)}
        if z_roll_list:
            z_roll_all = torch.cat(z_roll_list, dim=0)
            entry["lookahead_z_hat"] = latent_effective_rank(z_roll_all)
        rank_audit[crit_key] = entry

    # Surprise/Value-Gated Early Abort & Compute Routing Pareto Curve
    routing_curves: dict[str, Any] = {}
    for cname in ("@192t", "@256t"):
        if cname not in cached_scores_for_routing:
            continue
        ctok = dict(PREFIX_CUTOFFS)[cname]
        assert ctok is not None
        scores_map = cached_scores_for_routing[cname]
        per_arm_curve: dict[str, list[dict[str, float]]] = {}

        for arm_label in ("WorldModel-SIGReg-of-4", "Static-Probe-of-4", "Logprob-of-4"):
            rows = scores_map[arm_label]
            # Use empirical quantiles of branch-0 scores so routing thresholds are calibrated for every arm
            b0_scores = [row[0] for row in rows]
            quantiles = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            pts: list[dict[str, float]] = []
            for q in quantiles:
                if q == 0.0:
                    tau = -1e9  # Always accept branch 0 (1.0x cost)
                elif q == 1.0:
                    tau = 1e9   # Always expand to K branches at cutoff C
                else:
                    tau = float(np.quantile(b0_scores, q))
                n_ok = 0
                n_rebranch = 0
                tot_toks = 0
                for grp, row in zip(groups, rows):
                    lens = [int(r["n_tokens"]) for r in grp]
                    if row[0] >= tau:
                        # High value / low surprise -> keep branch 0 without expanding others!
                        pick_k = 0
                        tot_toks += lens[0]
                    else:
                        # Low value / high surprise -> abort branch 0 & expand K branches to cutoff C!
                        n_rebranch += 1
                        pick_k = int(np.argmax(row))
                        tot_toks += sum(min(ctok, l) for l in lens) + max(0, lens[pick_k] - ctok)
                    n_ok += int(bool(grp[pick_k]["correct"]))
                avg_toks = tot_toks / max(1, n_items)
                avg_k1 = max(1.0, sum(greedy_lens) / max(1, len(greedy_lens)))
                pts.append({
                    "rebranch_quantile": round(q, 2),
                    "threshold": round(tau, 4) if abs(tau) < 1e6 else (float("-inf") if tau < 0 else float("inf")),
                    "rebranch_rate": round(n_rebranch / max(1, n_items), 4),
                    "accuracy": round(n_ok / max(1, n_items), 4),
                    "avg_tokens": round(avg_toks, 1),
                    "cost_vs_k1": round(avg_toks / avg_k1, 3),
                })
            per_arm_curve[arm_label] = pts
        routing_curves[cname] = per_arm_curve

    return {
        "n_test": n_items,
        "k_samples": K,
        "k1_greedy_acc": round(k1_acc, 4),
        "random_of_k_acc": round(random_acc, 4),
        "oracle_pass_at_k": round(oracle_acc, 4),
        "by_cutoff": cutoff_results,
        "latent_effective_rank": rank_audit,
        "early_abort_routing": routing_curves,
    }


def _print_summary_table(report: dict[str, Any]) -> None:
    ev = report["evaluation"]
    print("\n" + "=" * 102)
    print(
        f"Latent World-Model Co-Pilot Showdown on Sealed Lockbox math_l5 "
        f"(n_test={ev['n_test']}, K={ev['k_samples']}, Oracle Pass@{ev['k_samples']}={100*ev['oracle_pass_at_k']:.1f}%)"
    )
    print("=" * 102)
    hdr = (
        f"{'Cutoff':7s} | {'K=1':6s} | {'Rand':6s} | {'LogP':6s} | {'Static':6s} | "
        f"{'WM-NoS':6s} | {'WM-SIG':6s} | {'AUROC':6s} | {'Cost':6s} | {'Save':5s} | {'p(K1)'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for cname, _ in PREFIX_CUTOFFS:
        c = ev["by_cutoff"][cname]
        acc = c["selector_accuracy"]
        auroc = c["auroc"]["WorldModel-SIGReg-of-4"]
        auroc_s = f"{auroc:.3f}" if auroc is not None else "  nan"
        cs = c["compute_savings"]
        pv = c["mcnemar"]["wm_sigreg_vs_k1_greedy"]["p_value"]
        print(
            f"{cname:7s} | {100*acc['K=1 Greedy']:5.1f}% | {100*acc['Random-of-4']:5.1f}% | "
            f"{100*acc['Logprob-of-4']:5.1f}% | {100*acc['Static-Probe-of-4']:5.1f}% | "
            f"{100*acc['WorldModel-NoSIGReg-of-4']:5.1f}% | {100*acc['WorldModel-SIGReg-of-4']:5.1f}% | "
            f"{auroc_s:6s} | {cs['cost_vs_k1']:5.2f}x | {cs['savings_multiplier_vs_bo4']:4.2f}x | {pv:.4f}"
        )
    rk = ev["latent_effective_rank"]
    print("-" * len(hdr))
    print(
        f"Latent Effective Rank -> WM-SIGReg: enc={rk['WorldModel-SIGReg']['encoded_z']['effective_rank']}, "
        f"rollout={rk['WorldModel-SIGReg']['lookahead_z_hat']['effective_rank']} | "
        f"WM-NoSIGReg: enc={rk['WorldModel-NoSIGReg']['encoded_z']['effective_rank']}, "
        f"rollout={rk['WorldModel-NoSIGReg']['lookahead_z_hat']['effective_rank']}"
    )
    print("=" * 102 + "\n", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track 2: Frozen Qwen3-4B + CoDA PingPong Latent World-Model Co-Pilot")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default="none", help="Optional base PEFT adapter or 'none'")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--loop-cd-omega", type=float, default=0.0)
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--chunk-tokens", type=int, default=64)
    ap.add_argument("--hidden-layer-idx", type=int, default=6)
    ap.add_argument("--gen-bs", type=int, default=8)
    ap.add_argument("--ext-bs", type=int, default=4)
    ap.add_argument("--latent-dim", type=int, default=256)
    ap.add_argument("--lookahead-k", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--critic-bs", type=int, default=16)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "world_model", "world_model_copilot_math50.json"))
    ap.add_argument("--tiny-smoke", action="store_true", help="0-GPU CPU end-to-end smoke test (< 15s)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    t_start = time.time()
    args = parse_args(argv)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        args.n_train = min(args.n_train, 6)
        args.n_test = min(args.n_test, 6)
        args.k_samples = 4
        args.max_new_tokens = 64
        args.chunk_tokens = 16
        args.gen_bs = 24
        args.ext_bs = 12
        args.latent_dim = 32
        args.epochs = 8
        args.critic_bs = 10
        if args.cache_dir is None:
            args.cache_dir = os.path.join("/tmp" if os.name != "nt" else os.environ.get("TEMP", "."), "wm_copilot_smoke_cache")
    elif args.cache_dir is None:
        args.cache_dir = os.path.join(ROOT, "results", "world_model", "cache")

    # 1. Strict zero-leakage disjoint split
    test_items, lockbox_math_bank = load_sealed_math_l5_test(n_test=int(args.n_test))
    train_items, overlap_audit = load_disjoint_authentic_math_train(
        n_train=int(args.n_train),
        lockbox_check_items=lockbox_math_bank,
        seed=int(args.seed),
    )
    print(
        f"[split] Disjoint train={len(train_items)} (authentic_math) | sealed test={len(test_items)} (lockbox math_l5) "
        f"| overlap exact={overlap_audit['exact_matches']}, max_6gram_jacc={overlap_audit['max_6gram_jaccard']}",
        flush=True,
    )

    # 2. Load frozen LLM + harvest (or load cached) on-policy trajectories
    model, tok, is_looped, llm_hidden, model_tag = _load_frozen_llm(args)
    train_harvest = harvest_or_load_split(
        "train", train_items,
        model=model, tok=tok, is_looped=is_looped, args=args, model_tag=model_tag, include_greedy=False,
    )
    test_harvest = harvest_or_load_split(
        "test", test_items,
        model=model, tok=tok, is_looped=is_looped, args=args, model_tag=model_tag, include_greedy=True,
    )

    # Free frozen LLM before critic training if desired (keeps peak VRAM ultra-low!)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Problem-disjoint 90/10 internal split of `authentic_math` train rollouts for early stopping
    n_train_items = int(train_harvest["n_items"])
    n_val_items = max(1, int(round(0.10 * n_train_items)))
    item_ids = list(range(n_train_items))
    random.Random(int(args.seed) + 999).shuffle(item_ids)
    val_item_set = set(item_ids[:n_val_items])

    tr_recs = [r for r in train_harvest["sampled"] if int(r["item_idx"]) not in val_item_set]
    va_recs = [r for r in train_harvest["sampled"] if int(r["item_idx"]) in val_item_set]
    critic_dev = torch.device("cuda" if (torch.cuda.is_available() and not args.tiny_smoke) else "cpu")

    # 4. Build & train 3 matched-parameter critics strictly on disjoint `authentic_math`
    d_lat = int(args.latent_dim)
    attn_dim = min(128, max(32, d_lat // 2))
    ffn_dim = min(192, max(64, (d_lat * 3) // 4))
    max_steps = max(32, math.ceil(int(args.max_new_tokens) / max(1, int(args.chunk_tokens))) + 4)

    cfg_sig = WorldModelCopilotConfig(
        llm_hidden_size=llm_hidden,
        latent_dim=d_lat,
        attn_dim=attn_dim,
        num_heads=4,
        ffn_dim=ffn_dim,
        num_layers=2,
        lookahead_k=int(args.lookahead_k),
        max_steps=max_steps,
        sigreg_weight=0.20,
    )
    cfg_nosig = WorldModelCopilotConfig(
        llm_hidden_size=llm_hidden,
        latent_dim=d_lat,
        attn_dim=attn_dim,
        num_heads=4,
        ffn_dim=ffn_dim,
        num_layers=2,
        lookahead_k=int(args.lookahead_k),
        max_steps=max_steps,
        sigreg_weight=0.0,
    )
    cfg_static = WorldModelCopilotConfig(
        llm_hidden_size=llm_hidden,
        latent_dim=d_lat,
        attn_dim=attn_dim,
        num_heads=4,
        ffn_dim=ffn_dim,
        num_layers=2,
        lookahead_k=int(args.lookahead_k),
        max_steps=max_steps,
        sigreg_weight=0.0,
    )

    critics: dict[str, LatentWorldModelCopilot | StaticPrefixCritic] = {
        "Static-Probe": StaticPrefixCritic(cfg_static),
        "WorldModel-NoSIGReg": LatentWorldModelCopilot(cfg_nosig),
        "WorldModel-SIGReg": LatentWorldModelCopilot(cfg_sig),
    }

    print(
        f"[train] Training 3 critics on {len(tr_recs)} train / {len(va_recs)} val trajectories "
        f"(device={critic_dev}, H_llm={llm_hidden}, D_lat={d_lat})...",
        flush=True,
    )
    train_summaries: dict[str, Any] = {}
    for c_name, crit in critics.items():
        train_summaries[c_name] = train_critic(
            c_name, crit, tr_recs, va_recs,
            epochs=int(args.epochs),
            batch_size=int(args.critic_bs),
            lr=float(args.critic_lr),
            seed=int(args.seed),
            device=critic_dev,
        )

    # 5. Evaluate all 6 selector arms at every prefix cutoff on sealed Lockbox `math_l5`
    eval_report = evaluate_all_critics(test_harvest, critics, device=critic_dev)

    report = {
        "experiment": "track2_latent_world_model_copilot_math_l5",
        "tiny_smoke": bool(args.tiny_smoke),
        "model_tag": model_tag,
        "config": {
            "base_model": "tiny_smoke_qwen3_4layer" if args.tiny_smoke else args.base_model,
            "adapter": args.adapter,
            "loop_adapter": args.loop_adapter,
            "num_passes": int(args.num_passes),
            "loop_cd_omega": float(args.loop_cd_omega),
            "n_train": int(args.n_train),
            "n_test": int(args.n_test),
            "k_samples": int(args.k_samples),
            "max_new_tokens": int(args.max_new_tokens),
            "chunk_tokens": int(args.chunk_tokens),
            "hidden_layer_idx": int(args.hidden_layer_idx),
            "llm_hidden_size": int(llm_hidden),
            "latent_dim": d_lat,
            "lookahead_k": int(args.lookahead_k),
            "seed": int(args.seed),
            "synthetic_smoke_labels": bool(
                train_harvest.get("synthetic_smoke_labels") or test_harvest.get("synthetic_smoke_labels")
            ),
        },
        "zero_overlap_audit": overlap_audit,
        "train_harvest_stats": {
            "n_trajectories": len(train_harvest["sampled"]),
            "pass_rate": round(
                sum(int(bool(r["correct"])) for r in train_harvest["sampled"])
                / max(1, len(train_harvest["sampled"])),
                4,
            ),
            "avg_tokens": round(
                sum(int(r["n_tokens"]) for r in train_harvest["sampled"]) / max(1, len(train_harvest["sampled"])),
                1,
            ),
        },
        "critic_training": train_summaries,
        "evaluation": eval_report,
        "elapsed_s": round(time.time() - t_start, 2),
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    _print_summary_table(report)
    print(f"[done] Saved full report -> {args.out} ({report['elapsed_s']}s)", flush=True)
    return report


if __name__ == "__main__":
    main()
