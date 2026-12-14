"""Track I-2: World-Model-Weighted Adaptive Search (`WM-Maj@5` + Selective `@384t` Escalation)
at Full `2,048t` Budget on Sealed Lockbox V2 `math_l5 (n=50)`.

Zero-Waste 3-Step Scientific Pipeline breaking past our `62.0% (31/50)` `Coda-PP-v1` champion:
  1. **Zero-Waste Greedy Scoring & 5-Fold World-Model Ensemble:**
       - Trains our 5-fold regularized `LatentWorldModelCopilot` (`SIGReg=0.10`, `lr=3e-4`,
         `wd=0.10`, `dropout=0.25`, `~1.36M` params) strictly on cached disjoint `authentic_math`
         rollouts (verified for 0 exact overlap & `< 0.25` 6-gram Jaccard vs Sealed Lockbox V2).
       - Loads the 50 cached `K=1 Greedy` `Coda-PP-v1` (`T=3, omega=0.15, max_new=2048`) traces
         (`31/50 = 62.0%`), enforces exact `50/50` item-ID & regrade alignment, extracts frozen
         middle-core stem chunks (`fwd_states[6]`, `64t` chunks) + exact completion logprobs
         (cached to `results/intelligence/cache/`), and scores every greedy trace at `@384t` & `full`.
  2. **Adaptive Escalation (`--escalate-frac 0.50`, `@384t` online vs `full` post-draft trigger):**
       - Ranks items by `V_worldmodel(@384t)` (or `V_worldmodel(full)`) and spawns `K=4` diverse
         sampled `2,048t` `T=3, omega=0.15` rollouts (`temp=0.70, top_p=0.95`) ONLY on the hardest
         bottom `escalate_frac` items.
       - Note on decoding: `adaptive_reverse_inference.generate_self_speculative` is strictly greedy
         (`argmax`), so sampled rollouts use length-adaptive VRAM-safe batched decoding (`bs=4` for
         `<=180t`, `bs=2` for `<=320t`, `bs=1` + CUDAGraph for `>320t`; peak `< 5.8 GiB`) with
         automatic OOM backoff and per-item incremental `.ckpt.pt` checkpointing so no rollout is
         ever lost.
  3. **Head-to-Head 6-Arm Showdown + `Oracle Pass@5`:**
       On `{1 Greedy + 4 Sampled}` for escalated items (keeping `K=1 Greedy` untouched on confident
       items):
         - `K=1 Greedy` (`31/50 = 62.0%`, `1.00x` baseline)
         - `Maj@5` (unweighted self-consistency over normalized extracted math answers; tie-break by greedy/order)
         - `LP-Bo5` (logprob Best-of-5)
         - `LP-Maj@5` (logprob-weighted majority vote via `softmax(beta * mean_logprob)`)
         - `WM-Bo5` (WorldModel Best-of-5)
         - `WM-Maj@5` (WorldModel-weighted majority vote via `exp(beta * V_worldmodel)`, default
           `beta=2.0` + full sensitivity sweep over `beta in (0.0, 1.0, 2.0, 4.0)`)
         - Plus `Oracle Pass@5`, exact two-sided McNemar p-values (`+wins / -losses`), exact token
           compute multiplier (`cost_vs_k1`), and `@384t` vs `full` trigger comparison!

Usage:
  # 0-GPU CPU smoke verification (< 15s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_wm_adaptive_search_2048.py \
      --tiny-smoke --out /tmp/wm_search_smoke.json

  # Full RTX 4070 8 GB run on Sealed Lockbox V2 math_l5 (n=50, 2,048t):
  /home/rdcdt/vllm-venv/bin/python -u eval_wm_adaptive_search_2048.py \
      --n-test 50 --max-new-tokens 2048 --k-samples 4 --escalate-frac 0.50 \
      --trigger-mode prefix384 --out results/intelligence/wm_adaptive_search_math50_2048.json
"""
from __future__ import annotations

import argparse
import gc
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

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from eval.datasets import _extract_boxed
from eval.score import _norm_math
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_world_model_copilot_math import (
    PREFIX_CUTOFFS,
    _collate_trajectories,
    _extract_stem_chunks_and_logprobs,
    _load_frozen_llm,
    _prefix_chunk_count,
    assert_zero_overlap,
    compute_auroc,
    load_disjoint_authentic_math_train,
    load_sealed_math_l5_test,
    mcnemar_exact_p,
)
from train_native_rlvr import is_degenerate
from world_model_copilot import (
    LatentWorldModelCopilot,
    WorldModelCopilotConfig,
    count_parameters,
)

DEFAULT_TRAIN_CACHE = os.path.join(
    "results",
    "world_model",
    "cache",
    "train_coda_pingpong_rlvr_v1_T3_d950061f_n50_K4_max1280_ch64_s2026.pt",
)
DEFAULT_GREEDY_PREDS = os.path.join(
    "results",
    "lockbox_v2_n50",
    "coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_math_l5_preds.jsonl",
)
DEFAULT_CACHE_DIR = os.path.join("results", "intelligence", "cache")
DEFAULT_OUT_JSON = os.path.join("results", "intelligence", "wm_adaptive_search_math50_2048.json")

ARM_NAMES: tuple[str, ...] = (
    "K=1 Greedy",
    "Maj@5",
    "LP-Bo5",
    "LP-Maj@5",
    "WM-Bo5",
    "WM-Maj@5",
)
BETA_SWEEP_VALUES: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0)


# --------------------------------------------------------------------------- #
# Normalized Math Answer Extraction & Weighted Majority Voting
# --------------------------------------------------------------------------- #
_EXPLICIT_ANS_RE = re.compile(
    r"(?:=>\s*ANS:|final\s+answer(?:\s+is)?\s*[:=]?|the\s+answer\s+is\s*[:=]?)\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)


def normalize_math_answer(raw: str | None) -> str:
    """Canonical normalization of an extracted math answer string for consensus voting."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    # Strip surrounding LaTeX display/inline delimiters and trailing markdown markers
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    # Unwrap outer \text{...} / \mathrm{...} / \mathbf{...} / \boxed{...}
    for _ in range(3):
        m_wrap = re.fullmatch(r"\\(?:text|mathrm|mathbf|textbf|mbox|boxed)\{([^{}]*)\}", s)
        if not m_wrap:
            break
        s = m_wrap.group(1).strip()
    # Apply repo-standard _norm_math
    s = _norm_math(s)
    # Strip trailing punctuation (semicolons, colons, periods)
    s = s.rstrip(".,;:")
    # Strip thousands commas inside integers like 1,000,000 without touching ordered pairs like (1,2)
    if "(" not in s and ")" not in s and "[" not in s and "]" not in s:
        s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    # Strip leading '+' on plain numeric literals and canonicalize -0 -> 0
    if re.fullmatch(r"\+\d+(?:\.\d+)?", s):
        s = s[1:]
    if s in ("-0", "+0", "0.0", "-0.0"):
        s = "0"
    return s


def extract_normalized_math_answer(raw_text: str | None) -> str:
    """Extract normalized final math answer for voting. Returns `""` if missing/truncated/degenerate.

    Intentionally avoids blind last-line prose fallback so truncated traces without a final answer
    do NOT cast spurious votes against completed `\boxed{...}` candidates.
    """
    text = str(raw_text or "")
    if not text.strip() or is_degenerate(text):
        return ""
    boxed = _extract_boxed(text)
    if boxed is not None:
        return normalize_math_answer(boxed)
    matches = list(_EXPLICIT_ANS_RE.finditer(text))
    if matches:
        cand = matches[-1].group(1).strip()
        # Trim trailing explanatory clause after common punctuation/emoji
        cand = re.split(r"(?:✅|✔|—|--|\.$)", cand)[0].strip()
        norm = normalize_math_answer(cand)
        # Guard against long truncated prose lines slipping through
        if norm and len(norm) <= 48:
            return norm
    return ""


def _stable_softmax(scores: list[float], beta: float) -> list[float]:
    if not scores:
        return []
    scaled = [float(beta) * float(s) for s in scores]
    m = max(scaled)
    exps = [math.exp(max(-60.0, min(60.0, x - m))) for x in scaled]
    z = sum(exps)
    if z <= 0.0 or not math.isfinite(z):
        return [1.0 / len(scores)] * len(scores)
    return [e / z for e in exps]


def _exp_weights(scores: list[float], beta: float) -> list[float]:
    """Numerically stabilized `exp(beta * score)` weights (`beta == 0` -> exact `1.0`)."""
    if not scores:
        return []
    b = float(beta)
    if b == 0.0:
        return [1.0] * len(scores)
    scaled = [b * float(s) for s in scores]
    m = max(scaled)
    return [math.exp(max(-60.0, min(60.0, x - m))) for x in scaled]


def unweighted_majority_vote(cands: list[dict[str, Any]]) -> dict[str, Any]:
    """Unweighted majority vote (`Maj@K`) over `vote_key` with greedy/order tie-breaking.

    - Candidates with missing/empty `vote_key` do NOT vote.
    - Ties on bucket count break deterministically by earliest candidate index (Greedy `idx 0` first).
    - If ALL candidates have missing `vote_key`, falls back cleanly to `idx 0` (Greedy).
    """
    return weighted_majority_vote(
        cands,
        scores=[0.0] * len(cands),
        beta=0.0,
        weight_mode="exp",
    )


def weighted_majority_vote(
    cands: list[dict[str, Any]],
    scores: list[float],
    *,
    beta: float = 2.0,
    weight_mode: str = "exp",
) -> dict[str, Any]:
    """Weighted majority vote over normalized `vote_key` with `exp(beta * s)` or `softmax(beta * s)`.

    Guarantees:
      - `beta == 0.0` produces bit-exact identical selection to `unweighted_majority_vote(cands)`.
      - Missing/empty `vote_key` candidates are excluded from voting buckets; if ALL candidates are
        missing answers, falls back to argmax score (or index `0` when `beta == 0.0`).
      - Deterministic tie-breaking by earliest first-seen candidate index (Greedy `idx 0` preferred).
    """
    if not cands:
        raise ValueError("weighted_majority_vote requires at least one candidate")
    if len(cands) != len(scores):
        raise ValueError(f"cands ({len(cands)}) and scores ({len(scores)}) length mismatch")

    b = float(beta)
    if weight_mode == "softmax":
        weights = _stable_softmax(scores, b)
    elif weight_mode == "exp":
        weights = _exp_weights(scores, b)
    else:
        raise ValueError(f"Unknown weight_mode={weight_mode!r}; expected 'exp' or 'softmax'")

    bucket_weight: dict[str, float] = {}
    bucket_first_idx: dict[str, int] = {}
    bucket_members: dict[str, list[int]] = {}

    for idx, (c, w) in enumerate(zip(cands, weights)):
        vk = str(c.get("vote_key", "") or "")
        if not vk:
            continue
        bucket_weight[vk] = bucket_weight.get(vk, 0.0) + float(w)
        if vk not in bucket_first_idx:
            bucket_first_idx[vk] = idx
            bucket_members[vk] = []
        bucket_members[vk].append(idx)

    if not bucket_weight:
        # All candidates missing an extracted answer: pick greedy if beta==0 else highest score (earliest tie-break)
        if b == 0.0:
            pick_idx = 0
        else:
            pick_idx = max(range(len(cands)), key=lambda i: (round(float(scores[i]), 12), -i))
        return {
            "picked_idx": int(pick_idx),
            "picked_candidate": cands[pick_idx],
            "winning_key": "",
            "winning_weight": 0.0,
            "weights": weights,
            "bucket_weights": {},
            "all_missing": True,
        }

    # Pick bucket with max total weight; ties break by earliest candidate index (Greedy first)
    win_key = max(
        bucket_weight.keys(),
        key=lambda k: (round(bucket_weight[k], 12), -bucket_first_idx[k]),
    )
    members = bucket_members[win_key]
    if b == 0.0:
        pick_idx = members[0]
    else:
        pick_idx = max(members, key=lambda i: (round(float(scores[i]), 12), -i))

    return {
        "picked_idx": int(pick_idx),
        "picked_candidate": cands[pick_idx],
        "winning_key": win_key,
        "winning_weight": float(bucket_weight[win_key]),
        "weights": weights,
        "bucket_weights": dict(bucket_weight),
        "all_missing": False,
    }


def select_best_of_k(cands: list[dict[str, Any]], scores: list[float]) -> dict[str, Any]:
    """Select single candidate with highest score (deterministic earliest-index tie-break)."""
    if not cands:
        raise ValueError("select_best_of_k requires at least one candidate")
    pick_idx = max(range(len(cands)), key=lambda i: (round(float(scores[i]), 12), -i))
    return {
        "picked_idx": int(pick_idx),
        "picked_candidate": cands[pick_idx],
        "winning_score": float(scores[pick_idx]),
    }


# --------------------------------------------------------------------------- #
# Cached Greedy Loader + Strict ID & Regrade Verification
# --------------------------------------------------------------------------- #
def load_and_verify_cached_greedy(
    items: list[dict[str, Any]],
    greedy_preds_path: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load cached `K=1 Greedy` `math_l5` JSONL and verify 100% ID & official regrade alignment."""
    if not os.path.exists(greedy_preds_path):
        raise FileNotFoundError(f"Cached greedy predictions not found: {greedy_preds_path}")
    with open(greedy_preds_path, encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    n = len(items)
    if len(rows) < n:
        raise ValueError(f"Cached greedy preds has only {len(rows)} rows, need {n}")
    rows = rows[:n]

    item_ids = [str(it["id"]) for it in items]
    pred_ids = [str(r["id"]) for r in rows]
    if item_ids != pred_ids:
        mismatches = [(i, a, b) for i, (a, b) in enumerate(zip(item_ids, pred_ids)) if a != b][:5]
        raise AssertionError(f"Exact ID alignment failed between Lockbox V2 math_l5 and cached greedy: {mismatches}")

    verified_recs: list[dict[str, Any]] = []
    stored_ok = 0
    regraded_ok = 0
    regrade_mismatches = 0
    trunc_n = 0
    boxed_corr = 0
    boxed_incorr = 0

    for idx, (it, r) in enumerate(zip(items, rows)):
        resp = str(r.get("response", ""))
        ok_regrade, ak_regrade = grade_item_v2(it, "math_l5", resp)
        ok_stored = bool(r.get("correct", False))
        if ok_stored != bool(ok_regrade):
            regrade_mismatches += 1
        stored_ok += int(ok_stored)
        regraded_ok += int(bool(ok_regrade))
        nt = int(r.get("n_tokens", 0))
        if nt >= 2046:
            trunc_n += 1
        has_boxed = _extract_boxed(resp) is not None
        if ok_regrade:
            boxed_corr += int(has_boxed)
        else:
            boxed_incorr += int(has_boxed)

        verified_recs.append({
            "item_idx": idx,
            "sample_idx": -1,  # Greedy branch 0
            "id": str(it["id"]),
            "correct": bool(ok_regrade),
            "ans_key": ak_regrade,
            "vote_key": extract_normalized_math_answer(resp),
            "n_tokens": nt,
            "response": resp,
        })

    audit = {
        "n_items": n,
        "exact_id_match": True,
        "stored_ok": stored_ok,
        "regraded_ok": regraded_ok,
        "regrade_mismatches": regrade_mismatches,
        "regrade_exact_match": bool(regrade_mismatches == 0),
        "k1_greedy_acc": round(regraded_ok / max(1, n), 4),
        "avg_greedy_tokens": round(sum(r["n_tokens"] for r in verified_recs) / max(1, n), 2),
        "trunc_count": trunc_n,
        "boxed_correct_count": boxed_corr,
        "boxed_incorrect_count": boxed_incorr,
        "source_path": greedy_preds_path,
    }
    return verified_recs, audit


# --------------------------------------------------------------------------- #
# Regularized 5-Fold WorldModel-SIGReg Ensemble Training & Scoring
# --------------------------------------------------------------------------- #
def _train_single_world_model(
    model: LatentWorldModelCopilot,
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    *,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 0.10,
    seed: int = 3000,
) -> dict[str, Any]:
    rng = random.Random(int(seed))
    torch.manual_seed(int(seed))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.1)

    best_val_bce = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ep = 0

    for ep in range(1, int(epochs) + 1):
        model.train()
        order = list(range(len(train_recs)))
        rng.shuffle(order)
        for b0 in range(0, len(order), max(1, int(batch_size))):
            batch_recs = [train_recs[i] for i in order[b0 : b0 + max(1, int(batch_size))]]
            hq, hs, lens, y = _collate_trajectories(batch_recs, device)
            opt.zero_grad(set_to_none=True)
            out = model.compute_loss(hq, hs, lens, y)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            hq_v, hs_v, lens_v, y_v = _collate_trajectories(val_recs, device)
            vm = model.compute_loss(hq_v, hs_v, lens_v, y_v)
            vbce = float(vm["l_val"].item())
        if vbce < best_val_bce:
            best_val_bce = vbce
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return {"best_ep": int(best_ep), "best_val_bce": round(best_val_bce, 4)}


def train_or_load_wm_ensemble(
    train_payload: dict[str, Any],
    *,
    cache_path: str | None,
    no_cache: bool,
    device: torch.device,
    n_seeds: int = 5,
    epochs: int = 24,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 0.10,
    dropout: float = 0.25,
    sigreg_weight: float = 0.10,
    latent_dim: int = 256,
    max_steps: int = 40,
    seed: int = 2026,
) -> tuple[list[LatentWorldModelCopilot], dict[str, Any]]:
    """Train (or reload cached) 5-fold problem-disjoint `WorldModel-SIGReg` ensemble."""
    if cache_path and (not no_cache) and os.path.exists(cache_path):
        ckpt = torch.load(cache_path, map_location="cpu", weights_only=False)
        cfg = WorldModelCopilotConfig(**ckpt["cfg"])
        models: list[LatentWorldModelCopilot] = []
        for sd in ckpt["state_dicts"]:
            m = LatentWorldModelCopilot(cfg)
            m.load_state_dict(sd)
            m.to(device).eval()
            models.append(m)
        print(f"[cache] Loaded {len(models)}-fold WorldModel-SIGReg ensemble from {cache_path}", flush=True)
        return models, ckpt["meta"]

    t0 = time.time()
    sampled = train_payload["sampled"]
    llm_hidden = int(sampled[0]["h_q"].shape[-1])
    attn_dim = min(128, max(32, int(latent_dim) // 2))
    ffn_dim = min(192, max(64, (int(latent_dim) * 3) // 4))

    cfg = WorldModelCopilotConfig(
        llm_hidden_size=llm_hidden,
        latent_dim=int(latent_dim),
        attn_dim=attn_dim,
        num_heads=4,
        ffn_dim=ffn_dim,
        num_layers=2,
        lookahead_k=3,
        max_steps=int(max_steps),
        dropout=float(dropout),
        sigreg_weight=float(sigreg_weight),
    )

    n_tr_items = int(train_payload["n_items"])
    all_ids = list(range(n_tr_items))
    random.Random(int(seed)).shuffle(all_ids)
    n_folds = max(1, min(int(n_seeds), n_tr_items))
    folds = [set(all_ids[i::n_folds]) for i in range(n_folds)]

    models = []
    fold_logs: list[dict[str, Any]] = []
    print(
        f"[train] Training {n_folds}-fold WorldModel-SIGReg-{sigreg_weight:.2f} "
        f"(H={llm_hidden}, D={latent_dim}, max_steps={max_steps}, ep={epochs}) on {device}...",
        flush=True,
    )
    for fi in range(n_folds):
        val_set = folds[fi]
        tr_r = [r for r in sampled if int(r["item_idx"]) not in val_set]
        va_r = [r for r in sampled if int(r["item_idx"]) in val_set]
        if not tr_r:
            tr_r = list(sampled)
        if not va_r:
            va_r = list(sampled[: max(1, len(sampled) // 5)])
        m = LatentWorldModelCopilot(cfg)
        log = _train_single_world_model(
            m,
            tr_r,
            va_r,
            device=device,
            epochs=int(epochs),
            batch_size=int(batch_size),
            lr=float(lr),
            weight_decay=float(weight_decay),
            seed=3000 + fi * 17,
        )
        models.append(m)
        fold_logs.append(log)

    mean_bce = sum(x["best_val_bce"] for x in fold_logs) / max(1, len(fold_logs))
    mean_ep = sum(x["best_ep"] for x in fold_logs) / max(1, len(fold_logs))
    meta = {
        "n_folds": n_folds,
        "sigreg_weight": float(sigreg_weight),
        "params_per_model": count_parameters(models[0]),
        "mean_val_bce": round(mean_bce, 4),
        "mean_best_ep": round(mean_ep, 2),
        "fold_logs": fold_logs,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [train] Done ({meta['elapsed_s']}s) | params={meta['params_per_model']:,} | "
        f"mean_val_bce={meta['mean_val_bce']:.4f} | mean_best_ep={meta['mean_best_ep']:.1f}/{epochs}",
        flush=True,
    )

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(
            {
                "cfg": cfg.to_dict(),
                "state_dicts": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models],
                "meta": meta,
            },
            cache_path,
        )
        print(f"[cache] Saved WorldModel-SIGReg ensemble -> {cache_path}", flush=True)
    return models, meta


@torch.no_grad()
def score_record_ensemble(
    models: list[LatentWorldModelCopilot],
    rec: dict[str, Any],
    cutoff_toks: int | None,
    device: torch.device,
) -> tuple[float, float]:
    """Return `(mean_combined_score, mean_surprise)` across ensemble at prefix `cutoff_toks`."""
    n_ch = _prefix_chunk_count(rec, cutoff_toks)
    hq_d = rec["h_q"].float().to(device)
    hs_d = rec["h_steps"][:n_ch].float().to(device)
    scs: list[float] = []
    surps: list[float] = []
    for m in models:
        res = m.score_prefix(hq_d, hs_d)
        scs.append(float(res["combined_score"]))
        surps.append(float(res.get("mean_surprise", 0.0)))
    return float(sum(scs) / len(scs)), float(sum(surps) / len(surps))


# --------------------------------------------------------------------------- #
# Length-Adaptive VRAM-Safe Sampled Generation with Incremental `.ckpt.pt`
# --------------------------------------------------------------------------- #
def _generate_k_for_item_vram_safe(
    model: Any,
    tok: Any,
    prompt_str: str,
    *,
    k_samples: int,
    is_looped: bool,
    num_passes: int,
    omega: float,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    max_gen_bs: int,
) -> list[tuple[list[int], list[int], str]]:
    """Generate `K` diverse rollouts for ONE problem using length-adaptive `bs=4/2/1` (< 5.8 GiB).

    Note: `adaptive_reverse_inference.generate_self_speculative` is greedy-only (`argmax`), so
    stochastic rollouts (`temperature > 0`) use batched `model.generate` over identical prompt copies
    (zero padding waste!), length-adaptive `bs=4/2/1`, `use_cudagraph=(bs==1)`, and automatic OOM
    backoff down to `bs=1`.
    """
    dev = next(model.workspace_entry.parameters()).device if is_looped else next(model.parameters()).device
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id)

    p_ids_single = tok.encode(prompt_str, add_special_tokens=False)
    p_len = len(p_ids_single)
    if dev.type == "cuda":
        # Total sequence length = p_len + max_new_tokens drives T=3 KV-cache VRAM.
        # On 8 GB WDDM GPUs (RTX 4070), bs=4 at 2048t spills silently over PCIe (>6.5 GiB).
        max_safe_bs = 2 if int(max_new_tokens) >= 1536 else 4
        if p_len > 320:
            cur_bs = 1
        elif p_len > 180:
            cur_bs = min(max(1, int(max_gen_bs)), min(2, max_safe_bs))
        else:
            cur_bs = min(max(1, int(max_gen_bs)), max_safe_bs)
    else:
        cur_bs = min(max(1, int(max_gen_bs)), int(k_samples))

    out: list[tuple[list[int], list[int], str]] = []
    remaining = int(k_samples)

    while remaining > 0:
        eff_bs = min(cur_bs, remaining)
        try:
            enc = tok(
                [prompt_str] * eff_bs,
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
                        use_cudagraph=(dev.type == "cuda"),
                    )
                else:
                    out_ids = model.generate(
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_new_tokens=int(max_new_tokens),
                        do_sample=(temperature > 0.0),
                        temperature=(float(temperature) if temperature > 0.0 else None),
                        top_p=(float(top_p) if temperature > 0.0 else None),
                        use_cache=True,
                        eos_token_id=eos_id,
                        pad_token_id=pad_id,
                    )

            for r_i in range(eff_bs):
                mask_row = enc["attention_mask"][r_i]
                p_ids = enc["input_ids"][r_i][mask_row == 1].detach().cpu().tolist()
                raw_new = out_ids[r_i, in_len:].detach().cpu().tolist()
                c_ids: list[int] = []
                for tid in raw_new:
                    if tid == pad_id and pad_id != eos_id:
                        break
                    c_ids.append(int(tid))
                    if tid == eos_id:
                        break
                if not c_ids:
                    c_ids = [eos_id]
                text = tok.decode(c_ids, skip_special_tokens=True).strip()
                out.append((p_ids, c_ids, text))

            remaining -= eff_bs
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
            print(f"    [oom-backoff] Reducing eff_bs -> {cur_bs} (prompt_len={p_len}t)", flush=True)

    return out


def harvest_escalated_candidates_incremental(
    items: list[dict[str, Any]],
    escalated_indices: list[int],
    *,
    model: Any,
    tok: Any,
    is_looped: bool,
    ckpt_path: str,
    no_cache: bool,
    k_samples: int,
    num_passes: int,
    omega: float,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    chunk_tokens: int,
    hidden_layer_idx: int,
    gen_bs: int,
    ext_bs: int,
    seed: int,
) -> dict[int, list[dict[str, Any]]]:
    """Generate & extract stem features for escalated items with per-item incremental `.ckpt.pt` caching."""
    cached_by_item: dict[int, list[dict[str, Any]]] = {}
    if (not no_cache) and os.path.exists(ckpt_path):
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for k_str, recs in raw.get("by_item", {}).items():
            cached_by_item[int(k_str)] = recs
        print(
            f"[cache] Loaded {len(cached_by_item)} cached escalated items from {ckpt_path}",
            flush=True,
        )

    missing = [i for i in escalated_indices if i not in cached_by_item or len(cached_by_item[i]) < k_samples]
    if not missing:
        return {i: cached_by_item[i][:k_samples] for i in escalated_indices}

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    tmp_ckpt = ckpt_path + ".tmp"

    print(
        f"[escalate] Generating K={k_samples} sampled rollouts for {len(missing)}/{len(escalated_indices)} "
        f"escalated items (temp={temperature}, top_p={top_p}, max_new={max_new_tokens}, T={num_passes}, w={omega})...",
        flush=True,
    )
    t_all = time.time()
    for step_n, idx in enumerate(missing, start=1):
        t_it = time.time()
        it = items[idx]
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        torch.manual_seed(int(seed) + 1000 + idx * 31)

        gen_k = _generate_k_for_item_vram_safe(
            model,
            tok,
            p_str,
            k_samples=int(k_samples),
            is_looped=is_looped,
            num_passes=int(num_passes),
            omega=float(omega),
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            max_gen_bs=int(gen_bs),
        )
        exts = _extract_stem_chunks_and_logprobs(
            model,
            [(p_ids, c_ids) for (p_ids, c_ids, _) in gen_k],
            is_looped=is_looped,
            pad_id=pad_id,
            chunk_tokens=int(chunk_tokens),
            hidden_layer_idx=int(hidden_layer_idx),
            ext_bs=int(ext_bs),
        )

        item_recs: list[dict[str, Any]] = []
        for s_i, ((_, _, txt), ext) in enumerate(zip(gen_k, exts)):
            ok, ak = grade_item_v2(it, "math_l5", txt)
            item_recs.append({
                "item_idx": int(idx),
                "sample_idx": int(s_i),
                "id": str(it["id"]),
                "correct": bool(ok),
                "ans_key": ak,
                "vote_key": extract_normalized_math_answer(txt),
                "n_tokens": int(ext["n_tokens"]),
                "chunk_end_toks": ext["chunk_end_toks"],
                "logprob_by_cutoff": ext["logprob_by_cutoff"],
                "h_q": ext["h_q"],
                "h_steps": ext["h_steps"],
                "response": txt,
            })

        cached_by_item[idx] = item_recs
        # Atomic incremental checkpoint write after every escalated item
        torch.save(
            {
                "k_samples": int(k_samples),
                "max_new_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "by_item": cached_by_item,
            },
            tmp_ckpt,
        )
        os.replace(tmp_ckpt, ckpt_path)

        tot_t = sum(r["n_tokens"] for r in item_recs)
        n_ok_k = sum(int(r["correct"]) for r in item_recs)
        dt_i = max(1e-3, time.time() - t_it)
        vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
        print(
            f"  [esc {step_n:2d}/{len(missing)}] item={idx:2d} ({it['id']}) | "
            f"ok={n_ok_k}/{k_samples} | toks={tot_t:4d} in {dt_i:5.1f}s ({tot_t/dt_i:5.1f} tok/s) | "
            f"peak_vram={vram_mb:.0f} MB | ckpt saved",
            flush=True,
        )

    print(
        f"[escalate] Finished {len(missing)} items in {(time.time() - t_all)/60.0:.2f} min -> {ckpt_path}",
        flush=True,
    )
    return {i: cached_by_item[i][:k_samples] for i in escalated_indices}


# --------------------------------------------------------------------------- #
# Evaluation Engine: Trigger Selection, 6 Arms + Oracle Pass@5 + Beta Sweep
# --------------------------------------------------------------------------- #
def select_escalated_indices(scores: list[float], escalate_frac: float) -> list[int]:
    """Select bottom `escalate_frac` item indices ranked by lowest score (tie-break index)."""
    n = len(scores)
    frac = float(escalate_frac)
    if frac <= 0.0 or n == 0:
        return []
    if frac >= 1.0:
        return list(range(n))
    n_esc = max(1, min(n, int(round(frac * n))))
    ranked = sorted(range(n), key=lambda i: (float(scores[i]), i))
    return sorted(ranked[:n_esc])


def _spearman_corr(x: list[float], y: list[float]) -> float:
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    sx = float(rx.std())
    sy = float(ry.std())
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def evaluate_adaptive_search_arm_suite(
    greedy_recs: list[dict[str, Any]],
    sampled_by_item: dict[int, list[dict[str, Any]]],
    escalated_indices: list[int],
    *,
    trigger_mode: str,
    escalate_frac: float,
    wm_beta_default: float = 2.0,
    lp_beta_default: float = 2.0,
) -> dict[str, Any]:
    """Evaluate all 6 arms + `Oracle Pass@5` + `WM-Maj@5` beta sweep on the adaptive pool."""
    n_test = len(greedy_recs)
    esc_set = set(escalated_indices)
    greedy_ok = [int(bool(g["correct"])) for g in greedy_recs]
    greedy_total_toks = sum(int(g["n_tokens"]) for g in greedy_recs)

    arm_flags: dict[str, list[int]] = {name: [] for name in ARM_NAMES}
    oracle_flags: list[int] = []
    beta_flags: dict[float, list[int]] = {b: [] for b in BETA_SWEEP_VALUES}
    if wm_beta_default not in beta_flags:
        beta_flags[float(wm_beta_default)] = []

    adaptive_total_toks = 0
    full_k5_total_toks_est = 0
    per_item: list[dict[str, Any]] = []

    # Escalated pool AUROC tracking
    esc_y: list[int] = []
    esc_wm_384: list[float] = []
    esc_wm_full: list[float] = []
    esc_lp_384: list[float] = []
    esc_lp_full: list[float] = []

    for i in range(n_test):
        g = greedy_recs[i]
        is_esc = i in esc_set
        if is_esc:
            cands = [g] + list(sampled_by_item[i])
            tok_i = sum(int(c["n_tokens"]) for c in cands)
            for c in cands:
                esc_y.append(int(bool(c["correct"])))
                esc_wm_384.append(float(c["wm_score_prefix384"]))
                esc_wm_full.append(float(c["wm_score_full"]))
                esc_lp_384.append(float(c["lp_score_prefix384"]))
                esc_lp_full.append(float(c["lp_score_full"]))
        else:
            cands = [g]
            tok_i = int(g["n_tokens"])

        adaptive_total_toks += tok_i
        if i in sampled_by_item:
            full_k5_total_toks_est += int(g["n_tokens"]) + sum(int(c["n_tokens"]) for c in sampled_by_item[i])
        else:
            # Conservative estimate for un-escalated items using greedy length * (1 + 4)
            full_k5_total_toks_est += int(g["n_tokens"]) * 5

        wm_scores = [float(c["wm_score_full"]) for c in cands]
        lp_scores = [float(c["lp_score_full"]) for c in cands]

        pick_greedy = cands[0]
        res_maj = unweighted_majority_vote(cands)
        res_lp_bo = select_best_of_k(cands, lp_scores)
        res_lp_maj = weighted_majority_vote(cands, lp_scores, beta=lp_beta_default, weight_mode="softmax")
        res_wm_bo = select_best_of_k(cands, wm_scores)
        res_wm_maj = weighted_majority_vote(cands, wm_scores, beta=wm_beta_default, weight_mode="exp")

        arm_flags["K=1 Greedy"].append(int(bool(pick_greedy["correct"])))
        arm_flags["Maj@5"].append(int(bool(res_maj["picked_candidate"]["correct"])))
        arm_flags["LP-Bo5"].append(int(bool(res_lp_bo["picked_candidate"]["correct"])))
        arm_flags["LP-Maj@5"].append(int(bool(res_lp_maj["picked_candidate"]["correct"])))
        arm_flags["WM-Bo5"].append(int(bool(res_wm_bo["picked_candidate"]["correct"])))
        arm_flags["WM-Maj@5"].append(int(bool(res_wm_maj["picked_candidate"]["correct"])))
        oracle_flags.append(int(any(bool(c["correct"]) for c in cands)))

        for b in beta_flags:
            rb = weighted_majority_vote(cands, wm_scores, beta=b, weight_mode="exp")
            beta_flags[b].append(int(bool(rb["picked_candidate"]["correct"])))

        per_item.append({
            "item_idx": i,
            "id": str(g["id"]),
            "escalated": is_esc,
            "n_cands": len(cands),
            "greedy_ok": bool(g["correct"]),
            "greedy_wm_384": round(float(g["wm_score_prefix384"]), 4),
            "greedy_wm_full": round(float(g["wm_score_full"]), 4),
            "greedy_vote_key": str(g.get("vote_key", "")),
            "cand_vote_keys": [str(c.get("vote_key", "")) for c in cands],
            "cand_correct": [bool(c["correct"]) for c in cands],
            "cand_wm_full": [round(float(c["wm_score_full"]), 4) for c in cands],
            "maj5_ok": bool(res_maj["picked_candidate"]["correct"]),
            "lp_maj5_ok": bool(res_lp_maj["picked_candidate"]["correct"]),
            "wm_bo5_ok": bool(res_wm_bo["picked_candidate"]["correct"]),
            "wm_maj5_ok": bool(res_wm_maj["picked_candidate"]["correct"]),
            "oracle_ok": bool(oracle_flags[-1]),
        })

    cost_vs_k1 = round(adaptive_total_toks / max(1, greedy_total_toks), 3)
    avg_k1 = round(greedy_total_toks / max(1, n_test), 1)
    avg_adapt = round(adaptive_total_toks / max(1, n_test), 1)

    def _summarize_arm(flags: list[int], is_k1: bool = False) -> dict[str, Any]:
        ok_n = sum(flags)
        mc = mcnemar_exact_p(flags, greedy_ok)
        return {
            "acc": round(ok_n / max(1, n_test), 4),
            "ok": int(ok_n),
            "n": int(n_test),
            "ok_str": f"{ok_n}/{n_test}",
            "delta_pp_vs_greedy": round(100.0 * (ok_n - sum(greedy_ok)) / max(1, n_test), 2),
            "cost_vs_k1": 1.0 if is_k1 else cost_vs_k1,
            "avg_tokens": avg_k1 if is_k1 else avg_adapt,
            "mcnemar_vs_greedy": mc,
        }

    arms_summary = {name: _summarize_arm(arm_flags[name], is_k1=(name == "K=1 Greedy")) for name in ARM_NAMES}
    oracle_summary = _summarize_arm(oracle_flags, is_k1=False)
    oracle_summary["rescued_from_greedy_errors"] = sum(
        1 for o, g in zip(oracle_flags, greedy_ok) if o == 1 and g == 0
    )

    beta_sweep_summary = {
        f"{b:.1f}": _summarize_arm(beta_flags[b], is_k1=False)
        for b in sorted(beta_flags.keys())
    }

    def _safe_auroc(y: list[int], s: list[float]) -> float | None:
        v = compute_auroc(y, s)
        return None if (isinstance(v, float) and math.isnan(v)) else round(float(v), 4)

    return {
        "trigger_mode": trigger_mode,
        "n_test": n_test,
        "n_escalated": len(escalated_indices),
        "escalate_frac": round(len(escalated_indices) / max(1, n_test), 4),
        "requested_escalate_frac": float(escalate_frac),
        "escalated_indices": escalated_indices,
        "arms": arms_summary,
        "oracle_pass5": oracle_summary,
        "wm_maj_beta_sweep": beta_sweep_summary,
        "compute": {
            "greedy_total_tokens": int(greedy_total_toks),
            "adaptive_total_tokens": int(adaptive_total_toks),
            "avg_tokens_k1": avg_k1,
            "avg_tokens_adaptive": avg_adapt,
            "cost_vs_k1": cost_vs_k1,
            "savings_vs_full_k5": round(full_k5_total_toks_est / max(1, adaptive_total_toks), 3),
        },
        "pool_auroc_escalated": {
            "n_trajectories": len(esc_y),
            "wm_prefix384": _safe_auroc(esc_y, esc_wm_384),
            "wm_full": _safe_auroc(esc_y, esc_wm_full),
            "lp_prefix384": _safe_auroc(esc_y, esc_lp_384),
            "lp_full": _safe_auroc(esc_y, esc_lp_full),
        },
        "per_item_summary": per_item,
    }


# --------------------------------------------------------------------------- #
# Tiny-Smoke Synthetic Helpers (Strictly Gated on `--tiny-smoke`)
# --------------------------------------------------------------------------- #
def _build_tiny_smoke_train_and_greedy(
    model: Any,
    tok: Any,
    is_looped: bool,
    train_items: list[dict[str, Any]],
    test_items: list[dict[str, Any]],
    *,
    k_samples: int,
    max_new_tokens: int,
    chunk_tokens: int,
    hidden_layer_idx: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Fast 0-GPU CPU harvest for `--tiny-smoke` with real frozen stem extraction."""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # 1. Tiny disjoint train trajectories
    train_seqs: list[tuple[list[int], list[int]]] = []
    train_meta: list[tuple[int, int, str]] = []
    torch.manual_seed(int(seed) + 11)
    for idx, it in enumerate(train_items):
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        gen_k = _generate_k_for_item_vram_safe(
            model, tok, p_str, k_samples=k_samples, is_looped=is_looped,
            num_passes=3, omega=0.15, max_new_tokens=max_new_tokens,
            temperature=0.70, top_p=0.95, max_gen_bs=k_samples,
        )
        for s_i, (p_ids, c_ids, txt) in enumerate(gen_k):
            train_seqs.append((p_ids, c_ids))
            train_meta.append((idx, s_i, txt))

    train_exts = _extract_stem_chunks_and_logprobs(
        model, train_seqs, is_looped=is_looped, pad_id=pad_id,
        chunk_tokens=chunk_tokens, hidden_layer_idx=hidden_layer_idx, ext_bs=12,
    )
    train_sampled: list[dict[str, Any]] = []
    for (idx, s_i, txt), ext in zip(train_meta, train_exts):
        it = train_items[idx]
        ok, ak = grade_item_v2(it, "math_l5", txt)
        train_sampled.append({
            "item_idx": idx,
            "sample_idx": s_i,
            "id": str(it["id"]),
            "correct": bool(ok),
            "ans_key": ak,
            "vote_key": extract_normalized_math_answer(txt),
            "n_tokens": int(ext["n_tokens"]),
            "chunk_end_toks": ext["chunk_end_toks"],
            "logprob_by_cutoff": ext["logprob_by_cutoff"],
            "h_q": ext["h_q"],
            "h_steps": ext["h_steps"],
            "response": txt,
        })

    # Ensure non-degenerate binary labels on untrained 4-layer smoke model
    if sum(int(r["correct"]) for r in train_sampled) in (0, len(train_sampled)):
        h_dim = int(train_sampled[0]["h_steps"].shape[-1])
        w = torch.randn(h_dim, generator=torch.Generator().manual_seed(int(seed) + 77))
        sc = [float((r["h_steps"][-1].float() @ w).item()) for r in train_sampled]
        med = float(np.median(sc))
        for i_r, (r, v) in enumerate(zip(train_sampled, sc)):
            r["correct"] = bool(v > med) if sc[0] != sc[-1] else bool(i_r % 2 == 0)

    train_payload = {
        "split": "train",
        "n_items": len(train_items),
        "k_samples": k_samples,
        "chunk_tokens": chunk_tokens,
        "items": [{"id": it["id"], "gold": it["gold"], "question": it["question"]} for it in train_items],
        "sampled": train_sampled,
    }

    # 2. Tiny test K=1 Greedy baseline
    greedy_seqs: list[tuple[list[int], list[int]]] = []
    greedy_txts: list[str] = []
    for idx, it in enumerate(test_items):
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        gen_1 = _generate_k_for_item_vram_safe(
            model, tok, p_str, k_samples=1, is_looped=is_looped,
            num_passes=3, omega=0.15, max_new_tokens=max_new_tokens,
            temperature=0.0, top_p=1.0, max_gen_bs=1,
        )
        p_ids, c_ids, txt = gen_1[0]
        greedy_seqs.append((p_ids, c_ids))
        greedy_txts.append(txt)

    greedy_exts = _extract_stem_chunks_and_logprobs(
        model, greedy_seqs, is_looped=is_looped, pad_id=pad_id,
        chunk_tokens=chunk_tokens, hidden_layer_idx=hidden_layer_idx, ext_bs=6,
    )
    greedy_recs: list[dict[str, Any]] = []
    for idx, (it, txt, ext) in enumerate(zip(test_items, greedy_txts, greedy_exts)):
        # Inject deterministic boxed answer for half the smoke items so voting/AUROC are exercised
        is_pos = (idx % 2 == 0)
        syn_ans = str(it.get("gold", str(idx + 1))) if is_pos else str(idx + 999)
        syn_resp = f"{txt}\n\\boxed{{{syn_ans}}}" if idx != len(test_items) - 1 else txt
        greedy_recs.append({
            "item_idx": idx,
            "sample_idx": -1,
            "id": str(it["id"]),
            "correct": bool(is_pos),
            "ans_key": normalize_math_answer(syn_ans) if idx != len(test_items) - 1 else "",
            "vote_key": extract_normalized_math_answer(syn_resp),
            "n_tokens": int(ext["n_tokens"]),
            "chunk_end_toks": ext["chunk_end_toks"],
            "logprob_by_cutoff": ext["logprob_by_cutoff"],
            "h_q": ext["h_q"],
            "h_steps": ext["h_steps"],
            "response": syn_resp,
        })

    n_ok = sum(int(r["correct"]) for r in greedy_recs)
    greedy_audit = {
        "n_items": len(test_items),
        "exact_id_match": True,
        "stored_ok": n_ok,
        "regraded_ok": n_ok,
        "regrade_mismatches": 0,
        "regrade_exact_match": True,
        "k1_greedy_acc": round(n_ok / max(1, len(test_items)), 4),
        "avg_greedy_tokens": round(sum(r["n_tokens"] for r in greedy_recs) / max(1, len(test_items)), 2),
        "trunc_count": 0,
        "boxed_correct_count": n_ok,
        "boxed_incorrect_count": len(test_items) - n_ok - 1,
        "source_path": "tiny_smoke_synthetic",
    }
    return train_payload, greedy_recs, greedy_audit


def _inject_smoke_sampled_answers(
    sampled_by_item: dict[int, list[dict[str, Any]]],
    test_items: list[dict[str, Any]],
) -> None:
    """Strictly for `--tiny-smoke`: give untrained 4-layer sampled rollouts realistic boxed answers."""
    for idx, recs in sampled_by_item.items():
        gold = normalize_math_answer(str(test_items[idx].get("gold", str(idx + 1))))
        wrong_a = f"{idx + 777}"
        wrong_b = f"{idx + 888}"
        for s_i, r in enumerate(recs):
            if s_i == 0:
                ans = gold
                r["correct"] = True
            elif s_i == 1 and idx % 2 == 1:
                ans = gold
                r["correct"] = True
            elif s_i == 2:
                ans = wrong_a
                r["correct"] = False
            else:
                ans = "" if s_i == 3 else wrong_b
                r["correct"] = False
            if ans:
                r["response"] = f"{r['response']}\n\\boxed{{{ans}}}"
            r["vote_key"] = extract_normalized_math_answer(r["response"])
            r["ans_key"] = r["vote_key"]


# --------------------------------------------------------------------------- #
# CLI & Main Pipeline
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Track I-2: World-Model-Weighted Adaptive Search (WM-Maj@5 + Selective @384t Escalation) at 2,048t"
    )
    ap.add_argument("--train-cache", default=DEFAULT_TRAIN_CACHE)
    ap.add_argument("--greedy-preds", default=DEFAULT_GREEDY_PREDS)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--loop-cd-omega", type=float, default=0.15)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.70)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--escalate-frac", type=float, default=0.50)
    ap.add_argument("--trigger-mode", choices=["prefix384", "full"], default="prefix384")
    ap.add_argument("--single-trigger-only", action="store_true", help="Only generate candidates for --trigger-mode (skip union delta for other trigger)")
    ap.add_argument("--chunk-tokens", type=int, default=64)
    ap.add_argument("--hidden-layer-idx", type=int, default=6)
    ap.add_argument("--gen-bs", type=int, default=2)
    ap.add_argument("--ext-bs", type=int, default=1)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--sigreg-weight", type=float, default=0.10)
    ap.add_argument("--wm-beta", type=float, default=2.0)
    ap.add_argument("--lp-beta", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--tiny-smoke", action="store_true", help="0-GPU CPU end-to-end verification (< 15s)")
    return ap.parse_args(argv)


def _print_summary_table(res: dict[str, Any], header_tag: str) -> None:
    print("\n" + "=" * 106, flush=True)
    print(
        f"Track I-2 Showdown [{header_tag}] | n={res['n_test']} | escalated={res['n_escalated']}/{res['n_test']} "
        f"({100.0*res['escalate_frac']:.0f}%) | cost_vs_k1={res['compute']['cost_vs_k1']:.2f}x",
        flush=True,
    )
    print("=" * 106, flush=True)
    print(
        f"{'Arm':18s} | {'Acc':8s} | {'Exact':7s} | {'Delta':8s} | {'Cost/K1':7s} | {'+W/-L':9s} | {'McNemar p':10s}",
        flush=True,
    )
    print("-" * 106, flush=True)
    for name in ARM_NAMES:
        a = res["arms"][name]
        mc = a["mcnemar_vs_greedy"]
        print(
            f"{name:18s} | {100.0*a['acc']:6.2f}% | {a['ok_str']:7s} | {a['delta_pp_vs_greedy']:+6.2f}pp | "
            f"{a['cost_vs_k1']:6.2f}x | +{mc['a_wins']:2d}/-{mc['b_wins']:2d}   | {mc['p_value']:10.4f}",
            flush=True,
        )
    o = res["oracle_pass5"]
    mco = o["mcnemar_vs_greedy"]
    print("-" * 106, flush=True)
    print(
        f"{'Oracle Pass@5':18s} | {100.0*o['acc']:6.2f}% | {o['ok_str']:7s} | {o['delta_pp_vs_greedy']:+6.2f}pp | "
        f"{o['cost_vs_k1']:6.2f}x | +{mco['a_wins']:2d}/-{mco['b_wins']:2d}   | {mco['p_value']:10.4f}",
        flush=True,
    )
    print("=" * 106, flush=True)
    print("  WM-Maj@5 Beta Sensitivity:", end=" ", flush=True)
    parts = [f"beta={k}: {100.0*v['acc']:.1f}% ({v['ok_str']})" for k, v in res["wm_maj_beta_sweep"].items()]
    print(" | ".join(parts), flush=True)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    t_start = time.time()
    args = parse_args(argv)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        args.n_test = min(int(args.n_test), 6)
        args.k_samples = 4
        args.max_new_tokens = 32
        args.chunk_tokens = 8
        args.n_seeds = 2
        args.epochs = 4
        args.gen_bs = 4
        args.ext_bs = 8
        prefix_trigger_toks = 16  # Exercises distinct 2-chunk (@384t-analog) vs 4-chunk (full) prefixes in smoke
        latent_dim = 32
        critic_bs = 8
        if args.cache_dir == DEFAULT_CACHE_DIR:
            args.cache_dir = os.path.join("/tmp" if os.name != "nt" else os.environ.get("TEMP", "."), "wm_adaptive_search_smoke")
    else:
        prefix_trigger_toks = 384
        latent_dim = 256
        critic_bs = 16

    os.makedirs(args.cache_dir, exist_ok=True)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.tiny_smoke) else "cpu")

    # 1. Load Sealed Lockbox V2 math_l5 items & zero-overlap audit
    test_items, lockbox_math_bank = load_sealed_math_l5_test(n_test=int(args.n_test))
    n_test = len(test_items)

    llm_model: Any = None
    llm_tok: Any = None
    is_looped: bool = True

    def _ensure_llm_loaded() -> tuple[Any, Any, bool]:
        nonlocal llm_model, llm_tok, is_looped
        if llm_model is None:
            llm_model, llm_tok, is_looped, _, _ = _load_frozen_llm(args)
        return llm_model, llm_tok, is_looped

    if args.tiny_smoke:
        train_items, overlap_audit = load_disjoint_authentic_math_train(
            n_train=4, lockbox_check_items=lockbox_math_bank, seed=int(args.seed)
        )
        m_llm, tok_llm, is_lp = _ensure_llm_loaded()
        train_payload, greedy_recs, greedy_audit = _build_tiny_smoke_train_and_greedy(
            m_llm,
            tok_llm,
            is_lp,
            train_items,
            test_items,
            k_samples=int(args.k_samples),
            max_new_tokens=int(args.max_new_tokens),
            chunk_tokens=int(args.chunk_tokens),
            hidden_layer_idx=int(args.hidden_layer_idx),
            seed=int(args.seed),
        )
        greedy_feat_cache = None
        ens_cache = None
    else:
        train_payload = torch.load(args.train_cache, map_location="cpu", weights_only=False)
        overlap_audit = assert_zero_overlap(
            train_payload["items"], lockbox_math_bank, max_jaccard_threshold=0.25
        )
        print(
            f"[audit] Zero-overlap verified: train={len(train_payload['items'])} vs lockbox_math={len(lockbox_math_bank)} | "
            f"exact={overlap_audit['exact_matches']}, max_6gram_jacc={overlap_audit['max_6gram_jaccard']}",
            flush=True,
        )

        # Load & verify 50/50 cached K=1 Greedy 2,048t Coda-PP-v1 champion
        greedy_base, greedy_audit = load_and_verify_cached_greedy(test_items, args.greedy_preds)
        print(
            f"[greedy] Verified {greedy_audit['n_items']}/{greedy_audit['n_items']} exact IDs | "
            f"K=1 Greedy={100.0*greedy_audit['k1_greedy_acc']:.1f}% ({greedy_audit['regraded_ok']}/{greedy_audit['n_items']}) | "
            f"avg_toks={greedy_audit['avg_greedy_tokens']:.1f} | boxed_ok={greedy_audit['boxed_correct_count']} boxed_err={greedy_audit['boxed_incorrect_count']}",
            flush=True,
        )

        greedy_feat_cache = os.path.join(
            args.cache_dir,
            f"greedy_feats_coda_pp_v1_T{args.num_passes}_n{n_test}_max{args.max_new_tokens}_ch{args.chunk_tokens}.pt",
        )
        if (not args.no_cache) and os.path.exists(greedy_feat_cache):
            greedy_recs = torch.load(greedy_feat_cache, map_location="cpu", weights_only=False)
            if len(greedy_recs) != n_test or [r["id"] for r in greedy_recs] != [r["id"] for r in greedy_base]:
                raise AssertionError(f"Cached greedy features ID mismatch in {greedy_feat_cache}")
            # Refresh vote_key from canonical extractor
            for r in greedy_recs:
                r["vote_key"] = extract_normalized_math_answer(r["response"])
            print(f"[cache] Loaded {len(greedy_recs)} greedy stem features from {greedy_feat_cache}", flush=True)
        else:
            m_llm, tok_llm, is_lp = _ensure_llm_loaded()
            pad_id = int(tok_llm.pad_token_id if tok_llm.pad_token_id is not None else tok_llm.eos_token_id)
            seqs: list[tuple[list[int], list[int]]] = []
            for idx, g in enumerate(greedy_base):
                p_str = _format_chat(tok_llm, item_messages_v2(test_items[idx], "math_l5"), disable_thinking=False)
                p_ids = tok_llm.encode(p_str, add_special_tokens=False)
                c_ids = tok_llm.encode(str(g["response"]), add_special_tokens=False)
                if not c_ids:
                    c_ids = [int(tok_llm.eos_token_id)]
                seqs.append((p_ids, c_ids))
            print(f"[extract:greedy] Extracting frozen stem chunks & logprobs for {len(seqs)} greedy 2048t traces...", flush=True)
            t_eg = time.time()
            feats = _extract_stem_chunks_and_logprobs(
                m_llm,
                seqs,
                is_looped=is_lp,
                pad_id=pad_id,
                chunk_tokens=int(args.chunk_tokens),
                hidden_layer_idx=int(args.hidden_layer_idx),
                ext_bs=int(args.ext_bs),
            )
            greedy_recs = []
            for g, f in zip(greedy_base, feats):
                rec = dict(g)
                rec.update(f)
                # Preserve exact logged generation token count from preds jsonl if present
                rec["n_tokens"] = int(g["n_tokens"]) if int(g.get("n_tokens", 0)) > 0 else int(f["n_tokens"])
                greedy_recs.append(rec)
            torch.save(greedy_recs, greedy_feat_cache)
            print(f"[cache] Saved greedy stem features ({time.time()-t_eg:.1f}s) -> {greedy_feat_cache}", flush=True)

        ens_cache = os.path.join(
            args.cache_dir,
            f"wm_sigreg_{args.sigreg_weight:.2f}_folds{args.n_seeds}_ep{args.epochs}_max{args.max_new_tokens}_s{args.seed}.pt",
        )

    # 2. Train (or reload) 5-fold WorldModel-SIGReg ensemble strictly on disjoint authentic_math
    max_steps = max(40, math.ceil(int(args.max_new_tokens) / max(1, int(args.chunk_tokens))) + 4)
    wm_models, ens_meta = train_or_load_wm_ensemble(
        train_payload,
        cache_path=ens_cache,
        no_cache=bool(args.no_cache),
        device=device,
        n_seeds=int(args.n_seeds),
        epochs=int(args.epochs),
        batch_size=critic_bs,
        lr=3e-4,
        weight_decay=0.10,
        dropout=0.25,
        sigreg_weight=float(args.sigreg_weight),
        latent_dim=latent_dim,
        max_steps=max_steps,
        seed=int(args.seed),
    )

    # 3. Score EVERY greedy trace at @384t and full (+ all standard cutoffs for diagnostics)
    greedy_y = [int(bool(g["correct"])) for g in greedy_recs]
    greedy_wm_384: list[float] = []
    greedy_wm_full: list[float] = []
    greedy_lp_384: list[float] = []
    greedy_lp_full: list[float] = []
    auroc_by_cutoff: dict[str, float | None] = {}

    for cname, ctok in PREFIX_CUTOFFS:
        eff_ctok = prefix_trigger_toks if (cname == "@384t" and args.tiny_smoke) else ctok
        sc_c = [score_record_ensemble(wm_models, g, eff_ctok, device)[0] for g in greedy_recs]
        au = compute_auroc(greedy_y, sc_c)
        auroc_by_cutoff[cname] = None if (isinstance(au, float) and math.isnan(au)) else round(float(au), 4)

    for g in greedy_recs:
        s384, surp384 = score_record_ensemble(wm_models, g, prefix_trigger_toks, device)
        sfull, surpfull = score_record_ensemble(wm_models, g, None, device)
        lp384 = float(g["logprob_by_cutoff"].get("@384t", g["logprob_by_cutoff"].get("full", -10.0)))
        lpfull = float(g["logprob_by_cutoff"].get("full", -10.0))
        g["wm_score_prefix384"] = s384
        g["wm_surprise_prefix384"] = surp384
        g["wm_score_full"] = sfull
        g["wm_surprise_full"] = surpfull
        g["lp_score_prefix384"] = lp384
        g["lp_score_full"] = lpfull
        greedy_wm_384.append(s384)
        greedy_wm_full.append(sfull)
        greedy_lp_384.append(lp384)
        greedy_lp_full.append(lpfull)

    def _fmt_au(y: list[int], s: list[float]) -> float | None:
        v = compute_auroc(y, s)
        return None if (isinstance(v, float) and math.isnan(v)) else round(float(v), 4)

    au_wm_384 = _fmt_au(greedy_y, greedy_wm_384)
    au_wm_full = _fmt_au(greedy_y, greedy_wm_full)
    au_lp_384 = _fmt_au(greedy_y, greedy_lp_384)
    au_lp_full = _fmt_au(greedy_y, greedy_lp_full)

    # Determine escalation sets for BOTH @384t online trigger AND full post-draft trigger
    esc_384 = select_escalated_indices(greedy_wm_384, float(args.escalate_frac))
    esc_full = select_escalated_indices(greedy_wm_full, float(args.escalate_frac))
    esc_primary = esc_384 if args.trigger_mode == "prefix384" else esc_full

    errors_total = sum(1 for y in greedy_y if y == 0)
    err_cap_384 = sum(1 for i in esc_384 if greedy_y[i] == 0)
    err_cap_full = sum(1 for i in esc_full if greedy_y[i] == 0)
    inter_n = len(set(esc_384) & set(esc_full))
    union_indices = sorted(set(esc_384) | set(esc_full))
    jacc_384_full = round(inter_n / max(1, len(union_indices)), 4)

    greedy_diag = {
        "auroc_wm_prefix384": au_wm_384,
        "auroc_wm_full": au_wm_full,
        "auroc_lp_prefix384": au_lp_384,
        "auroc_lp_full": au_lp_full,
        "auroc_by_cutoff": auroc_by_cutoff,
        "n_escalated": len(esc_primary),
        "errors_total": int(errors_total),
        "errors_captured_prefix384": int(err_cap_384),
        "errors_captured_full": int(err_cap_full),
        "error_recall_prefix384": round(err_cap_384 / max(1, errors_total), 4),
        "error_recall_full": round(err_cap_full / max(1, errors_total), 4),
        "trigger_overlap_count": int(inter_n),
        "trigger_union_count": len(union_indices),
        "trigger_overlap_jaccard": jacc_384_full,
        "spearman_corr_384_vs_full": _spearman_corr(greedy_wm_384, greedy_wm_full),
        "escalated_indices_prefix384": esc_384,
        "escalated_indices_full": esc_full,
    }
    print(
        f"\n[wm-diag] Greedy 2048t AUROC: WM(@384t)={au_wm_384} | WM(full)={au_wm_full} | "
        f"LP(@384t)={au_lp_384} | LP(full)={au_lp_full}",
        flush=True,
    )
    print(
        f"[wm-diag] Error recall in bottom {100*args.escalate_frac:.0f}% ({len(esc_primary)}/{n_test}): "
        f"@384t={err_cap_384}/{errors_total} ({100*greedy_diag['error_recall_prefix384']:.1f}%) | "
        f"full={err_cap_full}/{errors_total} ({100*greedy_diag['error_recall_full']:.1f}%) | "
        f"overlap={inter_n}/{len(esc_primary)} (union={len(union_indices)})",
        flush=True,
    )

    # 4. Step 2: Generate & extract K=4 diverse sampled rollouts ONLY for escalated items
    #    (Generates union `esc_384 | esc_full` by default so we evaluate BOTH triggers head-to-head!)
    harvest_indices = esc_primary if args.single_trigger_only else union_indices
    esc_ckpt_path = os.path.join(
        args.cache_dir,
        f"escalated_coda_pp_v1_T{args.num_passes}_w{args.loop_cd_omega:.2f}_K{args.k_samples}_"
        f"max{args.max_new_tokens}_t{args.temperature:.2f}_s{args.seed}.ckpt.pt",
    )

    # Check whether we even need the LLM loaded (skip loading 4B model if all needed items are cached!)
    need_llm = False
    if args.no_cache or (not os.path.exists(esc_ckpt_path)):
        need_llm = len(harvest_indices) > 0
    else:
        raw_ck = torch.load(esc_ckpt_path, map_location="cpu", weights_only=False)
        have_map = {int(k): v for k, v in raw_ck.get("by_item", {}).items()}
        need_llm = any(i not in have_map or len(have_map[i]) < int(args.k_samples) for i in harvest_indices)

    if need_llm:
        m_llm, tok_llm, is_lp = _ensure_llm_loaded()
    else:
        m_llm, tok_llm, is_lp = llm_model, llm_tok, is_looped

    sampled_by_item = harvest_escalated_candidates_incremental(
        test_items,
        harvest_indices,
        model=m_llm,
        tok=tok_llm,
        is_looped=is_lp,
        ckpt_path=esc_ckpt_path,
        no_cache=bool(args.no_cache),
        k_samples=int(args.k_samples),
        num_passes=int(args.num_passes),
        omega=float(args.loop_cd_omega),
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        chunk_tokens=int(args.chunk_tokens),
        hidden_layer_idx=int(args.hidden_layer_idx),
        gen_bs=int(args.gen_bs),
        ext_bs=int(args.ext_bs),
        seed=int(args.seed),
    )

    if args.tiny_smoke:
        _inject_smoke_sampled_answers(sampled_by_item, test_items)

    # Free frozen LLM before scoring/reporting
    if llm_model is not None:
        del llm_model
        llm_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Score all harvested sampled candidates with the 5-fold WorldModel-SIGReg ensemble
    for idx, recs in sampled_by_item.items():
        for r in recs:
            r["vote_key"] = extract_normalized_math_answer(r["response"])
            s384, surp384 = score_record_ensemble(wm_models, r, prefix_trigger_toks, device)
            sfull, surpfull = score_record_ensemble(wm_models, r, None, device)
            r["wm_score_prefix384"] = s384
            r["wm_surprise_prefix384"] = surp384
            r["wm_score_full"] = sfull
            r["wm_surprise_full"] = surpfull
            r["lp_score_prefix384"] = float(r["logprob_by_cutoff"].get("@384t", r["logprob_by_cutoff"].get("full", -10.0)))
            r["lp_score_full"] = float(r["logprob_by_cutoff"].get("full", -10.0))

    # 6. Step 3: Evaluate all 6 arms + Oracle Pass@5 + Beta Sweep for primary & comparison triggers
    trigger_comparison: dict[str, Any] = {}
    if all(i in sampled_by_item for i in esc_384):
        trigger_comparison["prefix384"] = evaluate_adaptive_search_arm_suite(
            greedy_recs,
            sampled_by_item,
            esc_384,
            trigger_mode="prefix384",
            escalate_frac=float(args.escalate_frac),
            wm_beta_default=float(args.wm_beta),
            lp_beta_default=float(args.lp_beta),
        )
    if all(i in sampled_by_item for i in esc_full):
        trigger_comparison["full"] = evaluate_adaptive_search_arm_suite(
            greedy_recs,
            sampled_by_item,
            esc_full,
            trigger_mode="full",
            escalate_frac=float(args.escalate_frac),
            wm_beta_default=float(args.wm_beta),
            lp_beta_default=float(args.lp_beta),
        )

    primary_results = trigger_comparison[args.trigger_mode]
    _print_summary_table(primary_results, f"trigger={args.trigger_mode}")
    other_mode = "full" if args.trigger_mode == "prefix384" else "prefix384"
    if other_mode in trigger_comparison:
        _print_summary_table(trigger_comparison[other_mode], f"trigger={other_mode} (comparison)")

    payload: dict[str, Any] = {
        "benchmark": "Track-I2-WM-Adaptive-Search-2048-LockboxV2-MathL5",
        "tiny_smoke": bool(args.tiny_smoke),
        "config": {
            "base_model": "tiny_smoke" if args.tiny_smoke else args.base_model,
            "loop_adapter": args.loop_adapter,
            "num_passes": int(args.num_passes),
            "loop_cd_omega": float(args.loop_cd_omega),
            "n_test": int(n_test),
            "max_new_tokens": int(args.max_new_tokens),
            "k_samples": int(args.k_samples),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "escalate_frac": float(args.escalate_frac),
            "trigger_mode": args.trigger_mode,
            "prefix_trigger_toks": int(prefix_trigger_toks),
            "chunk_tokens": int(args.chunk_tokens),
            "wm_beta_default": float(args.wm_beta),
            "lp_beta_default": float(args.lp_beta),
            "sigreg_weight": float(args.sigreg_weight),
            "n_seeds": int(args.n_seeds),
            "epochs": int(args.epochs),
            "seed": int(args.seed),
            "decoding_strategy": "length_adaptive_batched_bs4_2_1_vram_safe (generate_self_speculative is greedy-only)",
        },
        "zero_overlap_audit": overlap_audit,
        "greedy_alignment": greedy_audit,
        "ensemble_training": ens_meta,
        "greedy_world_model_diagnostics": greedy_diag,
        "primary_trigger_mode": args.trigger_mode,
        "primary_results": {k: v for k, v in primary_results.items() if k != "per_item_summary"},
        "trigger_comparison": {
            m: {k: v for k, v in res.items() if k != "per_item_summary"}
            for m, res in trigger_comparison.items()
        },
        "per_item_summary": primary_results["per_item_summary"],
        "elapsed_s": round(time.time() - t_start, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[done] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)
    return payload


if __name__ == "__main__":
    main()
