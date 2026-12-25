"""Milestone 2: Outcome-Verified `T=3 -> T=1` Self-Speculative Skill Compilation on Sealed Lockbox V2 `math_l5`.

Scientifically tests whether filtering self-speculative `T=3` traces strictly to **outcome-verified
correct solutions** (`correct == True`) fixes the `-5.0 pp` degradation observed in Track 2B when
compiling unverified/truncated `T=3` rollouts:

  1. **Zero-Generation Verified Pivot Harvesting (Instant):**
     - Loads the cached disjoint `authentic_math` `T=3` harvest (`--train-cache`, zero overlap
       with Sealed Lockbox V2 `math_l5`, audited via `assert_zero_overlap`).
     - Filters strictly to `correct == True` traces, deduplicating to at most `--max-per-problem 2`
       clean traces per unique problem (capped at `--max-traces 24`).
     - Runs ONE single-pass `T=1` forward pass (`num_passes=1`, no grad, chunked `lm_head` so peak
       VRAM `< 4.5 GB`) per trace to harvest exact disagreement pivot positions where
       `argmax(logits_T1[pos - 1]) != full_ids[pos]`.
  2. **VRAM-Safe `O(1)` Plastic Compilation (`LivingPlasticOverlay` `r=8`, `2.59 MB` INT8):**
     - Attaches `LivingPlasticOverlay(rank=8, alpha=16, L12..28, o_proj+down_proj, beta_kl=2.0,
       max_kl_anchor=0.035)` with `4` general math/STEM anchor probes.
     - Compiles verified pivots (`max_compile_len=512`, `max_pivots_per_trace=48`, `steps=3`,
       `lr=2e-4`) via `overlay.compile_self_speculative_pivots(...)` under hard KL rollback.
     - Compresses via `compact_all_svd(energy_threshold=0.98)` -> `save_int8_archive` -> wipe ->
       `load_int8_archive` to prove full persistence in `2.59 MB` INT8.
  3. **Matched Held-Out Sealed Lockbox V2 `math_l5` Evaluation (`--n-test 50`, `--max-new-tokens 2048`):**
     - **A. `T=1` Standalone Accuracy:** Length-adaptive VRAM-safe batched generation (`bs=4` for
       `<=180t`, `bs=2` for `<=320t`, `bs=1` for `>320t`, `use_cudagraph=(bs==1)`, peak `< 5.8 GiB`),
       optionally reusing cached BEFORE `T=1` predictions via `--reuse-cached-before-t1` with strict
       item-ID alignment checks.
     - **B. `T=1 -> T=3` Self-Speculative Acceptance & Speedup (`--n-spec-eval 16`, `max_new=512`):**
       Measures BEFORE vs AFTER `micro_acceptance_rate`, `avg_tokens_per_verify`, and `tok/s`.
     - Reports exact two-sided McNemar p-value (`+wins / -losses`), `kl_before`, `kl_after_int8`,
       `svd_rank_after`, `archive_mb`, `n_rollbacks`, and incremental JSON checkpoints.

Usage:
  # 0-GPU CPU smoke verification (< 15s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_verified_skill_compilation.py \
      --tiny-smoke --out /tmp/verified_skill_smoke.json

  # Full RTX 4070 8 GB evaluation on sealed Lockbox V2 math_l5 (reusing cached BEFORE T=1):
  /home/rdcdt/vllm-venv/bin/python -u eval_verified_skill_compilation.py \
      --n-test 50 --max-new-tokens 2048 \
      --reuse-cached-before-t1 results/lockbox_v2_n50/base_marlin_t1_2048_n50_math_l5_preds.jsonl \
      --n-spec-eval 16 --out results/world_model/verified_skill_compilation_math50.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from typing import Any

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from adaptive_reverse_inference import generate_self_speculative
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_world_model_copilot_math import assert_zero_overlap
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay
from looped_qwen3 import load_raw_4bit_base
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3, wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


DEFAULT_TRAIN_CACHE = os.path.join(
    "results",
    "world_model",
    "cache",
    "train_coda_pingpong_rlvr_v1_T3_d950061f_n50_K4_max1280_ch64_s2026.pt",
)
DEFAULT_OUT_JSON = os.path.join("results", "world_model", "verified_skill_compilation_math50.json")

BARE_SYSTEM_PROMPT = "You are a helpful assistant."

ANCHOR_PROBES: list[str] = [
    "Explain binary search time complexity concisely.",
    "What is the derivative of f(x) = 3x^3 - 5x + 2?",
    "Compute the greatest common divisor of 84 and 126.",
    "Describe conservation of angular momentum.",
]


# ---------------------------------------------------------------------------
# Small Utilities
# ---------------------------------------------------------------------------
def _ensure_t1_loop_disabled(model: Any) -> None:
    if hasattr(model, "_set_core_lora_active"):
        model._set_core_lora_active(False)
    if hasattr(model, "_set_coda_lora_active"):
        model._set_coda_lora_active(False)


def _detach_plastic_overlay(overlay: LivingPlasticOverlay) -> None:
    overlay.set_active(False)
    for lid in range(overlay.cfg.layer_start, overlay.cfg.layer_end):
        layer = overlay.qwen_model.layers[lid]
        for tname in overlay.cfg.targets:
            parent = layer.self_attn if tname in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
            cur = getattr(parent, tname, None)
            if hasattr(cur, "base") and hasattr(cur, "plastic_a"):
                setattr(parent, tname, cur.base)


def _eos_and_pad(tok: Any) -> tuple[list[int], int]:
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))
    return eos_ids, pad_id


def _get_device(model: Any) -> torch.device:
    if hasattr(model, "causallm"):
        return next(model.causallm.parameters()).device
    return next(model.parameters()).device


def _peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / 1e6, 1)
    return 0.0


def _build_anchor_prompt_ids(tok: Any, question: str) -> torch.LongTensor:
    msgs = [
        {"role": "system", "content": BARE_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    p_str = _format_chat(tok, msgs, disable_thinking=False)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    return torch.tensor([p_ids], dtype=torch.long)


# ---------------------------------------------------------------------------
# 1. Exact Paired Two-Sided McNemar Test & Cached Baseline Alignment
# ---------------------------------------------------------------------------
def mcnemar_exact_two_sided(before_correct: list[int], after_correct: list[int]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test comparing paired binary outcomes BEFORE vs AFTER."""
    if len(before_correct) != len(after_correct):
        raise ValueError(
            f"McNemar length mismatch: before={len(before_correct)} vs after={len(after_correct)}"
        )
    b_vec = [1 if bool(x) else 0 for x in before_correct]
    a_vec = [1 if bool(x) else 0 for x in after_correct]
    n = len(b_vec)

    wins = sum(1 for b, a in zip(b_vec, a_vec) if b == 0 and a == 1)      # +wins (AFTER fixes BEFORE)
    losses = sum(1 for b, a in zip(b_vec, a_vec) if b == 1 and a == 0)    # -losses (AFTER breaks BEFORE)
    both_ok = sum(1 for b, a in zip(b_vec, a_vec) if b == 1 and a == 1)
    both_bad = sum(1 for b, a in zip(b_vec, a_vec) if b == 0 and a == 0)
    n_disc = wins + losses

    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(wins, losses)
        tail = sum(math.comb(n_disc, j) for j in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)

    delta_pp = round(100.0 * (sum(a_vec) - sum(b_vec)) / max(1, n), 2)
    return {
        "n": n,
        "before_ok": int(sum(b_vec)),
        "after_ok": int(sum(a_vec)),
        "wins": int(wins),
        "losses": int(losses),
        "net_gain": int(wins - losses),
        "both_correct": int(both_ok),
        "both_wrong": int(both_bad),
        "discordant": int(n_disc),
        "delta_pp": delta_pp,
        "p_value": round(float(p_val), 6),
    }


def load_and_verify_cached_before_t1(
    jsonl_path: str,
    test_items: list[dict[str, Any]],
    *,
    max_new_tokens: int = 2048,
) -> dict[str, Any]:
    """Load cached BEFORE `T=1` predictions JSONL and strictly verify exact item-ID alignment."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Cached BEFORE T=1 predictions not found: {jsonl_path}")

    rows: list[dict[str, Any]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))

    by_id: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rows):
        rid = str(r.get("id", ""))
        if not rid:
            raise ValueError(f"Cached T=1 row {idx} is missing 'id' in {jsonl_path}")
        if rid in by_id:
            raise ValueError(f"Duplicate item id '{rid}' in cached T=1 predictions: {jsonl_path}")
        suite_val = r.get("suite")
        if suite_val is not None and str(suite_val) != "math_l5":
            raise ValueError(f"Cached T=1 row '{rid}' has suite='{suite_val}', expected 'math_l5'")
        by_id[rid] = r

    expected_ids = [str(it["id"]) for it in test_items]
    missing = [eid for eid in expected_ids if eid not in by_id]
    if missing:
        raise ValueError(
            f"Cached T=1 baseline ({jsonl_path}) is missing {len(missing)}/{len(expected_ids)} "
            f"test item IDs (first 5: {missing[:5]})"
        )

    aligned_rows = [by_id[eid] for eid in expected_ids]
    order_exact_prefix = (
        len(rows) >= len(expected_ids)
        and [str(r["id"]) for r in rows[: len(expected_ids)]] == expected_ids
    )

    correct_vec = [1 if bool(r.get("correct", False)) else 0 for r in aligned_rows]
    tok_lens = [int(r.get("n_tokens", 0)) for r in aligned_rows]
    n = max(1, len(aligned_rows))
    n_ok = int(sum(correct_vec))
    trunc_n = sum(1 for nt in tok_lens if nt >= max_new_tokens - 2)

    return {
        "n": len(aligned_rows),
        "ok": n_ok,
        "acc": round(n_ok / n, 4),
        "avg_tokens": round(sum(tok_lens) / n, 1),
        "trunc_rate": round(trunc_n / n, 4),
        "agg_tok_per_s": None,
        "peak_vram_mb": 0.0,
        "wall_s": 0.0,
        "reused_cache": True,
        "cache_path": jsonl_path,
        "exact_prefix_order_match": bool(order_exact_prefix),
        "correct_vec": correct_vec,
        "per_item": [
            {
                "id": str(r["id"]),
                "correct": bool(r.get("correct", False)),
                "ans_key": str(r.get("ans_key", "")),
                "n_tokens": int(r.get("n_tokens", 0)),
            }
            for r in aligned_rows
        ],
    }


# ---------------------------------------------------------------------------
# 2. Zero-Generation Verified Trace Filtering & Chunked Single-Pass T=1 Pivots
# ---------------------------------------------------------------------------
def filter_verified_traces(
    cache_payload: dict[str, Any],
    *,
    max_per_problem: int = 2,
    max_traces: int = 24,
    only_correct: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Strictly filter cached `T=3` rollouts by outcome verification and deduplicate per problem.

    When `only_correct=True` (default): drops EVERY record where `correct` is not strictly `True`,
    selects up to `max_per_problem` shortest verified traces per unique problem (maximizing reasoning
    density inside `max_compile_len`), and interleaves round-robin across problems up to `max_traces`.

    When `only_correct=False` (ablation control): selects strictly `correct == False` traces using
    the exact same deduplication & round-robin schedule.
    """
    items_list = list(cache_payload.get("items") or [])
    items_by_id: dict[str, dict[str, Any]] = {str(it["id"]): it for it in items_list}
    raw_recs = list(cache_payload.get("sampled") or cache_payload.get("records") or [])

    n_total = len(raw_recs)
    n_correct_all = 0
    n_incorrect_all = 0
    n_empty_dropped = 0
    n_missing_item_dropped = 0

    by_problem: dict[str, list[dict[str, Any]]] = {}
    problem_order: list[str] = []

    for rec in raw_recs:
        is_ok = rec.get("correct") is True
        if is_ok:
            n_correct_all += 1
        else:
            n_incorrect_all += 1

        if only_correct and (not is_ok):
            continue
        if (not only_correct) and is_ok:
            continue

        resp = str(rec.get("response") or "").strip()
        if not resp:
            n_empty_dropped += 1
            continue

        rid = str(rec.get("id", ""))
        item = items_by_id.get(rid)
        if item is None:
            item_idx = rec.get("item_idx")
            if isinstance(item_idx, int) and 0 <= item_idx < len(items_list):
                item = items_list[item_idx]
                rid = str(item.get("id", rid))
        if item is None or not str(item.get("question", "")).strip():
            n_missing_item_dropped += 1
            continue

        if rid not in by_problem:
            by_problem[rid] = []
            problem_order.append(rid)

        enriched = {
            "id": rid,
            "item_idx": int(rec.get("item_idx", -1)),
            "sample_idx": int(rec.get("sample_idx", 0)),
            "correct": bool(is_ok),
            "ans_key": str(rec.get("ans_key", "")),
            "n_tokens_cached": int(rec.get("n_tokens", 0)),
            "response": resp,
            "item": {
                "id": rid,
                "suite": "math_l5",
                "category": "math_bench",
                "question": str(item["question"]),
                "gold": str(item.get("gold", "")),
            },
        }
        by_problem[rid].append(enriched)

    # Deduplicate per problem: keep up to `max_per_problem` cleanest (shortest) traces per problem
    cap_per_prob = max(1, int(max_per_problem))
    per_prob_capped: dict[str, list[dict[str, Any]]] = {}
    for rid in problem_order:
        bucket = sorted(
            by_problem[rid],
            key=lambda r: (r["n_tokens_cached"] if r["n_tokens_cached"] > 0 else len(r["response"]), r["sample_idx"]),
        )
        per_prob_capped[rid] = bucket[:cap_per_prob]

    # Round-robin across unique problems to maximize problem diversity up to `max_traces`
    cap_total = max(0, int(max_traces))
    selected: list[dict[str, Any]] = []
    for slot in range(cap_per_prob):
        for rid in problem_order:
            if len(selected) >= cap_total:
                break
            b = per_prob_capped[rid]
            if slot < len(b):
                selected.append(b[slot])
        if len(selected) >= cap_total:
            break

    # Safety invariant check
    for tr in selected:
        if only_correct:
            assert tr["correct"] is True, f"BUG: non-verified trace leaked into verified set: {tr['id']}"
        else:
            assert tr["correct"] is False, f"BUG: verified trace leaked into unverified ablation: {tr['id']}"

    stats = {
        "mode": "verified_only" if only_correct else "unverified_only",
        "total_cached_records": n_total,
        "n_correct_in_cache": n_correct_all,
        "n_incorrect_in_cache": n_incorrect_all,
        "n_dropped_by_grade": n_incorrect_all if only_correct else n_correct_all,
        "n_empty_dropped": n_empty_dropped,
        "n_missing_item_dropped": n_missing_item_dropped,
        "n_unique_eligible_problems": len(problem_order),
        "max_per_problem": cap_per_prob,
        "max_traces": cap_total,
        "n_selected_traces": len(selected),
        "n_selected_unique_problems": len({tr["id"] for tr in selected}),
    }
    return selected, stats


@torch.no_grad()
def extract_t1_disagreement_pivots(
    model: Any,
    tok: Any,
    traces: list[dict[str, Any]],
    *,
    lm_head_chunk: int = 128,
    max_seq_len: int = 2048,
    max_compile_len: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ONE single-pass `T=1` forward per cached `T=3` trace with chunked `lm_head` (< 4.5 GB VRAM).

    Identifies exact token positions `pos` in `[prompt_len, L)` where:
        `argmax(logits_T1[pos - 1]) != full_ids[pos]`
    matching `LivingPlasticOverlay.compile_self_speculative_pivots(...)` index conventions bit-for-bit.
    """
    t0 = time.perf_counter()
    dev = _get_device(model)
    is_looped = hasattr(model, "qwen_model") and hasattr(model, "causallm")
    qwen_model = model.qwen_model if is_looped else model.model
    lm_head = model.causallm.lm_head if is_looped else model.lm_head

    _ensure_t1_loop_disabled(model)
    chunk_sz = max(1, int(lm_head_chunk))

    harvested: list[dict[str, Any]] = []
    total_comp_tokens = 0
    total_pivots_found = 0
    total_pivots_within_compile = 0

    for tr in traces:
        p_str = _format_chat(tok, item_messages_v2(tr["item"], "math_l5"), disable_thinking=False)
        p_ids = tok.encode(p_str, add_special_tokens=False)
        c_ids = tok.encode(tr["response"], add_special_tokens=False)
        if not p_ids or not c_ids:
            continue

        full_list = p_ids + c_ids
        if len(full_list) > int(max_seq_len):
            full_list = full_list[: int(max_seq_len)]
        L0 = len(p_ids)
        L_tot = len(full_list)
        Lc = L_tot - L0
        if Lc <= 0:
            continue

        ids = torch.tensor([full_list], dtype=torch.long, device=dev)
        base_out = qwen_model(input_ids=ids, use_cache=False)
        h_final = base_out.last_hidden_state[0]  # [L_tot, H]

        # Position `L0 + j - 1` predicts completion token `full_list[L0 + j]`
        pred_h = h_final[L0 - 1 : L_tot - 1]  # [Lc, H]
        tgt_ids = ids[0, L0:L_tot]            # [Lc]

        pivots: list[int] = []
        for c0 in range(0, Lc, chunk_sz):
            c1 = min(Lc, c0 + chunk_sz)
            logits_sl = lm_head(pred_h[c0:c1])
            preds_sl = logits_sl.argmax(dim=-1)
            mismatch_rel = torch.nonzero(preds_sl != tgt_ids[c0:c1], as_tuple=False).view(-1).tolist()
            for off in mismatch_rel:
                pivots.append(int(L0 + c0 + off))
            del logits_sl, preds_sl

        pivots_in_compile = sum(1 for p in pivots if 1 <= p < int(max_compile_len))
        total_comp_tokens += Lc
        total_pivots_found += len(pivots)
        total_pivots_within_compile += pivots_in_compile

        harvested.append({
            "id": tr["id"],
            "sample_idx": int(tr["sample_idx"]),
            "correct": bool(tr["correct"]),
            "seq_ids": ids.detach().cpu(),
            "prompt_len": int(L0),
            "comp_len": int(Lc),
            "pivots": pivots,
            "n_pivots": len(pivots),
            "n_pivots_within_compile_len": int(pivots_in_compile),
            "pivot_rate": round(len(pivots) / max(1, Lc), 4),
        })

        del ids, base_out, h_final, pred_h, tgt_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_tr = len(harvested)
    stats = {
        "n_verified_traces": n_tr,
        "total_tokens": int(total_comp_tokens),
        "total_pivots_found": int(total_pivots_found),
        "total_pivots_within_compile_len": int(total_pivots_within_compile),
        "pivot_rate": round(total_pivots_found / max(1, total_comp_tokens), 4),
        "mean_pivots_per_trace": round(total_pivots_found / max(1, n_tr), 2),
        "peak_vram_mb": _peak_vram_mb(),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return harvested, stats


# ---------------------------------------------------------------------------
# 3. VRAM-Safe O(1) Plastic Skill Compilation + QR-SVD + INT8 Archive Roundtrip
# ---------------------------------------------------------------------------
def compile_pivots_into_overlay(
    model: Any,
    tok: Any,
    harvested_traces: list[dict[str, Any]],
    *,
    tiny_smoke: bool,
    max_compile_len: int = 512,
    max_pivots_per_trace: int = 48,
    steps: int = 3,
    lr: float = 2e-4,
    beta_kl: float = 2.0,
    max_kl_anchor: float = 0.035,
    svd_energy: float = 0.98,
    save_archive_dir: str | None = None,
) -> tuple[LivingPlasticOverlay, dict[str, Any]]:
    """Compile harvested `T=1` disagreement pivots into `LivingPlasticOverlay` under KL rollback guard."""
    t0 = time.perf_counter()
    for p in model.parameters():
        p.requires_grad_(False)
    _ensure_t1_loop_disabled(model)

    is_looped = hasattr(model, "qwen_model")
    n_layers = len(model.qwen_model.layers) if is_looped else len(model.model.layers)
    if tiny_smoke:
        layer_start = 1
        layer_end = min(n_layers, 3)
        rank = 4
        alpha = 8.0
    else:
        layer_start = 12
        layer_end = min(n_layers, 28)
        rank = 8
        alpha = 16.0

    pcfg = LivingPlasticConfig(
        rank=rank,
        alpha=alpha,
        layer_start=layer_start,
        layer_end=layer_end,
        targets=("o_proj", "down_proj"),
        beta_kl=float(beta_kl),
        max_kl_anchor=float(max_kl_anchor),
        lr=float(lr),
    )
    overlay = LivingPlasticOverlay(model, cfg=pcfg)
    anchor_ids = [_build_anchor_prompt_ids(tok, q) for q in ANCHOR_PROBES]
    n_anchors = overlay.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)
    kl_before = round(overlay.measure_anchor_kl(), 6)

    compile_logs: list[dict[str, Any]] = []
    n_rollbacks = 0
    n_accepted_updates = 0
    total_pivots_compiled = 0

    for idx, tr in enumerate(harvested_traces):
        seq_cpu = tr["seq_ids"]
        seq_slice = seq_cpu[:, : int(max_compile_len)]
        pivs = [p for p in tr["pivots"] if 1 <= p < int(seq_slice.shape[1])]
        if not pivs:
            continue
        if len(pivs) > int(max_pivots_per_trace):
            stride = len(pivs) / float(max_pivots_per_trace)
            pivs = [pivs[int(i * stride)] for i in range(int(max_pivots_per_trace))]

        _ensure_t1_loop_disabled(model)
        rec = overlay.compile_self_speculative_pivots(
            seq_slice,
            pivs,
            steps=int(steps),
            lr=float(lr),
            beta_kl=float(beta_kl),
            max_kl_anchor=float(max_kl_anchor),
        )
        rec["trace_id"] = tr["id"]
        rec["sample_idx"] = int(tr["sample_idx"])
        rec["trace_correct"] = bool(tr["correct"])
        rec["seq_len_used"] = int(seq_slice.shape[1])
        compile_logs.append(rec)

        if rec.get("rolled_back"):
            n_rollbacks += 1
        else:
            n_accepted_updates += 1
            total_pivots_compiled += int(rec.get("n_pivots", 0))

        print(
            f"  [compile {idx + 1:2d}/{len(harvested_traces)}] {tr['id']}#s{tr['sample_idx']} | "
            f"pivs={rec['n_pivots']:2d} | CE {rec.get('ce_before', 0.0):.3f}->{rec.get('ce_after', 0.0):.3f} | "
            f"KL={rec.get('kl_after', 0.0):.5f} | rb={rec.get('rolled_back')} | peak_vram={_peak_vram_mb():.0f} MB",
            flush=True,
        )
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    # QR-SVD sleep compaction + INT8 save -> wipe -> reload persistence verification!
    svd_log = overlay.compact_all_svd(energy_threshold=float(svd_energy))
    if save_archive_dir:
        os.makedirs(save_archive_dir, exist_ok=True)
        arch_meta = overlay.save_int8_archive(save_archive_dir)
        overlay.reset_plastic_weights()
        overlay.load_int8_archive(save_archive_dir)
    else:
        with tempfile.TemporaryDirectory() as td:
            arch_meta = overlay.save_int8_archive(td)
            overlay.reset_plastic_weights()
            overlay.load_int8_archive(td)

    kl_after_int8 = round(overlay.measure_anchor_kl(), 6)
    archive_bytes = int(arch_meta["int8_archive_bytes"])
    archive_mb = round(archive_bytes / 1e6, 4)

    summary = {
        "config": pcfg.to_dict(),
        "n_anchor_probes": int(n_anchors),
        "max_compile_len": int(max_compile_len),
        "max_pivots_per_trace": int(max_pivots_per_trace),
        "steps_per_trace": int(steps),
        "lr": float(lr),
        "n_traces_attempted": len(compile_logs),
        "n_traces_accepted": int(n_accepted_updates),
        "n_rollbacks": int(n_rollbacks),
        "total_pivots_compiled": int(total_pivots_compiled),
        "kl_before": kl_before,
        "kl_after_int8": kl_after_int8,
        "max_kl_anchor": float(max_kl_anchor),
        "within_safe_kl": bool(kl_after_int8 <= float(max_kl_anchor)),
        "svd_rank_before": svd_log["mean_rank_before"],
        "svd_rank_after": svd_log["mean_rank_after"],
        "svd_energy_retained": svd_log["mean_energy_retained"],
        "svd_wall_ms": svd_log["wall_ms"],
        "archive_bytes": archive_bytes,
        "archive_mb": archive_mb,
        "delta_norm": round(overlay.total_delta_norm(), 5),
        "peak_vram_mb": _peak_vram_mb(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "trace_logs": compile_logs,
    }
    return overlay, summary


# ---------------------------------------------------------------------------
# 4. Length-Adaptive VRAM-Safe T=1 Evaluation & Self-Speculative T=1 -> T=3 Eval
# ---------------------------------------------------------------------------
@torch.no_grad()
def _eval_t1_adaptive_batched(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    gen_bs: int = 4,
    label: str = "T=1",
    preds_jsonl: str | None = None,
) -> dict[str, Any]:
    """Length-adaptive VRAM-safe batched greedy `T=1` evaluation on Lockbox V2 `math_l5`.

    Batching policy on CUDA (prevents Windows WDDM PCIe thrashing & stays `< 5.8 GiB` VRAM):
      - prompt `<= 180t`: `bs <= 4`
      - prompt `<= 320t`: `bs <= 2`
      - prompt `>  320t`: `bs == 1`
      - `use_cudagraph=(dev.type == 'cuda' and len(idxs) == 1)`
    """
    t0 = time.perf_counter()
    dev = _get_device(model)
    is_looped = hasattr(model, "cfg") and hasattr(model, "causallm")
    eos_ids, pad_id = _eos_and_pad(tok)
    _ensure_t1_loop_disabled(model)

    prompts = [_format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False) for it in items]
    prompt_tok_lens = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: prompt_tok_lens[i])

    outs: list[str] = [""] * len(items)
    tok_lens: list[int] = [0] * len(items)

    prev_side = tok.padding_side
    tok.padding_side = "left"
    cur_bs = max(1, int(gen_bs))
    pos = 0

    try:
        while pos < len(order):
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

            idxs = order[pos : pos + eff_bs]
            if dev.type == "cuda" and len(idxs) > 1:
                max_in_b = max(prompt_tok_lens[i] for i in idxs)
                if max_in_b > 320:
                    idxs = idxs[:1]
                elif max_in_b > 180 and len(idxs) > 2:
                    idxs = idxs[:2]

            tb = time.perf_counter()
            try:
                enc = tok(
                    [prompts[i] for i in idxs],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2800,
                    add_special_tokens=False,
                ).to(dev)
                in_len = int(enc["input_ids"].shape[1])

                if is_looped:
                    out_ids = model.generate(
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_new_tokens=int(max_new_tokens),
                        num_passes=1,
                        loop_cd_omega=0.0,
                        temperature=0.0,
                        eos_token_id=eos_ids,
                        pad_token_id=pad_id,
                        use_cudagraph=(dev.type == "cuda" and len(idxs) == 1),
                    )
                else:
                    out_ids = model.generate(
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_new_tokens=int(max_new_tokens),
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=eos_ids,
                        pad_token_id=pad_id,
                    )

                batch_toks = 0
                eos_set = set(eos_ids)
                for r_i, orig_i in enumerate(idxs):
                    raw_new = out_ids[r_i, in_len:].detach().cpu().tolist()
                    c_ids: list[int] = []
                    for tid in raw_new:
                        if tid == pad_id and pad_id not in eos_set:
                            break
                        c_ids.append(int(tid))
                        if tid in eos_set:
                            break
                    nt_i = len(c_ids)
                    tok_lens[orig_i] = nt_i
                    batch_toks += nt_i
                    outs[orig_i] = tok.decode(c_ids, skip_special_tokens=True).strip()

                pos += len(idxs)
                b_dt = max(1e-3, time.perf_counter() - tb)
                print(
                    f"  [{label}] {pos:2d}/{len(order)} | bs={len(idxs)} in={in_len:3d}t | "
                    f"{batch_toks:4d}t in {b_dt:5.1f}s ({batch_toks / b_dt:5.1f} tok/s) | "
                    f"peak_vram={_peak_vram_mb():.0f} MB",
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
                print(f"  [{label}] CUDA OOM -> reducing gen_bs to {cur_bs}", flush=True)
    finally:
        tok.padding_side = prev_side

    correct_vec: list[int] = []
    per_item: list[dict[str, Any]] = []
    trunc_n = 0

    pf = open(preds_jsonl, "w", encoding="utf-8") if preds_jsonl else None
    try:
        for it, raw, nt in zip(items, outs, tok_lens):
            ok, ak = grade_item_v2(it, "math_l5", raw)
            correct_vec.append(1 if ok else 0)
            trunc_n += int(nt >= int(max_new_tokens) - 2)
            per_item.append({
                "id": str(it["id"]),
                "correct": bool(ok),
                "ans_key": str(ak),
                "n_tokens": int(nt),
            })
            if pf is not None:
                pf.write(
                    json.dumps(
                        {
                            "id": str(it["id"]),
                            "suite": "math_l5",
                            "subfamily": str(it.get("subfamily") or "math_l5"),
                            "correct": bool(ok),
                            "ans_key": str(ak),
                            "n_tokens": int(nt),
                            "response": raw,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if pf is not None:
            pf.close()

    wall_s = max(1e-6, time.perf_counter() - t0)
    n = max(1, len(items))
    tot_toks = int(sum(tok_lens))
    n_ok = int(sum(correct_vec))
    return {
        "n": len(items),
        "ok": n_ok,
        "acc": round(n_ok / n, 4),
        "avg_tokens": round(tot_toks / n, 1),
        "trunc_rate": round(trunc_n / n, 4),
        "agg_tok_per_s": round(tot_toks / wall_s, 2),
        "peak_vram_mb": _peak_vram_mb(),
        "wall_s": round(wall_s, 2),
        "reused_cache": False,
        "preds_jsonl": preds_jsonl,
        "correct_vec": correct_vec,
        "per_item": per_item,
    }


@torch.no_grad()
def _eval_self_spec_subset(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int = 512,
    spec_k: int = 6,
    omega: float = 0.15,
    label: str = "SPEC",
) -> dict[str, Any]:
    """Evaluate `T=1 -> T=3` lossless self-speculative acceptance rate & speedup on `items`."""
    dev = _get_device(model)
    eos_ids, _ = _eos_and_pad(tok)
    use_cg = dev.type == "cuda"

    ok = 0
    tot_drafted = 0
    tot_accepted = 0
    tot_gen = 0
    tot_verify = 0
    tot_wall = 0.0
    acc_rates: list[float] = []
    per_item: list[dict[str, Any]] = []

    for idx, it in enumerate(items):
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        inp = torch.tensor([tok.encode(p_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        L0 = int(inp.shape[1])

        res = generate_self_speculative(
            model,
            inp,
            max_new_tokens=int(max_new_tokens),
            num_passes=3,
            spec_k=int(spec_k),
            loop_cd_omega=float(omega),
            eos_token_id=eos_ids,
            use_cudagraph=use_cg,
        )
        seq = res["sequences"]
        gen_ids = seq[0, L0:]
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        is_ok, ak = grade_item_v2(it, "math_l5", text)

        ok += int(bool(is_ok))
        tot_drafted += int(res["n_drafted"])
        tot_accepted += int(res["n_accepted_draft"])
        tot_gen += int(res["n_generated"])
        tot_verify += int(res["n_verify_calls"])
        tot_wall += float(res["wall_s"])
        acc_rates.append(float(res["acceptance_rate"]))

        per_item.append({
            "id": str(it["id"]),
            "t3_correct": bool(is_ok),
            "ans_key": str(ak),
            "n_generated": int(res["n_generated"]),
            "n_drafted": int(res["n_drafted"]),
            "n_accepted_draft": int(res["n_accepted_draft"]),
            "acceptance_rate": round(float(res["acceptance_rate"]), 4),
            "avg_tokens_per_verify": round(float(res["avg_tokens_per_verify"]), 3),
            "tok_per_s": round(float(res["tok_per_s"]), 2),
        })

        print(
            f"  [{label}] {idx + 1:2d}/{len(items)} {it['id']} | "
            f"accept={res['acceptance_rate'] * 100:5.1f}% ({res['n_accepted_draft']}/{res['n_drafted']}) | "
            f"tok/ver={res['avg_tokens_per_verify']:.2f} | {res['tok_per_s']:5.1f} tok/s | "
            f"peak_vram={_peak_vram_mb():.0f} MB",
            flush=True,
        )
        del inp, seq, res
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    n = max(1, len(items))
    micro_acc = tot_accepted / max(1, tot_drafted)
    return {
        "n": len(items),
        "max_new_tokens": int(max_new_tokens),
        "spec_k": int(spec_k),
        "omega": float(omega),
        "t3_ok": int(ok),
        "t3_acc": round(ok / n, 4),
        "total_drafted": int(tot_drafted),
        "total_accepted_draft": int(tot_accepted),
        "micro_acceptance_rate": round(micro_acc, 4),
        "mean_acceptance_rate": round(sum(acc_rates) / n, 4),
        "avg_tokens_per_verify": round(max(0, tot_gen - len(items)) / max(1, tot_verify), 3),
        "avg_tokens": round(tot_gen / n, 1),
        "agg_tok_per_s": round(tot_gen / max(1e-6, tot_wall), 2),
        "peak_vram_mb": _peak_vram_mb(),
        "wall_s": round(tot_wall, 2),
        "per_item": per_item,
    }


# ---------------------------------------------------------------------------
# 5. Tiny-Smoke 0-GPU CPU Builder (4-Layer Qwen3 + Synthetic Cached Traces)
# ---------------------------------------------------------------------------
def build_tiny_smoke_model_and_cache(seed: int = 2026) -> tuple[Any, Any, dict[str, Any]]:
    """Build a 4-layer CPU `Qwen3ForCausalLM` wrapped in `PingPongLoopedQwen3` + synthetic train cache."""
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    torch.manual_seed(int(seed))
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
        coda_feedback=True,
        coda_fb_rank=4,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=1,
        grad_checkpoint=False,
    )
    model = PingPongLoopedQwen3(base_m, pp_cfg).eval()
    # Perturb loop weights slightly so T=3 genuinely diverges from T=1 in CPU smoke!
    with torch.no_grad():
        g = torch.Generator().manual_seed(int(seed) + 123)
        for _, p in model.loop_named_parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.20)
    for p in model.parameters():
        p.requires_grad_(False)

    items = [
        {"id": "smoke-auth-01", "gold": "106", "question": "Compute 17 * 6 + 4 using integer arithmetic."},
        {"id": "smoke-auth-02", "gold": "87", "question": "Evaluate 25 * 4 - 13 step by step."},
        {"id": "smoke-auth-03", "gold": "91", "question": "Find the exact value of 13 * 7."},
        {"id": "smoke-auth-04", "gold": "42", "question": "Solve for x when 3x + 9 = 135."},
    ]
    sampled = [
        # Problem 1: 3 verified-correct + 1 wrong (tests max_per_problem=2 deduplication + dropping wrong!)
        {"item_idx": 0, "sample_idx": 0, "id": "smoke-auth-01", "correct": True, "ans_key": "106", "n_tokens": 24,
         "response": "First compute 17 * 6 = 102. Then add 4 to obtain 106. Thus the answer is \\boxed{106}."},
        {"item_idx": 0, "sample_idx": 1, "id": "smoke-auth-01", "correct": True, "ans_key": "106", "n_tokens": 30,
         "response": "Break 17 * 6 into 10 * 6 + 7 * 6 = 60 + 42 = 102, and 102 + 4 = 106. Answer: \\boxed{106}."},
        {"item_idx": 0, "sample_idx": 2, "id": "smoke-auth-01", "correct": True, "ans_key": "106", "n_tokens": 42,
         "response": "We multiply seventeen by six to get one hundred two, then add four to get one hundred six: \\boxed{106}."},
        {"item_idx": 0, "sample_idx": 3, "id": "smoke-auth-01", "correct": False, "ans_key": "96", "n_tokens": 20,
         "response": "17 * 6 = 92, plus 4 gives \\boxed{96}."},
        # Problem 2: 1 verified-correct + 1 wrong
        {"item_idx": 1, "sample_idx": 0, "id": "smoke-auth-02", "correct": False, "ans_key": "85", "n_tokens": 18,
         "response": "25 * 4 = 100 and 100 - 13 = \\boxed{85}."},
        {"item_idx": 1, "sample_idx": 1, "id": "smoke-auth-02", "correct": True, "ans_key": "87", "n_tokens": 22,
         "response": "Multiply 25 * 4 = 100. Subtract 13 to get 87. Final answer: \\boxed{87}."},
        # Problem 3: 1 verified-correct
        {"item_idx": 2, "sample_idx": 0, "id": "smoke-auth-03", "correct": True, "ans_key": "91", "n_tokens": 20,
         "response": "13 * 7 = 10 * 7 + 3 * 7 = 70 + 21 = 91. Therefore \\boxed{91}."},
        # Problem 4: 0 verified-correct (all wrong -> must be completely excluded!)
        {"item_idx": 3, "sample_idx": 0, "id": "smoke-auth-04", "correct": False, "ans_key": "40", "n_tokens": 20,
         "response": "3x = 120 so x = \\boxed{40}."},
    ]
    synthetic_cache = {
        "split": "train",
        "model_tag": "tiny_smoke_pp4_T3",
        "n_items": len(items),
        "k_samples": 4,
        "chunk_tokens": 64,
        "max_new_tokens": 64,
        "synthetic_smoke_labels": True,
        "items": items,
        "greedy": [],
        "sampled": sampled,
    }
    return model, tok, synthetic_cache


# ---------------------------------------------------------------------------
# Main Experiment Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Milestone 2: Outcome-Verified T=3 -> T=1 Self-Speculative Skill Compilation on Sealed Lockbox V2 math_l5"
    )
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--train-cache", default=DEFAULT_TRAIN_CACHE)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument(
        "--reuse-cached-before-t1",
        default=None,
        help="Optional path to cached BEFORE T=1 predictions jsonl (e.g. base_marlin_t1_2048_n50_math_l5_preds.jsonl)",
    )
    ap.add_argument("--n-spec-eval", type=int, default=16)
    ap.add_argument("--spec-max-new-tokens", type=int, default=512)
    ap.add_argument("--spec-k", type=int, default=6)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--max-traces", type=int, default=24)
    ap.add_argument("--max-per-problem", type=int, default=2)
    ap.add_argument("--max-compile-len", type=int, default=512)
    ap.add_argument("--max-pivots-per-trace", type=int, default=48)
    ap.add_argument("--compile-steps", type=int, default=3)
    ap.add_argument("--compile-lr", type=float, default=2e-4)
    ap.add_argument("--beta-kl", type=float, default=2.0)
    ap.add_argument("--max-kl-anchor", type=float, default=0.035)
    ap.add_argument("--svd-energy", type=float, default=0.98)
    ap.add_argument("--gen-bs", type=int, default=4)
    ap.add_argument("--lm-head-chunk", type=int, default=128)
    ap.add_argument(
        "--include-unverified-ablation",
        action="store_true",
        help="Also run an unverified (`correct == False`) trace compilation control arm on a fresh overlay",
    )
    ap.add_argument("--save-archive-dir", default=None, help="Optional directory to persist compiled INT8 archive")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 0-GPU CPU verification mode (< 15s)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    # 1. Load model, train cache, and sealed Lockbox V2 math_l5 test items
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok, cache_payload = build_tiny_smoke_model_and_cache(seed=int(args.seed))
        by_suite = load_sealed_lockbox_v2(verify_seal=True)
        all_lockbox_math = list(by_suite["math_l5"]) + list(by_suite.get("aime_24_25", []))
        n_test_eff = min(int(args.n_test), 3)
        test_items = list(by_suite["math_l5"])[:n_test_eff]
        n_spec_eff = min(int(args.n_spec_eval), 2, len(test_items))
        max_new_t1 = min(int(args.max_new_tokens), 12)
        max_new_spec = min(int(args.spec_max_new_tokens), 10)
        spec_k_eff = min(int(args.spec_k), 4)
        max_compile_len = min(int(args.max_compile_len), 96)
        max_pivs_per_tr = min(int(args.max_pivots_per_trace), 16)
        compile_steps = min(int(args.compile_steps), 2)
        compile_lr = 5e-3
        max_kl_anchor = 0.25
        gen_bs = 2
        train_cache_src = "<synthetic_tiny_smoke>"
    else:
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
        model = wrap_with_pingpong_adapter(
            base_m,
            loop_adapter_dir=args.loop_adapter,
            num_passes=3,
            loop_cd_omega=0.0,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        if not os.path.exists(args.train_cache):
            raise FileNotFoundError(f"Train cache .pt not found: {args.train_cache}")
        cache_payload = torch.load(args.train_cache, map_location="cpu", weights_only=False)
        by_suite = load_sealed_lockbox_v2(verify_seal=True)
        all_lockbox_math = list(by_suite["math_l5"]) + list(by_suite.get("aime_24_25", []))
        n_test_eff = min(int(args.n_test), len(by_suite["math_l5"]))
        test_items = list(by_suite["math_l5"])[:n_test_eff]
        n_spec_eff = min(int(args.n_spec_eval), len(test_items))
        max_new_t1 = int(args.max_new_tokens)
        max_new_spec = int(args.spec_max_new_tokens)
        spec_k_eff = int(args.spec_k)
        max_compile_len = int(args.max_compile_len)
        max_pivs_per_tr = int(args.max_pivots_per_trace)
        compile_steps = int(args.compile_steps)
        compile_lr = float(args.compile_lr)
        max_kl_anchor = float(args.max_kl_anchor)
        gen_bs = int(args.gen_bs)
        train_cache_src = str(args.train_cache)

    # Zero-leakage audit between train cache problems and Sealed Lockbox V2 math bank
    leakage_audit = assert_zero_overlap(list(cache_payload.get("items") or []), all_lockbox_math)
    print(
        f"[audit] Zero-leakage PASSED: {leakage_audit['n_train']} train vs {leakage_audit['n_test_checked']} "
        f"Lockbox math items (exact=0, max_6gram_jaccard={leakage_audit['max_6gram_jaccard']})",
        flush=True,
    )

    spec_items = test_items[:n_spec_eff]
    report: dict[str, Any] = {
        "experiment": "Milestone2_Verified_T3_to_T1_Skill_Compilation_LockboxV2_MathL5",
        "tiny_smoke": bool(args.tiny_smoke),
        "base_model": "tiny_smoke_4L" if args.tiny_smoke else args.base_model,
        "loop_adapter": "tiny_smoke_pp" if args.tiny_smoke else args.loop_adapter,
        "train_cache": train_cache_src,
        "n_test": len(test_items),
        "max_new_tokens_t1": max_new_t1,
        "n_spec_eval": len(spec_items),
        "max_new_tokens_spec": max_new_spec,
        "zero_leakage_audit": leakage_audit,
        "trace_filter": None,
        "pivot_harvest": None,
        "compilation": None,
        "before": {"t1": None, "self_spec": None},
        "after": {"t1": None, "self_spec": None},
        "mcnemar_t1": None,
        "deltas": None,
        "unverified_ablation": None,
    }

    def _flush() -> None:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        with open(out_abs, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    # 2. Zero-Generation Verified Trace Filtering + Single-Pass Chunked T=1 Pivot Harvesting
    print("\n=== [STEP 1: Zero-Generation Verified-Only T=3 -> T=1 Pivot Harvesting] ===", flush=True)
    verified_traces, filter_stats = filter_verified_traces(
        cache_payload,
        max_per_problem=int(args.max_per_problem),
        max_traces=int(args.max_traces),
        only_correct=True,
    )
    print(
        f"  [filter] selected={filter_stats['n_selected_traces']} verified traces across "
        f"{filter_stats['n_selected_unique_problems']} unique problems "
        f"(dropped {filter_stats['n_dropped_by_grade']} incorrect out of {filter_stats['total_cached_records']})",
        flush=True,
    )
    harvested_traces, pivot_stats = extract_t1_disagreement_pivots(
        model,
        tok,
        verified_traces,
        lm_head_chunk=int(args.lm_head_chunk),
        max_seq_len=2048,
        max_compile_len=max_compile_len,
    )
    print(
        f"  [pivots] traces={pivot_stats['n_verified_traces']} | total_tokens={pivot_stats['total_tokens']} | "
        f"total_pivots_found={pivot_stats['total_pivots_found']} (rate={pivot_stats['pivot_rate'] * 100:.2f}%, "
        f"within_{max_compile_len}t={pivot_stats['total_pivots_within_compile_len']}) | "
        f"wall={pivot_stats['wall_s']}s | peak_vram={pivot_stats['peak_vram_mb']:.0f} MB",
        flush=True,
    )
    report["trace_filter"] = filter_stats
    report["pivot_harvest"] = pivot_stats
    _flush()

    # 3. BEFORE Evaluation on Sealed Lockbox V2 math_l5 (T=1 + Self-Speculative)
    print("\n=== [STEP 2: BEFORE Compilation Baseline on Sealed Lockbox V2 math_l5] ===", flush=True)
    if args.reuse_cached_before_t1:
        t1_before = load_and_verify_cached_before_t1(
            args.reuse_cached_before_t1,
            test_items,
            max_new_tokens=max_new_t1,
        )
        print(
            f"  [BEFORE T=1 CACHED] {t1_before['ok']}/{t1_before['n']} ({t1_before['acc'] * 100:.1f}%) | "
            f"avg_tok={t1_before['avg_tokens']} | exact_order={t1_before['exact_prefix_order_match']} | "
            f"path={args.reuse_cached_before_t1}",
            flush=True,
        )
    else:
        before_preds_p = os.path.splitext(out_abs)[0] + "_before_t1_preds.jsonl"
        t1_before = _eval_t1_adaptive_batched(
            model,
            tok,
            test_items,
            max_new_tokens=max_new_t1,
            gen_bs=gen_bs,
            label="BEFORE-T1",
            preds_jsonl=before_preds_p,
        )
        print(
            f"  [BEFORE T=1 FRESH ] {t1_before['ok']}/{t1_before['n']} ({t1_before['acc'] * 100:.1f}%) | "
            f"avg_tok={t1_before['avg_tokens']} | {t1_before['agg_tok_per_s']} tok/s | wall={t1_before['wall_s']}s",
            flush=True,
        )
    report["before"]["t1"] = t1_before
    _flush()

    spec_before: dict[str, Any] | None = None
    if len(spec_items) > 0:
        spec_before = _eval_self_spec_subset(
            model,
            tok,
            spec_items,
            max_new_tokens=max_new_spec,
            spec_k=spec_k_eff,
            omega=float(args.omega),
            label="BEFORE-SPEC",
        )
        print(
            f"  [BEFORE SPEC n={spec_before['n']}] T=3 acc={spec_before['t3_acc'] * 100:.1f}% | "
            f"micro_accept={spec_before['micro_acceptance_rate'] * 100:.2f}% | "
            f"tok/ver={spec_before['avg_tokens_per_verify']:.3f} | {spec_before['agg_tok_per_s']:.1f} tok/s",
            flush=True,
        )
    report["before"]["self_spec"] = spec_before
    _flush()

    # 4. VRAM-Safe O(1) Plastic Compilation + QR-SVD + INT8 Archive Save/Wipe/Reload
    print("\n=== [STEP 3: Compiling Verified Pivots into LivingPlasticOverlay + QR-SVD + INT8] ===", flush=True)
    overlay, comp_summary = compile_pivots_into_overlay(
        model,
        tok,
        harvested_traces,
        tiny_smoke=bool(args.tiny_smoke),
        max_compile_len=max_compile_len,
        max_pivots_per_trace=max_pivs_per_tr,
        steps=compile_steps,
        lr=compile_lr,
        beta_kl=float(args.beta_kl),
        max_kl_anchor=max_kl_anchor,
        svd_energy=float(args.svd_energy),
        save_archive_dir=args.save_archive_dir,
    )
    print(
        f"  [compile DONE] compiled={comp_summary['total_pivots_compiled']} pivots across "
        f"{comp_summary['n_traces_accepted']}/{comp_summary['n_traces_attempted']} traces "
        f"(rollbacks={comp_summary['n_rollbacks']}) | KL: {comp_summary['kl_before']:.5f} -> "
        f"{comp_summary['kl_after_int8']:.5f} (<= {max_kl_anchor}) | SVD rank={comp_summary['svd_rank_after']} | "
        f"INT8={comp_summary['archive_mb']} MB | wall={comp_summary['wall_s']}s",
        flush=True,
    )
    report["compilation"] = comp_summary
    _flush()

    # 5. AFTER Evaluation on Exact Same Sealed Lockbox V2 math_l5 (T=1 + Self-Speculative)
    print("\n=== [STEP 4: AFTER Verified Compilation Held-Out Evaluation on Sealed Lockbox V2 math_l5] ===", flush=True)
    overlay.set_active(True)
    after_preds_p = os.path.splitext(out_abs)[0] + "_after_t1_preds.jsonl"
    t1_after = _eval_t1_adaptive_batched(
        model,
        tok,
        test_items,
        max_new_tokens=max_new_t1,
        gen_bs=gen_bs,
        label="AFTER-T1",
        preds_jsonl=after_preds_p,
    )
    report["after"]["t1"] = t1_after
    mcnemar_t1 = mcnemar_exact_two_sided(t1_before["correct_vec"], t1_after["correct_vec"])
    report["mcnemar_t1"] = mcnemar_t1
    print(
        f"  [AFTER T=1 ] {t1_after['ok']}/{t1_after['n']} ({t1_after['acc'] * 100:.1f}%) | "
        f"delta={mcnemar_t1['delta_pp']:+.2f} pp (+{mcnemar_t1['wins']}/-{mcnemar_t1['losses']}, "
        f"McNemar p={mcnemar_t1['p_value']:.4f}) | avg_tok={t1_after['avg_tokens']} | "
        f"{t1_after['agg_tok_per_s']} tok/s",
        flush=True,
    )
    _flush()

    spec_after: dict[str, Any] | None = None
    if len(spec_items) > 0:
        spec_after = _eval_self_spec_subset(
            model,
            tok,
            spec_items,
            max_new_tokens=max_new_spec,
            spec_k=spec_k_eff,
            omega=float(args.omega),
            label="AFTER-SPEC",
        )
        print(
            f"  [AFTER SPEC n={spec_after['n']}] T=3 acc={spec_after['t3_acc'] * 100:.1f}% | "
            f"micro_accept={spec_after['micro_acceptance_rate'] * 100:.2f}% | "
            f"tok/ver={spec_after['avg_tokens_per_verify']:.3f} | {spec_after['agg_tok_per_s']:.1f} tok/s",
            flush=True,
        )
    overlay.set_active(False)
    report["after"]["self_spec"] = spec_after

    deltas: dict[str, Any] = {
        "t1_acc_before": t1_before["acc"],
        "t1_acc_after": t1_after["acc"],
        "t1_acc_delta_pp": mcnemar_t1["delta_pp"],
        "t1_wins": mcnemar_t1["wins"],
        "t1_losses": mcnemar_t1["losses"],
        "t1_mcnemar_p": mcnemar_t1["p_value"],
    }
    if spec_before is not None and spec_after is not None:
        deltas["spec_micro_acceptance_before"] = spec_before["micro_acceptance_rate"]
        deltas["spec_micro_acceptance_after"] = spec_after["micro_acceptance_rate"]
        deltas["spec_acceptance_delta_pp"] = round(
            (spec_after["micro_acceptance_rate"] - spec_before["micro_acceptance_rate"]) * 100.0, 2
        )
        deltas["spec_tok_per_verify_delta"] = round(
            spec_after["avg_tokens_per_verify"] - spec_before["avg_tokens_per_verify"], 3
        )
        deltas["spec_speedup_ratio"] = round(
            spec_after["agg_tok_per_s"] / max(1e-6, spec_before["agg_tok_per_s"]), 3
        )
    report["deltas"] = deltas
    _flush()

    _detach_plastic_overlay(overlay)
    del overlay
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Optional Unverified (`correct == False`) Ablation Control
    if args.include_unverified_ablation:
        print("\n=== [ABLATION CONTROL: Unverified (`correct == False`) Trace Compilation] ===", flush=True)
        unver_traces, unver_filter = filter_verified_traces(
            cache_payload,
            max_per_problem=int(args.max_per_problem),
            max_traces=min(int(args.max_traces), max(1, len(verified_traces))),
            only_correct=False,
        )
        unver_harvested, unver_pivots = extract_t1_disagreement_pivots(
            model,
            tok,
            unver_traces,
            lm_head_chunk=int(args.lm_head_chunk),
            max_seq_len=2048,
            max_compile_len=max_compile_len,
        )
        ov_unver, unver_comp = compile_pivots_into_overlay(
            model,
            tok,
            unver_harvested,
            tiny_smoke=bool(args.tiny_smoke),
            max_compile_len=max_compile_len,
            max_pivots_per_trace=max_pivs_per_tr,
            steps=compile_steps,
            lr=compile_lr,
            beta_kl=float(args.beta_kl),
            max_kl_anchor=max_kl_anchor,
            svd_energy=float(args.svd_energy),
        )
        ov_unver.set_active(True)
        unver_t1 = _eval_t1_adaptive_batched(
            model,
            tok,
            test_items,
            max_new_tokens=max_new_t1,
            gen_bs=gen_bs,
            label="UNVER-T1",
        )
        ov_unver.set_active(False)
        unver_mcnemar = mcnemar_exact_two_sided(t1_before["correct_vec"], unver_t1["correct_vec"])
        report["unverified_ablation"] = {
            "trace_filter": unver_filter,
            "pivot_harvest": unver_pivots,
            "compilation": unver_comp,
            "t1_after": unver_t1,
            "mcnemar_vs_before": unver_mcnemar,
        }
        _detach_plastic_overlay(ov_unver)
        del ov_unver
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _flush()

    print(
        f"\n[Milestone 2 DONE] Saved {out_abs} ({report['elapsed_s']}s) | "
        f"T=1: {t1_before['acc'] * 100:.1f}% -> {t1_after['acc'] * 100:.1f}% "
        f"({mcnemar_t1['delta_pp']:+.2f}pp, +{mcnemar_t1['wins']}/-{mcnemar_t1['losses']}, "
        f"p={mcnemar_t1['p_value']:.4f}) | INT8={comp_summary['archive_mb']}MB | "
        f"KL={comp_summary['kl_after_int8']:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
