"""Track I-3: Selective Continuation (`2,048t -> 4,096t`) on Sealed Lockbox V2 (`math_l5`, `mmlu_pro_stem`).

Scientifically tests pure unprompted sequential continuation (`2,048t -> 4,096t`) ONLY on items that
hit the hard `2,048t` generation cap (`n_tokens >= trunc_threshold`), with ZERO wasted compute on
already-finished items (`extra_tokens = 0`), for BOTH:
  1. `coda_t3`: `Coda-PP-v1` (`T=3`, `omega=0.15`) via lossless shared-stem `generate_self_speculative`
     (`spec_k=6`, `use_cudagraph=True`).
  2. `base_t1`: Frozen Base (`T=1`, `omega=0.0`) via exact greedy `model.generate(num_passes=1, use_cudagraph=True)`.

Key Guarantees:
  - Strict `50/50` ID alignment + `0` re-grade mismatches against the real cached `2,048t` JSONLs.
  - Zero prompt injection: seamless mid-thought continuation from exact `prompt_ids + cached_resp_ids`
    (with any trailing EOS stripped), decoding ONLY the newly generated tokens and stitching onto
    `cached_response` without dropping boundary whitespace.
  - `< 6.0 GiB` VRAM safety on RTX 4070 8 GB (`B=1`, `gc.collect(); torch.cuda.empty_cache()` after
    every continued item so `StaticCache` + `CUDAGraph` pools never accumulate).
  - Atomic per-item `.ckpt.jsonl` checkpoint/resume + full 50-item `*_4096_preds.jsonl` outputs +
    exact two-sided McNemar tests (both `2,048t -> 4,096t` lift per arm and direct head-to-head
    `Coda-PP-v1 (4096t)` vs `Base (4096t)`).

Usage:
  # 0-GPU CPU smoke verification (< 15s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_selective_continuation_4096.py \
      --tiny-smoke --out /tmp/selective_cont_smoke.json

  # Full RTX 4070 8 GB evaluation (both arms x both suites, resumable):
  /home/rdcdt/vllm-venv/bin/python -u eval_selective_continuation_4096.py \
      --arms coda_t3,base_t1 --suites math_l5,mmlu_pro_stem --n-test 50 \
      --trunc-threshold 2048 --extra-tokens 2048 --num-passes 3 --omega 0.15 --spec-k 6 \
      --resume --out results/intelligence/selective_continuation_4096_n50.json
"""
from __future__ import annotations

import argparse
import gc
import json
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
from eval_verified_skill_compilation import (
    _eos_and_pad,
    _get_device,
    build_tiny_smoke_model_and_cache,
    mcnemar_exact_two_sided,
)
from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


VALID_ARMS = ("coda_t3", "base_t1")
DEFAULT_OUT_JSON = os.path.join("results", "intelligence", "selective_continuation_4096_n50.json")

DEFAULT_CACHED_BASELINES: dict[str, dict[str, str]] = {
    "coda_t3": {
        "math_l5": os.path.join(
            "results", "lockbox_v2_n50", "coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_math_l5_preds.jsonl"
        ),
        "mmlu_pro_stem": os.path.join(
            "results", "lockbox_v2_n50", "coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_mmlu_pro_stem_preds.jsonl"
        ),
    },
    "base_t1": {
        "math_l5": os.path.join(
            "results", "lockbox_v2_n50", "base_marlin_t1_2048_n50_math_l5_preds.jsonl"
        ),
        "mmlu_pro_stem": os.path.join(
            "results", "lockbox_v2_n50", "base_marlin_t1_2048_n50_mmlu_pro_stem_preds.jsonl"
        ),
    },
}


# ---------------------------------------------------------------------------
# 1. Atomic I/O & VRAM Helpers
# ---------------------------------------------------------------------------
def _atomic_write_text(path: str, text: str) -> None:
    """Atomically write UTF-8 text to `path` via sibling temp file + `os.replace`."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".part", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _atomic_write_json(path: str, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _atomic_write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)
    _atomic_write_text(path, content)


def _cur_vram_mb() -> float:
    if torch.cuda.is_available():
        return round(float(torch.cuda.memory_allocated()) / 1e6, 1)
    return 0.0


def _peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / 1e6, 1)
    return 0.0


def _reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. Cached 2,048t Baseline Loading, Alignment, and Re-Grade Verification
# ---------------------------------------------------------------------------
def is_truncated_row(row: dict[str, Any], trunc_threshold: int = 2048) -> bool:
    """Return True iff cached 2,048t row hit the truncation threshold."""
    if bool(row.get("truncated", False)):
        return True
    return int(row.get("n_tokens", 0)) >= int(trunc_threshold)


def load_and_verify_cached_2048_baseline(
    jsonl_path: str,
    test_items: list[dict[str, Any]],
    *,
    suite: str,
    trunc_threshold: int = 2048,
    verify_regrade: bool = True,
) -> dict[str, Any]:
    """Load a cached `2,048t` predictions JSONL, enforce exact ID alignment, and verify 0 regrade mismatches."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Cached 2,048t baseline not found for suite='{suite}': {jsonl_path}")

    rows: list[dict[str, Any]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))

    by_id: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rows):
        rid = str(r.get("id", ""))
        if not rid:
            raise ValueError(f"Cached row {idx} missing 'id' in {jsonl_path}")
        if rid in by_id:
            raise ValueError(f"Duplicate item id '{rid}' in cached baseline: {jsonl_path}")
        suite_val = r.get("suite")
        if suite_val is not None and str(suite_val) != str(suite):
            raise ValueError(
                f"Cached row '{rid}' has suite='{suite_val}', expected '{suite}' in {jsonl_path}"
            )
        by_id[rid] = r

    expected_ids = [str(it["id"]) for it in test_items]
    missing = [eid for eid in expected_ids if eid not in by_id]
    if missing:
        raise ValueError(
            f"Cached baseline ({jsonl_path}) missing {len(missing)}/{len(expected_ids)} "
            f"IDs for suite '{suite}' (first 5: {missing[:5]})"
        )

    aligned_rows = [by_id[eid] for eid in expected_ids]
    order_exact_prefix = (
        len(rows) >= len(expected_ids)
        and [str(r["id"]) for r in rows[: len(expected_ids)]] == expected_ids
    )
    order_exact_full = (
        len(rows) == len(expected_ids)
        and [str(r["id"]) for r in rows] == expected_ids
    )

    regrade_mismatches: list[dict[str, Any]] = []
    correct_vec: list[int] = []
    tok_lens: list[int] = []
    n_truncated = 0
    n_trunc_ok = 0
    n_finished = 0
    n_finished_ok = 0

    for it, r in zip(test_items, aligned_rows):
        resp = str(r.get("response", ""))
        cached_ok = bool(r.get("correct", False))
        regraded_ok, regraded_ak = grade_item_v2(it, suite, resp)
        if bool(regraded_ok) != cached_ok:
            regrade_mismatches.append({
                "id": str(r["id"]),
                "cached_ok": cached_ok,
                "regraded_ok": bool(regraded_ok),
                "cached_ans_key": str(r.get("ans_key", "")),
                "regraded_ans_key": str(regraded_ak),
            })
        nt = int(r.get("n_tokens", 0))
        is_trunc = is_truncated_row(r, trunc_threshold=trunc_threshold)
        correct_vec.append(1 if cached_ok else 0)
        tok_lens.append(nt)
        if is_trunc:
            n_truncated += 1
            n_trunc_ok += int(cached_ok)
        else:
            n_finished += 1
            n_finished_ok += int(cached_ok)

    if verify_regrade and regrade_mismatches:
        raise ValueError(
            f"Re-grade mismatch on {len(regrade_mismatches)}/{len(aligned_rows)} cached rows "
            f"for suite='{suite}' ({jsonl_path}): first={regrade_mismatches[0]}"
        )

    n = max(1, len(aligned_rows))
    n_ok = int(sum(correct_vec))
    tot_toks = int(sum(tok_lens))
    fin_prec = round(n_finished_ok / n_finished, 4) if n_finished > 0 else None

    return {
        "suite": str(suite),
        "cache_path": jsonl_path,
        "n": len(aligned_rows),
        "ok": n_ok,
        "acc": round(n_ok / n, 4),
        "trunc_threshold": int(trunc_threshold),
        "n_truncated": int(n_truncated),
        "n_trunc_ok": int(n_trunc_ok),
        "n_trunc_wrong": int(n_truncated - n_trunc_ok),
        "n_finished": int(n_finished),
        "n_finished_ok": int(n_finished_ok),
        "finished_precision": fin_prec,
        "total_tokens": tot_toks,
        "avg_tokens": round(tot_toks / n, 1),
        "regrade_mismatches": len(regrade_mismatches),
        "exact_prefix_order_match": bool(order_exact_prefix),
        "exact_full_order_match": bool(order_exact_full),
        "correct_vec": correct_vec,
        "aligned_rows": aligned_rows,
    }


# ---------------------------------------------------------------------------
# 3. Exact Unprompted Continuation Prefill & Stitching
# ---------------------------------------------------------------------------
def build_continuation_prefix_ids(
    tok: Any,
    item: dict[str, Any],
    suite: str,
    cached_response: str,
    eos_ids: list[int],
) -> tuple[list[int], int, int]:
    """Build exact mid-thought prefill token IDs (`prompt_ids + resp_ids`, trailing EOS stripped).

    Uses the exact same chat template (`_format_chat(..., disable_thinking=False)`) as
    `eval_lockbox_v2.py` with ZERO prompt injection, encoding prompt and cached response
    separately so the `<|im_start|>assistant\\n` boundary is never merged into the response.
    """
    prompt_str = _format_chat(tok, item_messages_v2(item, suite), disable_thinking=False)
    prompt_ids = [int(t) for t in tok.encode(prompt_str, add_special_tokens=False)]
    resp_ids = [int(t) for t in tok.encode(cached_response, add_special_tokens=False)]
    eos_set = set(int(e) for e in eos_ids)
    while resp_ids and resp_ids[-1] in eos_set:
        resp_ids.pop()
    return prompt_ids + resp_ids, len(prompt_ids), len(resp_ids)


def stitch_continuation_response(
    cached_response: str,
    raw_new_ids: list[int],
    tok: Any,
    eos_ids: list[int],
    pad_id: int,
) -> dict[str, Any]:
    """Decode ONLY newly generated continuation tokens and stitch seamlessly onto `cached_response`.

    Preserves leading whitespace on `continued_text` so mid-thought token boundaries (e.g.,
    `"- $B ="` + `" (1, 0, 0)"`) are never corrupted, then trims outer whitespace identically
    to `eval_lockbox_v2.py`.
    """
    eos_set = set(int(e) for e in eos_ids)
    clean_ids: list[int] = []
    hit_eos = False
    for tid_raw in raw_new_ids:
        tid = int(tid_raw)
        if tid == int(pad_id) and tid not in eos_set:
            break
        clean_ids.append(tid)
        if tid in eos_set:
            hit_eos = True
            break

    continued_text = tok.decode(clean_ids, skip_special_tokens=True)
    if cached_response:
        full_response = (cached_response + continued_text).strip()
    else:
        full_response = continued_text.strip()

    return {
        "full_response": full_response,
        "continued_text": continued_text,
        "extra_tokens": len(clean_ids),
        "hit_eos": hit_eos,
    }


# ---------------------------------------------------------------------------
# 4. Pure Metric Computation (Testable Independently of GPU)
# ---------------------------------------------------------------------------
def compute_arm_suite_metrics(
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    per_item_records: list[dict[str, Any]],
    trunc_threshold: int,
    extra_tokens_cap: int,
    regrade_mismatches_2048: int = 0,
    wall_s: float = 0.0,
    peak_vram_mb: float = 0.0,
    cache_path: str | None = None,
    ckpt_jsonl: str | None = None,
    preds_4096_jsonl: str | None = None,
) -> dict[str, Any]:
    """Aggregate exact scientific metrics for one `(arm, suite)` selective continuation run."""
    if len(items) != len(per_item_records):
        raise ValueError(f"Length mismatch: items={len(items)} vs records={len(per_item_records)}")

    n = len(per_item_records)
    n_safe = max(1, n)

    correct_vec_2048: list[int] = []
    correct_vec_4096: list[int] = []
    tot_tok_2048 = 0
    tot_tok_4096 = 0
    tot_extra_tok = 0

    n_trunc_2048 = 0
    n_trunc_ok_2048 = 0
    n_trunc_wrong_2048 = 0
    n_still_trunc_4096 = 0
    n_rescued_from_trunc = 0
    n_trunc_regressed = 0
    n_fin_2048 = 0
    n_fin_ok_2048 = 0
    n_fin_4096 = 0
    n_fin_ok_4096 = 0

    n_continued = 0
    n_resumed = 0
    tot_gen_wall = 0.0
    tot_drafted = 0
    tot_accepted = 0
    tot_verify_calls = 0

    win_ids: list[str] = []
    loss_ids: list[str] = []
    by_sf: dict[str, dict[str, int]] = {}

    for it, rec in zip(items, per_item_records):
        rid = str(rec["id"])
        assert rid == str(it["id"]), f"ID order mismatch: {rid} vs {it['id']}"
        sf = str(rec.get("subfamily") or it.get("subfamily") or it.get("meta", {}).get("domain") or suite)

        orig_ok = bool(rec["orig_correct"])
        new_ok = bool(rec["correct"])
        orig_tok = int(rec["orig_tokens"])
        extra_tok = int(rec["extra_tokens"])
        tot_tok = int(rec["n_tokens"])
        was_trunc = bool(rec["was_truncated_2048"])
        still_trunc = bool(rec["still_truncated_4096"])

        correct_vec_2048.append(1 if orig_ok else 0)
        correct_vec_4096.append(1 if new_ok else 0)
        tot_tok_2048 += orig_tok
        tot_tok_4096 += tot_tok
        tot_extra_tok += extra_tok

        if was_trunc:
            n_trunc_2048 += 1
            if orig_ok:
                n_trunc_ok_2048 += 1
                if not new_ok:
                    n_trunc_regressed += 1
            else:
                n_trunc_wrong_2048 += 1
                if new_ok:
                    n_rescued_from_trunc += 1
        else:
            n_fin_2048 += 1
            n_fin_ok_2048 += int(orig_ok)

        if still_trunc:
            n_still_trunc_4096 += 1
        else:
            n_fin_4096 += 1
            n_fin_ok_4096 += int(new_ok)

        if (not orig_ok) and new_ok:
            win_ids.append(rid)
        elif orig_ok and (not new_ok):
            loss_ids.append(rid)

        if bool(rec.get("was_continued", False)):
            n_continued += 1
            tot_gen_wall += float(rec.get("wall_s", 0.0))
            tot_drafted += int(rec.get("n_drafted", 0))
            tot_accepted += int(rec.get("n_accepted_draft", 0))
            tot_verify_calls += int(rec.get("n_verify_calls", 0))
        if bool(rec.get("resumed", False)):
            n_resumed += 1

        if sf not in by_sf:
            by_sf[sf] = {"n": 0, "ok_2048": 0, "ok_4096": 0}
        by_sf[sf]["n"] += 1
        by_sf[sf]["ok_2048"] += int(orig_ok)
        by_sf[sf]["ok_4096"] += int(new_ok)

    mc = mcnemar_exact_two_sided(correct_vec_2048, correct_vec_4096)
    ok_2048 = int(sum(correct_vec_2048))
    ok_4096 = int(sum(correct_vec_4096))

    fin_prec_2048 = round(n_fin_ok_2048 / n_fin_2048, 4) if n_fin_2048 > 0 else None
    fin_prec_4096 = round(n_fin_ok_4096 / n_fin_4096, 4) if n_fin_4096 > 0 else None
    rescue_rate_wrong = round(n_rescued_from_trunc / n_trunc_wrong_2048, 4) if n_trunc_wrong_2048 > 0 else None
    rescue_rate_all = round(n_rescued_from_trunc / n_trunc_2048, 4) if n_trunc_2048 > 0 else None
    cost_vs_2048 = round(tot_tok_4096 / max(1, tot_tok_2048), 4)
    agg_tps = round(tot_extra_tok / max(1e-6, tot_gen_wall), 2) if (tot_extra_tok > 0 and tot_gen_wall > 0.0) else None
    micro_acc = round(tot_accepted / tot_drafted, 4) if (arm == "coda_t3" and tot_drafted > 0) else None

    by_sf_out = {
        k: {
            "n": v["n"],
            "ok_2048": v["ok_2048"],
            "acc_2048": round(v["ok_2048"] / max(1, v["n"]), 4),
            "ok_4096": v["ok_4096"],
            "acc_4096": round(v["ok_4096"] / max(1, v["n"]), 4),
            "delta_pp": round(100.0 * (v["ok_4096"] - v["ok_2048"]) / max(1, v["n"]), 2),
        }
        for k, v in sorted(by_sf.items())
    }

    per_item_compact = [
        {
            "id": str(r["id"]),
            "subfamily": str(r.get("subfamily", suite)),
            "orig_tokens": int(r["orig_tokens"]),
            "extra_tokens": int(r["extra_tokens"]),
            "n_tokens": int(r["n_tokens"]),
            "was_truncated_2048": bool(r["was_truncated_2048"]),
            "still_truncated_4096": bool(r["still_truncated_4096"]),
            "was_continued": bool(r["was_continued"]),
            "hit_eos": bool(r["hit_eos"]),
            "orig_correct": bool(r["orig_correct"]),
            "correct": bool(r["correct"]),
            "orig_ans_key": str(r.get("orig_ans_key", "")),
            "ans_key": str(r.get("ans_key", "")),
            "acceptance_rate": r.get("acceptance_rate"),
            "tok_per_s": r.get("tok_per_s"),
            "peak_vram_mb": r.get("peak_vram_mb"),
        }
        for r in per_item_records
    ]

    return {
        "arm": arm,
        "suite": suite,
        "n": n,
        "trunc_threshold": int(trunc_threshold),
        "extra_tokens_cap": int(extra_tokens_cap),
        "regrade_mismatches_2048": int(regrade_mismatches_2048),
        "ok_2048": ok_2048,
        "acc_2048": round(ok_2048 / n_safe, 4),
        "ok_4096": ok_4096,
        "acc_4096": round(ok_4096 / n_safe, 4),
        "delta_pp": mc["delta_pp"],
        "wins": mc["wins"],
        "losses": mc["losses"],
        "net_gain": mc["net_gain"],
        "mcnemar_p": mc["p_value"],
        "mcnemar": mc,
        "win_ids": win_ids,
        "loss_ids": loss_ids,
        "n_truncated_2048": int(n_trunc_2048),
        "n_trunc_ok_2048": int(n_trunc_ok_2048),
        "n_trunc_wrong_2048": int(n_trunc_wrong_2048),
        "n_still_truncated_4096": int(n_still_trunc_4096),
        "n_trunc_finished_by_4096": int(n_trunc_2048 - n_still_trunc_4096),
        "n_rescued_from_trunc": int(n_rescued_from_trunc),
        "n_trunc_regressed": int(n_trunc_regressed),
        "rescue_rate_of_trunc": rescue_rate_wrong,
        "rescue_rate_of_all_trunc": rescue_rate_all,
        "n_finished_2048": int(n_fin_2048),
        "finished_ok_2048": int(n_fin_ok_2048),
        "finished_precision_2048": fin_prec_2048,
        "n_finished_4096": int(n_fin_4096),
        "finished_ok_4096": int(n_fin_ok_4096),
        "finished_precision_4096": fin_prec_4096,
        "total_tokens_2048": int(tot_tok_2048),
        "total_tokens_4096": int(tot_tok_4096),
        "total_extra_tokens": int(tot_extra_tok),
        "avg_tokens_2048": round(tot_tok_2048 / n_safe, 1),
        "avg_tokens_4096": round(tot_tok_4096 / n_safe, 1),
        "cost_vs_2048": cost_vs_2048,
        "n_continued_items": int(n_continued),
        "n_skipped_finished_items": int(n - n_continued),
        "n_resumed_items": int(n_resumed),
        "micro_acceptance_rate": micro_acc,
        "total_drafted": int(tot_drafted),
        "total_accepted_draft": int(tot_accepted),
        "total_verify_calls": int(tot_verify_calls),
        "agg_tok_per_s": agg_tps,
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "wall_s": round(float(wall_s), 2),
        "cache_path": cache_path,
        "ckpt_jsonl": ckpt_jsonl,
        "preds_4096_jsonl": preds_4096_jsonl,
        "by_subfamily": by_sf_out,
        "correct_vec_2048": correct_vec_2048,
        "correct_vec_4096": correct_vec_4096,
        "per_item": per_item_compact,
    }


def build_head_to_head_comparison(
    base_suite_res: dict[str, Any],
    coda_suite_res: dict[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    """Compute exact paired head-to-head `Coda-PP-v1` vs `Base` at both `2,048t` and `4,096t`."""
    b_ids = [str(r["id"]) for r in base_suite_res["per_item"]]
    c_ids = [str(r["id"]) for r in coda_suite_res["per_item"]]
    if b_ids != c_ids:
        raise ValueError(f"Head-to-head ID alignment mismatch on {label}: {b_ids[:3]} vs {c_ids[:3]}")

    mc_2048 = mcnemar_exact_two_sided(
        base_suite_res["correct_vec_2048"], coda_suite_res["correct_vec_2048"]
    )
    mc_4096 = mcnemar_exact_two_sided(
        base_suite_res["correct_vec_4096"], coda_suite_res["correct_vec_4096"]
    )

    wins_4096 = [
        rid
        for rid, b_ok, c_ok in zip(
            b_ids, base_suite_res["correct_vec_4096"], coda_suite_res["correct_vec_4096"]
        )
        if b_ok == 0 and c_ok == 1
    ]
    losses_4096 = [
        rid
        for rid, b_ok, c_ok in zip(
            b_ids, base_suite_res["correct_vec_4096"], coda_suite_res["correct_vec_4096"]
        )
        if b_ok == 1 and c_ok == 0
    ]

    n = max(1, len(b_ids))
    return {
        "suite": label,
        "n": len(b_ids),
        "at_2048": {
            "base_ok": mc_2048["before_ok"],
            "base_acc": round(mc_2048["before_ok"] / n, 4),
            "coda_ok": mc_2048["after_ok"],
            "coda_acc": round(mc_2048["after_ok"] / n, 4),
            "delta_pp": mc_2048["delta_pp"],
            "wins": mc_2048["wins"],
            "losses": mc_2048["losses"],
            "net_gain": mc_2048["net_gain"],
            "mcnemar_p": mc_2048["p_value"],
            "mcnemar": mc_2048,
        },
        "at_4096": {
            "base_ok": mc_4096["before_ok"],
            "base_acc": round(mc_4096["before_ok"] / n, 4),
            "coda_ok": mc_4096["after_ok"],
            "coda_acc": round(mc_4096["after_ok"] / n, 4),
            "delta_pp": mc_4096["delta_pp"],
            "wins": mc_4096["wins"],
            "losses": mc_4096["losses"],
            "net_gain": mc_4096["net_gain"],
            "mcnemar_p": mc_4096["p_value"],
            "mcnemar": mc_4096,
            "win_ids": wins_4096,
            "loss_ids": losses_4096,
            "base_avg_tokens_4096": base_suite_res["avg_tokens_4096"],
            "coda_avg_tokens_4096": coda_suite_res["avg_tokens_4096"],
            "base_cost_vs_2048": base_suite_res["cost_vs_2048"],
            "coda_cost_vs_2048": coda_suite_res["cost_vs_2048"],
        },
    }


def build_pooled_head_to_head(
    base_by_suite: dict[str, dict[str, Any]],
    coda_by_suite: dict[str, dict[str, Any]],
    suites: list[str],
) -> dict[str, Any]:
    """Pool head-to-head `Coda-PP-v1` vs `Base` across all evaluated suites."""
    b_2048: list[int] = []
    c_2048: list[int] = []
    b_4096: list[int] = []
    c_4096: list[int] = []
    b_tot_2048 = 0
    b_tot_4096 = 0
    c_tot_2048 = 0
    c_tot_4096 = 0
    for s in suites:
        br = base_by_suite[s]
        cr = coda_by_suite[s]
        b_2048.extend(br["correct_vec_2048"])
        c_2048.extend(cr["correct_vec_2048"])
        b_4096.extend(br["correct_vec_4096"])
        c_4096.extend(cr["correct_vec_4096"])
        b_tot_2048 += int(br["total_tokens_2048"])
        b_tot_4096 += int(br["total_tokens_4096"])
        c_tot_2048 += int(cr["total_tokens_2048"])
        c_tot_4096 += int(cr["total_tokens_4096"])

    mc_2048 = mcnemar_exact_two_sided(b_2048, c_2048)
    mc_4096 = mcnemar_exact_two_sided(b_4096, c_4096)
    n = max(1, len(b_4096))
    return {
        "suites": list(suites),
        "n": len(b_4096),
        "at_2048": {
            "base_ok": mc_2048["before_ok"],
            "base_acc": round(mc_2048["before_ok"] / n, 4),
            "coda_ok": mc_2048["after_ok"],
            "coda_acc": round(mc_2048["after_ok"] / n, 4),
            "delta_pp": mc_2048["delta_pp"],
            "wins": mc_2048["wins"],
            "losses": mc_2048["losses"],
            "net_gain": mc_2048["net_gain"],
            "mcnemar_p": mc_2048["p_value"],
            "mcnemar": mc_2048,
        },
        "at_4096": {
            "base_ok": mc_4096["before_ok"],
            "base_acc": round(mc_4096["before_ok"] / n, 4),
            "coda_ok": mc_4096["after_ok"],
            "coda_acc": round(mc_4096["after_ok"] / n, 4),
            "delta_pp": mc_4096["delta_pp"],
            "wins": mc_4096["wins"],
            "losses": mc_4096["losses"],
            "net_gain": mc_4096["net_gain"],
            "mcnemar_p": mc_4096["p_value"],
            "mcnemar": mc_4096,
            "base_avg_tokens_4096": round(b_tot_4096 / n, 1),
            "coda_avg_tokens_4096": round(c_tot_4096 / n, 1),
            "base_cost_vs_2048": round(b_tot_4096 / max(1, b_tot_2048), 4),
            "coda_cost_vs_2048": round(c_tot_4096 / max(1, c_tot_2048), 4),
        },
    }


# ---------------------------------------------------------------------------
# 5. Selective Continuation Executor (One Arm x One Suite)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _generate_continuation_tokens(
    model: Any,
    prefix_ids: list[int],
    *,
    arm: str,
    extra_tokens: int,
    num_passes: int,
    omega: float,
    spec_k: int,
    eos_ids: list[int],
    pad_id: int,
    use_cudagraph: bool,
) -> dict[str, Any]:
    """Run B=1 greedy continuation for up to `extra_tokens` new tokens and free KV/graph memory cleanly."""
    dev = _get_device(model)
    use_cg = bool(use_cudagraph and dev.type == "cuda")
    inp = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
    prefix_len = int(inp.shape[1])

    _reset_peak_vram()
    ti = time.perf_counter()

    if arm == "coda_t3":
        res = generate_self_speculative(
            model,
            inp,
            max_new_tokens=int(extra_tokens),
            num_passes=int(num_passes),
            spec_k=int(spec_k),
            loop_cd_omega=float(omega),
            eos_token_id=eos_ids,
            use_cudagraph=use_cg,
        )
        raw_new_ids = [int(x) for x in res["sequences"][0, prefix_len:].detach().cpu().tolist()]
        n_dr = int(res["n_drafted"])
        n_ac = int(res["n_accepted_draft"])
        n_vc = int(res["n_verify_calls"])
        acc_r: float | None = float(res["acceptance_rate"])
        wall_s = max(1e-6, float(res["wall_s"]))
        used_cg = bool(res["used_cudagraph"])
        del res
    elif arm == "base_t1":
        out_ids = model.generate(
            input_ids=inp,
            max_new_tokens=int(extra_tokens),
            num_passes=1,
            loop_cd_omega=0.0,
            temperature=0.0,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
            use_cudagraph=use_cg,
        )
        raw_new_ids = [int(x) for x in out_ids[0, prefix_len:].detach().cpu().tolist()]
        n_dr = 0
        n_ac = 0
        n_vc = 0
        acc_r = None
        wall_s = max(1e-6, time.perf_counter() - ti)
        used_cg = use_cg
        del out_ids
    else:
        raise ValueError(f"Unsupported arm '{arm}'. Expected one of {VALID_ARMS}")

    item_peak_vram = _peak_vram_mb()
    del inp
    _cleanup_cuda()
    post_gc_vram = _cur_vram_mb()

    return {
        "raw_new_ids": raw_new_ids,
        "n_drafted": n_dr,
        "n_accepted_draft": n_ac,
        "n_verify_calls": n_vc,
        "acceptance_rate": round(acc_r, 4) if acc_r is not None else None,
        "wall_s": round(wall_s, 3),
        "used_cudagraph": used_cg,
        "peak_vram_mb": item_peak_vram,
        "post_gc_vram_mb": post_gc_vram,
    }


@torch.no_grad()
def run_selective_continuation_suite(
    model: Any,
    tok: Any,
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    cached_baseline: dict[str, Any],
    trunc_threshold: int = 2048,
    extra_tokens: int = 2048,
    num_passes: int = 3,
    omega: float = 0.15,
    spec_k: int = 6,
    use_cudagraph: bool = True,
    ckpt_jsonl: str,
    preds_4096_jsonl: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Run selective `2,048t -> 4,096t` continuation for one `(arm, suite)` with atomic per-item checkpointing."""
    t0 = time.perf_counter()
    eos_ids, pad_id = _eos_and_pad(tok)
    aligned_rows: list[dict[str, Any]] = list(cached_baseline["aligned_rows"])

    resumed_by_id: dict[str, dict[str, Any]] = {}
    if resume and os.path.exists(ckpt_jsonl):
        with open(ckpt_jsonl, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                rid = str(rec.get("id", ""))
                if rid:
                    resumed_by_id[rid] = rec
        if resumed_by_id:
            print(
                f"  [{arm}/{suite}] Resuming from {ckpt_jsonl}: {len(resumed_by_id)}/{len(items)} items cached",
                flush=True,
            )

    ckpt_records: list[dict[str, Any]] = []
    max_peak_vram = 0.0

    for idx, (it, crow) in enumerate(zip(items, aligned_rows)):
        rid = str(it["id"])
        sf = str(crow.get("subfamily") or it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        orig_tok = int(crow.get("n_tokens", 0))
        orig_ok = bool(crow.get("correct", False))
        orig_ak = str(crow.get("ans_key", ""))
        cached_resp = str(crow.get("response", ""))
        was_trunc = is_truncated_row(crow, trunc_threshold=trunc_threshold)

        if rid in resumed_by_id:
            rec = dict(resumed_by_id[rid])
            rec["resumed"] = True
            item_peak = float(rec.get("peak_vram_mb") or 0.0)
            max_peak_vram = max(max_peak_vram, item_peak)
            ckpt_records.append(rec)
            acc_str = (
                f"accept={float(rec['acceptance_rate']) * 100:5.1f}%"
                if (arm == "coda_t3" and rec.get("acceptance_rate") is not None)
                else ("skip" if not rec.get("was_continued") else "T=1")
            )
            tps_val = float(rec.get("tok_per_s") or 0.0)
            print(
                f"  [{arm} {suite} {idx + 1:2d}/{len(items)} RESUMED] id={rid} "
                f"orig_tok={rec['orig_tokens']:4d} extra_tok={rec['extra_tokens']:4d} tot_tok={rec['n_tokens']:4d} | "
                f"{rec['orig_correct']}->{rec['correct']} | {acc_str} | {tps_val:5.1f} tok/s | "
                f"peak_vram={item_peak:.0f} MB",
                flush=True,
            )
            continue

        if not was_trunc:
            # ZERO WASTE on finished items: keep exact cached prediction & grade!
            rec = {
                "id": rid,
                "suite": suite,
                "subfamily": sf,
                "arm": arm,
                "orig_tokens": orig_tok,
                "extra_tokens": 0,
                "n_tokens": orig_tok,
                "was_truncated_2048": False,
                "still_truncated_4096": False,
                "was_continued": False,
                "hit_eos": True,
                "orig_correct": orig_ok,
                "correct": orig_ok,
                "orig_ans_key": orig_ak,
                "ans_key": orig_ak,
                "n_drafted": 0,
                "n_accepted_draft": 0,
                "n_verify_calls": 0,
                "acceptance_rate": None,
                "tok_per_s": None,
                "wall_s": 0.0,
                "used_cudagraph": False,
                "peak_vram_mb": _cur_vram_mb(),
                "post_gc_vram_mb": _cur_vram_mb(),
                "resumed": False,
                "response": cached_resp,
                "continued_text": "",
            }
            ckpt_records.append(rec)
            _atomic_write_jsonl(ckpt_jsonl, ckpt_records)
            print(
                f"  [{arm} {suite} {idx + 1:2d}/{len(items)} SKIP-FIN] id={rid} "
                f"orig_tok={orig_tok:4d} extra_tok=   0 tot_tok={orig_tok:4d} | "
                f"{orig_ok}->{orig_ok} | skip |   0.0 tok/s | peak_vram={rec['peak_vram_mb']:.0f} MB",
                flush=True,
            )
            continue

        # Truncated item: exact unprompted mid-thought continuation!
        prefix_ids, prompt_len, resp_len = build_continuation_prefix_ids(
            tok, it, suite, cached_resp, eos_ids=eos_ids
        )
        gen = _generate_continuation_tokens(
            model,
            prefix_ids,
            arm=arm,
            extra_tokens=int(extra_tokens),
            num_passes=int(num_passes),
            omega=float(omega),
            spec_k=int(spec_k),
            eos_ids=eos_ids,
            pad_id=pad_id,
            use_cudagraph=use_cudagraph,
        )
        stitched = stitch_continuation_response(
            cached_resp,
            gen["raw_new_ids"],
            tok,
            eos_ids=eos_ids,
            pad_id=pad_id,
        )
        full_response = stitched["full_response"]
        extra_tok = int(stitched["extra_tokens"])
        hit_eos = bool(stitched["hit_eos"])
        tot_tok = orig_tok + extra_tok
        still_trunc = bool((not hit_eos) and (extra_tok >= int(extra_tokens)))

        new_ok, new_ak = grade_item_v2(it, suite, full_response)
        item_tps = round(extra_tok / max(1e-6, float(gen["wall_s"])), 2)
        item_peak = float(gen["peak_vram_mb"])
        max_peak_vram = max(max_peak_vram, item_peak)

        rec = {
            "id": rid,
            "suite": suite,
            "subfamily": sf,
            "arm": arm,
            "prompt_tokens": int(prompt_len),
            "cached_resp_tokens": int(resp_len),
            "orig_tokens": orig_tok,
            "extra_tokens": extra_tok,
            "n_tokens": tot_tok,
            "was_truncated_2048": True,
            "still_truncated_4096": still_trunc,
            "was_continued": True,
            "hit_eos": hit_eos,
            "orig_correct": orig_ok,
            "correct": bool(new_ok),
            "orig_ans_key": orig_ak,
            "ans_key": str(new_ak),
            "n_drafted": int(gen["n_drafted"]),
            "n_accepted_draft": int(gen["n_accepted_draft"]),
            "n_verify_calls": int(gen["n_verify_calls"]),
            "acceptance_rate": gen["acceptance_rate"],
            "tok_per_s": item_tps,
            "wall_s": float(gen["wall_s"]),
            "used_cudagraph": bool(gen["used_cudagraph"]),
            "peak_vram_mb": item_peak,
            "post_gc_vram_mb": float(gen["post_gc_vram_mb"]),
            "resumed": False,
            "response": full_response,
            "continued_text": stitched["continued_text"],
        }
        ckpt_records.append(rec)
        _atomic_write_jsonl(ckpt_jsonl, ckpt_records)

        acc_str = (
            f"accept={float(gen['acceptance_rate']) * 100:5.1f}%"
            if (arm == "coda_t3" and gen["acceptance_rate"] is not None)
            else "T=1 greedy"
        )
        tag = "RESCUED" if ((not orig_ok) and new_ok) else ("REGRESS" if (orig_ok and not new_ok) else "CONT")
        print(
            f"  [{arm} {suite} {idx + 1:2d}/{len(items)} {tag:7s}] id={rid} "
            f"orig_tok={orig_tok:4d} extra_tok={extra_tok:4d} tot_tok={tot_tok:4d} | "
            f"{orig_ok}->{new_ok} | {acc_str} | {item_tps:5.1f} tok/s | "
            f"peak_vram={item_peak:.0f} MB (post_gc={gen['post_gc_vram_mb']:.0f} MB)",
            flush=True,
        )

    # Save final full 50-item 4,096t predictions JSONL atomically (Lockbox V2 compatible schema + continuation fields)
    final_preds_rows = [
        {
            "id": r["id"],
            "suite": r["suite"],
            "subfamily": r["subfamily"],
            "arm": r["arm"],
            "correct": bool(r["correct"]),
            "ans_key": str(r["ans_key"]),
            "n_tokens": int(r["n_tokens"]),
            "orig_tokens": int(r["orig_tokens"]),
            "extra_tokens": int(r["extra_tokens"]),
            "orig_correct": bool(r["orig_correct"]),
            "was_truncated_2048": bool(r["was_truncated_2048"]),
            "still_truncated_4096": bool(r["still_truncated_4096"]),
            "was_continued": bool(r["was_continued"]),
            "hit_eos": bool(r["hit_eos"]),
            "response": str(r["response"]),
        }
        for r in ckpt_records
    ]
    _atomic_write_jsonl(preds_4096_jsonl, final_preds_rows)

    wall_s = max(1e-6, time.perf_counter() - t0)
    return compute_arm_suite_metrics(
        arm=arm,
        suite=suite,
        items=items,
        per_item_records=ckpt_records,
        trunc_threshold=trunc_threshold,
        extra_tokens_cap=extra_tokens,
        regrade_mismatches_2048=int(cached_baseline["regrade_mismatches"]),
        wall_s=wall_s,
        peak_vram_mb=max_peak_vram,
        cache_path=str(cached_baseline["cache_path"]),
        ckpt_jsonl=ckpt_jsonl,
        preds_4096_jsonl=preds_4096_jsonl,
    )


# ---------------------------------------------------------------------------
# 6. Tiny-Smoke Synthetic 2,048t Cache Builder (0-GPU CPU End-to-End Verification)
# ---------------------------------------------------------------------------
def _build_tiny_smoke_cached_jsonl(
    out_dir: str,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    *,
    trunc_threshold_eff: int = 20,
) -> str:
    """Create a synthetic cached JSONL mixing finished (< thresh) and truncated (>= thresh) rows."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"smoke_cached_{arm}_{suite}_preds.jsonl")
    rows: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        sf = str(it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        if idx % 2 == 0:
            # Finished item (< trunc_threshold_eff) -> must be skipped with extra_tokens == 0!
            if suite == "math_l5":
                gold = str(it.get("gold", "0"))
                resp = f"By direct simplification we obtain the exact answer \\boxed{{{gold}}}." if arm == "coda_t3" else "We get \\boxed{999999}."
            else:
                gold = str(it.get("gold", "A"))
                resp = f"Analyzing the STEM statement carefully, the best choice is ({gold}). Final Answer: {gold}" if arm == "coda_t3" else "Final Answer: Z"
            nt = max(4, trunc_threshold_eff - 8)
        else:
            # Truncated item (>= trunc_threshold_eff) -> must be continued seamlessly!
            resp = "Step 1: Let us set up the equations carefully and analyze the terms. From the given condition we write x ="
            nt = trunc_threshold_eff

        ok, ak = grade_item_v2(it, suite, resp)
        rows.append({
            "id": str(it["id"]),
            "suite": suite,
            "subfamily": sf,
            "correct": bool(ok),
            "ans_key": str(ak),
            "n_tokens": int(nt),
            "response": resp,
        })
    _atomic_write_jsonl(path, rows)
    return path


# ---------------------------------------------------------------------------
# 7. CLI Entry Point & Summary Reporting
# ---------------------------------------------------------------------------
def _print_summary_tables(report: dict[str, Any]) -> None:
    print("\n" + "=" * 92, flush=True)
    print("TRACK I-3: SELECTIVE CONTINUATION (2,048t -> 4,096t) SUMMARY", flush=True)
    print("=" * 92, flush=True)
    print(
        f"{'Arm':<9} {'Suite':<14} {'2048t':>10} {'4096t':>10} {'Delta':>8} "
        f"{'+W/-L':>8} {'p-val':>8} {'Trunc->4k':>10} {'Rescue':>8} {'Cost':>7}",
        flush=True,
    )
    print("-" * 92, flush=True)
    for arm in report["arms"]:
        for suite in report["suites"]:
            r = report["results"].get(arm, {}).get(suite)
            if not r:
                continue
            print(
                f"{arm:<9} {suite:<14} "
                f"{r['ok_2048']:2d}/{r['n']:2d} ({100*r['acc_2048']:4.1f}%) "
                f"{r['ok_4096']:2d}/{r['n']:2d} ({100*r['acc_4096']:4.1f}%) "
                f"{r['delta_pp']:+6.1f}pp "
                f"+{r['wins']}/-{r['losses']:<3d} "
                f"{r['mcnemar_p']:8.4f} "
                f"{r['n_truncated_2048']:2d}->{r['n_still_truncated_4096']:2d}     "
                f"{r['n_rescued_from_trunc']:2d}/{r['n_trunc_wrong_2048']:2d}   "
                f"{r['cost_vs_2048']:6.2f}x",
                flush=True,
            )

    h2h = report.get("head_to_head_coda_vs_base")
    if h2h:
        print("\n" + "-" * 92, flush=True)
        print("HEAD-TO-HEAD: Coda-PP-v1 (4,096t) vs Base T=1 (4,096t)", flush=True)
        print("-" * 92, flush=True)
        print(
            f"{'Suite':<16} {'Base@4096':>14} {'Coda@4096':>14} {'Delta':>9} {'+W/-L':>9} {'McNemar p':>10}",
            flush=True,
        )
        for key in list(report["suites"]) + (["combined"] if "combined" in h2h else []):
            entry = h2h.get(key)
            if not entry:
                continue
            c4 = entry["at_4096"]
            n_i = entry["n"]
            print(
                f"{key:<16} "
                f"{c4['base_ok']:2d}/{n_i:2d} ({100*c4['base_acc']:5.1f}%) "
                f"{c4['coda_ok']:2d}/{n_i:2d} ({100*c4['coda_acc']:5.1f}%) "
                f"{c4['delta_pp']:+7.1f}pp "
                f"+{c4['wins']}/-{c4['losses']:<4d} "
                f"{c4['mcnemar_p']:10.5f}",
                flush=True,
            )
    print("=" * 92, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track I-3: Selective Continuation (2,048t -> 4,096t) on Sealed Lockbox V2"
    )
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--arms", default="coda_t3,base_t1", help="Comma-separated arms from {coda_t3, base_t1}")
    ap.add_argument("--suites", default="math_l5,mmlu_pro_stem", help="Comma-separated Lockbox V2 suites")
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--trunc-threshold", type=int, default=2048)
    ap.add_argument("--extra-tokens", type=int, default=2048)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--spec-k", type=int, default=6)
    ap.add_argument(
        "--use-cudagraph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDAGraph acceleration on CUDA devices (auto-disabled on CPU)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from atomic per-item .ckpt.jsonl files")
    ap.add_argument("--cache-coda-math-l5", default=DEFAULT_CACHED_BASELINES["coda_t3"]["math_l5"])
    ap.add_argument("--cache-coda-mmlu-pro-stem", default=DEFAULT_CACHED_BASELINES["coda_t3"]["mmlu_pro_stem"])
    ap.add_argument("--cache-base-math-l5", default=DEFAULT_CACHED_BASELINES["base_t1"]["math_l5"])
    ap.add_argument("--cache-base-mmlu-pro-stem", default=DEFAULT_CACHED_BASELINES["base_t1"]["mmlu_pro_stem"])
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 0-GPU CPU end-to-end verification (< 15s)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_abs = os.path.abspath(args.out)
    out_base = os.path.splitext(out_abs)[0]
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    if not arms:
        raise ValueError("No arms specified in --arms")
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"Unknown arm '{a}'. Valid arms: {VALID_ARMS}")

    suites = [s.strip() for s in str(args.suites).split(",") if s.strip()]
    if not suites:
        raise ValueError("No suites specified in --suites")

    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    for s in suites:
        if s not in by_suite:
            raise ValueError(f"Unknown Lockbox V2 suite '{s}'. Available: {sorted(by_suite.keys())}")

    cache_paths: dict[str, dict[str, str]] = {
        "coda_t3": {
            "math_l5": args.cache_coda_math_l5,
            "mmlu_pro_stem": args.cache_coda_mmlu_pro_stem,
        },
        "base_t1": {
            "math_l5": args.cache_base_math_l5,
            "mmlu_pro_stem": args.cache_base_mmlu_pro_stem,
        },
    }

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok, _ = build_tiny_smoke_model_and_cache(seed=int(args.seed))
        n_test_eff = min(int(args.n_test), 3)
        trunc_thresh_eff = min(int(args.trunc_threshold), 20)
        extra_tokens_eff = min(int(args.extra_tokens), 10)
        spec_k_eff = min(int(args.spec_k), 4)
        use_cg_eff = False

        smoke_cache_dir = out_base + "_smoke_caches"
        suite_items = {s: list(by_suite[s])[:n_test_eff] for s in suites}
        for arm in arms:
            for s in suites:
                cache_paths.setdefault(arm, {})[s] = _build_tiny_smoke_cached_jsonl(
                    smoke_cache_dir, arm, s, suite_items[s], trunc_threshold_eff=trunc_thresh_eff
                )
    else:
        n_test_eff = int(args.n_test)
        trunc_thresh_eff = int(args.trunc_threshold)
        extra_tokens_eff = int(args.extra_tokens)
        spec_k_eff = int(args.spec_k)
        use_cg_eff = bool(args.use_cudagraph)
        suite_items = {s: list(by_suite[s])[: min(n_test_eff, len(by_suite[s]))] for s in suites}

        # Verify ALL cached 2,048t baselines BEFORE spending time loading the GPU model!
        for arm in arms:
            for s in suites:
                cp = cache_paths.get(arm, {}).get(s, "")
                if not cp:
                    raise ValueError(f"No cached 2,048t baseline path configured for arm='{arm}', suite='{s}'")
                load_and_verify_cached_2048_baseline(
                    cp,
                    suite_items[s],
                    suite=s,
                    trunc_threshold=trunc_thresh_eff,
                    verify_regrade=True,
                )

        print(f"[load] Loading base model: {args.base_model}", flush=True)
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
        if "coda_t3" in arms:
            print(f"[load] Wrapping with PingPong adapter: {args.loop_adapter}", flush=True)
            model = wrap_with_pingpong_adapter(
                base_m,
                loop_adapter_dir=args.loop_adapter,
                num_passes=int(args.num_passes),
                loop_cd_omega=float(args.omega),
            )
        else:
            # Pure base_t1 run: lightweight frozen LoopedQwen3 wrapper with zero LoRA -> bit-exact T=1 + CUDAGraph
            model = LoopedQwen3(
                base_m,
                cfg=LoopConfig(num_passes=1, lora_rank=0, coda_lora_rank=0, coda_lora_layers=0),
            )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    report: dict[str, Any] = {
        "experiment": "Track_I3_Selective_Continuation_2048_to_4096",
        "tiny_smoke": bool(args.tiny_smoke),
        "base_model": "tiny_smoke_4L" if args.tiny_smoke else args.base_model,
        "loop_adapter": "tiny_smoke_pp" if args.tiny_smoke else (args.loop_adapter if "coda_t3" in arms else None),
        "arms": arms,
        "suites": suites,
        "n_test_per_suite": {s: len(its) for s, its in suite_items.items()},
        "trunc_threshold": trunc_thresh_eff,
        "extra_tokens": extra_tokens_eff,
        "total_budget_tokens": trunc_thresh_eff + extra_tokens_eff,
        "num_passes": int(args.num_passes),
        "omega": float(args.omega),
        "spec_k": spec_k_eff,
        "use_cudagraph": use_cg_eff,
        "results": {a: {} for a in arms},
        "head_to_head_coda_vs_base": None,
    }

    def _flush() -> None:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        _atomic_write_json(out_abs, report)

    for arm in arms:
        for s in suites:
            cp = cache_paths[arm][s]
            cached_bl = load_and_verify_cached_2048_baseline(
                cp,
                suite_items[s],
                suite=s,
                trunc_threshold=trunc_thresh_eff,
                verify_regrade=True,
            )
            print(
                f"\n=== [ARM={arm} | SUITE={s}] Cached 2,048t: {cached_bl['ok']}/{cached_bl['n']} "
                f"({cached_bl['acc'] * 100:.1f}%) | truncated={cached_bl['n_truncated']} "
                f"(wrong={cached_bl['n_trunc_wrong']}, ok={cached_bl['n_trunc_ok']}) | "
                f"finished={cached_bl['n_finished']} (prec={cached_bl['finished_precision']}) | "
                f"regrade_mismatches={cached_bl['regrade_mismatches']} ===",
                flush=True,
            )
            ckpt_p = f"{out_base}_{arm}_{s}.ckpt.jsonl"
            preds_4096_p = f"{out_base}_{arm}_{s}_4096_preds.jsonl"

            res = run_selective_continuation_suite(
                model,
                tok,
                arm=arm,
                suite=s,
                items=suite_items[s],
                cached_baseline=cached_bl,
                trunc_threshold=trunc_thresh_eff,
                extra_tokens=extra_tokens_eff,
                num_passes=int(args.num_passes),
                omega=float(args.omega),
                spec_k=spec_k_eff,
                use_cudagraph=use_cg_eff,
                ckpt_jsonl=ckpt_p,
                preds_4096_jsonl=preds_4096_p,
                resume=bool(args.resume),
            )
            report["results"][arm][s] = res
            _flush()
            print(
                f"  [DONE {arm}/{s}] 2048t={res['ok_2048']}/{res['n']} ({res['acc_2048']*100:.1f}%) -> "
                f"4096t={res['ok_4096']}/{res['n']} ({res['acc_4096']*100:.1f}%) | "
                f"delta={res['delta_pp']:+.1f}pp (+{res['wins']}/-{res['losses']}, p={res['mcnemar_p']:.4f}) | "
                f"rescued={res['n_rescued_from_trunc']}/{res['n_trunc_wrong_2048']} | "
                f"cost={res['cost_vs_2048']:.2f}x | peak_vram={res['peak_vram_mb']:.0f} MB",
                flush=True,
            )

    if "base_t1" in report["results"] and "coda_t3" in report["results"]:
        h2h: dict[str, Any] = {}
        for s in suites:
            if s in report["results"]["base_t1"] and s in report["results"]["coda_t3"]:
                h2h[s] = build_head_to_head_comparison(
                    report["results"]["base_t1"][s],
                    report["results"]["coda_t3"][s],
                    label=s,
                )
        if len(suites) > 1 and all(s in h2h for s in suites):
            h2h["combined"] = build_pooled_head_to_head(
                report["results"]["base_t1"],
                report["results"]["coda_t3"],
                suites,
            )
        report["head_to_head_coda_vs_base"] = h2h

    _flush()
    _print_summary_tables(report)
    print(f"\n[Track I-3] Saved report -> {out_abs}", flush=True)


if __name__ == "__main__":
    main()
