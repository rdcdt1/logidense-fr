"""Track I-10: Ultra-Horizon Scaling Law (`6k -> 8k` on `math_l5` + `mmlu_pro_stem`,
and two-stage `4k -> 6k -> 8k` on `aime_24_25 n=20`) on Sealed Lockbox V2.

Maps the complete `2k -> 4k -> 6k -> 8k` scaling law for `Coda-PP-v1 (T=3, omega=0.15)` vs
`Base (T=1)` + Zero-Oracle `Coda@8192 -> Base@8192` Cascade on THREE Sealed Lockbox V2
benchmarks, with ZERO wasted compute on already-finished items:

  1. `math_l5` (`n=50`, `6,144t -> 8,192t`):
     - `coda_t3`: `results/intelligence/cascade_6144_n50_coda_t3_math_l5_6144_preds.jsonl`
       (`40/50 = 80.0%`, ONLY `6` items `>= 6142t`)
     - `base_t1`: `results/intelligence/cascade_6144_n50_base_t1_math_l5_6144_preds.jsonl`
       (`36/50 = 72.0%`, ONLY `9` items `>= 6142t`)
  2. `mmlu_pro_stem` (`n=50`, `6,144t -> 8,192t`):
     - `coda_t3`: `results/intelligence/cascade_6144_n50_coda_t3_mmlu_pro_stem_6144_preds.jsonl`
       (`35/50 = 70.0%`, ONLY `6` items `>= 6142t`)
     - `base_t1`: `results/intelligence/cascade_6144_n50_base_t1_mmlu_pro_stem_6144_preds.jsonl`
       (`35/50 = 70.0%`, ONLY `7` items `>= 6142t`)
  3. `aime_24_25` (`n=20`, two-stage `4,096t -> 6,144t -> 8,192t`):
     - `coda_t3`: `results/lockbox_v2_n50/coda_pp_rlvr_v1_marlin_t3_w015_4096_n20_aime_aime_24_25_preds.jsonl`
       (`5/20 = 25.0%`, `14` items `>= 4094t`)
     - `base_t1`: `results/lockbox_v2_n50/base_marlin_t1_4096_n20_aime_aime_24_25_preds.jsonl`
       (`7/20 = 35.0%`, `14` items `>= 4094t`)

Strict VRAM Safety (`< 6.0 GiB` on 8 GB RTX 4070 at `8,192t`):
  - Single model load (`for_training=False`, Marlin INT4 `Qwen3-4B-Instruct-2507` + `Coda-PP-v1`).
  - CRITICAL STATIC-CACHE OOM GUARD:
    - For `coda_t3` (`PingPongLoopedQwen3`, 4 pass caches): when
      `len(prefix_ids) + extra_tokens > 6800`, sets `use_cudagraph=False` UPFRONT so
      `generate_self_speculative` uses `LoopedDynamicCache` (70 active layers instead of
      `4 x 36 = 144` full static layers — saving `~1.8 GB` VRAM and avoiding sticky CUDA OOM!).
      At `<= 6800` (e.g., `aime_24_25` Stage 1 `4k -> 6k`), uses `use_cudagraph=True` +
      `_call_with_oom_fallback`.
    - For `base_t1` (`num_passes=1`, single cache): `use_cudagraph=True` (~1.2 GB even at
      `8,900t`), wrapped in `_call_with_oom_fallback`.
  - Strict `B=1` + `gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()` after EVERY
    item, logging `peak_vram_mb` and `post_gc_vram_mb`.
  - Atomic per-item `.ckpt.jsonl` resume (`--resume`) + final `*_8192_preds.jsonl` (plus
    `*_6144_preds.jsonl` for `aime_24_25`).

Usage:
  # 0-GPU CPU end-to-end smoke test (< 20s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_ultra_horizon_8192.py \\
      --tiny-smoke --out /tmp/ultra_horizon_8192_smoke.json

  # Full RTX 4070 8 GB Track I-10 evaluation (all 3 suites, both arms, resumable):
  /home/rdcdt/vllm-venv/bin/python -u eval_ultra_horizon_8192.py \\
      --arms coda_t3,base_t1 --suites math_l5,mmlu_pro_stem,aime_24_25 \\
      --num-passes 3 --omega 0.15 --spec-k 6 --coda-static-cache-max-len 6800 \\
      --resume --out results/intelligence/ultra_horizon_8192.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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
from eval_cascade_6144 import (
    _call_with_oom_fallback,
    _pack_mcnemar,
    extract_valid_final_answer,
    route_coda_to_base_item,
)
from eval_lockbox_v2 import grade_item_v2, load_sealed_lockbox_v2
from eval_selective_continuation_4096 import (
    VALID_ARMS,
    _atomic_write_json,
    _atomic_write_jsonl,
    _cleanup_cuda,
    _cur_vram_mb,
    _peak_vram_mb,
    _reset_peak_vram,
    build_continuation_prefix_ids,
    stitch_continuation_response,
)
from eval_verified_skill_compilation import (
    _eos_and_pad,
    _get_device,
    build_tiny_smoke_model_and_cache,
)
from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


VALID_SUITES: tuple[str, ...] = ("math_l5", "mmlu_pro_stem", "aime_24_25")
DEFAULT_OUT_JSON = os.path.join("results", "intelligence", "ultra_horizon_8192.json")
DEFAULT_CODA_STATIC_CACHE_MAX_LEN = 6800

DEFAULT_N_TEST_PER_SUITE: dict[str, int] = {
    "math_l5": 50,
    "mmlu_pro_stem": 50,
    "aime_24_25": 20,
}

SUITE_START_BUDGET: dict[str, int] = {
    "math_l5": 6144,
    "mmlu_pro_stem": 6144,
    "aime_24_25": 4096,
}

DEFAULT_CACHED_INPUTS: dict[str, dict[str, str]] = {
    "coda_t3": {
        "math_l5": os.path.join(
            "results", "intelligence", "cascade_6144_n50_coda_t3_math_l5_6144_preds.jsonl"
        ),
        "mmlu_pro_stem": os.path.join(
            "results", "intelligence", "cascade_6144_n50_coda_t3_mmlu_pro_stem_6144_preds.jsonl"
        ),
        "aime_24_25": os.path.join(
            "results", "lockbox_v2_n50", "coda_pp_rlvr_v1_marlin_t3_w015_4096_n20_aime_aime_24_25_preds.jsonl"
        ),
    },
    "base_t1": {
        "math_l5": os.path.join(
            "results", "intelligence", "cascade_6144_n50_base_t1_math_l5_6144_preds.jsonl"
        ),
        "mmlu_pro_stem": os.path.join(
            "results", "intelligence", "cascade_6144_n50_base_t1_mmlu_pro_stem_6144_preds.jsonl"
        ),
        "aime_24_25": os.path.join(
            "results", "lockbox_v2_n50", "base_marlin_t1_4096_n20_aime_aime_24_25_preds.jsonl"
        ),
    },
}


# ---------------------------------------------------------------------------
# 1. VRAM Safety Guard (StaticCache vs LoopedDynamicCache Threshold)
# ---------------------------------------------------------------------------
def should_enable_cudagraph_for_item(
    *,
    arm: str,
    prefix_len: int,
    extra_tokens: int,
    requested_cudagraph: bool,
    device_type: str = "cuda",
    coda_static_cache_max_len: int = DEFAULT_CODA_STATIC_CACHE_MAX_LEN,
) -> tuple[bool, bool]:
    """Return `(enable_cudagraph, forced_dynamic_by_len_guard)` for one B=1 continuation item.

    CRITICAL VRAM SAFETY (`< 6.0 GiB` on 8 GB RTX 4070):
      - `coda_t3` (`PingPongLoopedQwen3`, 4 pass caches): whenever
        `prefix_len + extra_tokens > coda_static_cache_max_len` (default `6800`), return
        `(False, True)` upfront so `generate_self_speculative` uses `LoopedDynamicCache`
        (70 active layers instead of `4 x 36 = 144` full static layers — saving `~1.8 GB` VRAM!).
      - `coda_t3` at `<= 6800` (e.g., `aime_24_25` Stage 1 `4k -> 6k`): returns `(True, False)`
        (still protected by `_call_with_oom_fallback`).
      - `base_t1` (`num_passes=1`, single cache): returns `(True, False)` even at `8,900t`
        (`~1.2 GB` KV cache, still protected by `_call_with_oom_fallback`).
    """
    if (not requested_cudagraph) or str(device_type) != "cuda":
        return False, False
    total_seq_len = int(prefix_len) + int(extra_tokens)
    if arm == "coda_t3" and total_seq_len > int(coda_static_cache_max_len):
        return False, True
    return True, False


# ---------------------------------------------------------------------------
# 2. Cached Input Loading, Alignment & Re-Grade Verification
# ---------------------------------------------------------------------------
def is_truncated_at_threshold(row: dict[str, Any], trunc_threshold: int) -> bool:
    """Return True iff `row` hit/exceeded `trunc_threshold` without emitting EOS."""
    if row.get("hit_eos") is True:
        return False
    return int(row.get("n_tokens", 0)) >= int(trunc_threshold)


def load_and_verify_cached_input(
    jsonl_path: str,
    test_items: list[dict[str, Any]],
    *,
    suite: str,
    start_budget: int,
    trunc_threshold: int,
    trunc_threshold_2k: int = 2046,
    trunc_threshold_4k: int = 4094,
    verify_regrade: bool = True,
) -> dict[str, Any]:
    """Load a cached `4,096t` or `6,144t` predictions JSONL, enforcing exact ID alignment & 0 regrade mismatches."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(
            f"Cached {start_budget}t input not found for suite='{suite}': {jsonl_path}"
        )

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
            raise ValueError(f"Duplicate item id '{rid}' in cached input: {jsonl_path}")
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
            f"Cached input ({jsonl_path}) missing {len(missing)}/{len(expected_ids)} "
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
    correct_vec_start: list[int] = []
    tokens_vec_start: list[int] = []
    trunc_vec_start: list[bool] = []
    n_truncated = 0
    n_trunc_ok = 0
    n_finished = 0
    n_finished_ok = 0

    # Historical vectors if cached input is 6,144t (carrying 2048t and 4096t columns)
    has_2048 = bool(aligned_rows and ("correct_2048" in aligned_rows[0] or "tokens_2048" in aligned_rows[0]))
    has_4096 = bool(aligned_rows and ("correct_4096" in aligned_rows[0] or "tokens_4096" in aligned_rows[0]))
    correct_vec_2048: list[int] = []
    tokens_vec_2048: list[int] = []
    trunc_vec_2048: list[bool] = []
    correct_vec_4096: list[int] = []
    tokens_vec_4096: list[int] = []
    trunc_vec_4096: list[bool] = []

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
        is_tr = is_truncated_at_threshold(r, trunc_threshold)
        correct_vec_start.append(1 if cached_ok else 0)
        tokens_vec_start.append(nt)
        trunc_vec_start.append(is_tr)

        if is_tr:
            n_truncated += 1
            n_trunc_ok += int(cached_ok)
        else:
            n_finished += 1
            n_finished_ok += int(cached_ok)

        if has_2048:
            c2 = bool(r.get("correct_2048", cached_ok))
            t2 = int(r.get("tokens_2048", nt))
            correct_vec_2048.append(1 if c2 else 0)
            tokens_vec_2048.append(t2)
            trunc_vec_2048.append(bool(t2 >= int(trunc_threshold_2k)))
        if has_4096:
            c4 = bool(r.get("correct_4096", cached_ok))
            t4 = int(r.get("tokens_4096", nt))
            tr4 = (
                bool(r["was_truncated_4096"])
                if "was_truncated_4096" in r
                else bool(t4 >= int(trunc_threshold_4k))
            )
            correct_vec_4096.append(1 if c4 else 0)
            tokens_vec_4096.append(t4)
            trunc_vec_4096.append(tr4)

    if verify_regrade and regrade_mismatches:
        raise ValueError(
            f"Re-grade mismatch on {len(regrade_mismatches)}/{len(aligned_rows)} cached {start_budget}t rows "
            f"for suite='{suite}' ({jsonl_path}): first={regrade_mismatches[0]}"
        )

    n = max(1, len(aligned_rows))
    ok_start = int(sum(correct_vec_start))
    tot_tok_start = int(sum(tokens_vec_start))
    fin_prec = round(n_finished_ok / n_finished, 4) if n_finished > 0 else None

    return {
        "suite": str(suite),
        "cache_path": jsonl_path,
        "start_budget": int(start_budget),
        "trunc_threshold": int(trunc_threshold),
        "n": len(aligned_rows),
        "ok": ok_start,
        "acc": round(ok_start / n, 4),
        "n_truncated": int(n_truncated),
        "n_trunc_ok": int(n_trunc_ok),
        "n_trunc_wrong": int(n_truncated - n_trunc_ok),
        "n_finished": int(n_finished),
        "n_finished_ok": int(n_finished_ok),
        "finished_precision": fin_prec,
        "total_tokens": tot_tok_start,
        "avg_tokens": round(tot_tok_start / n, 1),
        "regrade_mismatches": len(regrade_mismatches),
        "exact_prefix_order_match": bool(order_exact_prefix),
        "exact_full_order_match": bool(order_exact_full),
        "correct_vec_start": correct_vec_start,
        "tokens_vec_start": tokens_vec_start,
        "trunc_vec_start": trunc_vec_start,
        "has_2048": has_2048,
        "has_4096": has_4096,
        "correct_vec_2048": correct_vec_2048 if has_2048 else None,
        "tokens_vec_2048": tokens_vec_2048 if has_2048 else None,
        "trunc_vec_2048": trunc_vec_2048 if has_2048 else None,
        "correct_vec_4096": correct_vec_4096 if has_4096 else None,
        "tokens_vec_4096": tokens_vec_4096 if has_4096 else None,
        "trunc_vec_4096": trunc_vec_4096 if has_4096 else None,
        "aligned_rows": aligned_rows,
    }


# ---------------------------------------------------------------------------
# 3. Horizon Scaling Law, Head-to-Head, and Zero-Oracle Cascade Metrics
# ---------------------------------------------------------------------------
def build_horizon_scaling_table(
    *,
    arm: str,
    suite: str,
    ids: list[str],
    horizon_data: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact multi-horizon scaling law (`2k -> 4k -> 6k -> 8k` or `4k -> 6k -> 8k`).

    Each entry in `horizon_data` must have:
      - `budget`: int (e.g. 2048, 4096, 6144, 8192)
      - `label`: str (e.g. "2048", "4096", "6144", "8192")
      - `correct_vec`: list[int]
      - `tokens_vec`: list[int]
      - `trunc_vec`: list[bool]
    """
    if not horizon_data:
        raise ValueError("horizon_data must be non-empty")

    n = len(ids)
    n_safe = max(1, n)
    start_entry = horizon_data[0]
    start_budget = int(start_entry["budget"])
    start_cvec = [1 if bool(x) else 0 for x in start_entry["correct_vec"]]
    start_tot_tok = max(1, int(sum(int(t) for t in start_entry["tokens_vec"])))

    points: list[dict[str, Any]] = []
    by_budget: dict[str, dict[str, Any]] = {}
    prev_cvec: list[int] | None = None
    prev_budget: int | None = None

    for idx, hd in enumerate(horizon_data):
        budget = int(hd["budget"])
        label = str(hd.get("label", budget))
        cvec = [1 if bool(x) else 0 for x in hd["correct_vec"]]
        tvec = [int(t) for t in hd["tokens_vec"]]
        trvec = [bool(t) for t in hd["trunc_vec"]]
        if not (len(cvec) == len(tvec) == len(trvec) == n):
            raise ValueError(
                f"Horizon vector length mismatch at {arm}/{suite}/{label}: "
                f"ids={n}, c={len(cvec)}, t={len(tvec)}, tr={len(trvec)}"
            )

        ok = int(sum(cvec))
        n_trunc = int(sum(1 for tr in trvec if tr))
        n_fin = n - n_trunc
        n_fin_ok = int(sum(c for c, tr in zip(cvec, trvec) if not tr))
        fin_prec = round(n_fin_ok / n_fin, 4) if n_fin > 0 else None
        tot_tok = int(sum(tvec))
        cost_vs_start = round(tot_tok / start_tot_tok, 4)

        vs_start = _pack_mcnemar(start_cvec, cvec, ids)
        vs_prev = _pack_mcnemar(prev_cvec, cvec, ids) if prev_cvec is not None else None

        pt: dict[str, Any] = {
            "budget": budget,
            "label": label,
            "n": n,
            "ok": ok,
            "acc": round(ok / n_safe, 4),
            "n_truncated": n_trunc,
            "trunc_rate": round(n_trunc / n_safe, 4),
            "n_finished": n_fin,
            "n_finished_ok": n_fin_ok,
            "finished_precision": fin_prec,
            "total_tokens": tot_tok,
            "avg_tokens": round(tot_tok / n_safe, 1),
            "cost_vs_start": cost_vs_start,
            "vs_start": vs_start,
            "prev_budget": prev_budget,
            "vs_prev": vs_prev,
            "correct_vec": cvec,
            "tokens_vec": tvec,
            "trunc_vec": trvec,
        }
        points.append(pt)
        by_budget[label] = pt
        prev_cvec = cvec
        prev_budget = budget

    return {
        "arm": arm,
        "suite": suite,
        "n": n,
        "start_budget": start_budget,
        "final_budget": int(horizon_data[-1]["budget"]),
        "horizons": [int(hd["budget"]) for hd in horizon_data],
        "points": points,
        "by_budget": by_budget,
    }


def build_head_to_head_ultra(
    base_table: dict[str, Any],
    coda_table: dict[str, Any],
    *,
    ids: list[str],
    label: str,
) -> dict[str, Any]:
    """Paired head-to-head `Coda-PP-v1` vs `Base T=1` across every shared horizon (`+W/-L`, McNemar `p`, Union Oracle)."""
    common_budgets = [
        b for b in coda_table["horizons"] if str(b) in base_table["by_budget"] and str(b) in coda_table["by_budget"]
    ]
    n = len(ids)
    n_safe = max(1, n)
    out: dict[str, Any] = {
        "suite": label,
        "n": n,
        "horizons": common_budgets,
    }
    for b in common_budgets:
        key = f"at_{b}"
        bv = base_table["by_budget"][str(b)]["correct_vec"]
        cv = coda_table["by_budget"][str(b)]["correct_vec"]
        mc = _pack_mcnemar(bv, cv, ids)
        union_ok = sum(int(bool(bx) or bool(cx)) for bx, cx in zip(bv, cv))
        out[key] = {
            "budget": int(b),
            "base_ok": mc["before_ok"],
            "base_acc": round(mc["before_ok"] / n_safe, 4),
            "coda_ok": mc["after_ok"],
            "coda_acc": round(mc["after_ok"] / n_safe, 4),
            "union_oracle_ok": int(union_ok),
            "union_oracle_acc": round(union_ok / n_safe, 4),
            "delta_pp": mc["delta_pp"],
            "wins": mc["wins"],
            "losses": mc["losses"],
            "net_gain": mc["net_gain"],
            "mcnemar_p": mc["p_value"],
            "mcnemar": mc,
        }
    return out


def build_pooled_head_to_head_ultra(
    base_tables: dict[str, dict[str, Any]],
    coda_tables: dict[str, dict[str, Any]],
    suites: list[str],
    *,
    budgets: list[int],
    label: str,
) -> dict[str, Any]:
    """Pool head-to-head `Coda` vs `Base` across multiple suites for the specified shared horizons."""
    out: dict[str, Any] = {
        "label": label,
        "suites": list(suites),
        "horizons": list(budgets),
    }
    for b in budgets:
        bv: list[int] = []
        cv: list[int] = []
        for s in suites:
            bv.extend(base_tables[s]["by_budget"][str(b)]["correct_vec"])
            cv.extend(coda_tables[s]["by_budget"][str(b)]["correct_vec"])
        n = len(bv)
        n_safe = max(1, n)
        out["n"] = n
        mc = _pack_mcnemar(bv, cv)
        union_ok = sum(int(bool(bx) or bool(cx)) for bx, cx in zip(bv, cv))
        out[f"at_{b}"] = {
            "budget": int(b),
            "base_ok": mc["before_ok"],
            "base_acc": round(mc["before_ok"] / n_safe, 4),
            "coda_ok": mc["after_ok"],
            "coda_acc": round(mc["after_ok"] / n_safe, 4),
            "union_oracle_ok": int(union_ok),
            "union_oracle_acc": round(union_ok / n_safe, 4),
            "delta_pp": mc["delta_pp"],
            "wins": mc["wins"],
            "losses": mc["losses"],
            "net_gain": mc["net_gain"],
            "mcnemar_p": mc["p_value"],
            "mcnemar": mc,
        }
    return out


def evaluate_ultra_cascade_suite(
    *,
    suite: str,
    items: list[dict[str, Any]],
    coda_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    budget_tokens: int,
    route_trunc_threshold: int | None = None,
    coda_start_correct_vec: list[int],
    base_start_correct_vec: list[int],
    coda_start_total_tokens: int,
    base_start_total_tokens: int,
    start_budget: int,
    label: str,
) -> dict[str, Any]:
    """Zero-Oracle `Coda -> Base` Cascade reusing `extract_valid_final_answer` + `route_coda_to_base_item`."""
    if not (len(items) == len(coda_rows) == len(base_rows)):
        raise ValueError(
            f"Cascade length mismatch on {label}/{suite}: "
            f"items={len(items)}, coda={len(coda_rows)}, base={len(base_rows)}"
        )

    eff_route_budget = int(route_trunc_threshold if route_trunc_threshold is not None else budget_tokens)
    ids: list[str] = []
    coda_vec: list[int] = []
    base_vec: list[int] = []
    cascade_vec: list[int] = []
    union_vec: list[int] = []
    per_item: list[dict[str, Any]] = []

    tot_coda_tok = 0
    tot_base_fb_tok = 0
    tot_casc_tok = 0
    n_coda_fin = 0
    n_coda_trunc_valid = 0
    n_fallback = 0

    for it, crow, brow in zip(items, coda_rows, base_rows):
        rid = str(it["id"])
        if str(crow["id"]) != rid or str(brow["id"]) != rid:
            raise ValueError(
                f"Cascade ID alignment error on {label}/{suite}: item={rid}, coda={crow['id']}, base={brow['id']}"
            )
        # If row explicitly records hit_eos=True, pass a budget above its token count so
        # route_coda_to_base_item treats it as genuinely finished (never misclassified by -2 margin).
        row_budget = (
            max(eff_route_budget, int(crow["n_tokens"]) + 1)
            if crow.get("hit_eos") is True
            else eff_route_budget
        )
        r = route_coda_to_base_item(
            coda_row=crow,
            base_row=brow,
            suite=suite,
            item=it,
            budget_tokens=row_budget,
        )
        per_item.append(r)
        ids.append(rid)
        coda_vec.append(1 if r["coda_correct"] else 0)
        base_vec.append(1 if r["base_correct"] else 0)
        cascade_vec.append(1 if r["cascade_correct"] else 0)
        union_vec.append(1 if r["union_oracle_correct"] else 0)

        tot_coda_tok += int(r["coda_tokens"])
        tot_base_fb_tok += int(r["base_tokens_paid"])
        tot_casc_tok += int(r["total_tokens"])
        if r["source"] == "coda_finished":
            n_coda_fin += 1
        elif r["source"] == "coda_trunc_valid_ans":
            n_coda_trunc_valid += 1
        else:
            n_fallback += 1

    n = len(per_item)
    n_safe = max(1, n)
    ok = int(sum(cascade_vec))
    coda_ok = int(sum(coda_vec))
    base_ok = int(sum(base_vec))
    union_ok = int(sum(union_vec))
    oracle_headroom = union_ok - coda_ok
    comp_gain = ok - coda_ok

    return {
        "label": label,
        "suite": suite,
        "start_budget": int(start_budget),
        "budget_tokens": int(budget_tokens),
        "route_trunc_threshold": int(eff_route_budget),
        "n": n,
        "ok": ok,
        "acc": round(ok / n_safe, 4),
        "coda_ok": coda_ok,
        "coda_acc": round(coda_ok / n_safe, 4),
        "base_ok": base_ok,
        "base_acc": round(base_ok / n_safe, 4),
        "union_oracle_ok": union_ok,
        "union_oracle_acc": round(union_ok / n_safe, 4),
        "complementarity_gain_vs_coda": int(comp_gain),
        "oracle_headroom_vs_coda": int(oracle_headroom),
        "oracle_capture_rate": round(comp_gain / oracle_headroom, 4) if oracle_headroom > 0 else None,
        "n_coda_finished": int(n_coda_fin),
        "n_coda_trunc_valid_ans": int(n_coda_trunc_valid),
        "n_fallback_to_base": int(n_fallback),
        "fallback_rate": round(n_fallback / n_safe, 4),
        "total_coda_tokens": int(tot_coda_tok),
        "total_base_fallback_tokens": int(tot_base_fb_tok),
        "total_cascade_tokens": int(tot_casc_tok),
        "avg_cascade_tokens": round(tot_casc_tok / n_safe, 1),
        "total_coda_start_tokens": int(coda_start_total_tokens),
        "total_base_start_tokens": int(base_start_total_tokens),
        "cost_vs_coda_start": round(tot_casc_tok / max(1, int(coda_start_total_tokens)), 4),
        "cost_vs_base_start": round(tot_casc_tok / max(1, int(base_start_total_tokens)), 4),
        "cost_vs_coda_at_budget": round(tot_casc_tok / max(1, tot_coda_tok), 4),
        "vs_coda_start": _pack_mcnemar(coda_start_correct_vec, cascade_vec, ids),
        "vs_base_start": _pack_mcnemar(base_start_correct_vec, cascade_vec, ids),
        "vs_coda_self": _pack_mcnemar(coda_vec, cascade_vec, ids),
        "vs_base_self": _pack_mcnemar(base_vec, cascade_vec, ids),
        "correct_vec": cascade_vec,
        "coda_correct_vec": coda_vec,
        "base_correct_vec": base_vec,
        "union_oracle_correct_vec": union_vec,
        "coda_start_correct_vec": list(coda_start_correct_vec),
        "base_start_correct_vec": list(base_start_correct_vec),
        "per_item": per_item,
    }


def pool_ultra_cascade_reports(
    per_suite: dict[str, dict[str, Any]],
    suites: list[str],
    *,
    label: str,
) -> dict[str, Any]:
    """Pool Zero-Oracle `Coda -> Base` cascade reports across a subset of suites."""
    casc_vec: list[int] = []
    coda_vec: list[int] = []
    base_vec: list[int] = []
    union_vec: list[int] = []
    c_start_vec: list[int] = []
    b_start_vec: list[int] = []

    tot_coda_tok = 0
    tot_base_fb_tok = 0
    tot_casc_tok = 0
    tot_c_start_tok = 0
    tot_b_start_tok = 0
    n_coda_fin = 0
    n_coda_trunc_valid = 0
    n_fallback = 0
    budget_tokens = 0

    for s in suites:
        r = per_suite[s]
        budget_tokens = int(r["budget_tokens"])
        casc_vec.extend(r["correct_vec"])
        coda_vec.extend(r["coda_correct_vec"])
        base_vec.extend(r["base_correct_vec"])
        union_vec.extend(r["union_oracle_correct_vec"])
        c_start_vec.extend(r["coda_start_correct_vec"])
        b_start_vec.extend(r["base_start_correct_vec"])

        tot_coda_tok += int(r["total_coda_tokens"])
        tot_base_fb_tok += int(r["total_base_fallback_tokens"])
        tot_casc_tok += int(r["total_cascade_tokens"])
        tot_c_start_tok += int(r["total_coda_start_tokens"])
        tot_b_start_tok += int(r["total_base_start_tokens"])
        n_coda_fin += int(r["n_coda_finished"])
        n_coda_trunc_valid += int(r["n_coda_trunc_valid_ans"])
        n_fallback += int(r["n_fallback_to_base"])

    n = len(casc_vec)
    n_safe = max(1, n)
    ok = int(sum(casc_vec))
    coda_ok = int(sum(coda_vec))
    base_ok = int(sum(base_vec))
    union_ok = int(sum(union_vec))
    oracle_headroom = union_ok - coda_ok
    comp_gain = ok - coda_ok

    return {
        "label": label,
        "suites": list(suites),
        "budget_tokens": budget_tokens,
        "n": n,
        "ok": ok,
        "acc": round(ok / n_safe, 4),
        "coda_ok": coda_ok,
        "coda_acc": round(coda_ok / n_safe, 4),
        "base_ok": base_ok,
        "base_acc": round(base_ok / n_safe, 4),
        "union_oracle_ok": union_ok,
        "union_oracle_acc": round(union_ok / n_safe, 4),
        "complementarity_gain_vs_coda": int(comp_gain),
        "oracle_headroom_vs_coda": int(oracle_headroom),
        "oracle_capture_rate": round(comp_gain / oracle_headroom, 4) if oracle_headroom > 0 else None,
        "n_coda_finished": int(n_coda_fin),
        "n_coda_trunc_valid_ans": int(n_coda_trunc_valid),
        "n_fallback_to_base": int(n_fallback),
        "fallback_rate": round(n_fallback / n_safe, 4),
        "total_coda_tokens": int(tot_coda_tok),
        "total_base_fallback_tokens": int(tot_base_fb_tok),
        "total_cascade_tokens": int(tot_casc_tok),
        "avg_cascade_tokens": round(tot_casc_tok / n_safe, 1),
        "total_coda_start_tokens": int(tot_c_start_tok),
        "total_base_start_tokens": int(tot_b_start_tok),
        "cost_vs_coda_start": round(tot_casc_tok / max(1, tot_c_start_tok), 4),
        "cost_vs_base_start": round(tot_casc_tok / max(1, tot_b_start_tok), 4),
        "cost_vs_coda_at_budget": round(tot_casc_tok / max(1, tot_coda_tok), 4),
        "vs_coda_start": _pack_mcnemar(c_start_vec, casc_vec),
        "vs_base_start": _pack_mcnemar(b_start_vec, casc_vec),
        "vs_coda_self": _pack_mcnemar(coda_vec, casc_vec),
        "vs_base_self": _pack_mcnemar(base_vec, casc_vec),
    }


# ---------------------------------------------------------------------------
# 4. VRAM-Safe Ultra-Horizon Continuation Engine (`4k->6k` & `6k->8k`)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _generate_chunked_prefill_dynamic(
    model: Any,
    input_ids: torch.LongTensor,
    *,
    max_new_tokens: int,
    num_passes: int,
    omega: float,
    eos_ids: list[int],
    prefill_chunk: int = 1024,
) -> list[int]:
    """Bit-exact B=1 greedy decode on `LoopedDynamicCache` with chunked prefill (`prefill_chunk=1024`).

    Avoids the ~450 MB unchunked 6,900t prefill activation & cuBLAS workspace spike on 8 GB RTX 4070
    while populating the exact same `LoopedDynamicCache` (`70` active layers vs `144` static).
    """
    from looped_qwen3 import LoopedDynamicCache

    dev = input_ids.device
    L0 = int(input_ids.shape[1])
    T = int(num_passes)
    is_coda_fb = bool(getattr(getattr(model, "cfg", None), "coda_feedback", False))
    need_passes = (T + 1) if (is_coda_fb and T > 1) else T
    eos_set = set(int(e) for e in eos_ids)

    cache = LoopedDynamicCache(model.config, num_passes=need_passes)
    last_logits: torch.Tensor | None = None
    chunk = max(64, int(prefill_chunk))
    for start in range(0, L0, chunk):
        end = min(L0, start + chunk)
        c_ids = input_ids[:, start:end]
        pos_c = torch.arange(start, end, device=dev, dtype=torch.long).unsqueeze(0)
        out = model.forward(
            input_ids=c_ids,
            attention_mask=None,
            position_ids=pos_c,
            past_key_values=cache,
            use_cache=True,
            num_passes=T,
            loop_cd_omega=float(omega),
            logit_slice=slice(-1, None),
        )
        last_logits = out["logits"][:, -1, :]
        del out, c_ids, pos_c
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert last_logits is not None
    gen_ids: list[int] = []
    if int(max_new_tokens) <= 0:
        return gen_ids

    tok_cur = int(last_logits.argmax(dim=-1).item())
    gen_ids.append(tok_cur)
    if tok_cur in eos_set:
        return gen_ids

    cur_pos = L0
    for _ in range(1, int(max_new_tokens)):
        t_in = torch.tensor([[tok_cur]], dtype=torch.long, device=dev)
        p_in = torch.tensor([[cur_pos]], dtype=torch.long, device=dev)
        out = model.forward(
            input_ids=t_in,
            attention_mask=None,
            position_ids=p_in,
            past_key_values=cache,
            use_cache=True,
            num_passes=T,
            loop_cd_omega=float(omega),
            logit_slice=slice(-1, None),
        )
        tok_cur = int(out["logits"][:, -1, :].argmax(dim=-1).item())
        gen_ids.append(tok_cur)
        cur_pos += 1
        del out, t_in, p_in
        if tok_cur in eos_set:
            break

    del cache
    return gen_ids


@torch.no_grad()
def _generate_continuation_tokens_ultra_safe(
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
    coda_static_cache_max_len: int = DEFAULT_CODA_STATIC_CACHE_MAX_LEN,
    item_id: str = "",
) -> dict[str, Any]:
    """Run B=1 greedy continuation with upfront `> 6800` StaticCache OOM guard + chunked prefill + strict GC."""
    dev = _get_device(model)
    prefix_len = len(prefix_ids)
    eff_use_cg, forced_dyn = should_enable_cudagraph_for_item(
        arm=arm,
        prefix_len=prefix_len,
        extra_tokens=int(extra_tokens),
        requested_cudagraph=bool(use_cudagraph),
        device_type=dev.type,
        coda_static_cache_max_len=int(coda_static_cache_max_len),
    )
    if forced_dyn:
        print(
            f"  [STATIC-CACHE-GUARD] arm={arm} id={item_id} prefix={prefix_len}+extra={extra_tokens}="
            f"{prefix_len + int(extra_tokens)} > {coda_static_cache_max_len}: using chunked-prefill "
            f"LoopedDynamicCache (1024t prefill chunks, 70 active layers vs 144 static)",
            flush=True,
        )

    def _run_once(enable_cg: bool) -> dict[str, Any]:
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
        _reset_peak_vram()
        ti = time.perf_counter()
        try:
            if arm == "coda_t3":
                if (not enable_cg) and prefix_len >= 2048:
                    raw_new_ids = _generate_chunked_prefill_dynamic(
                        model,
                        inp,
                        max_new_tokens=int(extra_tokens),
                        num_passes=int(num_passes),
                        omega=float(omega),
                        eos_ids=eos_ids,
                        prefill_chunk=1024,
                    )
                    n_dr = 0
                    n_ac = 0
                    n_vc = 0
                    acc_r = None
                    wall_s = max(1e-6, time.perf_counter() - ti)
                    used_cg = False
                else:
                    res = generate_self_speculative(
                        model,
                        inp,
                        max_new_tokens=int(extra_tokens),
                        num_passes=int(num_passes),
                        spec_k=int(spec_k),
                        loop_cd_omega=float(omega),
                        eos_token_id=eos_ids,
                        use_cudagraph=enable_cg,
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
                if (not enable_cg) and prefix_len >= 4096:
                    raw_new_ids = _generate_chunked_prefill_dynamic(
                        model,
                        inp,
                        max_new_tokens=int(extra_tokens),
                        num_passes=1,
                        omega=0.0,
                        eos_ids=eos_ids,
                        prefill_chunk=1024,
                    )
                else:
                    out_ids = model.generate(
                        input_ids=inp,
                        max_new_tokens=int(extra_tokens),
                        num_passes=1,
                        loop_cd_omega=0.0,
                        temperature=0.0,
                        eos_token_id=eos_ids,
                        pad_token_id=pad_id,
                        use_cudagraph=enable_cg,
                    )
                    raw_new_ids = [int(x) for x in out_ids[0, prefix_len:].detach().cpu().tolist()]
                    del out_ids
                n_dr = 0
                n_ac = 0
                n_vc = 0
                acc_r = None
                wall_s = max(1e-6, time.perf_counter() - ti)
                used_cg = enable_cg
            else:
                raise ValueError(f"Unsupported arm '{arm}'. Expected one of {VALID_ARMS}")
            item_peak = _peak_vram_mb()
        finally:
            del inp
        return {
            "raw_new_ids": raw_new_ids,
            "n_drafted": n_dr,
            "n_accepted_draft": n_ac,
            "n_verify_calls": n_vc,
            "acceptance_rate": round(acc_r, 4) if acc_r is not None else None,
            "wall_s": round(wall_s, 3),
            "used_cudagraph": used_cg,
            "peak_vram_mb": item_peak,
        }

    ctx_label = f"arm={arm} id={item_id} prefix_len={prefix_len} extra={extra_tokens}"
    gen_out, oom_fallback = _call_with_oom_fallback(_run_once, use_cudagraph=eff_use_cg, context_label=ctx_label)
    _cleanup_cuda()
    gen_out["post_gc_vram_mb"] = _cur_vram_mb()
    gen_out["forced_dynamic_by_len_guard"] = bool(forced_dyn)
    gen_out["oom_fallback_to_dynamic"] = bool(oom_fallback)
    return gen_out


@torch.no_grad()
def run_continuation_stage(
    model: Any,
    tok: Any,
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    input_rows: list[dict[str, Any]],
    start_budget: int,
    target_budget: int,
    trunc_threshold: int,
    next_trunc_threshold: int,
    extra_tokens: int = 2048,
    num_passes: int = 3,
    omega: float = 0.15,
    spec_k: int = 6,
    use_cudagraph: bool = True,
    coda_static_cache_max_len: int = DEFAULT_CODA_STATIC_CACHE_MAX_LEN,
    ckpt_jsonl: str,
    preds_jsonl: str,
    resume: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one selective continuation stage (`start_budget -> target_budget`) with atomic per-item resume."""
    if len(items) != len(input_rows):
        raise ValueError(f"Stage input mismatch on {arm}/{suite}: items={len(items)} vs rows={len(input_rows)}")

    t0 = time.perf_counter()
    eos_ids, pad_id = _eos_and_pad(tok)
    stage_tag = f"{start_budget}->{target_budget}"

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
                f"  [{arm}/{suite} {stage_tag}] Resuming from {ckpt_jsonl}: "
                f"{len(resumed_by_id)}/{len(items)} items cached",
                flush=True,
            )

    ckpt_records: list[dict[str, Any]] = []
    max_peak_vram = 0.0
    max_post_gc_vram = 0.0

    for idx, (it, in_row) in enumerate(zip(items, input_rows)):
        rid = str(it["id"])
        if str(in_row["id"]) != rid:
            raise ValueError(f"Row ID mismatch in {arm}/{suite} {stage_tag}: item={rid} vs row={in_row['id']}")

        sf = str(in_row.get("subfamily") or it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        start_tok = int(in_row.get("n_tokens", 0))
        start_ok = bool(in_row.get("correct", False))
        start_ak = str(in_row.get("ans_key", ""))
        cached_resp = str(in_row.get("response", ""))
        was_trunc = is_truncated_at_threshold(in_row, trunc_threshold)

        # Preserve historical horizon metadata cleanly across multi-stage runs
        hist_fields: dict[str, Any] = {}
        for h_k in (
            "tokens_2048", "correct_2048",
            "tokens_4096", "correct_4096", "was_truncated_4096",
            "tokens_6144", "correct_6144", "still_truncated_6144",
        ):
            if h_k in in_row:
                hist_fields[h_k] = in_row[h_k]
        # Ensure current start_budget is also recorded explicitly
        hist_fields[f"tokens_{start_budget}"] = start_tok
        hist_fields[f"correct_{start_budget}"] = start_ok
        hist_fields[f"was_truncated_{start_budget}"] = was_trunc

        if rid in resumed_by_id:
            rec = dict(resumed_by_id[rid])
            rec["resumed"] = True
            item_peak = float(rec.get("peak_vram_mb") or 0.0)
            item_post = float(rec.get("post_gc_vram_mb") or 0.0)
            max_peak_vram = max(max_peak_vram, item_peak)
            max_post_gc_vram = max(max_post_gc_vram, item_post)
            ckpt_records.append(rec)
            tps_val = float(rec.get("tok_per_s") or 0.0)
            print(
                f"  [{arm} {suite} {stage_tag} {idx + 1:2d}/{len(items)} RESUMED] id={rid} "
                f"in={rec['start_tokens']:4d} extra={rec['extra_tokens_stage']:4d} tot={rec['n_tokens']:4d} | "
                f"{rec['start_correct']}->{rec['correct']} | {tps_val:5.1f} tok/s | "
                f"peak_vram={item_peak:.0f} MB (post_gc={item_post:.0f} MB)",
                flush=True,
            )
            continue

        if not was_trunc:
            # ZERO WASTE on already-finished items!
            cur_v = _cur_vram_mb()
            rec = {
                "id": rid,
                "suite": suite,
                "subfamily": sf,
                "arm": arm,
                "start_budget": int(start_budget),
                "target_budget": int(target_budget),
                **hist_fields,
                f"tokens_{target_budget}": start_tok,
                f"correct_{target_budget}": start_ok,
                f"still_truncated_{target_budget}": False,
                "start_tokens": start_tok,
                "extra_tokens_stage": 0,
                "n_tokens": start_tok,
                "was_truncated_start": False,
                "still_truncated_target": False,
                "was_continued": False,
                "hit_eos": bool(in_row.get("hit_eos", True)),
                "start_correct": start_ok,
                "correct": start_ok,
                "ans_key_start": start_ak,
                "ans_key": start_ak,
                "n_drafted": 0,
                "n_accepted_draft": 0,
                "n_verify_calls": 0,
                "acceptance_rate": None,
                "tok_per_s": None,
                "wall_s": 0.0,
                "used_cudagraph": False,
                "forced_dynamic_by_len_guard": False,
                "oom_fallback_to_dynamic": False,
                "peak_vram_mb": cur_v,
                "post_gc_vram_mb": cur_v,
                "resumed": False,
                "response": cached_resp,
                "continued_text": "",
            }
            max_peak_vram = max(max_peak_vram, cur_v)
            max_post_gc_vram = max(max_post_gc_vram, cur_v)
            ckpt_records.append(rec)
            _atomic_write_jsonl(ckpt_jsonl, ckpt_records)
            print(
                f"  [{arm} {suite} {stage_tag} {idx + 1:2d}/{len(items)} SKIP-FIN] id={rid} "
                f"in={start_tok:4d} extra=   0 tot={start_tok:4d} | "
                f"{start_ok}->{start_ok} | skip |   0.0 tok/s | "
                f"peak_vram={cur_v:.0f} MB (post_gc={cur_v:.0f} MB)",
                flush=True,
            )
            continue

        # Truncated item: exact unprompted mid-thought continuation!
        prefix_ids, prompt_len, resp_len = build_continuation_prefix_ids(
            tok, it, suite, cached_resp, eos_ids=eos_ids
        )
        gen = _generate_continuation_tokens_ultra_safe(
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
            coda_static_cache_max_len=coda_static_cache_max_len,
            item_id=rid,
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
        tot_tok = start_tok + extra_tok
        still_trunc = bool(
            (not hit_eos) and (extra_tok >= int(extra_tokens) or tot_tok >= int(next_trunc_threshold))
        )

        new_ok, new_ak = grade_item_v2(it, suite, full_response)
        item_tps = round(extra_tok / max(1e-6, float(gen["wall_s"])), 2)
        item_peak = float(gen["peak_vram_mb"])
        item_post = float(gen["post_gc_vram_mb"])
        max_peak_vram = max(max_peak_vram, item_peak)
        max_post_gc_vram = max(max_post_gc_vram, item_post)

        rec = {
            "id": rid,
            "suite": suite,
            "subfamily": sf,
            "arm": arm,
            "start_budget": int(start_budget),
            "target_budget": int(target_budget),
            "prompt_tokens": int(prompt_len),
            "cached_resp_tokens": int(resp_len),
            **hist_fields,
            f"tokens_{target_budget}": tot_tok,
            f"correct_{target_budget}": bool(new_ok),
            f"still_truncated_{target_budget}": still_trunc,
            "start_tokens": start_tok,
            "extra_tokens_stage": extra_tok,
            "n_tokens": tot_tok,
            "was_truncated_start": True,
            "still_truncated_target": still_trunc,
            "was_continued": True,
            "hit_eos": hit_eos,
            "start_correct": start_ok,
            "correct": bool(new_ok),
            "ans_key_start": start_ak,
            "ans_key": str(new_ak),
            "n_drafted": int(gen["n_drafted"]),
            "n_accepted_draft": int(gen["n_accepted_draft"]),
            "n_verify_calls": int(gen["n_verify_calls"]),
            "acceptance_rate": gen["acceptance_rate"],
            "tok_per_s": item_tps,
            "wall_s": float(gen["wall_s"]),
            "used_cudagraph": bool(gen["used_cudagraph"]),
            "forced_dynamic_by_len_guard": bool(gen["forced_dynamic_by_len_guard"]),
            "oom_fallback_to_dynamic": bool(gen["oom_fallback_to_dynamic"]),
            "peak_vram_mb": item_peak,
            "post_gc_vram_mb": item_post,
            "resumed": False,
            "response": full_response,
            "continued_text": stitched["continued_text"],
        }
        ckpt_records.append(rec)
        _atomic_write_jsonl(ckpt_jsonl, ckpt_records)
        _cleanup_cuda()

        acc_str = (
            f"accept={float(gen['acceptance_rate']) * 100:5.1f}%"
            if (arm == "coda_t3" and gen["acceptance_rate"] is not None)
            else "T=1 greedy"
        )
        guard_tag = ""
        if gen["forced_dynamic_by_len_guard"]:
            guard_tag += " [DYN-GUARD]"
        if gen["oom_fallback_to_dynamic"]:
            guard_tag += " [OOM->DYN]"
        tag = "RESCUED" if ((not start_ok) and new_ok) else ("REGRESS" if (start_ok and not new_ok) else "CONT")
        print(
            f"  [{arm} {suite} {stage_tag} {idx + 1:2d}/{len(items)} {tag:7s}] id={rid} "
            f"in={start_tok:4d} extra={extra_tok:4d} tot={tot_tok:4d} | "
            f"{start_ok}->{new_ok} | {acc_str} | {item_tps:5.1f} tok/s | "
            f"peak_vram={item_peak:.0f} MB (post_gc={item_post:.0f} MB){guard_tag}",
            flush=True,
        )

    # Emit clean final predictions JSONL (preserves all historical horizon columns for downstream analysis)
    final_preds_rows: list[dict[str, Any]] = []
    for r in ckpt_records:
        row_out: dict[str, Any] = {
            "id": r["id"],
            "suite": r["suite"],
            "subfamily": r["subfamily"],
            "arm": r["arm"],
            "correct": bool(r["correct"]),
            "ans_key": str(r["ans_key"]),
            "n_tokens": int(r["n_tokens"]),
            "hit_eos": bool(r["hit_eos"]),
            "was_continued": bool(r["was_continued"]),
            "extra_tokens_stage": int(r["extra_tokens_stage"]),
            f"was_truncated_{start_budget}": bool(r["was_truncated_start"]),
            f"still_truncated_{target_budget}": bool(r["still_truncated_target"]),
            "used_cudagraph": bool(r.get("used_cudagraph", False)),
            "forced_dynamic_by_len_guard": bool(r.get("forced_dynamic_by_len_guard", False)),
            "oom_fallback_to_dynamic": bool(r.get("oom_fallback_to_dynamic", False)),
            "response": str(r["response"]),
        }
        for hk in (
            "tokens_2048", "correct_2048",
            "tokens_4096", "correct_4096", "was_truncated_4096",
            "tokens_6144", "correct_6144", "still_truncated_6144",
            "tokens_8192", "correct_8192", "still_truncated_8192",
        ):
            if hk in r:
                row_out[hk] = r[hk]
        final_preds_rows.append(row_out)
    _atomic_write_jsonl(preds_jsonl, final_preds_rows)

    # Aggregate stage-level telemetry
    wall_s = max(1e-6, time.perf_counter() - t0)
    ids = [str(it["id"]) for it in items]
    start_cvec = [1 if bool(r["start_correct"]) else 0 for r in ckpt_records]
    target_cvec = [1 if bool(r["correct"]) else 0 for r in ckpt_records]
    start_tvec = [int(r["start_tokens"]) for r in ckpt_records]
    target_tvec = [int(r["n_tokens"]) for r in ckpt_records]
    target_trvec = [bool(r["still_truncated_target"]) for r in ckpt_records]

    n = len(ckpt_records)
    n_safe = max(1, n)
    n_trunc_start = sum(1 for r in ckpt_records if bool(r["was_truncated_start"]))
    n_trunc_wrong_start = sum(
        1 for r in ckpt_records if bool(r["was_truncated_start"]) and not bool(r["start_correct"])
    )
    n_still_trunc = sum(1 for tr in target_trvec if tr)
    n_rescued = sum(
        1
        for r in ckpt_records
        if bool(r["was_truncated_start"]) and (not bool(r["start_correct"])) and bool(r["correct"])
    )
    n_regressed = sum(
        1
        for r in ckpt_records
        if bool(r["was_truncated_start"]) and bool(r["start_correct"]) and (not bool(r["correct"]))
    )
    n_continued = sum(1 for r in ckpt_records if bool(r["was_continued"]))
    n_resumed = sum(1 for r in ckpt_records if bool(r.get("resumed", False)))
    n_forced_dyn = sum(1 for r in ckpt_records if bool(r.get("forced_dynamic_by_len_guard", False)))
    n_oom_fb = sum(1 for r in ckpt_records if bool(r.get("oom_fallback_to_dynamic", False)))

    tot_extra_tok = sum(int(r["extra_tokens_stage"]) for r in ckpt_records)
    tot_gen_wall = sum(float(r.get("wall_s", 0.0)) for r in ckpt_records if bool(r["was_continued"]))
    tot_drafted = sum(int(r.get("n_drafted", 0)) for r in ckpt_records if bool(r["was_continued"]))
    tot_accepted = sum(int(r.get("n_accepted_draft", 0)) for r in ckpt_records if bool(r["was_continued"]))
    tot_verify_calls = sum(int(r.get("n_verify_calls", 0)) for r in ckpt_records if bool(r["was_continued"]))

    mc = _pack_mcnemar(start_cvec, target_cvec, ids)
    agg_tps = round(tot_extra_tok / max(1e-6, tot_gen_wall), 2) if (tot_extra_tok > 0 and tot_gen_wall > 0.0) else None
    micro_acc = round(tot_accepted / tot_drafted, 4) if (arm == "coda_t3" and tot_drafted > 0) else None

    stage_summary: dict[str, Any] = {
        "arm": arm,
        "suite": suite,
        "start_budget": int(start_budget),
        "target_budget": int(target_budget),
        "trunc_threshold": int(trunc_threshold),
        "next_trunc_threshold": int(next_trunc_threshold),
        "extra_tokens_cap": int(extra_tokens),
        "n": n,
        "ok_start": int(sum(start_cvec)),
        "acc_start": round(sum(start_cvec) / n_safe, 4),
        "ok_target": int(sum(target_cvec)),
        "acc_target": round(sum(target_cvec) / n_safe, 4),
        "mcnemar_stage": mc,
        "n_truncated_start": int(n_trunc_start),
        "n_trunc_wrong_start": int(n_trunc_wrong_start),
        "n_still_truncated_target": int(n_still_trunc),
        "n_rescued_from_trunc": int(n_rescued),
        "n_trunc_regressed": int(n_regressed),
        "rescue_rate_of_trunc_wrong": round(n_rescued / n_trunc_wrong_start, 4) if n_trunc_wrong_start > 0 else None,
        "total_tokens_start": int(sum(start_tvec)),
        "total_tokens_target": int(sum(target_tvec)),
        "total_extra_tokens": int(tot_extra_tok),
        "avg_tokens_target": round(sum(target_tvec) / n_safe, 1),
        "n_continued_items": int(n_continued),
        "n_skipped_finished_items": int(n - n_continued),
        "n_resumed_items": int(n_resumed),
        "n_forced_dynamic_by_len_guard": int(n_forced_dyn),
        "n_oom_fallbacks": int(n_oom_fb),
        "micro_acceptance_rate": micro_acc,
        "total_drafted": int(tot_drafted),
        "total_accepted_draft": int(tot_accepted),
        "total_verify_calls": int(tot_verify_calls),
        "agg_tok_per_s": agg_tps,
        "peak_vram_mb": round(float(max_peak_vram), 1),
        "max_post_gc_vram_mb": round(float(max_post_gc_vram), 1),
        "wall_s": round(float(wall_s), 2),
        "ckpt_jsonl": ckpt_jsonl,
        "preds_jsonl": preds_jsonl,
        "correct_vec_target": target_cvec,
        "tokens_vec_target": target_tvec,
        "trunc_vec_target": target_trvec,
        "per_item": [
            {
                "id": str(r["id"]),
                "subfamily": str(r["subfamily"]),
                "start_tokens": int(r["start_tokens"]),
                "extra_tokens_stage": int(r["extra_tokens_stage"]),
                "n_tokens": int(r["n_tokens"]),
                "was_truncated_start": bool(r["was_truncated_start"]),
                "still_truncated_target": bool(r["still_truncated_target"]),
                "was_continued": bool(r["was_continued"]),
                "hit_eos": bool(r["hit_eos"]),
                "start_correct": bool(r["start_correct"]),
                "correct": bool(r["correct"]),
                "ans_key_start": str(r.get("ans_key_start", "")),
                "ans_key": str(r.get("ans_key", "")),
                "acceptance_rate": r.get("acceptance_rate"),
                "tok_per_s": r.get("tok_per_s"),
                "used_cudagraph": bool(r.get("used_cudagraph", False)),
                "forced_dynamic_by_len_guard": bool(r.get("forced_dynamic_by_len_guard", False)),
                "oom_fallback_to_dynamic": bool(r.get("oom_fallback_to_dynamic", False)),
                "peak_vram_mb": r.get("peak_vram_mb"),
                "post_gc_vram_mb": r.get("post_gc_vram_mb"),
            }
            for r in ckpt_records
        ],
    }
    return stage_summary, final_preds_rows


# ---------------------------------------------------------------------------
# 5. Tiny-Smoke Synthetic Cache Builder (0-GPU CPU E2E Verification)
# ---------------------------------------------------------------------------
def _build_tiny_smoke_cached_input(
    out_dir: str,
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    start_budget: int,
    trunc_threshold_eff: int,
    stage_2k_eff: int = 12,
    stage_4k_eff: int = 20,
) -> str:
    """Create synthetic cached `6,144t` (math/mmlu) or `4,096t` (aime) JSONL covering finished + truncated items."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"smoke_{start_budget}_{arm}_{suite}_preds.jsonl")
    rows: list[dict[str, Any]] = []

    for idx, it in enumerate(items):
        sf = str(it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        gold = str(it.get("gold", "0" if suite != "mmlu_pro_stem" else "A"))

        if idx % 3 == 0:
            # Already finished -> skipped at ALL continuation stages
            if suite in ("math_l5", "aime_24_25"):
                resp = f"Direct calculation gives \\boxed{{{gold}}}." if arm == "coda_t3" else "We obtain \\boxed{999}."
            else:
                resp = f"Careful STEM analysis gives Final Answer: {gold}" if arm == "coda_t3" else "Final Answer: Z"
            ok, ak = grade_item_v2(it, suite, resp)
            nt = max(4, stage_2k_eff - 4)
            if start_budget == 6144:
                rows.append({
                    "id": str(it["id"]),
                    "suite": suite,
                    "subfamily": sf,
                    "arm": arm,
                    "correct": bool(ok),
                    "ans_key": str(ak),
                    "n_tokens": nt,
                    "tokens_2048": nt,
                    "tokens_4096": nt,
                    "correct_2048": bool(ok),
                    "correct_4096": bool(ok),
                    "was_truncated_4096": False,
                    "still_truncated_6144": False,
                    "was_continued": False,
                    "hit_eos": True,
                    "response": resp,
                })
            else:
                rows.append({
                    "id": str(it["id"]),
                    "suite": suite,
                    "subfamily": sf,
                    "correct": bool(ok),
                    "ans_key": str(ak),
                    "n_tokens": nt,
                    "response": resp,
                })

        elif idx % 3 == 1:
            # Truncated at `start_budget` -> MUST be continued!
            # Base emits valid gold answer while Coda is mid-thought so cascade fallback is exercised cleanly!
            if arm == "base_t1":
                if suite in ("math_l5", "aime_24_25"):
                    resp = f"Alternative derivation yields \\boxed{{{gold}}}."
                else:
                    resp = f"Alternative analysis gives Final Answer: {gold}"
            else:
                resp = "Step 1: Let us carefully set up the recurrence and compute the residues. Thus x ="
            ok, ak = grade_item_v2(it, suite, resp)
            nt = int(trunc_threshold_eff)
            if start_budget == 6144:
                rows.append({
                    "id": str(it["id"]),
                    "suite": suite,
                    "subfamily": sf,
                    "arm": arm,
                    "correct": bool(ok),
                    "ans_key": str(ak),
                    "n_tokens": nt,
                    "tokens_2048": stage_2k_eff,
                    "tokens_4096": stage_4k_eff,
                    "correct_2048": False,
                    "correct_4096": False,
                    "was_truncated_4096": True,
                    "still_truncated_6144": True,
                    "was_continued": True,
                    "hit_eos": False,
                    "response": resp,
                })
            else:
                rows.append({
                    "id": str(it["id"]),
                    "suite": suite,
                    "subfamily": sf,
                    "correct": bool(ok),
                    "ans_key": str(ak),
                    "n_tokens": nt,
                    "response": resp,
                })

        else:
            # Finished before `start_budget` -> skipped!
            if suite in ("math_l5", "aime_24_25"):
                resp = f"Continuing the proof, we find \\boxed{{{gold}}}."
            else:
                resp = f"Continuing the derivation, Final Answer: {gold}"
            ok, ak = grade_item_v2(it, suite, resp)
            nt = max(stage_2k_eff + 2, trunc_threshold_eff - 6)
            if start_budget == 6144:
                rows.append({
                    "id": str(it["id"]),
                    "suite": suite,
                    "subfamily": sf,
                    "arm": arm,
                    "correct": bool(ok),
                    "ans_key": str(ak),
                    "n_tokens": nt,
                    "tokens_2048": stage_2k_eff,
                    "tokens_4096": stage_4k_eff,
                    "correct_2048": False,
                    "correct_4096": False,
                    "was_truncated_4096": True,
                    "still_truncated_6144": False,
                    "was_continued": True,
                    "hit_eos": True,
                    "response": resp,
                })
            else:
                rows.append({
                    "id": str(it["id"]),
                    "suite": suite,
                    "subfamily": sf,
                    "correct": bool(ok),
                    "ans_key": str(ak),
                    "n_tokens": nt,
                    "response": resp,
                })

    _atomic_write_jsonl(path, rows)
    return path


# ---------------------------------------------------------------------------
# 6. Summary Printing & CLI Entry Point
# ---------------------------------------------------------------------------
def _print_summary_tables(report: dict[str, Any]) -> None:
    suites = report["suites"]
    arms = report["arms"]
    print("\n" + "=" * 114, flush=True)
    print("TRACK I-10: ULTRA-HORIZON SCALING LAW (2k -> 4k -> 6k -> 8k) SUMMARY", flush=True)
    print("=" * 114, flush=True)

    for s in suites:
        print(f"\n--- Suite: {s} (n={report['n_test_per_suite'][s]}) ---", flush=True)
        print(
            f"{'Arm':<9} {'Horizon':>7} {'Acc':>14} {'vsStart (+W/-L, p)':>22} "
            f"{'vsPrev (+W/-L, p)':>22} {'Trunc':>6} {'FinPrec':>8} {'Cost/Start':>10}",
            flush=True,
        )
        print("-" * 114, flush=True)
        for arm in arms:
            tbl = report.get("horizon_tables", {}).get(arm, {}).get(s)
            if not tbl:
                continue
            for pt in tbl["points"]:
                vs_s = pt["vs_start"]
                vs_p = pt["vs_prev"]
                vs_p_str = (
                    f"+{vs_p['wins']:2d}/-{vs_p['losses']:<2d} (p={vs_p['p_value']:.4f})"
                    if vs_p is not None
                    else "        --            "
                )
                fp_str = f"{100 * pt['finished_precision']:6.1f}%" if pt["finished_precision"] is not None else "    n/a"
                print(
                    f"{arm:<9} {pt['budget']:>6d}t "
                    f"{pt['ok']:2d}/{pt['n']:2d} ({100 * pt['acc']:5.1f}%) "
                    f"+{vs_s['wins']:2d}/-{vs_s['losses']:<2d} (p={vs_s['p_value']:.4f})  "
                    f"{vs_p_str:>22} "
                    f"{pt['n_truncated']:>6d} "
                    f"{fp_str:>8} "
                    f"{pt['cost_vs_start']:9.2f}x",
                    flush=True,
                )

    h2h = report.get("head_to_head_coda_vs_base")
    if h2h:
        print("\n" + "-" * 114, flush=True)
        print("HEAD-TO-HEAD: Coda-PP-v1@8192 vs Base@8192", flush=True)
        print("-" * 114, flush=True)
        print(
            f"{'Suite':<18} {'Coda@8k':>14} {'Base@8k':>14} {'Union@8k':>14} {'Coda vs Base (+W/-L, p)':>26}",
            flush=True,
        )
        for key in list(suites) + ["combined_math_mmlu", "combined_all_3"]:
            entry = h2h.get(key)
            if not entry:
                continue
            b_keys = [k for k in entry.keys() if k.startswith("at_")]
            if not b_keys:
                continue
            final_k = sorted(b_keys, key=lambda x: int(x.split("_")[1]))[-1]
            e = entry[final_k]
            n_i = entry["n"]
            print(
                f"{key:<18} "
                f"{e['coda_ok']:3d}/{n_i:<3d}({100 * e['coda_acc']:5.1f}%) "
                f"{e['base_ok']:3d}/{n_i:<3d}({100 * e['base_acc']:5.1f}%) "
                f"{e['union_oracle_ok']:3d}/{n_i:<3d}({100 * e['union_oracle_acc']:5.1f}%) "
                f"+{e['wins']:2d}/-{e['losses']:<2d} ({e['delta_pp']:+5.1f}pp, p={e['mcnemar_p']:.4f})",
                flush=True,
            )

    casc = report.get("cascade_8192")
    if casc:
        print("\n" + "-" * 114, flush=True)
        print("ZERO-ORACLE CASCADE @ 8,192t (Coda@8192 -> Base@8192)", flush=True)
        print("-" * 114, flush=True)
        print(
            f"{'Suite':<18} {'Cascade@8k':>15} {'Coda@8k':>10} {'Base@8k':>10} {'Union@8k':>10} "
            f"{'FB':>5} {'vsCodaStart (+W/-L, p)':>24} {'Cost/Start':>10}",
            flush=True,
        )
        for key in list(suites) + ["combined_math_mmlu", "combined_all_3"]:
            e = casc.get(key)
            if not e:
                continue
            vs = e["vs_coda_start"]
            n_i = e["n"]
            print(
                f"{key:<18} "
                f"{e['ok']:3d}/{n_i:<3d} ({100 * e['acc']:5.1f}%) "
                f"{e['coda_ok']:3d}/{n_i:<3d}   "
                f"{e['base_ok']:3d}/{n_i:<3d}   "
                f"{e['union_oracle_ok']:3d}/{n_i:<3d}   "
                f"{e['n_fallback_to_base']:3d}  "
                f"+{vs['wins']:2d}/-{vs['losses']:<2d} (p={vs['p_value']:.5f})   "
                f"{e['cost_vs_coda_start']:9.2f}x",
                flush=True,
            )
    print("=" * 114, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track I-10: Ultra-Horizon Scaling Law (6k->8k math_l5 + mmlu_pro_stem, 4k->6k->8k aime_24_25)"
    )
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--arms", default="coda_t3,base_t1", help="Comma-separated arms from {coda_t3, base_t1}")
    ap.add_argument(
        "--suites",
        default="math_l5,mmlu_pro_stem,aime_24_25",
        help="Comma-separated suites from {math_l5, mmlu_pro_stem, aime_24_25}",
    )
    ap.add_argument("--n-math-l5", type=int, default=DEFAULT_N_TEST_PER_SUITE["math_l5"])
    ap.add_argument("--n-mmlu-pro-stem", type=int, default=DEFAULT_N_TEST_PER_SUITE["mmlu_pro_stem"])
    ap.add_argument("--n-aime", type=int, default=DEFAULT_N_TEST_PER_SUITE["aime_24_25"])
    ap.add_argument("--trunc-threshold-4k", type=int, default=4094)
    ap.add_argument("--trunc-threshold-6k", type=int, default=6142)
    ap.add_argument("--trunc-threshold-8k", type=int, default=8190)
    ap.add_argument("--extra-tokens", type=int, default=2048)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--spec-k", type=int, default=6)
    ap.add_argument(
        "--coda-static-cache-max-len",
        type=int,
        default=DEFAULT_CODA_STATIC_CACHE_MAX_LEN,
        help="For coda_t3, force use_cudagraph=False (LoopedDynamicCache) whenever len(prefix_ids)+extra_tokens exceeds this",
    )
    ap.add_argument(
        "--use-cudagraph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDAGraph acceleration when safe (auto-disabled for coda_t3 > 6800t, with OOM fallback)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from atomic per-item .ckpt.jsonl files")
    ap.add_argument("--cache-coda-math-l5", default=DEFAULT_CACHED_INPUTS["coda_t3"]["math_l5"])
    ap.add_argument("--cache-base-math-l5", default=DEFAULT_CACHED_INPUTS["base_t1"]["math_l5"])
    ap.add_argument("--cache-coda-mmlu-pro-stem", default=DEFAULT_CACHED_INPUTS["coda_t3"]["mmlu_pro_stem"])
    ap.add_argument("--cache-base-mmlu-pro-stem", default=DEFAULT_CACHED_INPUTS["base_t1"]["mmlu_pro_stem"])
    ap.add_argument("--cache-coda-aime", default=DEFAULT_CACHED_INPUTS["coda_t3"]["aime_24_25"])
    ap.add_argument("--cache-base-aime", default=DEFAULT_CACHED_INPUTS["base_t1"]["aime_24_25"])
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 0-GPU CPU end-to-end verification (< 20s)")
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
    for s in suites:
        if s not in VALID_SUITES:
            raise ValueError(f"Unknown suite '{s}'. Valid suites: {VALID_SUITES}")

    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    n_by_suite_cfg = {
        "math_l5": int(args.n_math_l5),
        "mmlu_pro_stem": int(args.n_mmlu_pro_stem),
        "aime_24_25": int(args.n_aime),
    }

    cache_paths: dict[str, dict[str, str]] = {
        "coda_t3": {
            "math_l5": args.cache_coda_math_l5,
            "mmlu_pro_stem": args.cache_coda_mmlu_pro_stem,
            "aime_24_25": args.cache_coda_aime,
        },
        "base_t1": {
            "math_l5": args.cache_base_math_l5,
            "mmlu_pro_stem": args.cache_base_mmlu_pro_stem,
            "aime_24_25": args.cache_base_aime,
        },
    }

    model: Any = None
    tok: Any = None
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok, _ = build_tiny_smoke_model_and_cache(seed=int(args.seed))
        extra_tokens_eff = min(int(args.extra_tokens), 8)
        spec_k_eff = min(int(args.spec_k), 4)
        use_cg_eff = False
        # Compact synthetic thresholds matching 2k -> 4k -> 6k -> 8k geometry
        stage_2k_eff = 12
        trunc_4k_eff = 20
        trunc_6k_eff = trunc_4k_eff + extra_tokens_eff      # 28
        trunc_8k_eff = trunc_6k_eff + extra_tokens_eff      # 36
        budget_6k_eff = trunc_6k_eff
        budget_8k_eff = trunc_8k_eff
        suite_items = {s: list(by_suite[s])[: min(3, n_by_suite_cfg[s], len(by_suite[s]))] for s in suites}

        smoke_cache_dir = out_base + "_smoke_caches"
        for arm in arms:
            for s in suites:
                sb = SUITE_START_BUDGET[s]
                th = trunc_6k_eff if sb == 6144 else trunc_4k_eff
                cache_paths[arm][s] = _build_tiny_smoke_cached_input(
                    smoke_cache_dir,
                    arm=arm,
                    suite=s,
                    items=suite_items[s],
                    start_budget=sb,
                    trunc_threshold_eff=th,
                    stage_2k_eff=stage_2k_eff,
                    stage_4k_eff=trunc_4k_eff,
                )
    else:
        extra_tokens_eff = int(args.extra_tokens)
        spec_k_eff = int(args.spec_k)
        use_cg_eff = bool(args.use_cudagraph)
        stage_2k_eff = 2046
        trunc_4k_eff = int(args.trunc_threshold_4k)
        trunc_6k_eff = int(args.trunc_threshold_6k)
        trunc_8k_eff = int(args.trunc_threshold_8k)
        budget_6k_eff = 6144
        budget_8k_eff = 8192
        suite_items = {s: list(by_suite[s])[: min(n_by_suite_cfg[s], len(by_suite[s]))] for s in suites}

    # 1. Verify ALL cached inputs BEFORE loading any GPU weights!
    cached_by_arm: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
    cached_summary: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
    total_initial_trunc = 0
    for arm in arms:
        for s in suites:
            sb = SUITE_START_BUDGET[s]
            th = trunc_6k_eff if sb == 6144 else trunc_4k_eff
            cbl = load_and_verify_cached_input(
                cache_paths[arm][s],
                suite_items[s],
                suite=s,
                start_budget=sb,
                trunc_threshold=th,
                trunc_threshold_2k=stage_2k_eff,
                trunc_threshold_4k=trunc_4k_eff,
                verify_regrade=True,
            )
            cached_by_arm[arm][s] = cbl
            total_initial_trunc += int(cbl["n_truncated"])
            cached_summary[arm][s] = {
                "cache_path": cbl["cache_path"],
                "start_budget": cbl["start_budget"],
                "trunc_threshold": cbl["trunc_threshold"],
                "n": cbl["n"],
                "ok": cbl["ok"],
                "acc": cbl["acc"],
                "n_truncated": cbl["n_truncated"],
                "n_finished": cbl["n_finished"],
                "finished_precision": cbl["finished_precision"],
                "regrade_mismatches": cbl["regrade_mismatches"],
                "exact_full_order_match": cbl["exact_full_order_match"],
            }

    report: dict[str, Any] = {
        "experiment": "Track_I10_Ultra_Horizon_8192",
        "tiny_smoke": bool(args.tiny_smoke),
        "base_model": "tiny_smoke_4L" if args.tiny_smoke else args.base_model,
        "loop_adapter": "tiny_smoke_pp" if args.tiny_smoke else (args.loop_adapter if "coda_t3" in arms else None),
        "arms": arms,
        "suites": suites,
        "n_test_per_suite": {s: len(its) for s, its in suite_items.items()},
        "trunc_threshold_4k": trunc_4k_eff,
        "trunc_threshold_6k": trunc_6k_eff,
        "trunc_threshold_8k": trunc_8k_eff,
        "extra_tokens": extra_tokens_eff,
        "num_passes": int(args.num_passes),
        "omega": float(args.omega),
        "spec_k": spec_k_eff,
        "use_cudagraph": use_cg_eff,
        "coda_static_cache_max_len": int(args.coda_static_cache_max_len),
        "total_initial_truncated_items": int(total_initial_trunc),
        "cached_inputs_verified": cached_summary,
        "stages": {a: {} for a in arms},
        "horizon_tables": {a: {} for a in arms},
        "head_to_head_coda_vs_base": None,
        "cascade_6144": None,
        "cascade_8192": None,
    }

    def _flush() -> None:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        _atomic_write_json(out_abs, report)

    # 2. Single model load (shared by both coda_t3 and base_t1!)
    if not args.tiny_smoke:
        print(f"[load] Loading base model ONCE (for_training=False): {args.base_model}", flush=True)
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
            model = LoopedQwen3(
                base_m,
                cfg=LoopConfig(num_passes=1, lora_rank=0, coda_lora_rank=0, coda_lora_layers=0),
            )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    preds_6144_by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {a: {} for a in arms}
    preds_8192_by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {a: {} for a in arms}

    # 3. Execute Selective Continuation Stages across arms x suites
    for arm in arms:
        for s in suites:
            cbl = cached_by_arm[arm][s]
            sb = SUITE_START_BUDGET[s]
            items_s = suite_items[s]
            ids_s = [str(it["id"]) for it in items_s]

            print(
                f"\n=== [ARM={arm} | SUITE={s} | start={sb}t] Cached: {cbl['ok']}/{cbl['n']} "
                f"({100 * cbl['acc']:.1f}%) | truncated={cbl['n_truncated']} "
                f"(wrong={cbl['n_trunc_wrong']}, ok={cbl['n_trunc_ok']}) | "
                f"finished={cbl['n_finished']} (prec={cbl['finished_precision']}) | "
                f"regrade_mismatches={cbl['regrade_mismatches']} ===",
                flush=True,
            )

            if sb == 4096:
                # Two-stage continuation (`aime_24_25`): Stage 1 (4k -> 6k), then Stage 2 (6k -> 8k)
                ckpt_6k = f"{out_base}_{arm}_{s}_6144.ckpt.jsonl"
                preds_6k_p = f"{out_base}_{arm}_{s}_6144_preds.jsonl"
                st1_res, rows_6k = run_continuation_stage(
                    model,
                    tok,
                    arm=arm,
                    suite=s,
                    items=items_s,
                    input_rows=cbl["aligned_rows"],
                    start_budget=4096,
                    target_budget=6144,
                    trunc_threshold=trunc_4k_eff,
                    next_trunc_threshold=trunc_6k_eff,
                    extra_tokens=extra_tokens_eff,
                    num_passes=int(args.num_passes),
                    omega=float(args.omega),
                    spec_k=spec_k_eff,
                    use_cudagraph=use_cg_eff,
                    coda_static_cache_max_len=int(args.coda_static_cache_max_len),
                    ckpt_jsonl=ckpt_6k,
                    preds_jsonl=preds_6k_p,
                    resume=bool(args.resume),
                )
                preds_6144_by_arm[arm][s] = rows_6k

                ckpt_8k = f"{out_base}_{arm}_{s}_8192.ckpt.jsonl"
                preds_8k_p = f"{out_base}_{arm}_{s}_8192_preds.jsonl"
                st2_res, rows_8k = run_continuation_stage(
                    model,
                    tok,
                    arm=arm,
                    suite=s,
                    items=items_s,
                    input_rows=rows_6k,
                    start_budget=6144,
                    target_budget=8192,
                    trunc_threshold=trunc_6k_eff,
                    next_trunc_threshold=trunc_8k_eff,
                    extra_tokens=extra_tokens_eff,
                    num_passes=int(args.num_passes),
                    omega=float(args.omega),
                    spec_k=spec_k_eff,
                    use_cudagraph=use_cg_eff,
                    coda_static_cache_max_len=int(args.coda_static_cache_max_len),
                    ckpt_jsonl=ckpt_8k,
                    preds_jsonl=preds_8k_p,
                    resume=bool(args.resume),
                )
                preds_8192_by_arm[arm][s] = rows_8k

                report["stages"][arm][s] = {
                    "stage_4096_to_6144": st1_res,
                    "stage_6144_to_8192": st2_res,
                }
                horizon_data = [
                    {
                        "budget": 4096,
                        "label": "4096",
                        "correct_vec": cbl["correct_vec_start"],
                        "tokens_vec": cbl["tokens_vec_start"],
                        "trunc_vec": cbl["trunc_vec_start"],
                    },
                    {
                        "budget": 6144,
                        "label": "6144",
                        "correct_vec": st1_res["correct_vec_target"],
                        "tokens_vec": st1_res["tokens_vec_target"],
                        "trunc_vec": st1_res["trunc_vec_target"],
                    },
                    {
                        "budget": 8192,
                        "label": "8192",
                        "correct_vec": st2_res["correct_vec_target"],
                        "tokens_vec": st2_res["tokens_vec_target"],
                        "trunc_vec": st2_res["trunc_vec_target"],
                    },
                ]
            else:
                # Single-stage continuation (`math_l5`, `mmlu_pro_stem`): 6k -> 8k
                preds_6144_by_arm[arm][s] = cbl["aligned_rows"]
                ckpt_8k = f"{out_base}_{arm}_{s}_8192.ckpt.jsonl"
                preds_8k_p = f"{out_base}_{arm}_{s}_8192_preds.jsonl"
                st2_res, rows_8k = run_continuation_stage(
                    model,
                    tok,
                    arm=arm,
                    suite=s,
                    items=items_s,
                    input_rows=cbl["aligned_rows"],
                    start_budget=6144,
                    target_budget=8192,
                    trunc_threshold=trunc_6k_eff,
                    next_trunc_threshold=trunc_8k_eff,
                    extra_tokens=extra_tokens_eff,
                    num_passes=int(args.num_passes),
                    omega=float(args.omega),
                    spec_k=spec_k_eff,
                    use_cudagraph=use_cg_eff,
                    coda_static_cache_max_len=int(args.coda_static_cache_max_len),
                    ckpt_jsonl=ckpt_8k,
                    preds_jsonl=preds_8k_p,
                    resume=bool(args.resume),
                )
                preds_8192_by_arm[arm][s] = rows_8k
                report["stages"][arm][s] = {
                    "stage_6144_to_8192": st2_res,
                }
                horizon_data = []
                if cbl["has_2048"]:
                    horizon_data.append({
                        "budget": 2048,
                        "label": "2048",
                        "correct_vec": cbl["correct_vec_2048"],
                        "tokens_vec": cbl["tokens_vec_2048"],
                        "trunc_vec": cbl["trunc_vec_2048"],
                    })
                if cbl["has_4096"]:
                    horizon_data.append({
                        "budget": 4096,
                        "label": "4096",
                        "correct_vec": cbl["correct_vec_4096"],
                        "tokens_vec": cbl["tokens_vec_4096"],
                        "trunc_vec": cbl["trunc_vec_4096"],
                    })
                horizon_data.extend([
                    {
                        "budget": 6144,
                        "label": "6144",
                        "correct_vec": cbl["correct_vec_start"],
                        "tokens_vec": cbl["tokens_vec_start"],
                        "trunc_vec": cbl["trunc_vec_start"],
                    },
                    {
                        "budget": 8192,
                        "label": "8192",
                        "correct_vec": st2_res["correct_vec_target"],
                        "tokens_vec": st2_res["tokens_vec_target"],
                        "trunc_vec": st2_res["trunc_vec_target"],
                    },
                ])

            report["horizon_tables"][arm][s] = build_horizon_scaling_table(
                arm=arm,
                suite=s,
                ids=ids_s,
                horizon_data=horizon_data,
            )
            _flush()

    # 4. Head-to-Head (`Coda` vs `Base`) + Zero-Oracle `Coda -> Base` Cascade at 6,144t and 8,192t
    if "coda_t3" in arms and "base_t1" in arms:
        h2h: dict[str, Any] = {}
        casc_6k: dict[str, Any] = {}
        casc_8k: dict[str, Any] = {}

        for s in suites:
            ids_s = [str(it["id"]) for it in suite_items[s]]
            c_tbl = report["horizon_tables"]["coda_t3"][s]
            b_tbl = report["horizon_tables"]["base_t1"][s]
            h2h[s] = build_head_to_head_ultra(b_tbl, c_tbl, ids=ids_s, label=s)

            start_b = int(c_tbl["start_budget"])
            c_start_pt = c_tbl["by_budget"][str(start_b)]
            b_start_pt = b_tbl["by_budget"][str(start_b)]

            casc_6k[s] = evaluate_ultra_cascade_suite(
                suite=s,
                items=suite_items[s],
                coda_rows=preds_6144_by_arm["coda_t3"][s],
                base_rows=preds_6144_by_arm["base_t1"][s],
                budget_tokens=budget_6k_eff,
                route_trunc_threshold=trunc_6k_eff,
                coda_start_correct_vec=c_start_pt["correct_vec"],
                base_start_correct_vec=b_start_pt["correct_vec"],
                coda_start_total_tokens=c_start_pt["total_tokens"],
                base_start_total_tokens=b_start_pt["total_tokens"],
                start_budget=start_b,
                label="cascade_6144",
            )
            casc_8k[s] = evaluate_ultra_cascade_suite(
                suite=s,
                items=suite_items[s],
                coda_rows=preds_8192_by_arm["coda_t3"][s],
                base_rows=preds_8192_by_arm["base_t1"][s],
                budget_tokens=budget_8k_eff,
                route_trunc_threshold=trunc_8k_eff,
                coda_start_correct_vec=c_start_pt["correct_vec"],
                base_start_correct_vec=b_start_pt["correct_vec"],
                coda_start_total_tokens=c_start_pt["total_tokens"],
                base_start_total_tokens=b_start_pt["total_tokens"],
                start_budget=start_b,
                label="cascade_8192",
            )

        if "math_l5" in suites and "mmlu_pro_stem" in suites:
            mm_suites = ["math_l5", "mmlu_pro_stem"]
            mm_budgets = [
                b for b in (2048, 4096, 6144, 8192)
                if all(str(b) in report["horizon_tables"]["coda_t3"][s]["by_budget"] for s in mm_suites)
            ]
            h2h["combined_math_mmlu"] = build_pooled_head_to_head_ultra(
                report["horizon_tables"]["base_t1"],
                report["horizon_tables"]["coda_t3"],
                mm_suites,
                budgets=mm_budgets,
                label="combined_math_mmlu",
            )
            casc_6k["combined_math_mmlu"] = pool_ultra_cascade_reports(
                casc_6k, mm_suites, label="cascade_6144_math_mmlu"
            )
            casc_8k["combined_math_mmlu"] = pool_ultra_cascade_reports(
                casc_8k, mm_suites, label="cascade_8192_math_mmlu"
            )

        if len(suites) == 3 and set(suites) == set(VALID_SUITES):
            all_budgets = [
                b for b in (4096, 6144, 8192)
                if all(str(b) in report["horizon_tables"]["coda_t3"][s]["by_budget"] for s in suites)
            ]
            h2h["combined_all_3"] = build_pooled_head_to_head_ultra(
                report["horizon_tables"]["base_t1"],
                report["horizon_tables"]["coda_t3"],
                suites,
                budgets=all_budgets,
                label="combined_all_3",
            )
            casc_6k["combined_all_3"] = pool_ultra_cascade_reports(
                casc_6k, suites, label="cascade_6144_all_3"
            )
            casc_8k["combined_all_3"] = pool_ultra_cascade_reports(
                casc_8k, suites, label="cascade_8192_all_3"
            )

        report["head_to_head_coda_vs_base"] = h2h
        report["cascade_6144"] = casc_6k
        report["cascade_8192"] = casc_8k

    _flush()
    _print_summary_tables(report)
    print(f"\n[Track I-10] Saved report -> {out_abs}", flush=True)


if __name__ == "__main__":
    main()
