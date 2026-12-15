"""Track I-5: `6,144t` Landing + `Coda -> Base` Complementarity Cascade on Sealed Lockbox V2.

Builds a clean, zero-waste evaluator that:
  1. Loads the EXACT cached `4,096t` prediction JSONLs from Track I-3 (strict `50/50` exact ID
     alignment & `0` regrade mismatch verification!) across BOTH arms (`coda_t3`, `base_t1`) and
     BOTH unsaturated Lockbox V2 suites (`math_l5`, `mmlu_pro_stem`).
  2. Continues ONLY items with `n_tokens >= 4096` (`50` items total across all 4 files:
     `13, 10, 14, 13`) for up to `--extra-tokens 2048` more tokens (reaching `6,144t` total budget),
     skipping ALL `150` already-finished items at ZERO GPU cost!
     - Reuses exact unprompted mid-thought prefill/stitching + single-load dual-arm execution from
       Track I-3 (`eval_selective_continuation_4096.py`).
     - Critical VRAM safety on 8 GB RTX 4070 (`< 6.0 GiB` ceiling): guards CUDA-Graph
       `LoopedStaticCache` execution with `try ... except torch.cuda.OutOfMemoryError` fallback to
       `use_cudagraph=False` (`LoopedDynamicCache`), runs explicit
       `gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()` after EVERY item, and logs
       both `peak_vram_mb` and `post_gc_vram_mb` per item.
     - Atomic per-item `.ckpt.jsonl` checkpoint/resume (`--resume`) + final 50-item
       `*_6144_preds.jsonl` outputs.
  3. Evaluates the zero-oracle, 100% deployable **`Coda -> Base` Complementarity Cascade** at BOTH
     `4,096t` AND `6,144t`, plus the **Hybrid Cascade**
     (`Coda@2048 -> Coda@4096 -> Coda@6144 -> Base@4096/6144` fallback):
     - Rule: Run `Coda-PP-v1` first (`91.9%` finished precision). Keep `Coda`'s answer on EVERY
       item where `Coda` finishes (`n_tokens < budget`) OR emits a valid non-empty extracted final
       answer (`\boxed{...}` / explicit math answer / explicit choice letter). ONLY on items where
       `Coda` STILL truncates (`n_tokens >= budget` AND no valid extracted final answer), fall back
       to `Base T=1`.
     - Reports exact end-to-end token cost multiplier (`cost_vs_coda2048`), exact `+W/-L` &
       two-sided McNemar `p`-values vs `Coda@2048`, `Base@2048`, `Coda@budget`, and `Base@budget`,
       plus the `Union Oracle` ceiling.

Usage:
  # 0-GPU CPU smoke verification (< 15s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_cascade_6144.py \
      --tiny-smoke --out /tmp/cascade_6144_smoke.json

  # 0-GPU offline 4,096t cascade analysis on real Track I-3 JSONLs (< 5s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_cascade_6144.py \
      --offline-4096-only --out results/intelligence/cascade_4096_offline_n50.json

  # Full RTX 4070 8 GB Track I-5 evaluation (50 truncated items across 4 files, resumable):
  /home/rdcdt/vllm-venv/bin/python -u eval_cascade_6144.py \
      --arms coda_t3,base_t1 --suites math_l5,mmlu_pro_stem --n-test 50 \
      --trunc-threshold 4096 --extra-tokens 2048 --num-passes 3 --omega 0.15 --spec-k 6 \
      --resume --out results/intelligence/cascade_6144_n50.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Callable

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")

from adaptive_reverse_inference import generate_self_speculative
from eval.datasets import _extract_boxed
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
    mcnemar_exact_two_sided,
)
from eval_wm_adaptive_search_2048 import normalize_math_answer
from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from train_native_rlvr import is_degenerate
from win_nommap_loader import windows_nommap_safetensors


DEFAULT_OUT_JSON = os.path.join("results", "intelligence", "cascade_6144_n50.json")

DEFAULT_CACHED_4096_BASELINES: dict[str, dict[str, str]] = {
    "coda_t3": {
        "math_l5": os.path.join(
            "results", "intelligence", "selective_continuation_4096_n50_coda_t3_math_l5_4096_preds.jsonl"
        ),
        "mmlu_pro_stem": os.path.join(
            "results", "intelligence", "selective_continuation_4096_n50_coda_t3_mmlu_pro_stem_4096_preds.jsonl"
        ),
    },
    "base_t1": {
        "math_l5": os.path.join(
            "results", "intelligence", "selective_continuation_4096_n50_base_t1_math_l5_4096_preds.jsonl"
        ),
        "mmlu_pro_stem": os.path.join(
            "results", "intelligence", "selective_continuation_4096_n50_base_t1_mmlu_pro_stem_4096_preds.jsonl"
        ),
    },
}


# ---------------------------------------------------------------------------
# 1. Cached 4,096t Baseline Loading, Alignment & Re-Grade Verification
# ---------------------------------------------------------------------------
def is_truncated_4096_row(row: dict[str, Any], trunc_threshold: int = 4096) -> bool:
    """Return True iff the cached `4,096t` row reached/exceeded `trunc_threshold` tokens."""
    return int(row.get("n_tokens", 0)) >= int(trunc_threshold)


def load_and_verify_cached_4096_baseline(
    jsonl_path: str,
    test_items: list[dict[str, Any]],
    *,
    suite: str,
    trunc_threshold: int = 4096,
    verify_regrade: bool = True,
) -> dict[str, Any]:
    """Load a cached Track I-3 `4,096t` predictions JSONL, enforce exact ID alignment & 0 regrade mismatches."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Cached 4,096t baseline not found for suite='{suite}': {jsonl_path}")

    rows: list[dict[str, Any]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))

    by_id: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rows):
        rid = str(r.get("id", ""))
        if not rid:
            raise ValueError(f"Cached 4,096t row {idx} missing 'id' in {jsonl_path}")
        if rid in by_id:
            raise ValueError(f"Duplicate item id '{rid}' in cached 4,096t baseline: {jsonl_path}")
        suite_val = r.get("suite")
        if suite_val is not None and str(suite_val) != str(suite):
            raise ValueError(
                f"Cached 4,096t row '{rid}' has suite='{suite_val}', expected '{suite}' in {jsonl_path}"
            )
        by_id[rid] = r

    expected_ids = [str(it["id"]) for it in test_items]
    missing = [eid for eid in expected_ids if eid not in by_id]
    if missing:
        raise ValueError(
            f"Cached 4,096t baseline ({jsonl_path}) missing {len(missing)}/{len(expected_ids)} "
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
    correct_vec_2048: list[int] = []
    correct_vec_4096: list[int] = []
    tok_lens_2048: list[int] = []
    tok_lens_4096: list[int] = []
    n_truncated_4096 = 0
    n_trunc_ok_4096 = 0
    n_finished_4096 = 0
    n_finished_ok_4096 = 0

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

        nt_4096 = int(r.get("n_tokens", 0))
        nt_2048 = int(r.get("orig_tokens", nt_4096))
        ok_2048 = bool(r.get("orig_correct", cached_ok))
        is_trunc = is_truncated_4096_row(r, trunc_threshold=trunc_threshold)

        correct_vec_2048.append(1 if ok_2048 else 0)
        correct_vec_4096.append(1 if cached_ok else 0)
        tok_lens_2048.append(nt_2048)
        tok_lens_4096.append(nt_4096)

        if is_trunc:
            n_truncated_4096 += 1
            n_trunc_ok_4096 += int(cached_ok)
        else:
            n_finished_4096 += 1
            n_finished_ok_4096 += int(cached_ok)

    if verify_regrade and regrade_mismatches:
        raise ValueError(
            f"Re-grade mismatch on {len(regrade_mismatches)}/{len(aligned_rows)} cached 4,096t rows "
            f"for suite='{suite}' ({jsonl_path}): first={regrade_mismatches[0]}"
        )

    n = max(1, len(aligned_rows))
    ok_2048_tot = int(sum(correct_vec_2048))
    ok_4096_tot = int(sum(correct_vec_4096))
    tot_tok_2048 = int(sum(tok_lens_2048))
    tot_tok_4096 = int(sum(tok_lens_4096))
    fin_prec = round(n_finished_ok_4096 / n_finished_4096, 4) if n_finished_4096 > 0 else None

    return {
        "suite": str(suite),
        "cache_path": jsonl_path,
        "n": len(aligned_rows),
        "ok_2048": ok_2048_tot,
        "acc_2048": round(ok_2048_tot / n, 4),
        "ok_4096": ok_4096_tot,
        "acc_4096": round(ok_4096_tot / n, 4),
        "trunc_threshold": int(trunc_threshold),
        "n_truncated_4096": int(n_truncated_4096),
        "n_trunc_ok_4096": int(n_trunc_ok_4096),
        "n_trunc_wrong_4096": int(n_truncated_4096 - n_trunc_ok_4096),
        "n_finished_4096": int(n_finished_4096),
        "n_finished_ok_4096": int(n_finished_ok_4096),
        "finished_precision_4096": fin_prec,
        "total_tokens_2048": tot_tok_2048,
        "avg_tokens_2048": round(tot_tok_2048 / n, 1),
        "total_tokens_4096": tot_tok_4096,
        "avg_tokens_4096": round(tot_tok_4096 / n, 1),
        "regrade_mismatches": len(regrade_mismatches),
        "exact_prefix_order_match": bool(order_exact_prefix),
        "exact_full_order_match": bool(order_exact_full),
        "correct_vec_2048": correct_vec_2048,
        "correct_vec_4096": correct_vec_4096,
        "aligned_rows": aligned_rows,
    }


# ---------------------------------------------------------------------------
# 2. Zero-Oracle Final-Answer Extraction & `Coda -> Base` Cascade Routing
# ---------------------------------------------------------------------------
_MATH_EXPLICIT_MARKER_RE = re.compile(
    r"(?:=>\s*ANS:|final\s+answer(?:\s+is)?\s*[:=])\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_valid_final_answer(
    raw_text: str | None,
    suite: str,
    item: dict[str, Any] | None = None,
) -> str:
    """Zero-oracle extractor returning a non-empty canonical final answer ONLY when explicitly emitted.

    Crucially avoids blind last-line / bare-letter prose fallbacks so mid-thought truncated traces
    without an explicit final answer (`\\boxed{...}`, `=> ANS:`, `Final Answer: X`) return `""` and
    cleanly trigger `Base` fallback in the `Coda -> Base` cascade.
    """
    text = str(raw_text or "")
    if not text.strip() or is_degenerate(text):
        return ""

    if suite == "math_l5":
        boxed = _extract_boxed(text)
        if boxed is not None:
            return normalize_math_answer(boxed)
        matches = list(_MATH_EXPLICIT_MARKER_RE.finditer(text))
        if matches:
            cand = matches[-1].group(1).strip()
            cand = re.split(r"(?:✅|✔|—|--|\.$)", cand)[0].strip()
            norm = normalize_math_answer(cand)
            # Reject pure-alphabetical prose clauses (e.g. "unique due to additional constraints")
            if norm and len(norm) <= 48 and not re.fullmatch(r"[a-zA-Z]+", norm):
                return norm
        return ""

    if suite == "mmlu_pro_stem":
        valid = str((item or {}).get("valid", "ABCDEFGHIJ")).upper()
        pattern = "[" + valid + "]"
        boxed = _extract_boxed(text)
        if boxed is not None:
            b_clean = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^}]*)\}", r"\1", boxed)
            b_clean = b_clean.strip().strip("().$ ")
            if len(b_clean) == 1 and b_clean.upper() in valid:
                return b_clean.upper()
            m_b = re.match(r"^\(?(" + pattern + r")\)?(?:[\.\)\s:]|$)", b_clean, re.IGNORECASE)
            if m_b:
                return m_b.group(1).upper()
        norm = text.replace("**", "").replace("__", "")
        norm = re.sub(r"[\u2705\u2713\u2714\u2728\U0001f3af\U0001f525]", "", norm)
        phrase = re.compile(
            r"(?:final\s+answer|answer\s+choice|correct\s+answer|best\s+answer|the\s+answer)"
            r"\s*(?:is|:|=)?\s*(?:\n+\s*)?\(?(" + pattern + r")\)?(?![a-z])",
            re.IGNORECASE,
        )
        matches = phrase.findall(norm)
        if matches:
            return matches[-1].upper()
        return ""

    if suite == "aime_24_25":
        def _parse_aime_int_0_999(raw_val: str) -> str:
            s_clean = str(raw_val or "").strip()
            s_clean = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\{([^}]*)\}", r"\1", s_clean)
            s_clean = s_clean.replace("$", "").replace(",", "").replace(" ", "")
            m = re.fullmatch(r"0*(\d{1,3})(?:\.0+)?", s_clean)
            if m:
                v = int(m.group(1))
                if 0 <= v <= 999:
                    return str(v)
            m_eq = re.fullmatch(r"[a-zA-Z_\\][a-zA-Z0-9_\\]*=0*(\d{1,3})(?:\.0+)?", s_clean)
            if m_eq:
                v = int(m_eq.group(1))
                if 0 <= v <= 999:
                    return str(v)
            return ""

        boxed = _extract_boxed(text)
        if boxed is not None:
            parsed = _parse_aime_int_0_999(boxed)
            if parsed:
                return parsed
        m_ans = re.findall(
            r"(?:final\s+answer(?:\s+is)?|=>\s*ANS:)\s*[:=]?\s*\$?0*(\d{1,3})\$?(?![\d.])",
            text,
            re.IGNORECASE,
        )
        if m_ans:
            v = int(m_ans[-1])
            if 0 <= v <= 999:
                return str(v)
        return ""

    # Generic fallback for other math/numeric suites (Olympiad physics, etc.)
    boxed = _extract_boxed(text)
    if boxed is not None:
        return normalize_math_answer(boxed)
    return ""


def route_coda_to_base_item(
    *,
    coda_row: dict[str, Any],
    base_row: dict[str, Any],
    suite: str,
    item: dict[str, Any] | None,
    budget_tokens: int,
) -> dict[str, Any]:
    """Apply the 100% deployable, zero-oracle `Coda -> Base` cascade rule to a single paired item.

    Rule:
      1. If `Coda` finished (`coda_tokens < budget_tokens`): keep `Coda`, pay `0` Base tokens.
      2. Else if `Coda` emitted a valid non-empty extracted final answer: keep `Coda`, pay `0` Base tokens.
      3. Else (`Coda` truncated AND emitted no valid final answer): fall back to `Base`, paying
         `coda_tokens + base_tokens`.
    """
    rid = str(coda_row["id"])
    if str(base_row["id"]) != rid:
        raise ValueError(f"Cascade item ID mismatch: coda={rid} vs base={base_row['id']}")

    coda_tok = int(coda_row["n_tokens"])
    base_tok = int(base_row["n_tokens"])
    coda_ok = bool(coda_row["correct"])
    base_ok = bool(base_row["correct"])
    coda_trunc = bool(coda_tok >= int(budget_tokens))
    coda_extracted = extract_valid_final_answer(coda_row.get("response", ""), suite, item)

    if not coda_trunc:
        source = "coda_finished"
        used_fallback = False
        chosen_ok = coda_ok
        chosen_ak = str(coda_row.get("ans_key", ""))
        base_tok_paid = 0
        total_tok = coda_tok
    elif coda_extracted:
        source = "coda_trunc_valid_ans"
        used_fallback = False
        chosen_ok = coda_ok
        chosen_ak = str(coda_row.get("ans_key", "") or coda_extracted)
        base_tok_paid = 0
        total_tok = coda_tok
    else:
        source = "base_fallback"
        used_fallback = True
        chosen_ok = base_ok
        chosen_ak = str(base_row.get("ans_key", ""))
        base_tok_paid = base_tok
        total_tok = coda_tok + base_tok

    return {
        "id": rid,
        "suite": suite,
        "source": source,
        "used_fallback": used_fallback,
        "coda_truncated": coda_trunc,
        "coda_extracted_ans": coda_extracted,
        "coda_tokens": coda_tok,
        "base_tokens": base_tok,
        "base_tokens_paid": base_tok_paid,
        "total_tokens": total_tok,
        "coda_correct": coda_ok,
        "base_correct": base_ok,
        "cascade_correct": chosen_ok,
        "union_oracle_correct": bool(coda_ok or base_ok),
        "ans_key": chosen_ak,
    }


def _pack_mcnemar(
    before_vec: list[int],
    after_vec: list[int],
    ids: list[str] | None = None,
) -> dict[str, Any]:
    mc = mcnemar_exact_two_sided(before_vec, after_vec)
    out = dict(mc)
    if ids is not None:
        out["win_ids"] = [rid for rid, b, a in zip(ids, before_vec, after_vec) if b == 0 and a == 1]
        out["loss_ids"] = [rid for rid, b, a in zip(ids, before_vec, after_vec) if b == 1 and a == 0]
    return out


def evaluate_coda_to_base_cascade(
    *,
    suite: str,
    items: list[dict[str, Any]],
    coda_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    budget_tokens: int,
    label: str,
    coda_2048_correct_vec: list[int] | None = None,
    base_2048_correct_vec: list[int] | None = None,
    coda_2048_total_tokens: int | None = None,
    base_2048_total_tokens: int | None = None,
    coda_4096_correct_vec: list[int] | None = None,
    coda_4096_total_tokens: int | None = None,
    stage_2048_threshold: int = 2048,
    stage_4096_threshold: int = 4096,
) -> dict[str, Any]:
    """Evaluate zero-oracle `Coda -> Base` cascade (or Hybrid multi-stage cascade) on one suite."""
    if not (len(items) == len(coda_rows) == len(base_rows)):
        raise ValueError(
            f"Length mismatch for {label}/{suite}: items={len(items)}, coda={len(coda_rows)}, base={len(base_rows)}"
        )

    ids: list[str] = []
    coda_vec: list[int] = []
    base_vec: list[int] = []
    cascade_vec: list[int] = []
    union_vec: list[int] = []
    c2048_vec_inferred: list[int] = []
    b2048_vec_inferred: list[int] = []
    c2048_tok_inferred = 0
    b2048_tok_inferred = 0

    tot_coda_tok = 0
    tot_base_fb_tok = 0
    tot_casc_tok = 0

    n_coda_fin = 0
    n_coda_trunc_valid = 0
    n_fallback = 0

    # Hybrid stage-exit breakdown (exact when sequential 2048 -> 4096 -> 6144 continuation is used)
    n_stopped_2048 = 0
    n_stopped_4096 = 0
    n_stopped_6144_fin = 0
    n_stopped_6144_valid = 0

    per_item: list[dict[str, Any]] = []
    for it, crow, brow in zip(items, coda_rows, base_rows):
        rid = str(it["id"])
        if str(crow["id"]) != rid or str(brow["id"]) != rid:
            raise ValueError(
                f"ID alignment error in {label}/{suite}: item={rid}, coda={crow['id']}, base={brow['id']}"
            )
        r = route_coda_to_base_item(
            coda_row=crow,
            base_row=brow,
            suite=suite,
            item=it,
            budget_tokens=int(budget_tokens),
        )
        per_item.append(r)
        ids.append(rid)
        coda_vec.append(1 if r["coda_correct"] else 0)
        base_vec.append(1 if r["base_correct"] else 0)
        cascade_vec.append(1 if r["cascade_correct"] else 0)
        union_vec.append(1 if r["union_oracle_correct"] else 0)

        c2048_ok = bool(crow.get("correct_2048", crow.get("orig_correct", crow["correct"])))
        b2048_ok = bool(brow.get("correct_2048", brow.get("orig_correct", brow["correct"])))
        c2048_tok = int(crow.get("tokens_2048", crow.get("orig_tokens", crow["n_tokens"])))
        b2048_tok = int(brow.get("tokens_2048", brow.get("orig_tokens", brow["n_tokens"])))
        c2048_vec_inferred.append(1 if c2048_ok else 0)
        b2048_vec_inferred.append(1 if b2048_ok else 0)
        c2048_tok_inferred += c2048_tok
        b2048_tok_inferred += b2048_tok

        tot_coda_tok += int(r["coda_tokens"])
        tot_base_fb_tok += int(r["base_tokens_paid"])
        tot_casc_tok += int(r["total_tokens"])

        if r["source"] == "coda_finished":
            n_coda_fin += 1
            if r["coda_tokens"] < int(stage_2048_threshold):
                n_stopped_2048 += 1
            elif r["coda_tokens"] < int(stage_4096_threshold):
                n_stopped_4096 += 1
            else:
                n_stopped_6144_fin += 1
        elif r["source"] == "coda_trunc_valid_ans":
            n_coda_trunc_valid += 1
            n_stopped_6144_valid += 1
        else:
            n_fallback += 1

    c2048_vec = list(coda_2048_correct_vec) if coda_2048_correct_vec is not None else c2048_vec_inferred
    b2048_vec = list(base_2048_correct_vec) if base_2048_correct_vec is not None else b2048_vec_inferred
    c2048_tot = int(coda_2048_total_tokens) if coda_2048_total_tokens is not None else int(c2048_tok_inferred)
    b2048_tot = int(base_2048_total_tokens) if base_2048_total_tokens is not None else int(b2048_tok_inferred)

    n = len(per_item)
    n_safe = max(1, n)
    ok = int(sum(cascade_vec))
    coda_ok = int(sum(coda_vec))
    base_ok = int(sum(base_vec))
    union_ok = int(sum(union_vec))

    oracle_headroom = union_ok - coda_ok
    comp_gain = ok - coda_ok
    oracle_capture = round(comp_gain / oracle_headroom, 4) if oracle_headroom > 0 else None

    vs_coda_2048 = _pack_mcnemar(c2048_vec, cascade_vec, ids)
    vs_base_2048 = _pack_mcnemar(b2048_vec, cascade_vec, ids)
    vs_coda_self = _pack_mcnemar(coda_vec, cascade_vec, ids)
    vs_base_self = _pack_mcnemar(base_vec, cascade_vec, ids)
    vs_coda_4096 = (
        _pack_mcnemar(list(coda_4096_correct_vec), cascade_vec, ids)
        if coda_4096_correct_vec is not None
        else None
    )

    out: dict[str, Any] = {
        "label": label,
        "suite": suite,
        "budget_tokens": int(budget_tokens),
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
        "oracle_capture_rate": oracle_capture,
        "n_coda_finished": int(n_coda_fin),
        "n_coda_trunc_valid_ans": int(n_coda_trunc_valid),
        "n_fallback_to_base": int(n_fallback),
        "fallback_rate": round(n_fallback / n_safe, 4),
        "stage_exit_counts": {
            "stopped_lt_2048": int(n_stopped_2048),
            "stopped_2048_to_4096": int(n_stopped_4096),
            "stopped_4096_to_6144_fin": int(n_stopped_6144_fin),
            "stopped_trunc_valid_ans": int(n_stopped_6144_valid),
            "fallback_to_base": int(n_fallback),
        },
        "total_coda_tokens": int(tot_coda_tok),
        "total_base_fallback_tokens": int(tot_base_fb_tok),
        "total_cascade_tokens": int(tot_casc_tok),
        "avg_cascade_tokens": round(tot_casc_tok / n_safe, 1),
        "total_coda_2048_tokens": int(c2048_tot),
        "total_base_2048_tokens": int(b2048_tot),
        "cost_vs_coda2048": round(tot_casc_tok / max(1, c2048_tot), 4),
        "cost_vs_base2048": round(tot_casc_tok / max(1, b2048_tot), 4),
        "cost_vs_coda_at_budget": round(tot_casc_tok / max(1, tot_coda_tok), 4),
        "cost_vs_coda4096": (
            round(tot_casc_tok / max(1, int(coda_4096_total_tokens)), 4)
            if coda_4096_total_tokens is not None
            else None
        ),
        "vs_coda_2048": vs_coda_2048,
        "vs_base_2048": vs_base_2048,
        "vs_coda_self": vs_coda_self,
        "vs_base_self": vs_base_self,
        "vs_coda_4096": vs_coda_4096,
        "correct_vec": cascade_vec,
        "coda_correct_vec": coda_vec,
        "base_correct_vec": base_vec,
        "union_oracle_correct_vec": union_vec,
        "coda_2048_correct_vec": c2048_vec,
        "base_2048_correct_vec": b2048_vec,
        "coda_4096_correct_vec": list(coda_4096_correct_vec) if coda_4096_correct_vec is not None else None,
        "total_coda_4096_tokens": int(coda_4096_total_tokens) if coda_4096_total_tokens is not None else None,
        "per_item": per_item,
    }
    return out


def pool_cascade_reports(
    per_suite: dict[str, dict[str, Any]],
    suites: list[str],
    *,
    label: str,
) -> dict[str, Any]:
    """Pool exact `Coda -> Base` cascade metrics, McNemar tests, and token costs across suites."""
    cascade_vec: list[int] = []
    coda_vec: list[int] = []
    base_vec: list[int] = []
    union_vec: list[int] = []
    c2048_vec: list[int] = []
    b2048_vec: list[int] = []
    c4096_vec: list[int] = []
    has_c4096 = True

    tot_coda_tok = 0
    tot_base_fb_tok = 0
    tot_casc_tok = 0
    tot_c2048_tok = 0
    tot_b2048_tok = 0
    tot_c4096_tok = 0

    n_coda_fin = 0
    n_coda_trunc_valid = 0
    n_fallback = 0
    stage_sums = {
        "stopped_lt_2048": 0,
        "stopped_2048_to_4096": 0,
        "stopped_4096_to_6144_fin": 0,
        "stopped_trunc_valid_ans": 0,
        "fallback_to_base": 0,
    }
    budget_tokens = 0

    for s in suites:
        r = per_suite[s]
        budget_tokens = int(r["budget_tokens"])
        cascade_vec.extend(r["correct_vec"])
        coda_vec.extend(r["coda_correct_vec"])
        base_vec.extend(r["base_correct_vec"])
        union_vec.extend(r["union_oracle_correct_vec"])
        c2048_vec.extend(r["coda_2048_correct_vec"])
        b2048_vec.extend(r["base_2048_correct_vec"])
        if r.get("coda_4096_correct_vec") is not None and r.get("total_coda_4096_tokens") is not None:
            c4096_vec.extend(r["coda_4096_correct_vec"])
            tot_c4096_tok += int(r["total_coda_4096_tokens"])
        else:
            has_c4096 = False

        tot_coda_tok += int(r["total_coda_tokens"])
        tot_base_fb_tok += int(r["total_base_fallback_tokens"])
        tot_casc_tok += int(r["total_cascade_tokens"])
        tot_c2048_tok += int(r["total_coda_2048_tokens"])
        tot_b2048_tok += int(r["total_base_2048_tokens"])
        n_coda_fin += int(r["n_coda_finished"])
        n_coda_trunc_valid += int(r["n_coda_trunc_valid_ans"])
        n_fallback += int(r["n_fallback_to_base"])
        for k in stage_sums:
            stage_sums[k] += int(r["stage_exit_counts"][k])

    n = len(cascade_vec)
    n_safe = max(1, n)
    ok = int(sum(cascade_vec))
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
        "stage_exit_counts": stage_sums,
        "total_coda_tokens": int(tot_coda_tok),
        "total_base_fallback_tokens": int(tot_base_fb_tok),
        "total_cascade_tokens": int(tot_casc_tok),
        "avg_cascade_tokens": round(tot_casc_tok / n_safe, 1),
        "total_coda_2048_tokens": int(tot_c2048_tok),
        "total_base_2048_tokens": int(tot_b2048_tok),
        "cost_vs_coda2048": round(tot_casc_tok / max(1, tot_c2048_tok), 4),
        "cost_vs_base2048": round(tot_casc_tok / max(1, tot_b2048_tok), 4),
        "cost_vs_coda_at_budget": round(tot_casc_tok / max(1, tot_coda_tok), 4),
        "cost_vs_coda4096": round(tot_casc_tok / max(1, tot_c4096_tok), 4) if has_c4096 else None,
        "vs_coda_2048": _pack_mcnemar(c2048_vec, cascade_vec),
        "vs_base_2048": _pack_mcnemar(b2048_vec, cascade_vec),
        "vs_coda_self": _pack_mcnemar(coda_vec, cascade_vec),
        "vs_base_self": _pack_mcnemar(base_vec, cascade_vec),
        "vs_coda_4096": _pack_mcnemar(c4096_vec, cascade_vec) if has_c4096 else None,
    }


def evaluate_offline_4096_cascade(
    suites: list[str],
    suite_items: dict[str, list[dict[str, Any]]],
    cached_4096_by_arm: dict[str, dict[str, dict[str, Any]]],
    *,
    budget_tokens: int = 4096,
    stage_2048_threshold: int = 2048,
) -> dict[str, Any]:
    """Evaluate zero-oracle `Coda@4096 -> Base@4096` cascade purely from verified Track I-3 JSONLs."""
    out: dict[str, Any] = {}
    for s in suites:
        cbl = cached_4096_by_arm["coda_t3"][s]
        bbl = cached_4096_by_arm["base_t1"][s]
        out[s] = evaluate_coda_to_base_cascade(
            suite=s,
            items=suite_items[s],
            coda_rows=cbl["aligned_rows"],
            base_rows=bbl["aligned_rows"],
            budget_tokens=int(budget_tokens),
            label="cascade_4096",
            coda_2048_correct_vec=cbl["correct_vec_2048"],
            base_2048_correct_vec=bbl["correct_vec_2048"],
            coda_2048_total_tokens=cbl["total_tokens_2048"],
            base_2048_total_tokens=bbl["total_tokens_2048"],
            coda_4096_correct_vec=cbl["correct_vec_4096"],
            coda_4096_total_tokens=cbl["total_tokens_4096"],
            stage_2048_threshold=stage_2048_threshold,
            stage_4096_threshold=budget_tokens,
        )
    if len(suites) > 1:
        out["combined"] = pool_cascade_reports(out, suites, label="cascade_4096")
    return out


# ---------------------------------------------------------------------------
# 3. Pure Metric Aggregation for 4,096t -> 6,144t Continuation + Head-to-Head
# ---------------------------------------------------------------------------
def compute_arm_suite_6144_metrics(
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    per_item_records: list[dict[str, Any]],
    trunc_threshold: int,
    extra_tokens_cap: int,
    regrade_mismatches_4096: int = 0,
    wall_s: float = 0.0,
    peak_vram_mb: float = 0.0,
    max_post_gc_vram_mb: float = 0.0,
    cache_path: str | None = None,
    ckpt_jsonl: str | None = None,
    preds_6144_jsonl: str | None = None,
) -> dict[str, Any]:
    """Aggregate exact scientific metrics for one `(arm, suite)` `4,096t -> 6,144t` continuation run."""
    if len(items) != len(per_item_records):
        raise ValueError(f"Length mismatch: items={len(items)} vs records={len(per_item_records)}")

    n = len(per_item_records)
    n_safe = max(1, n)

    correct_vec_2048: list[int] = []
    correct_vec_4096: list[int] = []
    correct_vec_6144: list[int] = []
    tot_tok_2048 = 0
    tot_tok_4096 = 0
    tot_tok_6144 = 0
    tot_extra_tok = 0

    n_trunc_4096 = 0
    n_trunc_ok_4096 = 0
    n_trunc_wrong_4096 = 0
    n_still_trunc_6144 = 0
    n_rescued_from_4096_trunc = 0
    n_trunc_regressed = 0
    n_fin_4096 = 0
    n_fin_ok_4096 = 0
    n_fin_6144 = 0
    n_fin_ok_6144 = 0

    n_continued = 0
    n_resumed = 0
    n_oom_fallbacks = 0
    tot_gen_wall = 0.0
    tot_drafted = 0
    tot_accepted = 0
    tot_verify_calls = 0

    win_ids_4k_to_6k: list[str] = []
    loss_ids_4k_to_6k: list[str] = []

    for it, rec in zip(items, per_item_records):
        rid = str(rec["id"])
        assert rid == str(it["id"]), f"ID order mismatch: {rid} vs {it['id']}"

        ok_2048 = bool(rec["correct_2048"])
        ok_4096 = bool(rec["correct_4096"])
        ok_6144 = bool(rec["correct"])
        tok_2048 = int(rec["tokens_2048"])
        tok_4096 = int(rec["tokens_4096"])
        extra_tok = int(rec["extra_tokens_6144"])
        tok_6144 = int(rec["n_tokens"])
        was_trunc = bool(rec["was_truncated_4096"])
        still_trunc = bool(rec["still_truncated_6144"])

        correct_vec_2048.append(1 if ok_2048 else 0)
        correct_vec_4096.append(1 if ok_4096 else 0)
        correct_vec_6144.append(1 if ok_6144 else 0)
        tot_tok_2048 += tok_2048
        tot_tok_4096 += tok_4096
        tot_tok_6144 += tok_6144
        tot_extra_tok += extra_tok

        if was_trunc:
            n_trunc_4096 += 1
            if ok_4096:
                n_trunc_ok_4096 += 1
                if not ok_6144:
                    n_trunc_regressed += 1
            else:
                n_trunc_wrong_4096 += 1
                if ok_6144:
                    n_rescued_from_4096_trunc += 1
        else:
            n_fin_4096 += 1
            n_fin_ok_4096 += int(ok_4096)

        if still_trunc:
            n_still_trunc_6144 += 1
        else:
            n_fin_6144 += 1
            n_fin_ok_6144 += int(ok_6144)

        if (not ok_4096) and ok_6144:
            win_ids_4k_to_6k.append(rid)
        elif ok_4096 and (not ok_6144):
            loss_ids_4k_to_6k.append(rid)

        if bool(rec.get("was_continued", False)):
            n_continued += 1
            tot_gen_wall += float(rec.get("wall_s", 0.0))
            tot_drafted += int(rec.get("n_drafted", 0))
            tot_accepted += int(rec.get("n_accepted_draft", 0))
            tot_verify_calls += int(rec.get("n_verify_calls", 0))
        if bool(rec.get("resumed", False)):
            n_resumed += 1
        if bool(rec.get("oom_fallback_to_dynamic", False)):
            n_oom_fallbacks += 1

    mc_4k_6k = mcnemar_exact_two_sided(correct_vec_4096, correct_vec_6144)
    mc_2k_6k = mcnemar_exact_two_sided(correct_vec_2048, correct_vec_6144)
    ok_2048_tot = int(sum(correct_vec_2048))
    ok_4096_tot = int(sum(correct_vec_4096))
    ok_6144_tot = int(sum(correct_vec_6144))

    fin_prec_4096 = round(n_fin_ok_4096 / n_fin_4096, 4) if n_fin_4096 > 0 else None
    fin_prec_6144 = round(n_fin_ok_6144 / n_fin_6144, 4) if n_fin_6144 > 0 else None
    rescue_rate_wrong = (
        round(n_rescued_from_4096_trunc / n_trunc_wrong_4096, 4) if n_trunc_wrong_4096 > 0 else None
    )
    agg_tps = round(tot_extra_tok / max(1e-6, tot_gen_wall), 2) if (tot_extra_tok > 0 and tot_gen_wall > 0.0) else None
    micro_acc = round(tot_accepted / tot_drafted, 4) if (arm == "coda_t3" and tot_drafted > 0) else None

    per_item_compact = [
        {
            "id": str(r["id"]),
            "subfamily": str(r.get("subfamily", suite)),
            "tokens_2048": int(r["tokens_2048"]),
            "tokens_4096": int(r["tokens_4096"]),
            "extra_tokens_6144": int(r["extra_tokens_6144"]),
            "n_tokens": int(r["n_tokens"]),
            "was_truncated_4096": bool(r["was_truncated_4096"]),
            "still_truncated_6144": bool(r["still_truncated_6144"]),
            "was_continued": bool(r["was_continued"]),
            "hit_eos": bool(r["hit_eos"]),
            "correct_2048": bool(r["correct_2048"]),
            "correct_4096": bool(r["correct_4096"]),
            "correct": bool(r["correct"]),
            "ans_key_4096": str(r.get("ans_key_4096", "")),
            "ans_key": str(r.get("ans_key", "")),
            "acceptance_rate": r.get("acceptance_rate"),
            "tok_per_s": r.get("tok_per_s"),
            "used_cudagraph": bool(r.get("used_cudagraph", False)),
            "oom_fallback_to_dynamic": bool(r.get("oom_fallback_to_dynamic", False)),
            "peak_vram_mb": r.get("peak_vram_mb"),
            "post_gc_vram_mb": r.get("post_gc_vram_mb"),
        }
        for r in per_item_records
    ]

    return {
        "arm": arm,
        "suite": suite,
        "n": n,
        "trunc_threshold": int(trunc_threshold),
        "extra_tokens_cap": int(extra_tokens_cap),
        "regrade_mismatches_4096": int(regrade_mismatches_4096),
        "ok_2048": ok_2048_tot,
        "acc_2048": round(ok_2048_tot / n_safe, 4),
        "ok_4096": ok_4096_tot,
        "acc_4096": round(ok_4096_tot / n_safe, 4),
        "ok_6144": ok_6144_tot,
        "acc_6144": round(ok_6144_tot / n_safe, 4),
        "delta_pp_4096_to_6144": mc_4k_6k["delta_pp"],
        "wins_4096_to_6144": mc_4k_6k["wins"],
        "losses_4096_to_6144": mc_4k_6k["losses"],
        "mcnemar_p_4096_to_6144": mc_4k_6k["p_value"],
        "mcnemar_4096_to_6144": mc_4k_6k,
        "delta_pp_2048_to_6144": mc_2k_6k["delta_pp"],
        "wins_2048_to_6144": mc_2k_6k["wins"],
        "losses_2048_to_6144": mc_2k_6k["losses"],
        "mcnemar_p_2048_to_6144": mc_2k_6k["p_value"],
        "mcnemar_2048_to_6144": mc_2k_6k,
        "win_ids_4096_to_6144": win_ids_4k_to_6k,
        "loss_ids_4096_to_6144": loss_ids_4k_to_6k,
        "n_truncated_4096": int(n_trunc_4096),
        "n_trunc_ok_4096": int(n_trunc_ok_4096),
        "n_trunc_wrong_4096": int(n_trunc_wrong_4096),
        "n_still_truncated_6144": int(n_still_trunc_6144),
        "n_trunc_finished_by_6144": int(n_trunc_4096 - n_still_trunc_6144),
        "n_rescued_from_4096_trunc": int(n_rescued_from_4096_trunc),
        "n_trunc_regressed": int(n_trunc_regressed),
        "rescue_rate_of_4096_trunc": rescue_rate_wrong,
        "n_finished_4096": int(n_fin_4096),
        "finished_ok_4096": int(n_fin_ok_4096),
        "finished_precision_4096": fin_prec_4096,
        "n_finished_6144": int(n_fin_6144),
        "finished_ok_6144": int(n_fin_ok_6144),
        "finished_precision_6144": fin_prec_6144,
        "total_tokens_2048": int(tot_tok_2048),
        "total_tokens_4096": int(tot_tok_4096),
        "total_tokens_6144": int(tot_tok_6144),
        "total_extra_tokens_6144": int(tot_extra_tok),
        "avg_tokens_2048": round(tot_tok_2048 / n_safe, 1),
        "avg_tokens_4096": round(tot_tok_4096 / n_safe, 1),
        "avg_tokens_6144": round(tot_tok_6144 / n_safe, 1),
        "cost_vs_2048": round(tot_tok_6144 / max(1, tot_tok_2048), 4),
        "cost_vs_4096": round(tot_tok_6144 / max(1, tot_tok_4096), 4),
        "n_continued_items": int(n_continued),
        "n_skipped_finished_items": int(n - n_continued),
        "n_resumed_items": int(n_resumed),
        "n_oom_fallbacks": int(n_oom_fallbacks),
        "micro_acceptance_rate": micro_acc,
        "total_drafted": int(tot_drafted),
        "total_accepted_draft": int(tot_accepted),
        "total_verify_calls": int(tot_verify_calls),
        "agg_tok_per_s": agg_tps,
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "max_post_gc_vram_mb": round(float(max_post_gc_vram_mb), 1),
        "wall_s": round(float(wall_s), 2),
        "cache_path": cache_path,
        "ckpt_jsonl": ckpt_jsonl,
        "preds_6144_jsonl": preds_6144_jsonl,
        "correct_vec_2048": correct_vec_2048,
        "correct_vec_4096": correct_vec_4096,
        "correct_vec_6144": correct_vec_6144,
        "per_item": per_item_compact,
    }


def build_head_to_head_6144(
    base_suite_res: dict[str, Any],
    coda_suite_res: dict[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    """Compute exact paired head-to-head `Coda-PP-v1` vs `Base T=1` at `2,048t`, `4,096t`, and `6,144t`."""
    b_ids = [str(r["id"]) for r in base_suite_res["per_item"]]
    c_ids = [str(r["id"]) for r in coda_suite_res["per_item"]]
    if b_ids != c_ids:
        raise ValueError(f"Head-to-head ID alignment mismatch on {label}: {b_ids[:3]} vs {c_ids[:3]}")

    n = max(1, len(b_ids))
    out: dict[str, Any] = {"suite": label, "n": len(b_ids)}
    for tag, vec_key in (("at_2048", "correct_vec_2048"), ("at_4096", "correct_vec_4096"), ("at_6144", "correct_vec_6144")):
        bv = base_suite_res[vec_key]
        cv = coda_suite_res[vec_key]
        mc = _pack_mcnemar(bv, cv, b_ids)
        union_ok = sum(int(bool(b) or bool(c)) for b, c in zip(bv, cv))
        out[tag] = {
            "base_ok": mc["before_ok"],
            "base_acc": round(mc["before_ok"] / n, 4),
            "coda_ok": mc["after_ok"],
            "coda_acc": round(mc["after_ok"] / n, 4),
            "union_oracle_ok": int(union_ok),
            "union_oracle_acc": round(union_ok / n, 4),
            "delta_pp": mc["delta_pp"],
            "wins": mc["wins"],
            "losses": mc["losses"],
            "net_gain": mc["net_gain"],
            "mcnemar_p": mc["p_value"],
            "mcnemar": mc,
        }
    return out


def build_pooled_head_to_head_6144(
    base_by_suite: dict[str, dict[str, Any]],
    coda_by_suite: dict[str, dict[str, Any]],
    suites: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {"suites": list(suites)}
    for tag, vec_key in (("at_2048", "correct_vec_2048"), ("at_4096", "correct_vec_4096"), ("at_6144", "correct_vec_6144")):
        bv: list[int] = []
        cv: list[int] = []
        for s in suites:
            bv.extend(base_by_suite[s][vec_key])
            cv.extend(coda_by_suite[s][vec_key])
        n = max(1, len(bv))
        out["n"] = len(bv)
        mc = _pack_mcnemar(bv, cv)
        union_ok = sum(int(bool(b) or bool(c)) for b, c in zip(bv, cv))
        out[tag] = {
            "base_ok": mc["before_ok"],
            "base_acc": round(mc["before_ok"] / n, 4),
            "coda_ok": mc["after_ok"],
            "coda_acc": round(mc["after_ok"] / n, 4),
            "union_oracle_ok": int(union_ok),
            "union_oracle_acc": round(union_ok / n, 4),
            "delta_pp": mc["delta_pp"],
            "wins": mc["wins"],
            "losses": mc["losses"],
            "net_gain": mc["net_gain"],
            "mcnemar_p": mc["p_value"],
            "mcnemar": mc,
        }
    return out


# ---------------------------------------------------------------------------
# 4. VRAM-Safe Selective Continuation Executor (`4,096t -> 6,144t`)
# ---------------------------------------------------------------------------
def _call_with_oom_fallback(
    run_fn: Callable[[bool], dict[str, Any]],
    *,
    use_cudagraph: bool,
    context_label: str,
) -> tuple[dict[str, Any], bool]:
    """Run `run_fn(use_cudagraph)` with automatic `torch.cuda.OutOfMemoryError` fallback to dynamic cache."""
    try:
        return run_fn(bool(use_cudagraph)), False
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or ("out of memory" in str(exc).lower())
        if (not is_oom) or (not use_cudagraph):
            _cleanup_cuda()
            raise
        print(
            f"  [VRAM-OOM-FALLBACK] {context_label}: CUDA OOM under use_cudagraph=True "
            f"(LoopedStaticCache); freeing cache and retrying with use_cudagraph=False (LoopedDynamicCache)...",
            flush=True,
        )
        _cleanup_cuda()
        _reset_peak_vram()
        return run_fn(False), True


@torch.no_grad()
def _generate_continuation_tokens_vram_safe(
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
    item_id: str = "",
) -> dict[str, Any]:
    """Run B=1 greedy `4096t -> 6144t` continuation with OOM fallback to `LoopedDynamicCache` + strict GC."""
    dev = _get_device(model)
    use_cg = bool(use_cudagraph and dev.type == "cuda")
    prefix_len = len(prefix_ids)

    def _run_once(enable_cg: bool) -> dict[str, Any]:
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
        _reset_peak_vram()
        ti = time.perf_counter()
        try:
            if arm == "coda_t3":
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
                n_dr = 0
                n_ac = 0
                n_vc = 0
                acc_r = None
                wall_s = max(1e-6, time.perf_counter() - ti)
                used_cg = enable_cg
                del out_ids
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
    gen_out, oom_fallback = _call_with_oom_fallback(_run_once, use_cudagraph=use_cg, context_label=ctx_label)
    _cleanup_cuda()
    gen_out["post_gc_vram_mb"] = _cur_vram_mb()
    gen_out["oom_fallback_to_dynamic"] = bool(oom_fallback)
    return gen_out


@torch.no_grad()
def run_selective_continuation_6144_suite(
    model: Any,
    tok: Any,
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    cached_4096: dict[str, Any],
    trunc_threshold: int = 4096,
    extra_tokens: int = 2048,
    num_passes: int = 3,
    omega: float = 0.15,
    spec_k: int = 6,
    use_cudagraph: bool = True,
    ckpt_jsonl: str,
    preds_6144_jsonl: str,
    resume: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run selective `4,096t -> 6,144t` continuation for one `(arm, suite)` with atomic per-item resume."""
    t0 = time.perf_counter()
    eos_ids, pad_id = _eos_and_pad(tok)
    aligned_rows: list[dict[str, Any]] = list(cached_4096["aligned_rows"])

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
    max_post_gc_vram = 0.0

    for idx, (it, crow) in enumerate(zip(items, aligned_rows)):
        rid = str(it["id"])
        sf = str(crow.get("subfamily") or it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        tok_4096 = int(crow.get("n_tokens", 0))
        tok_2048 = int(crow.get("orig_tokens", tok_4096))
        ok_4096 = bool(crow.get("correct", False))
        ok_2048 = bool(crow.get("orig_correct", ok_4096))
        ak_4096 = str(crow.get("ans_key", ""))
        cached_resp = str(crow.get("response", ""))
        was_trunc = is_truncated_4096_row(crow, trunc_threshold=trunc_threshold)

        if rid in resumed_by_id:
            rec = dict(resumed_by_id[rid])
            rec["resumed"] = True
            item_peak = float(rec.get("peak_vram_mb") or 0.0)
            item_post = float(rec.get("post_gc_vram_mb") or 0.0)
            max_peak_vram = max(max_peak_vram, item_peak)
            max_post_gc_vram = max(max_post_gc_vram, item_post)
            ckpt_records.append(rec)
            acc_str = (
                f"accept={float(rec['acceptance_rate']) * 100:5.1f}%"
                if (arm == "coda_t3" and rec.get("acceptance_rate") is not None)
                else ("skip" if not rec.get("was_continued") else "T=1")
            )
            tps_val = float(rec.get("tok_per_s") or 0.0)
            print(
                f"  [{arm} {suite} {idx + 1:2d}/{len(items)} RESUMED] id={rid} "
                f"4k_tok={rec['tokens_4096']:4d} extra={rec['extra_tokens_6144']:4d} tot={rec['n_tokens']:4d} | "
                f"{rec['correct_4096']}->{rec['correct']} | {acc_str} | {tps_val:5.1f} tok/s | "
                f"peak_vram={item_peak:.0f} MB (post_gc={item_post:.0f} MB)",
                flush=True,
            )
            continue

        if not was_trunc:
            # ZERO WASTE on already-finished items (< 4,096t): keep exact cached response & grade!
            cur_v = _cur_vram_mb()
            rec = {
                "id": rid,
                "suite": suite,
                "subfamily": sf,
                "arm": arm,
                "tokens_2048": tok_2048,
                "tokens_4096": tok_4096,
                "extra_tokens_6144": 0,
                "n_tokens": tok_4096,
                "was_truncated_4096": False,
                "still_truncated_6144": False,
                "was_continued": False,
                "hit_eos": bool(crow.get("hit_eos", True)),
                "correct_2048": ok_2048,
                "correct_4096": ok_4096,
                "correct": ok_4096,
                "ans_key_4096": ak_4096,
                "ans_key": ak_4096,
                "n_drafted": 0,
                "n_accepted_draft": 0,
                "n_verify_calls": 0,
                "acceptance_rate": None,
                "tok_per_s": None,
                "wall_s": 0.0,
                "used_cudagraph": False,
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
                f"  [{arm} {suite} {idx + 1:2d}/{len(items)} SKIP-FIN] id={rid} "
                f"4k_tok={tok_4096:4d} extra=   0 tot={tok_4096:4d} | "
                f"{ok_4096}->{ok_4096} | skip |   0.0 tok/s | peak_vram={cur_v:.0f} MB (post_gc={cur_v:.0f} MB)",
                flush=True,
            )
            continue

        # Truncated (>= 4,096t) item: exact unprompted mid-thought continuation to 6,144t!
        prefix_ids, prompt_len, resp_len = build_continuation_prefix_ids(
            tok, it, suite, cached_resp, eos_ids=eos_ids
        )
        gen = _generate_continuation_tokens_vram_safe(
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
        tot_tok = tok_4096 + extra_tok
        still_trunc = bool((not hit_eos) and (extra_tok >= int(extra_tokens)))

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
            "prompt_tokens": int(prompt_len),
            "cached_resp_tokens": int(resp_len),
            "tokens_2048": tok_2048,
            "tokens_4096": tok_4096,
            "extra_tokens_6144": extra_tok,
            "n_tokens": tot_tok,
            "was_truncated_4096": True,
            "still_truncated_6144": still_trunc,
            "was_continued": True,
            "hit_eos": hit_eos,
            "correct_2048": ok_2048,
            "correct_4096": ok_4096,
            "correct": bool(new_ok),
            "ans_key_4096": ak_4096,
            "ans_key": str(new_ak),
            "n_drafted": int(gen["n_drafted"]),
            "n_accepted_draft": int(gen["n_accepted_draft"]),
            "n_verify_calls": int(gen["n_verify_calls"]),
            "acceptance_rate": gen["acceptance_rate"],
            "tok_per_s": item_tps,
            "wall_s": float(gen["wall_s"]),
            "used_cudagraph": bool(gen["used_cudagraph"]),
            "oom_fallback_to_dynamic": bool(gen["oom_fallback_to_dynamic"]),
            "peak_vram_mb": item_peak,
            "post_gc_vram_mb": item_post,
            "resumed": False,
            "response": full_response,
            "continued_text": stitched["continued_text"],
        }
        ckpt_records.append(rec)
        _atomic_write_jsonl(ckpt_jsonl, ckpt_records)
        # Explicit extra GC barrier after every item checkpoint write
        _cleanup_cuda()

        acc_str = (
            f"accept={float(gen['acceptance_rate']) * 100:5.1f}%"
            if (arm == "coda_t3" and gen["acceptance_rate"] is not None)
            else "T=1 greedy"
        )
        oom_tag = " [OOM->DYN]" if gen["oom_fallback_to_dynamic"] else ""
        tag = "RESCUED" if ((not ok_4096) and new_ok) else ("REGRESS" if (ok_4096 and not new_ok) else "CONT")
        print(
            f"  [{arm} {suite} {idx + 1:2d}/{len(items)} {tag:7s}] id={rid} "
            f"4k_tok={tok_4096:4d} extra={extra_tok:4d} tot={tot_tok:4d} | "
            f"{ok_4096}->{new_ok} | {acc_str} | {item_tps:5.1f} tok/s | "
            f"peak_vram={item_peak:.0f} MB (post_gc={item_post:.0f} MB){oom_tag}",
            flush=True,
        )

    final_preds_rows = [
        {
            "id": r["id"],
            "suite": r["suite"],
            "subfamily": r["subfamily"],
            "arm": r["arm"],
            "correct": bool(r["correct"]),
            "ans_key": str(r["ans_key"]),
            "n_tokens": int(r["n_tokens"]),
            "tokens_2048": int(r["tokens_2048"]),
            "tokens_4096": int(r["tokens_4096"]),
            "extra_tokens_6144": int(r["extra_tokens_6144"]),
            "correct_2048": bool(r["correct_2048"]),
            "correct_4096": bool(r["correct_4096"]),
            "was_truncated_4096": bool(r["was_truncated_4096"]),
            "still_truncated_6144": bool(r["still_truncated_6144"]),
            "was_continued": bool(r["was_continued"]),
            "hit_eos": bool(r["hit_eos"]),
            "oom_fallback_to_dynamic": bool(r.get("oom_fallback_to_dynamic", False)),
            "response": str(r["response"]),
        }
        for r in ckpt_records
    ]
    _atomic_write_jsonl(preds_6144_jsonl, final_preds_rows)

    wall_s = max(1e-6, time.perf_counter() - t0)
    metrics = compute_arm_suite_6144_metrics(
        arm=arm,
        suite=suite,
        items=items,
        per_item_records=ckpt_records,
        trunc_threshold=trunc_threshold,
        extra_tokens_cap=extra_tokens,
        regrade_mismatches_4096=int(cached_4096["regrade_mismatches"]),
        wall_s=wall_s,
        peak_vram_mb=max_peak_vram,
        max_post_gc_vram_mb=max_post_gc_vram,
        cache_path=str(cached_4096["cache_path"]),
        ckpt_jsonl=ckpt_jsonl,
        preds_6144_jsonl=preds_6144_jsonl,
    )
    return metrics, final_preds_rows


# ---------------------------------------------------------------------------
# 5. Tiny-Smoke Synthetic 4,096t Cache Builder (0-GPU CPU E2E Verification)
# ---------------------------------------------------------------------------
def _build_tiny_smoke_4096_jsonl(
    out_dir: str,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    *,
    trunc_threshold_eff: int = 40,
    stage_2048_eff: int = 20,
) -> str:
    """Create a synthetic cached `4,096t` JSONL covering finished@2k, finished@4k, and truncated@4k."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"smoke_4096_{arm}_{suite}_preds.jsonl")
    rows: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        sf = str(it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        gold = str(it.get("gold", "0" if suite == "math_l5" else "A"))
        if idx % 3 == 0:
            # Finished at stage 1 (< 2048) -> skipped at 6,144t
            if suite == "math_l5":
                resp = f"Direct calculation yields \\boxed{{{gold}}}." if arm == "coda_t3" else "We get \\boxed{999999}."
            else:
                resp = f"Careful STEM deduction gives Final Answer: {gold}" if arm == "coda_t3" else "Final Answer: Z"
            orig_tok = max(4, stage_2048_eff - 6)
            nt = orig_tok
            was_trunc_2048 = False
            still_trunc_4096 = False
        elif idx % 3 == 1:
            # Truncated at 4,096t (>= trunc_threshold_eff) -> MUST be continued!
            # Make Base correct on this item so cascade fallback complementarity is exercised cleanly!
            if arm == "base_t1":
                resp = f"Alternative derivation yields \\boxed{{{gold}}}." if suite == "math_l5" else f"Final Answer: {gold}"
                orig_tok = stage_2048_eff
                nt = trunc_threshold_eff
                was_trunc_2048 = True
                still_trunc_4096 = True
            else:
                resp = "Step 1: Let us set up the equations carefully and analyze the terms. From the condition we write x ="
                orig_tok = stage_2048_eff
                nt = trunc_threshold_eff
                was_trunc_2048 = True
                still_trunc_4096 = True
        else:
            # Finished between 2,048t and 4,096t -> skipped at 6,144t
            if suite == "math_l5":
                resp = f"Continuing the proof, we conclude \\boxed{{{gold}}}."
            else:
                resp = f"Continuing the analysis, Final Answer: {gold}"
            orig_tok = stage_2048_eff
            nt = max(stage_2048_eff + 4, trunc_threshold_eff - 8)
            was_trunc_2048 = True
            still_trunc_4096 = False

        ok, ak = grade_item_v2(it, suite, resp)
        orig_ok = bool(ok) if (not was_trunc_2048) else False
        rows.append({
            "id": str(it["id"]),
            "suite": suite,
            "subfamily": sf,
            "arm": arm,
            "correct": bool(ok),
            "ans_key": str(ak),
            "n_tokens": int(nt),
            "orig_tokens": int(orig_tok),
            "extra_tokens": int(nt - orig_tok),
            "orig_correct": bool(orig_ok),
            "was_truncated_2048": bool(was_trunc_2048),
            "still_truncated_4096": bool(still_trunc_4096),
            "was_continued": bool(was_trunc_2048),
            "hit_eos": not still_trunc_4096,
            "response": resp,
        })
    _atomic_write_jsonl(path, rows)
    return path


# ---------------------------------------------------------------------------
# 6. Summary Printing & CLI Entry Point
# ---------------------------------------------------------------------------
def _print_cascade_table(title: str, cascade_block: dict[str, Any], suites: list[str]) -> None:
    print("\n" + "-" * 102, flush=True)
    print(title, flush=True)
    print("-" * 102, flush=True)
    print(
        f"{'Suite':<14} {'Cascade':>14} {'Coda':>10} {'Base':>10} {'Union':>10} "
        f"{'FB':>5} {'vsCoda2k (+W/-L, p)':>22} {'Cost/C2k':>9}",
        flush=True,
    )
    for key in list(suites) + (["combined"] if "combined" in cascade_block else []):
        e = cascade_block.get(key)
        if not e:
            continue
        vc = e["vs_coda_2048"]
        n_i = e["n"]
        print(
            f"{key:<14} "
            f"{e['ok']:2d}/{n_i:2d} ({100*e['acc']:5.1f}%) "
            f"{e['coda_ok']:2d}/{n_i:2d}     "
            f"{e['base_ok']:2d}/{n_i:2d}     "
            f"{e['union_oracle_ok']:2d}/{n_i:2d}     "
            f"{e['n_fallback_to_base']:2d}    "
            f"+{vc['wins']:2d}/-{vc['losses']:<2d} (p={vc['p_value']:.5f}) "
            f"{e['cost_vs_coda2048']:8.2f}x",
            flush=True,
        )


def _print_summary_tables(report: dict[str, Any]) -> None:
    suites = report["suites"]
    print("\n" + "=" * 102, flush=True)
    print("TRACK I-5: 6,144t LANDING + CODA -> BASE COMPLEMENTARITY CASCADE SUMMARY", flush=True)
    print("=" * 102, flush=True)

    if any(report.get("results", {}).get(a) for a in report["arms"]):
        print(
            f"{'Arm':<9} {'Suite':<14} {'2048t':>9} {'4096t':>9} {'6144t':>9} "
            f"{'4k->6k':>8} {'Trunc->6k':>10} {'Rescue':>8} {'Cost/2k':>8} {'OOM':>4}",
            flush=True,
        )
        print("-" * 102, flush=True)
        for arm in report["arms"]:
            for s in suites:
                r = report["results"].get(arm, {}).get(s)
                if not r:
                    continue
                print(
                    f"{arm:<9} {s:<14} "
                    f"{r['ok_2048']:2d}/{r['n']:2d}    "
                    f"{r['ok_4096']:2d}/{r['n']:2d}    "
                    f"{r['ok_6144']:2d}/{r['n']:2d}    "
                    f"{r['delta_pp_4096_to_6144']:+6.1f}pp "
                    f"{r['n_truncated_4096']:2d}->{r['n_still_truncated_6144']:2d}     "
                    f"{r['n_rescued_from_4096_trunc']:2d}/{r['n_trunc_wrong_4096']:2d}   "
                    f"{r['cost_vs_2048']:7.2f}x "
                    f"{r['n_oom_fallbacks']:4d}",
                    flush=True,
                )

    if report.get("cascade_4096"):
        _print_cascade_table("ZERO-ORACLE CASCADE @ 4,096t (Coda@4096 -> Base@4096)", report["cascade_4096"], suites)
    if report.get("cascade_6144"):
        _print_cascade_table("ZERO-ORACLE CASCADE @ 6,144t (Coda@6144 -> Base@6144)", report["cascade_6144"], suites)
    if report.get("hybrid_cascade_base4096"):
        _print_cascade_table(
            "HYBRID CASCADE: Coda@2048 -> Coda@4096 -> Coda@6144 -> Base@4096",
            report["hybrid_cascade_base4096"],
            suites,
        )
    if report.get("hybrid_cascade_base6144"):
        _print_cascade_table(
            "HYBRID CASCADE: Coda@2048 -> Coda@4096 -> Coda@6144 -> Base@6144",
            report["hybrid_cascade_base6144"],
            suites,
        )
    print("=" * 102, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track I-5: 6,144t Landing + Coda -> Base Complementarity Cascade on Sealed Lockbox V2"
    )
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--arms", default="coda_t3,base_t1", help="Comma-separated arms from {coda_t3, base_t1}")
    ap.add_argument("--suites", default="math_l5,mmlu_pro_stem", help="Comma-separated Lockbox V2 suites")
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--trunc-threshold", type=int, default=4096)
    ap.add_argument("--extra-tokens", type=int, default=2048)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--spec-k", type=int, default=6)
    ap.add_argument(
        "--use-cudagraph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDAGraph acceleration on CUDA devices (auto-falls back to LoopedDynamicCache on OOM)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from atomic per-item .ckpt.jsonl files")
    ap.add_argument("--cache-coda-math-l5", default=DEFAULT_CACHED_4096_BASELINES["coda_t3"]["math_l5"])
    ap.add_argument("--cache-coda-mmlu-pro-stem", default=DEFAULT_CACHED_4096_BASELINES["coda_t3"]["mmlu_pro_stem"])
    ap.add_argument("--cache-base-math-l5", default=DEFAULT_CACHED_4096_BASELINES["base_t1"]["math_l5"])
    ap.add_argument("--cache-base-mmlu-pro-stem", default=DEFAULT_CACHED_4096_BASELINES["base_t1"]["mmlu_pro_stem"])
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--offline-4096-only",
        action="store_true",
        help="0-GPU mode: verify all 4 cached 4,096t JSONLs and compute offline 4,096t Coda->Base cascade only",
    )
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

    model: Any = None
    tok: Any = None
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok, _ = build_tiny_smoke_model_and_cache(seed=int(args.seed))
        n_test_eff = min(int(args.n_test), 3)
        trunc_thresh_eff = min(int(args.trunc_threshold), 40)
        stage_2048_eff = max(10, trunc_thresh_eff // 2)
        extra_tokens_eff = min(int(args.extra_tokens), 10)
        spec_k_eff = min(int(args.spec_k), 4)
        use_cg_eff = False

        smoke_cache_dir = out_base + "_smoke_caches"
        suite_items = {s: list(by_suite[s])[:n_test_eff] for s in suites}
        for arm in arms:
            for s in suites:
                cache_paths.setdefault(arm, {})[s] = _build_tiny_smoke_4096_jsonl(
                    smoke_cache_dir,
                    arm,
                    s,
                    suite_items[s],
                    trunc_threshold_eff=trunc_thresh_eff,
                    stage_2048_eff=stage_2048_eff,
                )
    else:
        n_test_eff = int(args.n_test)
        trunc_thresh_eff = int(args.trunc_threshold)
        stage_2048_eff = 2048
        extra_tokens_eff = int(args.extra_tokens)
        spec_k_eff = int(args.spec_k)
        use_cg_eff = bool(args.use_cudagraph)
        suite_items = {s: list(by_suite[s])[: min(n_test_eff, len(by_suite[s]))] for s in suites}

    # Verify ALL cached 4,096t baselines BEFORE loading any GPU model!
    cached_4096_by_arm: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
    total_trunc_to_continue = 0
    for arm in arms:
        for s in suites:
            cp = cache_paths.get(arm, {}).get(s, "")
            if not cp:
                raise ValueError(f"No cached 4,096t baseline path configured for arm='{arm}', suite='{s}'")
            cbl = load_and_verify_cached_4096_baseline(
                cp,
                suite_items[s],
                suite=s,
                trunc_threshold=trunc_thresh_eff,
                verify_regrade=True,
            )
            cached_4096_by_arm[arm][s] = cbl
            total_trunc_to_continue += int(cbl["n_truncated_4096"])

    cascade_4096: dict[str, Any] | None = None
    if "coda_t3" in cached_4096_by_arm and "base_t1" in cached_4096_by_arm:
        cascade_4096 = evaluate_offline_4096_cascade(
            suites,
            suite_items,
            cached_4096_by_arm,
            budget_tokens=trunc_thresh_eff,
            stage_2048_threshold=stage_2048_eff,
        )

    report: dict[str, Any] = {
        "experiment": "Track_I5_Cascade_6144",
        "tiny_smoke": bool(args.tiny_smoke),
        "offline_4096_only": bool(args.offline_4096_only),
        "base_model": "tiny_smoke_4L" if args.tiny_smoke else (None if args.offline_4096_only else args.base_model),
        "loop_adapter": (
            "tiny_smoke_pp"
            if args.tiny_smoke
            else (None if args.offline_4096_only else (args.loop_adapter if "coda_t3" in arms else None))
        ),
        "arms": arms,
        "suites": suites,
        "n_test_per_suite": {s: len(its) for s, its in suite_items.items()},
        "trunc_threshold": trunc_thresh_eff,
        "extra_tokens": extra_tokens_eff,
        "total_budget_tokens": trunc_thresh_eff + extra_tokens_eff,
        "total_truncated_items_at_4096": int(total_trunc_to_continue),
        "num_passes": int(args.num_passes),
        "omega": float(args.omega),
        "spec_k": spec_k_eff,
        "use_cudagraph": use_cg_eff,
        "results": {a: {} for a in arms},
        "head_to_head_coda_vs_base": None,
        "cascade_4096": cascade_4096,
        "cascade_6144": None,
        "hybrid_cascade_base4096": None,
        "hybrid_cascade_base6144": None,
    }

    def _flush() -> None:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        _atomic_write_json(out_abs, report)

    if args.offline_4096_only:
        _flush()
        _print_summary_tables(report)
        print(f"\n[Track I-5 Offline 4,096t] Saved report -> {out_abs}", flush=True)
        return

    if not args.tiny_smoke:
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
            model = LoopedQwen3(
                base_m,
                cfg=LoopConfig(num_passes=1, lora_rank=0, coda_lora_rank=0, coda_lora_layers=0),
            )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    preds_6144_by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {a: {} for a in arms}
    for arm in arms:
        for s in suites:
            cbl = cached_4096_by_arm[arm][s]
            print(
                f"\n=== [ARM={arm} | SUITE={s}] Cached 4,096t: {cbl['ok_4096']}/{cbl['n']} "
                f"({cbl['acc_4096'] * 100:.1f}%) | truncated={cbl['n_truncated_4096']} "
                f"(wrong={cbl['n_trunc_wrong_4096']}, ok={cbl['n_trunc_ok_4096']}) | "
                f"finished={cbl['n_finished_4096']} (prec={cbl['finished_precision_4096']}) | "
                f"regrade_mismatches={cbl['regrade_mismatches']} ===",
                flush=True,
            )
            ckpt_p = f"{out_base}_{arm}_{s}.ckpt.jsonl"
            preds_6144_p = f"{out_base}_{arm}_{s}_6144_preds.jsonl"

            res, final_rows = run_selective_continuation_6144_suite(
                model,
                tok,
                arm=arm,
                suite=s,
                items=suite_items[s],
                cached_4096=cbl,
                trunc_threshold=trunc_thresh_eff,
                extra_tokens=extra_tokens_eff,
                num_passes=int(args.num_passes),
                omega=float(args.omega),
                spec_k=spec_k_eff,
                use_cudagraph=use_cg_eff,
                ckpt_jsonl=ckpt_p,
                preds_6144_jsonl=preds_6144_p,
                resume=bool(args.resume),
            )
            report["results"][arm][s] = res
            preds_6144_by_arm[arm][s] = final_rows
            _flush()
            print(
                f"  [DONE {arm}/{s}] 4096t={res['ok_4096']}/{res['n']} ({res['acc_4096']*100:.1f}%) -> "
                f"6144t={res['ok_6144']}/{res['n']} ({res['acc_6144']*100:.1f}%) | "
                f"delta={res['delta_pp_4096_to_6144']:+.1f}pp (+{res['wins_4096_to_6144']}/-{res['losses_4096_to_6144']}, "
                f"p={res['mcnemar_p_4096_to_6144']:.4f}) | "
                f"rescued={res['n_rescued_from_4096_trunc']}/{res['n_trunc_wrong_4096']} | "
                f"cost_vs_2048={res['cost_vs_2048']:.2f}x | peak_vram={res['peak_vram_mb']:.0f} MB "
                f"(max_post_gc={res['max_post_gc_vram_mb']:.0f} MB, oom_fb={res['n_oom_fallbacks']})",
                flush=True,
            )

    if "base_t1" in report["results"] and "coda_t3" in report["results"]:
        budget_6144 = trunc_thresh_eff + extra_tokens_eff
        h2h: dict[str, Any] = {}
        casc_6144: dict[str, Any] = {}
        hyb_b4096: dict[str, Any] = {}
        hyb_b6144: dict[str, Any] = {}

        for s in suites:
            if s not in report["results"]["base_t1"] or s not in report["results"]["coda_t3"]:
                continue
            h2h[s] = build_head_to_head_6144(
                report["results"]["base_t1"][s],
                report["results"]["coda_t3"][s],
                label=s,
            )
            cbl = cached_4096_by_arm["coda_t3"][s]
            bbl = cached_4096_by_arm["base_t1"][s]
            c6 = preds_6144_by_arm["coda_t3"][s]
            b6 = preds_6144_by_arm["base_t1"][s]

            # 1. Pure 6,144t Cascade: Coda@6144 -> Base@6144
            casc_6144[s] = evaluate_coda_to_base_cascade(
                suite=s,
                items=suite_items[s],
                coda_rows=c6,
                base_rows=b6,
                budget_tokens=budget_6144,
                label="cascade_6144",
                coda_2048_correct_vec=cbl["correct_vec_2048"],
                base_2048_correct_vec=bbl["correct_vec_2048"],
                coda_2048_total_tokens=cbl["total_tokens_2048"],
                base_2048_total_tokens=bbl["total_tokens_2048"],
                coda_4096_correct_vec=cbl["correct_vec_4096"],
                coda_4096_total_tokens=cbl["total_tokens_4096"],
                stage_2048_threshold=stage_2048_eff,
                stage_4096_threshold=trunc_thresh_eff,
            )
            # 2. Hybrid Cascade (Coda@2048 -> Coda@4096 -> Coda@6144 -> Base@4096 fallback)
            hyb_b4096[s] = evaluate_coda_to_base_cascade(
                suite=s,
                items=suite_items[s],
                coda_rows=c6,
                base_rows=bbl["aligned_rows"],
                budget_tokens=budget_6144,
                label="hybrid_cascade_base4096",
                coda_2048_correct_vec=cbl["correct_vec_2048"],
                base_2048_correct_vec=bbl["correct_vec_2048"],
                coda_2048_total_tokens=cbl["total_tokens_2048"],
                base_2048_total_tokens=bbl["total_tokens_2048"],
                coda_4096_correct_vec=cbl["correct_vec_4096"],
                coda_4096_total_tokens=cbl["total_tokens_4096"],
                stage_2048_threshold=stage_2048_eff,
                stage_4096_threshold=trunc_thresh_eff,
            )
            # 3. Hybrid Cascade (Coda@2048 -> Coda@4096 -> Coda@6144 -> Base@6144 fallback)
            hyb_b6144[s] = evaluate_coda_to_base_cascade(
                suite=s,
                items=suite_items[s],
                coda_rows=c6,
                base_rows=b6,
                budget_tokens=budget_6144,
                label="hybrid_cascade_base6144",
                coda_2048_correct_vec=cbl["correct_vec_2048"],
                base_2048_correct_vec=bbl["correct_vec_2048"],
                coda_2048_total_tokens=cbl["total_tokens_2048"],
                base_2048_total_tokens=bbl["total_tokens_2048"],
                coda_4096_correct_vec=cbl["correct_vec_4096"],
                coda_4096_total_tokens=cbl["total_tokens_4096"],
                stage_2048_threshold=stage_2048_eff,
                stage_4096_threshold=trunc_thresh_eff,
            )

        if len(suites) > 1 and all(s in h2h for s in suites):
            h2h["combined"] = build_pooled_head_to_head_6144(
                report["results"]["base_t1"], report["results"]["coda_t3"], suites
            )
            casc_6144["combined"] = pool_cascade_reports(casc_6144, suites, label="cascade_6144")
            hyb_b4096["combined"] = pool_cascade_reports(hyb_b4096, suites, label="hybrid_cascade_base4096")
            hyb_b6144["combined"] = pool_cascade_reports(hyb_b6144, suites, label="hybrid_cascade_base6144")

        report["head_to_head_coda_vs_base"] = h2h
        report["cascade_6144"] = casc_6144
        report["hybrid_cascade_base4096"] = hyb_b4096
        report["hybrid_cascade_base6144"] = hyb_b6144

    _flush()
    _print_summary_tables(report)
    print(f"\n[Track I-5] Saved report -> {out_abs}", flush=True)


if __name__ == "__main__":
    main()
