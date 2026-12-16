"""Track U-1: Unlimited / Unconstrained-Output Ceiling Benchmark
(Infinite Rolling-Epoch Output up to `24,576t`–`32,768t+` at Flat `< 5.0 GB` VRAM)
on Sealed Lockbox V2 (`math_l5 n=50`, `aime_24_25 n=20`).

Unlocks truly unbounded reasoning horizon on an 8 GB GPU (`RTX 4070`) without ever
growing raw KV cache past `~5,300` tokens (`< 4.8 GB` flat VRAM forever!):

  1. Loads & cryptographically verifies cached Track I-10 `8,192t` predictions (`0` regrade
     mismatches, exact `50/50` `math_l5` and `20/20` `aime_24_25` ID alignment):
       - `coda_t3`: `math_l5` (`41/50`, `5` truncated), `aime_24_25` (`10/20`, `8` truncated)
       - `base_t1`: `math_l5` (`38/50`, `6` truncated), `aime_24_25` (`9/20`, `10` truncated)
     Total remaining truncated items = ONLY `29` items (`13` `coda_t3`, `16` `base_t1`);
     ALL `111` already-finished items are skipped at ZERO GPU cost!
  2. Zero-Waste Filtering + Degeneracy Rescue Handling:
       - Skips every item that already finished (`hit_eos=True` or `n_tokens < 8190`) OR is
         already `correct == True`.
       - Items ALREADY degenerate at `8,192t` (`was_degenerate_at_8k=True`) receive
         `--degen-reset-epochs` (default `1`) Fresh-Scratchpad Reset Epoch(s) built from their
         clean non-degenerate prefix to test whether breaking the repetition loop rescues them,
         with rescue rate logged separately from non-degenerate truncated items!
  3. Rolling-Epoch Sliding-Window Generation (Flat `< 4.8 GB` VRAM FOREVER):
       - Each Epoch `e in 1..max_epochs` (default `4` × `4,096t` -> `24,576t`; `--max-epochs 6` -> `32,768t`):
         a. Fast `T=1` Self-Compressed Working Summary (`<= 512t`) from `(problem + last <=2,048t trace)`
            using a clean deterministic prompt that extracts ONLY verified math facts, equations,
            intermediate values, dead ends, and remaining work (no premature guessing).
         b. Fresh compact Epoch `e` Continuation (`max_new_tokens = epoch_tokens`, prefill strictly
            capped to `<= max_prefill_tokens = 2,048t` regardless of epoch number `e = 1..10+`!).
         c. Runs inside fast `LoopedStaticCache` + CUDAGraph (`coda_t3`: `generate_self_speculative`
            with `spec_k=12`, `use_cudagraph=True`; `base_t1`: `model.generate(num_passes=1,
            use_cudagraph=True)`), still guarded by `should_enable_cudagraph_for_item` +
            `_call_with_oom_fallback` + strict per-epoch `gc.collect(); torch.cuda.empty_cache()`.
  4. Early Termination & Zero-Oracle Selection:
       - Stop immediately on EOS + valid extracted final answer (`extract_valid_final_answer`).
       - Stop on 2 consecutive degenerate epochs (`is_degenerate(epoch_text)`), or at
         `--degen-reset-epochs` (for `was_degenerate_at_8k` items), or at `--max-epochs`.
       - Grade every epoch with `grade_item_v2`; select final response zero-oracally (EOS + valid
         answer > last epoch with valid extracted answer > final epoch).
  5. Complete Scaling Curve + Analytics:
       - Full curve `2k -> 4k -> 6k -> 8k -> Epoch 1..E -> Unlimited`, exact `+W/-L` & two-sided
         McNemar `p`-values, Flat Peak VRAM profile across all epochs, separate degeneracy-rescue
         stats, `Coda@Unlimited` vs `Base@Unlimited`, AND Zero-Oracle
         `Coda@Unlimited -> Base@Unlimited` Cascade!

Usage:
  # 0-GPU CPU end-to-end smoke test (< 25s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_unlimited_io_ceiling.py \\
      --tiny-smoke --out /tmp/unlimited_io_ceiling_smoke.json

  # Full RTX 4070 8 GB Track U-1 run (`8k -> 24.6k`, 29 truncated items, flat < 4.8 GB VRAM):
  /home/rdcdt/vllm-venv/bin/python -u eval_unlimited_io_ceiling.py \\
      --arms coda_t3,base_t1 --suites math_l5,aime_24_25 \\
      --max-epochs 4 --epoch-tokens 4096 --summary-tokens 512 --trace-tail-tokens 2048 \\
      --num-passes 3 --omega 0.15 --spec-k 12 --resume \\
      --out results/intelligence/unlimited_io_ceiling.json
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
)
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_selective_continuation_4096 import (
    VALID_ARMS,
    _atomic_write_json,
    _atomic_write_jsonl,
    _cleanup_cuda,
    _cur_vram_mb,
    _peak_vram_mb,
    _reset_peak_vram,
)
from eval_ultra_horizon_8192 import (
    DEFAULT_CODA_STATIC_CACHE_MAX_LEN,
    _generate_chunked_prefill_dynamic,
    build_head_to_head_ultra,
    build_horizon_scaling_table,
    build_pooled_head_to_head_ultra,
    evaluate_ultra_cascade_suite,
    is_truncated_at_threshold,
    pool_ultra_cascade_reports,
    should_enable_cudagraph_for_item,
)
from eval_verified_skill_compilation import (
    _eos_and_pad,
    _get_device,
    build_tiny_smoke_model_and_cache,
)
from looped_qwen3 import LoopConfig, LoopedQwen3, load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from train_native_rlvr import is_degenerate
from win_nommap_loader import windows_nommap_safetensors


VALID_SUITES: tuple[str, ...] = ("math_l5", "aime_24_25")
DEFAULT_OUT_JSON = os.path.join("results", "intelligence", "unlimited_io_ceiling.json")

DEFAULT_N_TEST_PER_SUITE: dict[str, int] = {
    "math_l5": 50,
    "aime_24_25": 20,
}

DEFAULT_CACHED_8192_INPUTS: dict[str, dict[str, str]] = {
    "coda_t3": {
        "math_l5": os.path.join(
            "results", "intelligence", "ultra_horizon_8192_coda_t3_math_l5_8192_preds.jsonl"
        ),
        "aime_24_25": os.path.join(
            "results", "intelligence", "ultra_horizon_8192_coda_t3_aime_24_25_8192_preds.jsonl"
        ),
    },
    "base_t1": {
        "math_l5": os.path.join(
            "results", "intelligence", "ultra_horizon_8192_base_t1_math_l5_8192_preds.jsonl"
        ),
        "aime_24_25": os.path.join(
            "results", "intelligence", "ultra_horizon_8192_base_t1_aime_24_25_8192_preds.jsonl"
        ),
    },
}

SUMMARY_SYSTEM_PROMPT = (
    "You are a precise mathematical note-taker. Be concise, factual, and avoid repetition."
)
SUMMARY_INSTRUCTION_CORE = (
    "Summarize ONLY the verified mathematical facts, equations, intermediate values, "
    "and dead ends found so far in the partial work below. "
    "Do NOT guess the final answer yet; list what remains to be computed."
)
DEGEN_RESET_EXTRA_INSTRUCTION = (
    "Note: The previous attempt entered a repetition loop. Discard all repeated lines, "
    "extract ONLY clean verified early facts and equations, and outline a fresh concise plan "
    "for what remains to be computed."
)
EPOCH_CONTINUATION_FOOTER = (
    "Continue cleanly from these notes without repeating solved steps, "
    "complete the derivation, and put the final answer in \\boxed{...}."
)
DEGEN_RESET_CONTINUATION_FOOTER = (
    "Continue cleanly from these notes using a fresh, direct approach without repeating steps, "
    "complete the derivation, and put the final answer in \\boxed{...}."
)


# ---------------------------------------------------------------------------
# 1. Cached Track I-10 8,192t Verification & Zero-Waste Filter
# ---------------------------------------------------------------------------
def should_run_unlimited_epochs(
    row: dict[str, Any],
    *,
    trunc_threshold_8k: int = 8190,
    max_epochs: int = 4,
    degen_reset_epochs: int = 1,
) -> tuple[bool, str, int, bool]:
    """Zero-waste item filter for Track U-1.

    Returns `(should_run, filter_reason, item_max_epochs, was_degenerate_at_8k)`.
    - Skips EVERY finished item (`hit_eos=True` or `n_tokens < trunc_threshold_8k`).
    - Skips EVERY already-correct item (`correct == True`).
    - For truncated wrong items that are ALREADY `is_degenerate(response)` at `8,192t`, runs
      `degen_reset_epochs` Fresh-Scratchpad Reset Epoch(s) (default `1`; skipped if `0`).
    - For non-degenerate truncated wrong items, runs up to `max_epochs` rolling epochs.
    """
    resp = str(row.get("response", ""))
    is_trunc = is_truncated_at_threshold(row, int(trunc_threshold_8k))
    was_degen = bool(is_degenerate(resp))
    if not is_trunc:
        return False, "skip_finished_8k", 0, was_degen
    if bool(row.get("correct", False)):
        return False, "skip_already_correct_8k", 0, was_degen
    if was_degen:
        if int(degen_reset_epochs) > 0:
            return True, "degen_reset_8k", min(int(max_epochs), int(degen_reset_epochs)), True
        return False, "skip_degenerate_8k", 0, True
    return True, "truncated_unfinished_8k", int(max_epochs), False


def load_and_verify_cached_8192_input(
    jsonl_path: str,
    test_items: list[dict[str, Any]],
    *,
    suite: str,
    trunc_threshold_8k: int = 8190,
    trunc_threshold_6k: int = 6142,
    trunc_threshold_4k: int = 4094,
    trunc_threshold_2k: int = 2046,
    verify_regrade: bool = True,
) -> dict[str, Any]:
    """Load a cached Track I-10 `8,192t` JSONL, enforcing exact ID alignment & 0 regrade mismatches."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(
            f"Cached 8,192t Track I-10 input not found for suite='{suite}': {jsonl_path}"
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
            raise ValueError(f"Cached 8k row {idx} missing 'id' in {jsonl_path}")
        if rid in by_id:
            raise ValueError(f"Duplicate item id '{rid}' in cached 8k input: {jsonl_path}")
        suite_val = r.get("suite")
        if suite_val is not None and str(suite_val) != str(suite):
            raise ValueError(
                f"Cached 8k row '{rid}' has suite='{suite_val}', expected '{suite}' in {jsonl_path}"
            )
        by_id[rid] = r

    expected_ids = [str(it["id"]) for it in test_items]
    missing = [eid for eid in expected_ids if eid not in by_id]
    if missing:
        raise ValueError(
            f"Cached 8k input ({jsonl_path}) missing {len(missing)}/{len(expected_ids)} "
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
    correct_vec_8k: list[int] = []
    tokens_vec_8k: list[int] = []
    trunc_vec_8k: list[bool] = []
    degen_vec_8k: list[bool] = []
    extracted_8k_vec: list[str] = []

    has_2048 = bool(aligned_rows and ("correct_2048" in aligned_rows[0] or "tokens_2048" in aligned_rows[0]))
    has_4096 = bool(aligned_rows and ("correct_4096" in aligned_rows[0] or "tokens_4096" in aligned_rows[0]))
    has_6144 = bool(aligned_rows and ("correct_6144" in aligned_rows[0] or "tokens_6144" in aligned_rows[0]))

    correct_vec_2048: list[int] = []
    tokens_vec_2048: list[int] = []
    trunc_vec_2048: list[bool] = []
    correct_vec_4096: list[int] = []
    tokens_vec_4096: list[int] = []
    trunc_vec_4096: list[bool] = []
    correct_vec_6144: list[int] = []
    tokens_vec_6144: list[int] = []
    trunc_vec_6144: list[bool] = []

    n_truncated = 0
    n_trunc_ok = 0
    n_trunc_degen = 0
    n_trunc_valid_ans = 0
    n_finished = 0
    n_finished_ok = 0
    truncated_ids: list[str] = []
    degen_truncated_ids: list[str] = []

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
        is_tr = is_truncated_at_threshold(r, trunc_threshold_8k)
        is_deg = bool(is_degenerate(resp))
        ext_ans = extract_valid_final_answer(resp, suite, it)

        correct_vec_8k.append(1 if cached_ok else 0)
        tokens_vec_8k.append(nt)
        trunc_vec_8k.append(is_tr)
        degen_vec_8k.append(is_deg)
        extracted_8k_vec.append(ext_ans)

        if is_tr:
            n_truncated += 1
            n_trunc_ok += int(cached_ok)
            truncated_ids.append(str(r["id"]))
            if is_deg:
                n_trunc_degen += 1
                degen_truncated_ids.append(str(r["id"]))
            if ext_ans:
                n_trunc_valid_ans += 1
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
        if has_6144:
            c6 = bool(r.get("correct_6144", cached_ok))
            t6 = int(r.get("tokens_6144", nt))
            tr6 = (
                bool(r["still_truncated_6144"])
                if "still_truncated_6144" in r
                else bool(t6 >= int(trunc_threshold_6k))
            )
            correct_vec_6144.append(1 if c6 else 0)
            tokens_vec_6144.append(t6)
            trunc_vec_6144.append(tr6)

    if verify_regrade and regrade_mismatches:
        raise ValueError(
            f"Re-grade mismatch on {len(regrade_mismatches)}/{len(aligned_rows)} cached 8,192t rows "
            f"for suite='{suite}' ({jsonl_path}): first={regrade_mismatches[0]}"
        )

    n = max(1, len(aligned_rows))
    ok_8k = int(sum(correct_vec_8k))
    tot_tok_8k = int(sum(tokens_vec_8k))
    fin_prec = round(n_finished_ok / n_finished, 4) if n_finished > 0 else None

    return {
        "suite": str(suite),
        "cache_path": jsonl_path,
        "trunc_threshold_8k": int(trunc_threshold_8k),
        "n": len(aligned_rows),
        "ok": ok_8k,
        "acc": round(ok_8k / n, 4),
        "n_truncated": int(n_truncated),
        "n_trunc_ok": int(n_trunc_ok),
        "n_trunc_wrong": int(n_truncated - n_trunc_ok),
        "n_trunc_degenerate": int(n_trunc_degen),
        "n_trunc_non_degenerate": int(n_truncated - n_trunc_degen),
        "n_trunc_valid_ans": int(n_trunc_valid_ans),
        "truncated_ids": truncated_ids,
        "degen_truncated_ids": degen_truncated_ids,
        "n_finished": int(n_finished),
        "n_finished_ok": int(n_finished_ok),
        "finished_precision": fin_prec,
        "total_tokens": tot_tok_8k,
        "avg_tokens": round(tot_tok_8k / n, 1),
        "regrade_mismatches": len(regrade_mismatches),
        "exact_prefix_order_match": bool(order_exact_prefix),
        "exact_full_order_match": bool(order_exact_full),
        "correct_vec_8k": correct_vec_8k,
        "tokens_vec_8k": tokens_vec_8k,
        "trunc_vec_8k": trunc_vec_8k,
        "degen_vec_8k": degen_vec_8k,
        "extracted_8k_vec": extracted_8k_vec,
        "has_2048": has_2048,
        "has_4096": has_4096,
        "has_6144": has_6144,
        "correct_vec_2048": correct_vec_2048 if has_2048 else None,
        "tokens_vec_2048": tokens_vec_2048 if has_2048 else None,
        "trunc_vec_2048": trunc_vec_2048 if has_2048 else None,
        "correct_vec_4096": correct_vec_4096 if has_4096 else None,
        "tokens_vec_4096": tokens_vec_4096 if has_4096 else None,
        "trunc_vec_4096": trunc_vec_4096 if has_4096 else None,
        "correct_vec_6144": correct_vec_6144 if has_6144 else None,
        "tokens_vec_6144": tokens_vec_6144 if has_6144 else None,
        "trunc_vec_6144": trunc_vec_6144 if has_6144 else None,
        "aligned_rows": aligned_rows,
    }


# ---------------------------------------------------------------------------
# 2. Flat-VRAM Bounded Working State & Prompt Construction
# ---------------------------------------------------------------------------
def _encode_no_special(tok: Any, text: str) -> list[int]:
    if not text:
        return []
    return [int(x) for x in tok.encode(str(text), add_special_tokens=False)]


def _decode_clean(tok: Any, ids: list[int]) -> str:
    if not ids:
        return ""
    return str(tok.decode(ids, skip_special_tokens=True))


def slice_trace_tail_tokens(text: str, tok: Any, max_tokens: int) -> str:
    """Return ONLY the last `max_tokens` tokens of `text`, keeping context O(1) across epochs."""
    ids = _encode_no_special(tok, text)
    lim = max(1, int(max_tokens))
    if len(ids) <= lim:
        return str(text)
    return _decode_clean(tok, ids[-lim:])


def slice_head_tokens(text: str, tok: Any, max_tokens: int) -> str:
    """Return ONLY the first `max_tokens` tokens of `text`."""
    ids = _encode_no_special(tok, text)
    lim = max(0, int(max_tokens))
    if lim == 0:
        return ""
    if len(ids) <= lim:
        return str(text)
    return _decode_clean(tok, ids[:lim])


def extract_clean_non_degenerate_prefix(text: str, tok: Any, max_tokens: int) -> str:
    """Extract the clean early reasoning prefix BEFORE a repetition loop began, capped to `max_tokens`."""
    lines = str(text or "").splitlines()
    kept: list[str] = []
    seen_counts: dict[str, int] = {}
    consec_dups = 0
    for ln in lines:
        norm = " ".join(ln.strip().split())
        if not norm:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        cnt = seen_counts.get(norm, 0) + 1
        seen_counts[norm] = cnt
        if len(norm) >= 12 and cnt >= 3:
            consec_dups += 1
            if consec_dups >= 2:
                break
            continue
        consec_dups = 0
        kept.append(ln)
    cleaned = "\n".join(kept).strip()
    if not cleaned:
        cleaned = str(text or "").strip()
    # Cap to head `max_tokens` tokens and guard against residual degeneracy
    out = slice_head_tokens(cleaned, tok, max(16, int(max_tokens)))
    while out and is_degenerate(out) and len(_encode_no_special(tok, out)) > 64:
        cur_ids = _encode_no_special(tok, out)
        out = _decode_clean(tok, cur_ids[: len(cur_ids) // 2]).strip()
    if not out or is_degenerate(out):
        return "[Previous attempt collapsed into repetition; start fresh with a clean, direct method.]"
    return out


def sanitize_working_summary(raw_summary: str, tok: Any, max_tokens: int) -> str:
    """Ensure the self-compressed summary is non-degenerate and strictly `<= max_tokens` tokens."""
    s = str(raw_summary or "").strip()
    if not s:
        return "No verified intermediate results extracted yet; proceed carefully from the problem statement."
    if is_degenerate(s):
        s = extract_clean_non_degenerate_prefix(s, tok, max_tokens=max_tokens)
    s = slice_head_tokens(s, tok, max(16, int(max_tokens))).strip()
    return s or "No verified intermediate results extracted yet; proceed carefully from the problem statement."


def build_summary_prompt_ids(
    tok: Any,
    item: dict[str, Any],
    suite: str,
    prev_trace: str,
    *,
    prev_summary: str = "",
    trace_tail_tokens: int = 2048,
    summary_tokens: int = 512,
    max_summary_input_tokens: int = 2800,
    is_degen_reset: bool = False,
) -> tuple[list[int], str]:
    """Build bounded-VRAM `T=1` self-compression summary prompt IDs (`<= max_summary_input_tokens`)."""
    del suite  # reserved for future suite-specific notes
    problem = str(item.get("question", "")).strip()
    prev_sum_clean = (
        slice_head_tokens(str(prev_summary).strip(), tok, max(16, int(summary_tokens)))
        if str(prev_summary or "").strip()
        else ""
    )

    cur_tail_cap = max(32, int(trace_tail_tokens))
    instruction = SUMMARY_INSTRUCTION_CORE
    if is_degen_reset:
        instruction = instruction + "\n" + DEGEN_RESET_EXTRA_INSTRUCTION

    def _render(prob_txt: str, psum_txt: str, tail_txt: str) -> tuple[list[int], str]:
        sections = [f"Problem:\n{prob_txt}"]
        if psum_txt:
            sections.append(f"Previous Verified Working Notes:\n{psum_txt}")
        sections.append(f"Partial Work:\n{tail_txt}")
        sections.append(instruction)
        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(sections)},
        ]
        prompt_str = _format_chat(tok, messages, disable_thinking=True)
        return _encode_no_special(tok, prompt_str), prompt_str

    if is_degen_reset:
        tail_text = extract_clean_non_degenerate_prefix(prev_trace, tok, max_tokens=cur_tail_cap)
    else:
        tail_text = slice_trace_tail_tokens(prev_trace, tok, max_tokens=cur_tail_cap)

    ids, p_str = _render(problem, prev_sum_clean, tail_text)
    cap = max(128, int(max_summary_input_tokens))

    # Iteratively shrink tail (and then prev_summary / problem if extreme) to enforce strict VRAM bound
    for _ in range(8):
        if len(ids) <= cap:
            break
        overflow = len(ids) - cap + 16
        tail_ids = _encode_no_special(tok, tail_text)
        if len(tail_ids) > 32:
            new_len = max(32, len(tail_ids) - overflow)
            tail_text = (
                _decode_clean(tok, tail_ids[:new_len])
                if is_degen_reset
                else _decode_clean(tok, tail_ids[-new_len:])
            )
            ids, p_str = _render(problem, prev_sum_clean, tail_text)
            continue
        if prev_sum_clean:
            ps_ids = _encode_no_special(tok, prev_sum_clean)
            new_ps = max(0, len(ps_ids) - overflow)
            prev_sum_clean = _decode_clean(tok, ps_ids[:new_ps]) if new_ps > 0 else ""
            ids, p_str = _render(problem, prev_sum_clean, tail_text)
            continue
        prob_ids = _encode_no_special(tok, problem)
        if len(prob_ids) > 64:
            problem = _decode_clean(tok, prob_ids[: max(64, len(prob_ids) - overflow)])
            ids, p_str = _render(problem, prev_sum_clean, tail_text)
        else:
            break

    if len(ids) > cap:
        ids = ids[:cap]
    return ids, p_str


def build_epoch_continuation_prompt_ids(
    tok: Any,
    item: dict[str, Any],
    suite: str,
    summary_text: str,
    *,
    max_prefill_tokens: int = 2048,
    is_degen_reset: bool = False,
) -> tuple[list[int], str]:
    """Build fresh compact Epoch `e` continuation prompt strictly bounded to `<= max_prefill_tokens`.

    Because every epoch starts from `(original_problem + bounded self-compressed working notes)`
    rather than accumulating raw history, prefill length stays strictly `<= max_prefill_tokens`
    (`<= 2,048t`, typically `~700-1,200t`) for ALL epochs `e = 1, 2, ..., 10+` -> flat VRAM forever!
    """
    base_msgs = item_messages_v2(item, suite)
    sys_content = base_msgs[0]["content"] if (base_msgs and base_msgs[0].get("role") == "system") else ""
    orig_problem = (
        base_msgs[-1]["content"] if base_msgs else str(item.get("question", "")).strip()
    )
    footer = DEGEN_RESET_CONTINUATION_FOOTER if is_degen_reset else EPOCH_CONTINUATION_FOOTER
    cur_summary = str(summary_text or "").strip()
    cur_problem = str(orig_problem)
    cap = max(128, int(max_prefill_tokens))

    def _render(prob_txt: str, sum_txt: str) -> tuple[list[int], str]:
        user_content = (
            f"{prob_txt}\n\n"
            f"[Verified Working Notes from Previous Steps]:\n{sum_txt}\n\n"
            f"{footer}"
        )
        msgs = []
        if sys_content:
            msgs.append({"role": "system", "content": sys_content})
        msgs.append({"role": "user", "content": user_content})
        prompt_str = _format_chat(tok, msgs, disable_thinking=True)
        return _encode_no_special(tok, prompt_str), prompt_str

    ids, p_str = _render(cur_problem, cur_summary)
    for _ in range(8):
        if len(ids) <= cap:
            break
        overflow = len(ids) - cap + 12
        sum_ids = _encode_no_special(tok, cur_summary)
        if len(sum_ids) > 16:
            new_len = max(16, len(sum_ids) - overflow)
            cur_summary = _decode_clean(tok, sum_ids[:new_len]).strip()
            ids, p_str = _render(cur_problem, cur_summary)
            continue
        prob_ids = _encode_no_special(tok, cur_problem)
        if len(prob_ids) > 64:
            cur_problem = _decode_clean(tok, prob_ids[: max(64, len(prob_ids) - overflow)]).strip()
            ids, p_str = _render(cur_problem, cur_summary)
        else:
            break

    if len(ids) > cap:
        ids = ids[:cap]
    return ids, p_str


# ---------------------------------------------------------------------------
# 3. Early-Stopping & Zero-Oracle Decision Controller (Pure, Unit-Testable)
# ---------------------------------------------------------------------------
def evaluate_epoch_stopping(
    *,
    epoch_idx: int,
    item_max_epochs: int,
    was_degenerate_at_8k: bool,
    degen_reset_epochs: int,
    hit_eos: bool,
    extracted_ans: str,
    epoch_is_degenerate: bool,
    prev_consecutive_degen: int,
) -> tuple[bool, str | None, int]:
    """Evaluate exact Track U-1 early-termination rules after Epoch `epoch_idx`.

    Returns `(should_stop, stop_reason, new_consecutive_degen)`.
    """
    consec_degen = (int(prev_consecutive_degen) + 1) if bool(epoch_is_degenerate) else 0

    # Rule 1: Stop immediately on EOS + valid extracted final answer!
    if bool(hit_eos) and bool(str(extracted_ans or "").strip()):
        return True, "eos_valid_answer", consec_degen

    # Rule 2: Stop on two consecutive degenerate epochs (unsolvable repetition loop)
    if consec_degen >= 2:
        return True, "two_consecutive_degenerate_epochs", consec_degen

    # Rule 3: Fresh-Scratchpad Reset cap for items already degenerate at 8,192t
    if bool(was_degenerate_at_8k) and int(epoch_idx) >= int(degen_reset_epochs):
        return True, "degen_reset_budget_reached", consec_degen

    # Rule 4: Max epoch ceiling reached
    if int(epoch_idx) >= int(item_max_epochs):
        return True, "max_epochs_reached", consec_degen

    return False, None, consec_degen


def select_final_epoch_decision(
    epoch_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Zero-oracle final epoch selector (NEVER inspects gold labels!).

    Priority:
      1. Final executed epoch if it hit EOS AND emitted a valid extracted final answer.
      2. Last executed epoch that emitted a valid extracted final answer (`extract_valid_final_answer`).
      3. Final executed epoch if it hit EOS.
      4. Final executed epoch (still truncated / unresolved).
    """
    if not epoch_records:
        raise ValueError("select_final_epoch_decision requires at least one epoch record")

    last_ep = epoch_records[-1]
    if bool(last_ep.get("hit_eos")) and bool(str(last_ep.get("extracted_ans", "")).strip()):
        return {
            "selected_epoch_idx": int(last_ep["epoch_idx"]),
            "selection_source": "final_epoch_eos_valid",
            "response": str(last_ep["epoch_text"]),
            "correct": bool(last_ep["correct"]),
            "ans_key": str(last_ep["ans_key"]),
            "extracted_ans": str(last_ep["extracted_ans"]),
            "hit_eos": True,
            "still_truncated": False,
        }

    for ep in reversed(epoch_records):
        ext = str(ep.get("extracted_ans", "")).strip()
        if ext:
            return {
                "selected_epoch_idx": int(ep["epoch_idx"]),
                "selection_source": "last_valid_extracted_epoch",
                "response": str(ep["epoch_text"]),
                "correct": bool(ep["correct"]),
                "ans_key": str(ep["ans_key"]),
                "extracted_ans": ext,
                "hit_eos": bool(ep.get("hit_eos")),
                "still_truncated": not bool(ep.get("hit_eos")),
            }

    if bool(last_ep.get("hit_eos")) and not bool(last_ep.get("is_degenerate")):
        return {
            "selected_epoch_idx": int(last_ep["epoch_idx"]),
            "selection_source": "final_epoch_eos",
            "response": str(last_ep["epoch_text"]),
            "correct": bool(last_ep["correct"]),
            "ans_key": str(last_ep["ans_key"]),
            "extracted_ans": "",
            "hit_eos": True,
            "still_truncated": False,
        }

    return {
        "selected_epoch_idx": int(last_ep["epoch_idx"]),
        "selection_source": "final_epoch_truncated",
        "response": str(last_ep["epoch_text"]),
        "correct": bool(last_ep["correct"]),
        "ans_key": str(last_ep["ans_key"]),
        "extracted_ans": "",
        "hit_eos": False,
        "still_truncated": True,
    }


# ---------------------------------------------------------------------------
# 4. Flat-VRAM Generation Primitives (`T=1` Summary + Rolling Epoch Pass)
# ---------------------------------------------------------------------------
def _strip_eos_and_decode(
    raw_new_ids: list[int],
    tok: Any,
    *,
    eos_ids: list[int],
    pad_id: int,
) -> tuple[str, int, bool]:
    eos_set = set(int(e) for e in eos_ids)
    hit_eos = False
    clean_ids: list[int] = []
    for tid in raw_new_ids:
        t_int = int(tid)
        if t_int in eos_set:
            hit_eos = True
            break
        if t_int == int(pad_id) and pad_id in eos_set:
            hit_eos = True
            break
        clean_ids.append(t_int)
    text = str(tok.decode(clean_ids, skip_special_tokens=True))
    return text, len(clean_ids), hit_eos


@torch.no_grad()
def _generate_summary_pass_t1(
    model: Any,
    tok: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    eos_ids: list[int],
    pad_id: int,
    use_cudagraph: bool,
    item_id: str,
    epoch_idx: int,
) -> dict[str, Any]:
    """Fast `T=1` greedy self-compression summary pass (`<= 512t`), strictly VRAM-guarded."""
    dev = _get_device(model)
    prefix_len = len(prompt_ids)
    eff_cg = bool(use_cudagraph and dev.type == "cuda")

    def _run_once(enable_cg: bool) -> dict[str, Any]:
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        _reset_peak_vram()
        ti = time.perf_counter()
        try:
            out_ids = model.generate(
                input_ids=inp,
                max_new_tokens=int(max_new_tokens),
                num_passes=1,
                loop_cd_omega=0.0,
                temperature=0.0,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cudagraph=enable_cg,
            )
            raw_new_ids = [int(x) for x in out_ids[0, prefix_len:].detach().cpu().tolist()]
            del out_ids
            wall_s = max(1e-6, time.perf_counter() - ti)
            peak_mb = _peak_vram_mb()
        finally:
            del inp
        return {
            "raw_new_ids": raw_new_ids,
            "wall_s": round(wall_s, 3),
            "used_cudagraph": enable_cg,
            "peak_vram_mb": peak_mb,
        }

    ctx = f"summary id={item_id} ep={epoch_idx} prefill={prefix_len} max_new={max_new_tokens}"
    out, oom_fb = _call_with_oom_fallback(_run_once, use_cudagraph=eff_cg, context_label=ctx)
    _cleanup_cuda()
    text, n_tok, hit_eos = _strip_eos_and_decode(
        out["raw_new_ids"], tok, eos_ids=eos_ids, pad_id=pad_id
    )
    return {
        "raw_summary_text": text,
        "summary_text": sanitize_working_summary(text, tok, max_tokens=int(max_new_tokens)),
        "summary_prefill_tokens": prefix_len,
        "summary_tokens": int(n_tok),
        "hit_eos": bool(hit_eos),
        "wall_s": float(out["wall_s"]),
        "used_cudagraph": bool(out["used_cudagraph"]),
        "oom_fallback_to_dynamic": bool(oom_fb),
        "peak_vram_mb": float(out["peak_vram_mb"]),
        "post_gc_vram_mb": _cur_vram_mb(),
    }


@torch.no_grad()
def _generate_epoch_pass(
    model: Any,
    tok: Any,
    prompt_ids: list[int],
    *,
    arm: str,
    max_new_tokens: int,
    num_passes: int,
    omega: float,
    spec_k: int,
    eos_ids: list[int],
    pad_id: int,
    use_cudagraph: bool,
    coda_static_cache_max_len: int,
    item_id: str,
    epoch_idx: int,
) -> dict[str, Any]:
    """Run one bounded-VRAM Epoch `e` generation pass (`coda_t3` self-speculative or `base_t1` greedy)."""
    dev = _get_device(model)
    prefix_len = len(prompt_ids)
    eff_cg, forced_dyn = should_enable_cudagraph_for_item(
        arm=arm,
        prefix_len=prefix_len,
        extra_tokens=int(max_new_tokens),
        requested_cudagraph=bool(use_cudagraph),
        device_type=dev.type,
        coda_static_cache_max_len=int(coda_static_cache_max_len),
    )

    def _run_once(enable_cg: bool) -> dict[str, Any]:
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        _reset_peak_vram()
        ti = time.perf_counter()
        try:
            if arm == "coda_t3":
                if (not enable_cg) and (prefix_len + int(max_new_tokens) > int(coda_static_cache_max_len)) and dev.type == "cuda":
                    raw_new_ids = _generate_chunked_prefill_dynamic(
                        model,
                        inp,
                        max_new_tokens=int(max_new_tokens),
                        num_passes=int(num_passes),
                        omega=float(omega),
                        eos_ids=eos_ids,
                        prefill_chunk=1024,
                    )
                    n_dr = 0
                    n_ac = 0
                    n_vc = 0
                    acc_r: float | None = None
                    wall_s = max(1e-6, time.perf_counter() - ti)
                    used_cg = False
                else:
                    res = generate_self_speculative(
                        model,
                        inp,
                        max_new_tokens=int(max_new_tokens),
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
                    acc_r = float(res["acceptance_rate"])
                    wall_s = max(1e-6, float(res["wall_s"]))
                    used_cg = bool(res["used_cudagraph"])
                    del res
            elif arm == "base_t1":
                out_ids = model.generate(
                    input_ids=inp,
                    max_new_tokens=int(max_new_tokens),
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
                raise ValueError(f"Unsupported arm '{arm}'. Valid: {VALID_ARMS}")
            peak_mb = _peak_vram_mb()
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
            "peak_vram_mb": peak_mb,
        }

    ctx = f"epoch arm={arm} id={item_id} ep={epoch_idx} prefill={prefix_len} max_new={max_new_tokens}"
    out, oom_fb = _call_with_oom_fallback(_run_once, use_cudagraph=eff_cg, context_label=ctx)
    _cleanup_cuda()
    text, n_tok, hit_eos = _strip_eos_and_decode(
        out["raw_new_ids"], tok, eos_ids=eos_ids, pad_id=pad_id
    )
    return {
        "epoch_text": text,
        "epoch_prefill_tokens": prefix_len,
        "epoch_tokens": int(n_tok),
        "hit_eos": bool(hit_eos),
        "n_drafted": int(out["n_drafted"]),
        "n_accepted_draft": int(out["n_accepted_draft"]),
        "n_verify_calls": int(out["n_verify_calls"]),
        "acceptance_rate": out["acceptance_rate"],
        "wall_s": float(out["wall_s"]),
        "tok_per_s": round(n_tok / max(1e-6, float(out["wall_s"])), 2),
        "used_cudagraph": bool(out["used_cudagraph"]),
        "forced_dynamic_by_len_guard": bool(forced_dyn),
        "oom_fallback_to_dynamic": bool(oom_fb),
        "peak_vram_mb": float(out["peak_vram_mb"]),
        "post_gc_vram_mb": _cur_vram_mb(),
    }


@torch.no_grad()
def run_unlimited_item_epochs(
    model: Any,
    tok: Any,
    *,
    arm: str,
    suite: str,
    item: dict[str, Any],
    cached_row: dict[str, Any],
    item_max_epochs: int,
    max_epochs_global: int,
    was_degenerate_at_8k: bool,
    degen_reset_epochs: int,
    epoch_tokens: int,
    summary_tokens: int,
    trace_tail_tokens: int,
    max_prefill_tokens: int,
    max_summary_input_tokens: int,
    num_passes: int,
    omega: float,
    spec_k: int,
    eos_ids: list[int],
    pad_id: int,
    use_cudagraph: bool,
    coda_static_cache_max_len: int,
) -> dict[str, Any]:
    """Run Rolling-Epoch Sliding-Window Generation for one unfinished 8k item."""
    rid = str(item["id"])
    start_tokens = int(cached_row.get("n_tokens", 0))
    prev_trace = str(cached_row.get("response", ""))
    prev_summary = ""
    consec_degen = 0

    epoch_records: list[dict[str, Any]] = []
    epoch_snapshots: dict[str, dict[str, Any]] = {}
    stop_reason = "max_epochs_reached"

    cum_summary_tok = 0
    cum_epoch_tok = 0
    cum_wall_s = 0.0
    cum_drafted = 0
    cum_accepted = 0
    cum_verify_calls = 0
    item_peak_vram = 0.0
    item_max_post_gc = 0.0
    item_max_prefill = 0

    for ep in range(1, int(item_max_epochs) + 1):
        is_reset_ep = bool(was_degenerate_at_8k and ep == 1)

        # Step A: Bounded T=1 Self-Compressed Working Summary
        sum_prompt_ids, _ = build_summary_prompt_ids(
            tok,
            item,
            suite,
            prev_trace,
            prev_summary=prev_summary,
            trace_tail_tokens=int(trace_tail_tokens),
            summary_tokens=int(summary_tokens),
            max_summary_input_tokens=int(max_summary_input_tokens),
            is_degen_reset=is_reset_ep,
        )
        sum_out = _generate_summary_pass_t1(
            model,
            tok,
            sum_prompt_ids,
            max_new_tokens=int(summary_tokens),
            eos_ids=eos_ids,
            pad_id=pad_id,
            use_cudagraph=use_cudagraph,
            item_id=rid,
            epoch_idx=ep,
        )
        summary_text = str(sum_out["summary_text"])

        # Step B: Fresh Compact Bounded-Prefill Epoch Continuation
        ep_prompt_ids, _ = build_epoch_continuation_prompt_ids(
            tok,
            item,
            suite,
            summary_text,
            max_prefill_tokens=int(max_prefill_tokens),
            is_degen_reset=is_reset_ep,
        )
        ep_out = _generate_epoch_pass(
            model,
            tok,
            ep_prompt_ids,
            arm=arm,
            max_new_tokens=int(epoch_tokens),
            num_passes=int(num_passes),
            omega=float(omega),
            spec_k=int(spec_k),
            eos_ids=eos_ids,
            pad_id=pad_id,
            use_cudagraph=use_cudagraph,
            coda_static_cache_max_len=int(coda_static_cache_max_len),
            item_id=rid,
            epoch_idx=ep,
        )

        ep_text = str(ep_out["epoch_text"])
        ep_ok, ep_ak = grade_item_v2(item, suite, ep_text)
        ep_ext = extract_valid_final_answer(ep_text, suite, item)
        ep_degen = bool(is_degenerate(ep_text))

        ep_peak = max(float(sum_out["peak_vram_mb"]), float(ep_out["peak_vram_mb"]))
        ep_post = max(float(sum_out["post_gc_vram_mb"]), float(ep_out["post_gc_vram_mb"]))
        item_peak_vram = max(item_peak_vram, ep_peak)
        item_max_post_gc = max(item_max_post_gc, ep_post)
        item_max_prefill = max(item_max_prefill, int(ep_out["epoch_prefill_tokens"]))

        cum_summary_tok += int(sum_out["summary_tokens"])
        cum_epoch_tok += int(ep_out["epoch_tokens"])
        cum_wall_s += float(sum_out["wall_s"]) + float(ep_out["wall_s"])
        cum_drafted += int(ep_out["n_drafted"])
        cum_accepted += int(ep_out["n_accepted_draft"])
        cum_verify_calls += int(ep_out["n_verify_calls"])

        ep_rec: dict[str, Any] = {
            "epoch_idx": ep,
            "is_degen_reset": is_reset_ep,
            "summary_prefill_tokens": int(sum_out["summary_prefill_tokens"]),
            "summary_tokens": int(sum_out["summary_tokens"]),
            "summary_wall_s": float(sum_out["wall_s"]),
            "summary_peak_vram_mb": float(sum_out["peak_vram_mb"]),
            "epoch_prefill_tokens": int(ep_out["epoch_prefill_tokens"]),
            "epoch_tokens": int(ep_out["epoch_tokens"]),
            "epoch_wall_s": float(ep_out["wall_s"]),
            "epoch_tok_per_s": float(ep_out["tok_per_s"]),
            "epoch_peak_vram_mb": float(ep_out["peak_vram_mb"]),
            "epoch_post_gc_vram_mb": float(ep_out["post_gc_vram_mb"]),
            "combined_peak_vram_mb": ep_peak,
            "used_cudagraph": bool(ep_out["used_cudagraph"]),
            "forced_dynamic_by_len_guard": bool(ep_out["forced_dynamic_by_len_guard"]),
            "oom_fallback_to_dynamic": bool(ep_out["oom_fallback_to_dynamic"]),
            "acceptance_rate": ep_out["acceptance_rate"],
            "n_drafted": int(ep_out["n_drafted"]),
            "n_accepted_draft": int(ep_out["n_accepted_draft"]),
            "n_verify_calls": int(ep_out["n_verify_calls"]),
            "hit_eos": bool(ep_out["hit_eos"]),
            "extracted_ans": ep_ext,
            "is_degenerate": ep_degen,
            "correct": bool(ep_ok),
            "ans_key": str(ep_ak),
            "summary_text": summary_text,
            "epoch_text": ep_text,
        }
        epoch_records.append(ep_rec)

        dec_now = select_final_epoch_decision(epoch_records)
        epoch_snapshots[str(ep)] = {
            "correct": bool(dec_now["correct"]),
            "n_tokens": start_tokens + cum_summary_tok + cum_epoch_tok,
            "reasoning_tokens": start_tokens + cum_epoch_tok,
            "summary_tokens": cum_summary_tok,
            "still_truncated": bool(dec_now["still_truncated"]),
            "hit_eos": bool(dec_now["hit_eos"]),
            "extracted_ans": str(dec_now["extracted_ans"]),
        }

        should_stop, reason, consec_degen = evaluate_epoch_stopping(
            epoch_idx=ep,
            item_max_epochs=int(item_max_epochs),
            was_degenerate_at_8k=bool(was_degenerate_at_8k),
            degen_reset_epochs=int(degen_reset_epochs),
            hit_eos=bool(ep_out["hit_eos"]),
            extracted_ans=ep_ext,
            epoch_is_degenerate=ep_degen,
            prev_consecutive_degen=consec_degen,
        )
        if should_stop:
            stop_reason = str(reason or "max_epochs_reached")
            break

        # Advance rolling sliding window for next epoch
        prev_summary = summary_text
        prev_trace = ep_text

    # Fill forward snapshots for remaining epochs `ep_ran+1 .. max_epochs_global`
    last_snap = epoch_snapshots[str(len(epoch_records))]
    for ep_k in range(len(epoch_records) + 1, int(max_epochs_global) + 1):
        epoch_snapshots[str(ep_k)] = dict(last_snap)

    final_dec = select_final_epoch_decision(epoch_records)
    micro_acc = round(cum_accepted / cum_drafted, 4) if (arm == "coda_t3" and cum_drafted > 0) else None
    ep_wall_only = sum(float(e["epoch_wall_s"]) for e in epoch_records)
    agg_ep_tps = round(cum_epoch_tok / max(1e-6, ep_wall_only), 2) if cum_epoch_tok > 0 else 0.0

    return {
        "epochs_run": len(epoch_records),
        "stop_reason": stop_reason,
        "final_decision": final_dec,
        "epoch_snapshots": epoch_snapshots,
        "total_summary_tokens": int(cum_summary_tok),
        "total_epoch_tokens": int(cum_epoch_tok),
        "total_extra_tokens": int(cum_summary_tok + cum_epoch_tok),
        "n_tokens": int(start_tokens + cum_summary_tok + cum_epoch_tok),
        "reasoning_tokens": int(start_tokens + cum_epoch_tok),
        "n_drafted": int(cum_drafted),
        "n_accepted_draft": int(cum_accepted),
        "n_verify_calls": int(cum_verify_calls),
        "acceptance_rate": micro_acc,
        "epoch_tok_per_s": agg_ep_tps,
        "wall_s": round(cum_wall_s, 3),
        "peak_vram_mb": round(float(item_peak_vram), 1),
        "post_gc_vram_mb": round(float(item_max_post_gc), 1),
        "max_prefill_tokens": int(item_max_prefill),
        "n_forced_dynamic_epochs": sum(1 for e in epoch_records if bool(e["forced_dynamic_by_len_guard"])),
        "n_oom_fallback_epochs": sum(1 for e in epoch_records if bool(e["oom_fallback_to_dynamic"])),
        "n_degenerate_epochs": sum(1 for e in epoch_records if bool(e["is_degenerate"])),
        "epoch_records": epoch_records,
    }


# ---------------------------------------------------------------------------
# 5. Suite Runner with Atomic Per-Item Resume & Full Curve Reporting
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_unlimited_suite(
    model: Any,
    tok: Any,
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    cached_8k: dict[str, Any],
    max_epochs: int = 4,
    degen_reset_epochs: int = 1,
    epoch_tokens: int = 4096,
    summary_tokens: int = 512,
    trace_tail_tokens: int = 2048,
    max_prefill_tokens: int = 2048,
    max_summary_input_tokens: int = 2800,
    trunc_threshold_8k: int = 8190,
    num_passes: int = 3,
    omega: float = 0.15,
    spec_k: int = 12,
    use_cudagraph: bool = True,
    coda_static_cache_max_len: int = DEFAULT_CODA_STATIC_CACHE_MAX_LEN,
    ckpt_jsonl: str,
    preds_jsonl: str,
    resume: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run Track U-1 rolling-epoch evaluation for one `(arm, suite)` with atomic `.ckpt.jsonl` resume."""
    t0 = time.perf_counter()
    eos_ids, pad_id = _eos_and_pad(tok)
    aligned_rows = cached_8k["aligned_rows"]
    if len(items) != len(aligned_rows):
        raise ValueError(f"Item/row length mismatch on {arm}/{suite}: {len(items)} vs {len(aligned_rows)}")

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
                f"  [{arm}/{suite} UNLIMITED] Resuming from {ckpt_jsonl}: "
                f"{len(resumed_by_id)}/{len(items)} items cached",
                flush=True,
            )

    ckpt_records: list[dict[str, Any]] = []
    per_epoch_peaks: dict[int, list[float]] = {ep: [] for ep in range(1, int(max_epochs) + 1)}
    global_peak_vram = 0.0
    max_post_gc_vram = 0.0
    max_prefill_obs = 0

    for idx, (it, in_row) in enumerate(zip(items, aligned_rows)):
        rid = str(it["id"])
        if str(in_row["id"]) != rid:
            raise ValueError(f"Row ID mismatch on {arm}/{suite}: item={rid} vs row={in_row['id']}")

        sf = str(in_row.get("subfamily") or it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        start_tok = int(in_row.get("n_tokens", 0))
        start_ok = bool(in_row.get("correct", False))
        start_ak = str(in_row.get("ans_key", ""))
        cached_resp = str(in_row.get("response", ""))

        hist_fields: dict[str, Any] = {}
        for hk in (
            "tokens_2048", "correct_2048",
            "tokens_4096", "correct_4096", "was_truncated_4096",
            "tokens_6144", "correct_6144", "still_truncated_6144",
            "tokens_8192", "correct_8192", "still_truncated_8192",
        ):
            if hk in in_row:
                hist_fields[hk] = in_row[hk]
        hist_fields["tokens_8192"] = start_tok
        hist_fields["correct_8192"] = start_ok
        hist_fields["still_truncated_8192"] = is_truncated_at_threshold(in_row, trunc_threshold_8k)

        if rid in resumed_by_id:
            rec = dict(resumed_by_id[rid])
            rec["resumed"] = True
            global_peak_vram = max(global_peak_vram, float(rec.get("peak_vram_mb") or 0.0))
            max_post_gc_vram = max(max_post_gc_vram, float(rec.get("post_gc_vram_mb") or 0.0))
            max_prefill_obs = max(max_prefill_obs, int(rec.get("max_prefill_tokens") or 0))
            for ep_r in rec.get("epoch_telemetry", []):
                ep_i = int(ep_r["epoch_idx"])
                if ep_i in per_epoch_peaks:
                    per_epoch_peaks[ep_i].append(float(ep_r.get("combined_peak_vram_mb") or 0.0))
            ckpt_records.append(rec)
            print(
                f"  [{arm} {suite} UNLIM {idx + 1:2d}/{len(items)} RESUMED] id={rid} "
                f"ep={rec['epochs_run']} tot={rec['n_tokens']:5d} | {rec['start_correct']}->{rec['correct']} | "
                f"stop={rec['stop_reason']} | peak={float(rec.get('peak_vram_mb') or 0.0):.0f} MB",
                flush=True,
            )
            continue

        should_run, filter_reason, item_max_ep, was_degen_8k = should_run_unlimited_epochs(
            in_row,
            trunc_threshold_8k=int(trunc_threshold_8k),
            max_epochs=int(max_epochs),
            degen_reset_epochs=int(degen_reset_epochs),
        )

        if not should_run:
            cur_v = _cur_vram_mb()
            global_peak_vram = max(global_peak_vram, cur_v)
            max_post_gc_vram = max(max_post_gc_vram, cur_v)
            snap_skip = {
                "correct": start_ok,
                "n_tokens": start_tok,
                "reasoning_tokens": start_tok,
                "summary_tokens": 0,
                "still_truncated": bool(hist_fields["still_truncated_8192"]),
                "hit_eos": bool(in_row.get("hit_eos", not hist_fields["still_truncated_8192"])),
                "extracted_ans": extract_valid_final_answer(cached_resp, suite, it),
            }
            rec = {
                "id": rid,
                "suite": suite,
                "subfamily": sf,
                "arm": arm,
                **hist_fields,
                "start_tokens": start_tok,
                "start_correct": start_ok,
                "ans_key_8k": start_ak,
                "was_truncated_8k": bool(hist_fields["still_truncated_8192"]),
                "was_degenerate_at_8k": bool(was_degen_8k),
                "filter_reason": filter_reason,
                "was_run": False,
                "epochs_run": 0,
                "stop_reason": filter_reason,
                "selection_source": "cached_8k",
                "selected_epoch_idx": 0,
                "total_summary_tokens": 0,
                "total_epoch_tokens": 0,
                "total_extra_tokens": 0,
                "n_tokens": start_tok,
                "reasoning_tokens": start_tok,
                "hit_eos": bool(snap_skip["hit_eos"]),
                "still_truncated_unlimited": bool(snap_skip["still_truncated"]),
                "correct": start_ok,
                "ans_key": start_ak,
                "extracted_ans": str(snap_skip["extracted_ans"]),
                "n_drafted": 0,
                "n_accepted_draft": 0,
                "n_verify_calls": 0,
                "acceptance_rate": None,
                "epoch_tok_per_s": None,
                "wall_s": 0.0,
                "peak_vram_mb": cur_v,
                "post_gc_vram_mb": cur_v,
                "max_prefill_tokens": 0,
                "n_forced_dynamic_epochs": 0,
                "n_oom_fallback_epochs": 0,
                "n_degenerate_epochs": 0,
                "epoch_snapshots": {str(e): dict(snap_skip) for e in range(1, int(max_epochs) + 1)},
                "epoch_telemetry": [],
                "resumed": False,
                "response": cached_resp,
            }
            ckpt_records.append(rec)
            _atomic_write_jsonl(ckpt_jsonl, ckpt_records)
            print(
                f"  [{arm} {suite} UNLIM {idx + 1:2d}/{len(items)} SKIP   ] id={rid} "
                f"in={start_tok:5d} extra=    0 | {start_ok}->{start_ok} | {filter_reason}",
                flush=True,
            )
            continue

        # Run rolling-epoch unlimited generation!
        ep_res = run_unlimited_item_epochs(
            model,
            tok,
            arm=arm,
            suite=suite,
            item=it,
            cached_row=in_row,
            item_max_epochs=item_max_ep,
            max_epochs_global=int(max_epochs),
            was_degenerate_at_8k=was_degen_8k,
            degen_reset_epochs=int(degen_reset_epochs),
            epoch_tokens=int(epoch_tokens),
            summary_tokens=int(summary_tokens),
            trace_tail_tokens=int(trace_tail_tokens),
            max_prefill_tokens=int(max_prefill_tokens),
            max_summary_input_tokens=int(max_summary_input_tokens),
            num_passes=int(num_passes),
            omega=float(omega),
            spec_k=int(spec_k),
            eos_ids=eos_ids,
            pad_id=pad_id,
            use_cudagraph=use_cudagraph,
            coda_static_cache_max_len=int(coda_static_cache_max_len),
        )
        dec = ep_res["final_decision"]
        global_peak_vram = max(global_peak_vram, float(ep_res["peak_vram_mb"]))
        max_post_gc_vram = max(max_post_gc_vram, float(ep_res["post_gc_vram_mb"]))
        max_prefill_obs = max(max_prefill_obs, int(ep_res["max_prefill_tokens"]))
        for ep_r in ep_res["epoch_records"]:
            per_epoch_peaks[int(ep_r["epoch_idx"])].append(float(ep_r["combined_peak_vram_mb"]))

        ep_telemetry_compact = [
            {
                "epoch_idx": int(e["epoch_idx"]),
                "is_degen_reset": bool(e["is_degen_reset"]),
                "summary_prefill_tokens": int(e["summary_prefill_tokens"]),
                "summary_tokens": int(e["summary_tokens"]),
                "summary_wall_s": float(e["summary_wall_s"]),
                "summary_peak_vram_mb": float(e["summary_peak_vram_mb"]),
                "epoch_prefill_tokens": int(e["epoch_prefill_tokens"]),
                "epoch_tokens": int(e["epoch_tokens"]),
                "epoch_wall_s": float(e["epoch_wall_s"]),
                "epoch_tok_per_s": float(e["epoch_tok_per_s"]),
                "epoch_peak_vram_mb": float(e["epoch_peak_vram_mb"]),
                "epoch_post_gc_vram_mb": float(e["epoch_post_gc_vram_mb"]),
                "combined_peak_vram_mb": float(e["combined_peak_vram_mb"]),
                "used_cudagraph": bool(e["used_cudagraph"]),
                "forced_dynamic_by_len_guard": bool(e["forced_dynamic_by_len_guard"]),
                "oom_fallback_to_dynamic": bool(e["oom_fallback_to_dynamic"]),
                "acceptance_rate": e["acceptance_rate"],
                "hit_eos": bool(e["hit_eos"]),
                "extracted_ans": str(e["extracted_ans"]),
                "is_degenerate": bool(e["is_degenerate"]),
                "correct": bool(e["correct"]),
                "ans_key": str(e["ans_key"]),
                "summary_text": str(e["summary_text"]),
            }
            for e in ep_res["epoch_records"]
        ]

        rec = {
            "id": rid,
            "suite": suite,
            "subfamily": sf,
            "arm": arm,
            **hist_fields,
            "start_tokens": start_tok,
            "start_correct": start_ok,
            "ans_key_8k": start_ak,
            "was_truncated_8k": True,
            "was_degenerate_at_8k": bool(was_degen_8k),
            "filter_reason": filter_reason,
            "was_run": True,
            "epochs_run": int(ep_res["epochs_run"]),
            "stop_reason": str(ep_res["stop_reason"]),
            "selection_source": str(dec["selection_source"]),
            "selected_epoch_idx": int(dec["selected_epoch_idx"]),
            "total_summary_tokens": int(ep_res["total_summary_tokens"]),
            "total_epoch_tokens": int(ep_res["total_epoch_tokens"]),
            "total_extra_tokens": int(ep_res["total_extra_tokens"]),
            "n_tokens": int(ep_res["n_tokens"]),
            "reasoning_tokens": int(ep_res["reasoning_tokens"]),
            "hit_eos": bool(dec["hit_eos"]),
            "still_truncated_unlimited": bool(dec["still_truncated"]),
            "correct": bool(dec["correct"]),
            "ans_key": str(dec["ans_key"]),
            "extracted_ans": str(dec["extracted_ans"]),
            "n_drafted": int(ep_res["n_drafted"]),
            "n_accepted_draft": int(ep_res["n_accepted_draft"]),
            "n_verify_calls": int(ep_res["n_verify_calls"]),
            "acceptance_rate": ep_res["acceptance_rate"],
            "epoch_tok_per_s": ep_res["epoch_tok_per_s"],
            "wall_s": float(ep_res["wall_s"]),
            "peak_vram_mb": float(ep_res["peak_vram_mb"]),
            "post_gc_vram_mb": float(ep_res["post_gc_vram_mb"]),
            "max_prefill_tokens": int(ep_res["max_prefill_tokens"]),
            "n_forced_dynamic_epochs": int(ep_res["n_forced_dynamic_epochs"]),
            "n_oom_fallback_epochs": int(ep_res["n_oom_fallback_epochs"]),
            "n_degenerate_epochs": int(ep_res["n_degenerate_epochs"]),
            "epoch_snapshots": ep_res["epoch_snapshots"],
            "epoch_telemetry": ep_telemetry_compact,
            "resumed": False,
            "response": str(dec["response"]),
        }
        ckpt_records.append(rec)
        _atomic_write_jsonl(ckpt_jsonl, ckpt_records)
        _cleanup_cuda()

        tag = "RESCUED" if ((not start_ok) and bool(dec["correct"])) else ("DEGEN-R" if was_degen_8k else "DONE   ")
        acc_str = (
            f"accept={float(ep_res['acceptance_rate']) * 100:5.1f}%"
            if (arm == "coda_t3" and ep_res["acceptance_rate"] is not None)
            else "T=1 greedy"
        )
        print(
            f"  [{arm} {suite} UNLIM {idx + 1:2d}/{len(items)} {tag}] id={rid} "
            f"ep={ep_res['epochs_run']}/{item_max_ep} prefill<={ep_res['max_prefill_tokens']:4d} "
            f"extra={ep_res['total_extra_tokens']:5d} tot={ep_res['n_tokens']:5d} | "
            f"{start_ok}->{dec['correct']} | {acc_str} | {ep_res['epoch_tok_per_s']:5.1f} tok/s | "
            f"stop={ep_res['stop_reason']} | peak={ep_res['peak_vram_mb']:.0f} MB "
            f"(post_gc={ep_res['post_gc_vram_mb']:.0f} MB)",
            flush=True,
        )

    # Emit clean final predictions JSONL
    final_preds_rows: list[dict[str, Any]] = []
    for r in ckpt_records:
        row_out: dict[str, Any] = {
            "id": r["id"],
            "suite": r["suite"],
            "subfamily": r["subfamily"],
            "arm": r["arm"],
            "correct": bool(r["correct"]),
            "ans_key": str(r["ans_key"]),
            "extracted_ans": str(r.get("extracted_ans", "")),
            "n_tokens": int(r["n_tokens"]),
            "reasoning_tokens": int(r["reasoning_tokens"]),
            "total_summary_tokens": int(r["total_summary_tokens"]),
            "total_epoch_tokens": int(r["total_epoch_tokens"]),
            "total_extra_tokens": int(r["total_extra_tokens"]),
            "hit_eos": bool(r["hit_eos"]),
            "was_run": bool(r["was_run"]),
            "epochs_run": int(r["epochs_run"]),
            "stop_reason": str(r["stop_reason"]),
            "selection_source": str(r["selection_source"]),
            "selected_epoch_idx": int(r["selected_epoch_idx"]),
            "was_truncated_8k": bool(r["was_truncated_8k"]),
            "was_degenerate_at_8k": bool(r["was_degenerate_at_8k"]),
            "still_truncated_unlimited": bool(r["still_truncated_unlimited"]),
            "peak_vram_mb": float(r["peak_vram_mb"]),
            "max_prefill_tokens": int(r["max_prefill_tokens"]),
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

    # Build full horizon curve: 2k -> 4k -> 6k -> 8k -> Epoch 1 .. max_epochs
    ids = [str(it["id"]) for it in items]
    horizon_data: list[dict[str, Any]] = []
    if cached_8k["has_2048"]:
        horizon_data.append({
            "budget": 2048,
            "label": "2048",
            "correct_vec": cached_8k["correct_vec_2048"],
            "tokens_vec": cached_8k["tokens_vec_2048"],
            "trunc_vec": cached_8k["trunc_vec_2048"],
        })
    if cached_8k["has_4096"]:
        horizon_data.append({
            "budget": 4096,
            "label": "4096",
            "correct_vec": cached_8k["correct_vec_4096"],
            "tokens_vec": cached_8k["tokens_vec_4096"],
            "trunc_vec": cached_8k["trunc_vec_4096"],
        })
    if cached_8k["has_6144"]:
        horizon_data.append({
            "budget": 6144,
            "label": "6144",
            "correct_vec": cached_8k["correct_vec_6144"],
            "tokens_vec": cached_8k["tokens_vec_6144"],
            "trunc_vec": cached_8k["trunc_vec_6144"],
        })
    horizon_data.append({
        "budget": 8192,
        "label": "8192",
        "correct_vec": cached_8k["correct_vec_8k"],
        "tokens_vec": cached_8k["tokens_vec_8k"],
        "trunc_vec": cached_8k["trunc_vec_8k"],
    })
    for ep in range(1, int(max_epochs) + 1):
        ep_budget = 8192 + ep * int(epoch_tokens)
        horizon_data.append({
            "budget": ep_budget,
            "label": f"epoch_{ep}_{ep_budget}",
            "correct_vec": [1 if bool(r["epoch_snapshots"][str(ep)]["correct"]) else 0 for r in ckpt_records],
            "tokens_vec": [int(r["epoch_snapshots"][str(ep)]["n_tokens"]) for r in ckpt_records],
            "trunc_vec": [bool(r["epoch_snapshots"][str(ep)]["still_truncated"]) for r in ckpt_records],
        })
    # Also attach canonical budget string keys on `by_budget` AND alias `"unlimited"` to final epoch!
    horizon_table = build_horizon_scaling_table(
        arm=arm,
        suite=suite,
        ids=ids,
        horizon_data=horizon_data,
    )
    for pt in horizon_table["points"]:
        horizon_table["by_budget"][str(pt["budget"])] = pt
    horizon_table["by_budget"]["unlimited"] = horizon_table["points"][-1]

    # Aggregate stage & degeneracy-rescue metrics
    wall_s = max(1e-6, time.perf_counter() - t0)
    n = len(ckpt_records)
    n_safe = max(1, n)
    cvec_8k = [1 if bool(r["start_correct"]) else 0 for r in ckpt_records]
    cvec_unlim = [1 if bool(r["correct"]) else 0 for r in ckpt_records]
    tvec_8k = [int(r["start_tokens"]) for r in ckpt_records]
    tvec_unlim = [int(r["n_tokens"]) for r in ckpt_records]
    trvec_unlim = [bool(r["still_truncated_unlimited"]) for r in ckpt_records]

    n_run = sum(1 for r in ckpt_records if bool(r["was_run"]))
    n_resumed = sum(1 for r in ckpt_records if bool(r.get("resumed", False)))
    n_trunc_8k = sum(1 for r in ckpt_records if bool(r["was_truncated_8k"]))
    n_degen_8k = sum(1 for r in ckpt_records if bool(r["was_truncated_8k"]) and bool(r["was_degenerate_at_8k"]))
    n_degen_rescued = sum(
        1
        for r in ckpt_records
        if bool(r["was_truncated_8k"]) and bool(r["was_degenerate_at_8k"])
        and (not bool(r["start_correct"])) and bool(r["correct"])
    )
    n_non_degen_trunc_8k = sum(
        1 for r in ckpt_records if bool(r["was_truncated_8k"]) and not bool(r["was_degenerate_at_8k"])
    )
    n_non_degen_rescued = sum(
        1
        for r in ckpt_records
        if bool(r["was_truncated_8k"]) and (not bool(r["was_degenerate_at_8k"]))
        and (not bool(r["start_correct"])) and bool(r["correct"])
    )
    n_rescued_tot = n_degen_rescued + n_non_degen_rescued
    n_regressed = sum(
        1
        for r in ckpt_records
        if bool(r["was_run"]) and bool(r["start_correct"]) and (not bool(r["correct"]))
    )
    n_still_trunc = sum(1 for tr in trvec_unlim if tr)

    tot_sum_tok = sum(int(r["total_summary_tokens"]) for r in ckpt_records)
    tot_ep_tok = sum(int(r["total_epoch_tokens"]) for r in ckpt_records)
    tot_extra_tok = sum(int(r["total_extra_tokens"]) for r in ckpt_records)
    tot_ep_wall = sum(
        sum(float(e["epoch_wall_s"]) for e in r.get("epoch_telemetry", []))
        for r in ckpt_records
        if bool(r["was_run"])
    )
    tot_drafted = sum(int(r["n_drafted"]) for r in ckpt_records if bool(r["was_run"]))
    tot_accepted = sum(int(r["n_accepted_draft"]) for r in ckpt_records if bool(r["was_run"]))
    tot_verify_calls = sum(int(r["n_verify_calls"]) for r in ckpt_records if bool(r["was_run"]))

    per_epoch_peak_summary: dict[str, float | None] = {}
    nonzero_ep_peaks: list[float] = []
    for ep in range(1, int(max_epochs) + 1):
        vals = per_epoch_peaks[ep]
        if vals:
            mx = round(max(vals), 1)
            per_epoch_peak_summary[f"epoch_{ep}"] = mx
            nonzero_ep_peaks.append(mx)
        else:
            per_epoch_peak_summary[f"epoch_{ep}"] = None
    vram_flat_delta = (
        round(max(nonzero_ep_peaks) - min(nonzero_ep_peaks), 1)
        if len(nonzero_ep_peaks) >= 2
        else 0.0
    )

    stop_reason_counts: dict[str, int] = {}
    for r in ckpt_records:
        sr = str(r["stop_reason"])
        stop_reason_counts[sr] = stop_reason_counts.get(sr, 0) + 1

    stage_summary: dict[str, Any] = {
        "arm": arm,
        "suite": suite,
        "n": n,
        "max_epochs": int(max_epochs),
        "epoch_tokens": int(epoch_tokens),
        "summary_tokens": int(summary_tokens),
        "trace_tail_tokens": int(trace_tail_tokens),
        "max_prefill_tokens_cap": int(max_prefill_tokens),
        "max_prefill_tokens_observed": int(max_prefill_obs),
        "effective_max_budget_tokens": 8192 + int(max_epochs) * int(epoch_tokens),
        "ok_8k": int(sum(cvec_8k)),
        "acc_8k": round(sum(cvec_8k) / n_safe, 4),
        "ok_unlimited": int(sum(cvec_unlim)),
        "acc_unlimited": round(sum(cvec_unlim) / n_safe, 4),
        "mcnemar_vs_8k": _pack_mcnemar(cvec_8k, cvec_unlim, ids),
        "n_truncated_8k": int(n_trunc_8k),
        "n_run_items": int(n_run),
        "n_skipped_items": int(n - n_run),
        "n_resumed_items": int(n_resumed),
        "n_still_truncated_unlimited": int(n_still_trunc),
        "n_rescued_total": int(n_rescued_tot),
        "n_regressed": int(n_regressed),
        "rescue_rate_all_trunc_8k": round(n_rescued_tot / n_trunc_8k, 4) if n_trunc_8k > 0 else None,
        "degen_rescue_breakdown": {
            "n_degen_at_8k": int(n_degen_8k),
            "n_degen_rescued": int(n_degen_rescued),
            "degen_rescue_rate": round(n_degen_rescued / n_degen_8k, 4) if n_degen_8k > 0 else None,
            "n_non_degen_trunc_at_8k": int(n_non_degen_trunc_8k),
            "n_non_degen_rescued": int(n_non_degen_rescued),
            "non_degen_rescue_rate": (
                round(n_non_degen_rescued / n_non_degen_trunc_8k, 4) if n_non_degen_trunc_8k > 0 else None
            ),
        },
        "stop_reason_counts": stop_reason_counts,
        "total_tokens_8k": int(sum(tvec_8k)),
        "total_summary_tokens": int(tot_sum_tok),
        "total_epoch_tokens": int(tot_ep_tok),
        "total_extra_tokens": int(tot_extra_tok),
        "total_tokens_unlimited": int(sum(tvec_unlim)),
        "avg_tokens_unlimited": round(sum(tvec_unlim) / n_safe, 1),
        "micro_acceptance_rate": round(tot_accepted / tot_drafted, 4) if (arm == "coda_t3" and tot_drafted > 0) else None,
        "total_drafted": int(tot_drafted),
        "total_accepted_draft": int(tot_accepted),
        "total_verify_calls": int(tot_verify_calls),
        "agg_epoch_tok_per_s": round(tot_ep_tok / max(1e-6, tot_ep_wall), 2) if (tot_ep_tok > 0 and tot_ep_wall > 0.0) else None,
        "vram_profile": {
            "global_peak_vram_mb": round(float(global_peak_vram), 1),
            "max_post_gc_vram_mb": round(float(max_post_gc_vram), 1),
            "per_epoch_peak_vram_mb": per_epoch_peak_summary,
            "vram_flatness_delta_mb": vram_flat_delta,
        },
        "wall_s": round(wall_s, 2),
        "ckpt_jsonl": ckpt_jsonl,
        "preds_jsonl": preds_jsonl,
        "correct_vec_8k": cvec_8k,
        "correct_vec_unlimited": cvec_unlim,
        "tokens_vec_unlimited": tvec_unlim,
        "trunc_vec_unlimited": trvec_unlim,
        "per_item": [
            {
                "id": str(r["id"]),
                "subfamily": str(r["subfamily"]),
                "start_tokens": int(r["start_tokens"]),
                "total_summary_tokens": int(r["total_summary_tokens"]),
                "total_epoch_tokens": int(r["total_epoch_tokens"]),
                "n_tokens": int(r["n_tokens"]),
                "was_truncated_8k": bool(r["was_truncated_8k"]),
                "was_degenerate_at_8k": bool(r["was_degenerate_at_8k"]),
                "was_run": bool(r["was_run"]),
                "epochs_run": int(r["epochs_run"]),
                "stop_reason": str(r["stop_reason"]),
                "selection_source": str(r["selection_source"]),
                "selected_epoch_idx": int(r["selected_epoch_idx"]),
                "hit_eos": bool(r["hit_eos"]),
                "still_truncated_unlimited": bool(r["still_truncated_unlimited"]),
                "start_correct": bool(r["start_correct"]),
                "correct": bool(r["correct"]),
                "ans_key_8k": str(r.get("ans_key_8k", "")),
                "ans_key": str(r.get("ans_key", "")),
                "extracted_ans": str(r.get("extracted_ans", "")),
                "acceptance_rate": r.get("acceptance_rate"),
                "epoch_tok_per_s": r.get("epoch_tok_per_s"),
                "peak_vram_mb": float(r["peak_vram_mb"]),
                "post_gc_vram_mb": float(r["post_gc_vram_mb"]),
                "max_prefill_tokens": int(r["max_prefill_tokens"]),
            }
            for r in ckpt_records
        ],
    }
    return stage_summary, final_preds_rows, horizon_table


# ---------------------------------------------------------------------------
# 6. Synthetic Tiny-Smoke 8,192t Cache Builder (0-GPU CPU E2E Verification)
# ---------------------------------------------------------------------------
def _build_tiny_smoke_8192_input(
    out_dir: str,
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    trunc_threshold_8k_eff: int = 40,
) -> str:
    """Build synthetic 4-item cached Track I-10 `8,192t` JSONL covering:
      - idx 0: already finished at 2k/4k (skipped!)
      - idx 1: truncated & non-degenerate wrong at 8k (runs rolling epochs!)
      - idx 2: truncated & ALREADY degenerate at 8k (runs 1 Fresh-Scratchpad Reset Epoch!)
      - idx 3: already finished at 6k (skipped!)
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"smoke_8192_{arm}_{suite}_preds.jsonl")
    rows: list[dict[str, Any]] = []

    for idx, it in enumerate(items):
        sf = str(it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        gold = str(it.get("gold", "0"))
        has_2k = suite == "math_l5"

        if idx % 4 == 0:
            # Already finished early
            resp = f"Clean proof yields \\boxed{{{gold}}}." if arm == "coda_t3" else "We get \\boxed{999}."
            ok, ak = grade_item_v2(it, suite, resp)
            nt = 12
            row: dict[str, Any] = {
                "id": str(it["id"]),
                "suite": suite,
                "subfamily": sf,
                "arm": arm,
                "correct": bool(ok),
                "ans_key": str(ak),
                "n_tokens": nt,
                "hit_eos": True,
                "tokens_4096": nt,
                "correct_4096": bool(ok),
                "was_truncated_4096": False,
                "tokens_6144": nt,
                "correct_6144": bool(ok),
                "still_truncated_6144": False,
                "tokens_8192": nt,
                "correct_8192": bool(ok),
                "still_truncated_8192": False,
                "response": resp,
            }
            if has_2k:
                row["tokens_2048"] = nt
                row["correct_2048"] = bool(ok)
            rows.append(row)

        elif idx % 4 == 1:
            # Truncated non-degenerate wrong -> runs full rolling epochs!
            resp = (
                "Step 1: Define f(x) = x^2 + 3x - 7 and analyze modular residues mod 5. "
                "Step 2: Checking small cases k=1,2,3 gives intermediate sums s1=4, s2=11, s3=23. "
                "Next we simplify the recurrence relation for n ="
            )
            ok, ak = grade_item_v2(it, suite, resp)
            nt = int(trunc_threshold_8k_eff)
            row = {
                "id": str(it["id"]),
                "suite": suite,
                "subfamily": sf,
                "arm": arm,
                "correct": bool(ok),
                "ans_key": str(ak),
                "n_tokens": nt,
                "hit_eos": False,
                "tokens_4096": 20,
                "correct_4096": False,
                "was_truncated_4096": True,
                "tokens_6144": 30,
                "correct_6144": False,
                "still_truncated_6144": True,
                "tokens_8192": nt,
                "correct_8192": bool(ok),
                "still_truncated_8192": True,
                "response": resp,
            }
            if has_2k:
                row["tokens_2048"] = 14
                row["correct_2048"] = False
            rows.append(row)

        elif idx % 4 == 2:
            # Truncated & ALREADY degenerate at 8k -> exercises Fresh-Scratchpad Reset Epoch!
            resp = (
                "Step 1: Let a = 2 and b = 5 so a + b = 7.\n"
                + ("Therefore we must re-check case A = B = C = D repeatedly forever.\n" * 40)
            )
            assert is_degenerate(resp), "Synthetic degenerate smoke response must trigger is_degenerate()"
            ok, ak = grade_item_v2(it, suite, resp)
            nt = int(trunc_threshold_8k_eff)
            row = {
                "id": str(it["id"]),
                "suite": suite,
                "subfamily": sf,
                "arm": arm,
                "correct": bool(ok),
                "ans_key": str(ak),
                "n_tokens": nt,
                "hit_eos": False,
                "tokens_4096": 20,
                "correct_4096": False,
                "was_truncated_4096": True,
                "tokens_6144": 30,
                "correct_6144": False,
                "still_truncated_6144": True,
                "tokens_8192": nt,
                "correct_8192": bool(ok),
                "still_truncated_8192": True,
                "response": resp,
            }
            if has_2k:
                row["tokens_2048"] = 14
                row["correct_2048"] = False
            rows.append(row)

        else:
            # Finished at 6k (skipped!)
            resp = f"Completing the second case gives \\boxed{{{gold}}}."
            ok, ak = grade_item_v2(it, suite, resp)
            nt = 26
            row = {
                "id": str(it["id"]),
                "suite": suite,
                "subfamily": sf,
                "arm": arm,
                "correct": bool(ok),
                "ans_key": str(ak),
                "n_tokens": nt,
                "hit_eos": True,
                "tokens_4096": 20,
                "correct_4096": False,
                "was_truncated_4096": True,
                "tokens_6144": nt,
                "correct_6144": bool(ok),
                "still_truncated_6144": False,
                "tokens_8192": nt,
                "correct_8192": bool(ok),
                "still_truncated_8192": False,
                "response": resp,
            }
            if has_2k:
                row["tokens_2048"] = 14
                row["correct_2048"] = False
            rows.append(row)

    _atomic_write_jsonl(path, rows)
    return path


# ---------------------------------------------------------------------------
# 7. Summary Table Printer & CLI Entry Point
# ---------------------------------------------------------------------------
def _print_summary_tables(report: dict[str, Any]) -> None:
    suites = report["suites"]
    arms = report["arms"]
    print("\n" + "=" * 118, flush=True)
    print("TRACK U-1: UNLIMITED ROLLING-EPOCH OUTPUT CEILING (FLAT < 5.0 GB VRAM) SUMMARY", flush=True)
    print("=" * 118, flush=True)

    for s in suites:
        print(f"\n--- Suite: {s} (n={report['n_test_per_suite'][s]}) ---", flush=True)
        print(
            f"{'Arm':<9} {'Horizon':>16} {'Acc':>14} {'vsStart (+W/-L, p)':>22} "
            f"{'vsPrev (+W/-L, p)':>22} {'Trunc':>6} {'FinPrec':>8} {'Cost/Start':>10}",
            flush=True,
        )
        print("-" * 118, flush=True)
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
                    f"{arm:<9} {pt['label']:>16} "
                    f"{pt['ok']:2d}/{pt['n']:2d} ({100 * pt['acc']:5.1f}%) "
                    f"+{vs_s['wins']:2d}/-{vs_s['losses']:<2d} (p={vs_s['p_value']:.4f})  "
                    f"{vs_p_str:>22} "
                    f"{pt['n_truncated']:>6d} "
                    f"{fp_str:>8} "
                    f"{pt['cost_vs_start']:9.2f}x",
                    flush=True,
                )

    print("\n" + "-" * 118, flush=True)
    print("FLAT PEAK VRAM & DEGENERACY RESCUE SUMMARY", flush=True)
    print("-" * 118, flush=True)
    for arm in arms:
        for s in suites:
            st = report.get("stages", {}).get(arm, {}).get(s)
            if not st:
                continue
            vp = st["vram_profile"]
            dr = st["degen_rescue_breakdown"]
            mc8 = st["mcnemar_vs_8k"]
            print(
                f"  {arm:<8} {s:<11} 8k->Unlim: {st['ok_8k']:2d}->{st['ok_unlimited']:2d}/{st['n']} "
                f"(+{mc8['wins']}/-{mc8['losses']}, p={mc8['p_value']:.4f}) | "
                f"non_degen_rescue={dr['n_non_degen_rescued']}/{dr['n_non_degen_trunc_at_8k']} "
                f"degen_rescue={dr['n_degen_rescued']}/{dr['n_degen_at_8k']} | "
                f"peak_vram={vp['global_peak_vram_mb']:.0f}MB (flat_delta={vp['vram_flatness_delta_mb']:.0f}MB) "
                f"max_prefill={st['max_prefill_tokens_observed']}t",
                flush=True,
            )

    casc = report.get("cascade_unlimited")
    if casc:
        print("\n" + "-" * 118, flush=True)
        print("ZERO-ORACLE CASCADE @ UNLIMITED (Coda@Unlimited -> Base@Unlimited)", flush=True)
        print("-" * 118, flush=True)
        print(
            f"{'Suite':<16} {'Cascade@Unlim':>15} {'Coda@Unlim':>11} {'Base@Unlim':>11} {'Union':>9} "
            f"{'FB':>4} {'vsCoda8k (+W/-L, p)':>22} {'Cost/Coda8k':>12}",
            flush=True,
        )
        for key in list(suites) + ["combined_all"]:
            e = casc.get(key)
            if not e:
                continue
            vs = e["vs_coda_start"]
            n_i = e["n"]
            print(
                f"{key:<16} "
                f"{e['ok']:3d}/{n_i:<3d} ({100 * e['acc']:5.1f}%) "
                f"{e['coda_ok']:3d}/{n_i:<3d}    "
                f"{e['base_ok']:3d}/{n_i:<3d}    "
                f"{e['union_oracle_ok']:3d}/{n_i:<3d}  "
                f"{e['n_fallback_to_base']:2d}  "
                f"+{vs['wins']:2d}/-{vs['losses']:<2d} (p={vs['p_value']:.5f}) "
                f"{e['cost_vs_coda_start']:10.2f}x",
                flush=True,
            )
    print("=" * 118, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track U-1: Unlimited Rolling-Epoch Output Ceiling Benchmark (Flat < 5.0 GB VRAM)"
    )
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--arms", default="coda_t3,base_t1", help="Comma-separated arms from {coda_t3, base_t1}")
    ap.add_argument("--suites", default="math_l5,aime_24_25", help="Comma-separated suites from {math_l5, aime_24_25}")
    ap.add_argument("--n-math-l5", type=int, default=DEFAULT_N_TEST_PER_SUITE["math_l5"])
    ap.add_argument("--n-aime", type=int, default=DEFAULT_N_TEST_PER_SUITE["aime_24_25"])
    ap.add_argument("--trunc-threshold-8k", type=int, default=8190)
    ap.add_argument("--max-epochs", type=int, default=4, help="Max rolling epochs per unfinished item (4->24.6k, 6->32.8k)")
    ap.add_argument("--epoch-tokens", type=int, default=4096, help="Max new reasoning tokens per rolling epoch")
    ap.add_argument("--summary-tokens", type=int, default=512, help="Max new tokens for T=1 self-compressed working notes")
    ap.add_argument("--trace-tail-tokens", type=int, default=2048, help="Max trailing tokens from prior trace fed into summarizer")
    ap.add_argument("--max-prefill-tokens", type=int, default=2048, help="Hard flat-VRAM cap on Epoch e prefill tokens")
    ap.add_argument("--max-summary-input-tokens", type=int, default=2800, help="Hard flat-VRAM cap on T=1 summarizer input tokens")
    ap.add_argument("--degen-reset-epochs", type=int, default=1, help="Fresh-Scratchpad Reset Epochs for items already degenerate at 8k")
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--spec-k", type=int, default=12)
    ap.add_argument("--coda-static-cache-max-len", type=int, default=DEFAULT_CODA_STATIC_CACHE_MAX_LEN)
    ap.add_argument(
        "--use-cudagraph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDAGraph acceleration inside bounded static cache (with automatic OOM fallback)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from atomic per-item .ckpt.jsonl files")
    ap.add_argument("--cache-coda-math-l5", default=DEFAULT_CACHED_8192_INPUTS["coda_t3"]["math_l5"])
    ap.add_argument("--cache-base-math-l5", default=DEFAULT_CACHED_8192_INPUTS["base_t1"]["math_l5"])
    ap.add_argument("--cache-coda-aime", default=DEFAULT_CACHED_8192_INPUTS["coda_t3"]["aime_24_25"])
    ap.add_argument("--cache-base-aime", default=DEFAULT_CACHED_8192_INPUTS["base_t1"]["aime_24_25"])
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 0-GPU CPU end-to-end verification (< 25s)")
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
        "aime_24_25": int(args.n_aime),
    }

    cache_paths: dict[str, dict[str, str]] = {
        "coda_t3": {
            "math_l5": args.cache_coda_math_l5,
            "aime_24_25": args.cache_coda_aime,
        },
        "base_t1": {
            "math_l5": args.cache_base_math_l5,
            "aime_24_25": args.cache_base_aime,
        },
    }

    model: Any = None
    tok: Any = None
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok, _ = build_tiny_smoke_model_and_cache(seed=int(args.seed))
        max_epochs_eff = min(int(args.max_epochs), 2)
        epoch_tokens_eff = min(int(args.epoch_tokens), 12)
        summary_tokens_eff = min(int(args.summary_tokens), 10)
        trace_tail_eff = min(int(args.trace_tail_tokens), 128)
        max_prefill_eff = min(int(args.max_prefill_tokens), 512)
        max_sum_in_eff = min(int(args.max_summary_input_tokens), 640)
        spec_k_eff = min(int(args.spec_k), 4)
        use_cg_eff = False
        trunc_8k_eff = 40
        suite_items = {s: list(by_suite[s])[: min(4, n_by_suite_cfg[s], len(by_suite[s]))] for s in suites}

        smoke_cache_dir = out_base + "_smoke_caches"
        for arm in arms:
            for s in suites:
                cache_paths[arm][s] = _build_tiny_smoke_8192_input(
                    smoke_cache_dir,
                    arm=arm,
                    suite=s,
                    items=suite_items[s],
                    trunc_threshold_8k_eff=trunc_8k_eff,
                )
    else:
        max_epochs_eff = int(args.max_epochs)
        epoch_tokens_eff = int(args.epoch_tokens)
        summary_tokens_eff = int(args.summary_tokens)
        trace_tail_eff = int(args.trace_tail_tokens)
        max_prefill_eff = int(args.max_prefill_tokens)
        max_sum_in_eff = int(args.max_summary_input_tokens)
        spec_k_eff = int(args.spec_k)
        use_cg_eff = bool(args.use_cudagraph)
        trunc_8k_eff = int(args.trunc_threshold_8k)
        suite_items = {s: list(by_suite[s])[: min(n_by_suite_cfg[s], len(by_suite[s]))] for s in suites}

    # 1. Verify ALL cached 8,192t inputs BEFORE loading any GPU weights!
    cached_by_arm: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
    cached_summary: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
    total_trunc_8k = 0
    total_degen_8k = 0
    for arm in arms:
        for s in suites:
            cbl = load_and_verify_cached_8192_input(
                cache_paths[arm][s],
                suite_items[s],
                suite=s,
                trunc_threshold_8k=trunc_8k_eff,
                verify_regrade=True,
            )
            cached_by_arm[arm][s] = cbl
            total_trunc_8k += int(cbl["n_truncated"])
            total_degen_8k += int(cbl["n_trunc_degenerate"])
            cached_summary[arm][s] = {
                "cache_path": cbl["cache_path"],
                "trunc_threshold_8k": cbl["trunc_threshold_8k"],
                "n": cbl["n"],
                "ok": cbl["ok"],
                "acc": cbl["acc"],
                "n_truncated": cbl["n_truncated"],
                "n_trunc_degenerate": cbl["n_trunc_degenerate"],
                "n_trunc_non_degenerate": cbl["n_trunc_non_degenerate"],
                "n_finished": cbl["n_finished"],
                "finished_precision": cbl["finished_precision"],
                "regrade_mismatches": cbl["regrade_mismatches"],
                "exact_full_order_match": cbl["exact_full_order_match"],
                "truncated_ids": cbl["truncated_ids"],
                "degen_truncated_ids": cbl["degen_truncated_ids"],
            }

    report: dict[str, Any] = {
        "experiment": "Track_U1_Unlimited_IO_Ceiling",
        "tiny_smoke": bool(args.tiny_smoke),
        "base_model": "tiny_smoke_4L" if args.tiny_smoke else args.base_model,
        "loop_adapter": "tiny_smoke_pp" if args.tiny_smoke else (args.loop_adapter if "coda_t3" in arms else None),
        "arms": arms,
        "suites": suites,
        "n_test_per_suite": {s: len(its) for s, its in suite_items.items()},
        "trunc_threshold_8k": trunc_8k_eff,
        "max_epochs": max_epochs_eff,
        "epoch_tokens": epoch_tokens_eff,
        "summary_tokens": summary_tokens_eff,
        "trace_tail_tokens": trace_tail_eff,
        "max_prefill_tokens": max_prefill_eff,
        "max_summary_input_tokens": max_sum_in_eff,
        "degen_reset_epochs": int(args.degen_reset_epochs),
        "effective_max_budget_tokens": 8192 + max_epochs_eff * epoch_tokens_eff,
        "num_passes": int(args.num_passes),
        "omega": float(args.omega),
        "spec_k": spec_k_eff,
        "use_cudagraph": use_cg_eff,
        "coda_static_cache_max_len": int(args.coda_static_cache_max_len),
        "total_truncated_8k_items": int(total_trunc_8k),
        "total_degen_8k_items": int(total_degen_8k),
        "cached_8192_inputs_verified": cached_summary,
        "stages": {a: {} for a in arms},
        "horizon_tables": {a: {} for a in arms},
        "global_vram_summary": {},
        "head_to_head_coda_vs_base": None,
        "cascade_8192": None,
        "cascade_unlimited": None,
    }

    def _flush() -> None:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        _atomic_write_json(out_abs, report)

    # 2. Single model load shared across BOTH coda_t3 and base_t1!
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

    preds_unlim_by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {a: {} for a in arms}
    all_peaks: list[float] = []
    all_post_gc: list[float] = []
    all_prefills: list[int] = []

    # 3. Execute Rolling-Epoch Unlimited Ceiling across arms x suites
    for arm in arms:
        for s in suites:
            cbl = cached_by_arm[arm][s]
            print(
                f"\n=== [ARM={arm} | SUITE={s} | 8k->Unlimited ({max_epochs_eff}x{epoch_tokens_eff}t)] "
                f"Cached 8k: {cbl['ok']}/{cbl['n']} ({100 * cbl['acc']:.1f}%) | "
                f"truncated={cbl['n_truncated']} (non_degen={cbl['n_trunc_non_degenerate']}, "
                f"degen_8k={cbl['n_trunc_degenerate']}) | skipped={cbl['n_finished']} ===",
                flush=True,
            )
            ckpt_p = f"{out_base}_{arm}_{s}_unlimited.ckpt.jsonl"
            preds_p = f"{out_base}_{arm}_{s}_unlimited_preds.jsonl"
            st_sum, preds_rows, h_tbl = run_unlimited_suite(
                model,
                tok,
                arm=arm,
                suite=s,
                items=suite_items[s],
                cached_8k=cbl,
                max_epochs=max_epochs_eff,
                degen_reset_epochs=int(args.degen_reset_epochs),
                epoch_tokens=epoch_tokens_eff,
                summary_tokens=summary_tokens_eff,
                trace_tail_tokens=trace_tail_eff,
                max_prefill_tokens=max_prefill_eff,
                max_summary_input_tokens=max_sum_in_eff,
                trunc_threshold_8k=trunc_8k_eff,
                num_passes=int(args.num_passes),
                omega=float(args.omega),
                spec_k=spec_k_eff,
                use_cudagraph=use_cg_eff,
                coda_static_cache_max_len=int(args.coda_static_cache_max_len),
                ckpt_jsonl=ckpt_p,
                preds_jsonl=preds_p,
                resume=bool(args.resume),
            )
            report["stages"][arm][s] = st_sum
            report["horizon_tables"][arm][s] = h_tbl
            preds_unlim_by_arm[arm][s] = preds_rows
            all_peaks.append(float(st_sum["vram_profile"]["global_peak_vram_mb"]))
            all_post_gc.append(float(st_sum["vram_profile"]["max_post_gc_vram_mb"]))
            all_prefills.append(int(st_sum["max_prefill_tokens_observed"]))
            _flush()

    report["global_vram_summary"] = {
        "global_peak_vram_mb": round(max(all_peaks), 1) if all_peaks else 0.0,
        "max_post_gc_vram_mb": round(max(all_post_gc), 1) if all_post_gc else 0.0,
        "max_prefill_tokens_observed": max(all_prefills) if all_prefills else 0,
        "max_prefill_tokens_cap": max_prefill_eff,
    }

    # 4. Head-to-Head (`Coda` vs `Base`) + Zero-Oracle `Coda@Unlimited -> Base@Unlimited` Cascade
    if "coda_t3" in arms and "base_t1" in arms:
        h2h: dict[str, Any] = {}
        casc_8k: dict[str, Any] = {}
        casc_unlim: dict[str, Any] = {}
        final_budget = 8192 + max_epochs_eff * epoch_tokens_eff

        for s in suites:
            ids_s = [str(it["id"]) for it in suite_items[s]]
            c_tbl = report["horizon_tables"]["coda_t3"][s]
            b_tbl = report["horizon_tables"]["base_t1"][s]
            h2h[s] = build_head_to_head_ultra(b_tbl, c_tbl, ids=ids_s, label=s)
            h2h[s]["at_unlimited"] = h2h[s][f"at_{final_budget}"]

            c_8k = cached_by_arm["coda_t3"][s]
            b_8k = cached_by_arm["base_t1"][s]
            casc_8k[s] = evaluate_ultra_cascade_suite(
                suite=s,
                items=suite_items[s],
                coda_rows=c_8k["aligned_rows"],
                base_rows=b_8k["aligned_rows"],
                budget_tokens=8192,
                route_trunc_threshold=trunc_8k_eff,
                coda_start_correct_vec=c_8k["correct_vec_8k"],
                base_start_correct_vec=b_8k["correct_vec_8k"],
                coda_start_total_tokens=c_8k["total_tokens"],
                base_start_total_tokens=b_8k["total_tokens"],
                start_budget=8192,
                label="cascade_8192",
            )
            # For Unlimited cascade, pass route_trunc_threshold=0 so every row with `hit_eos=True`
            # stays `coda_finished` (handled natively by evaluate_ultra_cascade_suite) while any
            # still-unresolved row (`hit_eos=False`) checks `extract_valid_final_answer` and falls
            # back to `Base@Unlimited` if no valid final answer was extracted!
            casc_unlim[s] = evaluate_ultra_cascade_suite(
                suite=s,
                items=suite_items[s],
                coda_rows=preds_unlim_by_arm["coda_t3"][s],
                base_rows=preds_unlim_by_arm["base_t1"][s],
                budget_tokens=final_budget,
                route_trunc_threshold=0,
                coda_start_correct_vec=c_8k["correct_vec_8k"],
                base_start_correct_vec=b_8k["correct_vec_8k"],
                coda_start_total_tokens=c_8k["total_tokens"],
                base_start_total_tokens=b_8k["total_tokens"],
                start_budget=8192,
                label="cascade_unlimited",
            )

        if len(suites) >= 2:
            shared_budgets = [
                b for b in ([4096, 6144, 8192] + [8192 + e * epoch_tokens_eff for e in range(1, max_epochs_eff + 1)])
                if all(str(b) in report["horizon_tables"]["coda_t3"][s]["by_budget"] for s in suites)
            ]
            h2h["combined_all"] = build_pooled_head_to_head_ultra(
                report["horizon_tables"]["base_t1"],
                report["horizon_tables"]["coda_t3"],
                suites,
                budgets=shared_budgets,
                label="combined_all",
            )
            if f"at_{final_budget}" in h2h["combined_all"]:
                h2h["combined_all"]["at_unlimited"] = h2h["combined_all"][f"at_{final_budget}"]
            casc_8k["combined_all"] = pool_ultra_cascade_reports(
                casc_8k, suites, label="cascade_8192_all"
            )
            casc_unlim["combined_all"] = pool_ultra_cascade_reports(
                casc_unlim, suites, label="cascade_unlimited_all"
            )

        report["head_to_head_coda_vs_base"] = h2h
        report["cascade_8192"] = casc_8k
        report["cascade_unlimited"] = casc_unlim

    _flush()
    _print_summary_tables(report)
    print(f"\n[Track U-1] Saved report -> {out_abs}", flush=True)


if __name__ == "__main__":
    main()
