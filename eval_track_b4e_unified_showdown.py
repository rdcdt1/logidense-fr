"""Stage N-9 (Track B-4e — Block 6 of Overnight Plan):
Best-of-Both-Worlds Unified `Qwen3.5-4B` Frontier Showdown on Sealed Lockbox V2 (`n=140`, `< 5.2 GB` Peak VRAM).

Combines ALL 3 overnight architectural breakthroughs in a strict, paired, zero-leakage head-to-head
showdown on SHA-256 Sealed Lockbox V2 (`math_l5 n=50`, `aime_24_25 n=30`, `code_live n=30`,
`olympiad_physics n=30`, `bs=4`, greedy):

  - `arm1_base_direct_2k`:
      Stock `Qwen3.5-4B` (`T=1`, `enable_thinking=False`, `2,048t`, greedy).
  - `arm2_base_budget_forced_think`:
      Stock `Qwen3.5-4B` Zero-Shot Hard `</think>` Budget-Forcing (auto-reads winning
      `best_think_budget` from `results/intelligence/qwen35_track_b4c_budget_forced_think.json`,
      fallback `1280`, `answer_budget=512`, greedy).
  - `arm3_concise_think_lora`:
      Block 2 Trained `7.83 MB` Concise-`<think>` Upper-LoRA (`adapters/qwen35_budget_forced_think_b4c.pt`,
      graceful zero-init fallback if missing) + Hard `</think>` Budget-Forcing.
  - `arm4_pingpong_v2_entropy_gated`:
      Block 4 Trained `2.51 MB` `DualHybridPingPongBridge` (`adapters/qwen35_scaled_pingpong_v2_b4d.pt`,
      graceful zero-init fallback if missing) + Entropy-Gated `T=2` (`tau=0.65`, `2,048t` Direct CoT).
  - `arm5_unified_stack`:
      Unified Stack combining ALL 3 overnight breakthroughs simultaneously:
        1. Trained `Concise-<think>` Upper-LoRA (`layers 20..31`)
        2. Trained `DualHybridPingPongBridge` (`L23 -> L15` + `L31 -> L23`) with Zero-Mutation
           Read-Only Shadow Pass Entropy-Gated `T=2` INSIDE Hard `</think>` Budget-Forcing
        3. Explicit `CenteredSpanOverwriteBank` O(1) memory-capped `4,096t` long-context stress subset
           verifying zero degradation under strict O(1) KV capping (`<= 704` slots = `22.0 MiB` fixed KV).

Smart Zero-Redundancy Caching:
  - Automatically verifies exact item IDs AND generation config against completed rows in
    `results/intelligence/qwen35_track_b4c_budget_forced_think.json` and
    `results/intelligence/qwen35_track_b4d_scaled_pingpong_v2.json` (when present on disk),
    reusing ONLY cryptographically-matched verified rows and generating all remaining items freshly.
  - Pass `--no-reuse-cache` to disable all cross-run cache reuse and compute every arm freshly.

Usage:
  # 100% Pure CPU-only smoke test (zero GPU touch):
  CUDA_VISIBLE_DEVICES='-1' python -u eval_track_b4e_unified_showdown.py --cpu-smoke

  # Live RTX 4070 run (~1.0-1.25h with verified cache reuse, < 5.2 GB VRAM, --resume supported):
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_b4e_unified_showdown.py \\
      --out results/intelligence/qwen35_track_b4e_unified_showdown.json --resume
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn as nn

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

from eval_qwen35_centered_span_continual_v2 import (
    CenteredSpanOverwriteBank,
    classify_overwrite_answer_dual,
)
from eval_track_b4c_budget_forced_think import (
    _cleanup_cuda_safe,
    _direct_prompt_for_suite,
    _exact_mcnemar_p,
    _format_chat_mode,
    _has_repeated_closed_boxed_safe,
    _load_json_safe,
    _make_hybrid_cache_local,
    _model_device,
    _peak_vram_mb_safe,
    _run_qwen35_layer_cached,
    _save_atomic_json,
    _strip_think_for_grading,
    _think_prompt_for_suite,
    generate_batch_budget_forced_think,
    resolve_think_close_tokens,
)
from eval_track_b4d_scaled_pingpong_v2 import (
    DualHybridPingPongBridge,
    DualHybridPingPongConfig,
    _create_dual_pp_cudagraph_step,
    _get_static_gdn_tensor,
    _make_tiny_qwen35_cpu,
    _snapshot_dynamic_pre_step,
    assert_cache_snapshots_equal,
    compute_top_k_entropy,
    generate_dual_pingpong,
    run_readonly_shadow_pass2,
    snapshot_full_cache_for_audit,
)
from qwen35_onpolicy_rlvr_pingpong import (
    UpperLoRALinear,
    attach_upper_loras,
    load_upper_loras,
    lora_param_stats,
    set_loras_active,
)

LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")

DEFAULT_SUITES: tuple[str, ...] = ("math_l5", "aime_24_25", "code_live", "olympiad_physics")
DEFAULT_SUITE_LIMITS: dict[str, int] = {
    "math_l5": 50,
    "aime_24_25": 30,
    "code_live": 30,
    "olympiad_physics": 30,
}
ALL_ARMS: tuple[str, ...] = (
    "arm1_base_direct_2k",
    "arm2_base_budget_forced_think",
    "arm3_concise_think_lora",
    "arm4_pingpong_v2_entropy_gated",
    "arm5_unified_stack",
)

DEFAULT_B4C_JSON = os.path.join(ROOT, "results", "intelligence", "qwen35_track_b4c_budget_forced_think.json")
DEFAULT_B4D_JSON = os.path.join(ROOT, "results", "intelligence", "qwen35_track_b4d_scaled_pingpong_v2.json")
DEFAULT_LORA_CKPT = os.path.join(ROOT, "adapters", "qwen35_budget_forced_think_b4c.pt")
DEFAULT_BRIDGE_CKPT = os.path.join(ROOT, "adapters", "qwen35_scaled_pingpong_v2_b4d.pt")
DEFAULT_KV_BANK_CKPT = os.path.join(ROOT, "adapters", "qwen35_learned_salience_only_2mb_a1d.pt")
DEFAULT_OUT_JSON = os.path.join(ROOT, "results", "intelligence", "qwen35_track_b4e_unified_showdown.json")


# =============================================================================
# 1. Sealed Lockbox V2 Loading, Prompting, Grading & Budget Resolution
# =============================================================================

def load_lockbox_v2_explicit(
    jsonl_path: str = LOCKBOX_JSONL,
    manifest_path: str = LOCKBOX_MANIFEST,
    *,
    verify_seal: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Load Sealed Lockbox V2 with explicit JSONL + SHA-256 manifest paths."""
    from eval_lockbox_v2 import load_sealed_lockbox_v2

    return load_sealed_lockbox_v2(
        jsonl_path=jsonl_path,
        manifest_path=manifest_path,
        verify_seal=verify_seal,
    )


def resolve_best_think_budget(
    b4c_json_path: str = DEFAULT_B4C_JSON,
    *,
    cli_override: int = 0,
    fallback: int = 1280,
) -> tuple[int, str]:
    """Auto-read winning `best_think_budget` from Block 2 JSON (fallback `1280` if missing)."""
    if int(cli_override) > 0:
        return int(cli_override), "cli_override"
    data = _load_json_safe(b4c_json_path)
    candidates = [
        ("summary.best_think_budget", data.get("summary", {}).get("best_think_budget") if isinstance(data.get("summary"), dict) else None),
        ("part1_budget_sweep.best_think_budget", data.get("part1_budget_sweep", {}).get("best_think_budget") if isinstance(data.get("part1_budget_sweep"), dict) else None),
        ("part3_eval.config.think_budget", (data.get("part3_eval", {}).get("config", {}) or {}).get("think_budget") if isinstance(data.get("part3_eval"), dict) else None),
    ]
    for src, val in candidates:
        if isinstance(val, (int, float)) and int(val) > 0:
            return int(val), f"{os.path.basename(b4c_json_path)}:{src}"
    return int(fallback), "fallback_default"


def direct_prompt_for_suite_v2(tok: Any, item: dict[str, Any], suite: str) -> str:
    """Build Direct CoT (`enable_thinking=False`) prompt across all 4 Lockbox V2 showdown suites."""
    if suite == "code_live":
        from eval_lockbox_v2 import item_messages_v2

        msgs = item_messages_v2(item, "code_live")
        return _format_chat_mode(tok, msgs, enable_thinking=False)
    return _direct_prompt_for_suite(tok, item, suite)


def think_prompt_for_suite_v2(tok: Any, item: dict[str, Any], suite: str) -> str:
    """Build `<think>` (`enable_thinking=True`) prompt across all 4 Lockbox V2 showdown suites."""
    if suite == "code_live":
        from eval_lockbox_v2 import item_messages_v2

        base_msgs = [dict(m) for m in item_messages_v2(item, "code_live")]
        hint = (
            " Think concisely inside <think>...</think>, close </think> promptly once you verify your "
            "algorithm, and then output the complete, clean Python solution."
        )
        if base_msgs and base_msgs[0].get("role") == "system":
            base_msgs[0]["content"] = str(base_msgs[0]["content"]).rstrip() + hint
        else:
            base_msgs.insert(
                0,
                {"role": "system", "content": "You are an expert competitive programmer." + hint},
            )
        return _format_chat_mode(tok, base_msgs, enable_thinking=True)
    return _think_prompt_for_suite(tok, item, suite)


def grade_lockbox_v2_item_unified(item: dict[str, Any], suite: str, raw_text: str) -> tuple[bool, str]:
    """Grade Lockbox V2 items with `<think>`-aware post-tag extraction.

    - `code_live`: uses exact `grade_item_v2` safe Python execution grader from `eval_lockbox_v2.py`.
    - `math_l5`, `aime_24_25`: uses robust math/AIME grader matching Block 2/4 (fallback `grade_item_v2`).
    - `olympiad_physics`: uses exact `grade_item_v2` from `eval_lockbox_v2.py`.
    """
    from eval_lockbox_v2 import grade_item_v2

    text = str(raw_text or "")
    post = _strip_think_for_grading(text)

    if suite == "code_live":
        ok, ans = grade_item_v2(item, "code_live", post)
        if ok or post == text:
            return bool(ok), str(ans)
        ok2, ans2 = grade_item_v2(item, "code_live", text)
        return bool(ok2), str(ans2)

    if suite in ("math_l5", "aime_24_25"):
        try:
            from eval_qwen35_sampling_breakthrough_i14 import _grade_robust

            ok, ans = _grade_robust(item, suite, post)
            if ok or post == text:
                return bool(ok), str(ans)
            ok2, ans2 = _grade_robust(item, suite, text)
            return bool(ok2), str(ans2)
        except Exception:
            pass

    ok, ans = grade_item_v2(item, suite, post)
    if ok or post == text:
        return bool(ok), str(ans)
    ok2, ans2 = grade_item_v2(item, suite, text)
    return bool(ok2), str(ans2)


# =============================================================================
# 2. Smart Zero-Redundancy Verified Cache Validator & Reuser
# =============================================================================

def _extract_b4c_arm_rows(
    b4c_data: dict[str, Any],
    *,
    arm: str,
    suite: str,
    target_ids: list[str],
    direct_max_new: int,
    think_budget: int,
    answer_budget: int,
    lora_ckpt_path: str,
    lora_loaded: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None, str]:
    """Validate and extract exact matching rows from Block 2 (`b4c`) JSON for `arm1`, `arm2`, or `arm3`."""
    p3 = b4c_data.get("part3_eval")
    if not isinstance(p3, dict):
        return {}, None, "b4c:missing_part3_eval"
    cfg = p3.get("config")
    if not isinstance(cfg, dict):
        return {}, None, "b4c:missing_part3_config"
    if "greedy" not in str(cfg.get("decoding", "greedy")).lower():
        return {}, None, f"b4c:non_greedy_decoding({cfg.get('decoding')})"

    sdata = p3.get(suite)
    if not isinstance(sdata, dict) or not isinstance(sdata.get("rows"), list):
        return {}, None, f"b4c:suite_missing({suite})"

    if arm == "arm1_base_direct_2k":
        if int(cfg.get("direct_max_new", -1)) != int(direct_max_new):
            return {}, None, f"b4c:direct_max_new_mismatch({cfg.get('direct_max_new')}!={direct_max_new})"
        arm_prefix = "arm1"
        summary_key = "arm1_base_direct_2k"
    elif arm == "arm2_base_budget_forced_think":
        if int(cfg.get("think_budget", -1)) != int(think_budget):
            return {}, None, f"b4c:think_budget_mismatch({cfg.get('think_budget')}!={think_budget})"
        if int(cfg.get("answer_budget", -1)) != int(answer_budget):
            return {}, None, f"b4c:answer_budget_mismatch({cfg.get('answer_budget')}!={answer_budget})"
        arm_prefix = "arm2"
        summary_key = "arm2_base_budget_forced_think"
    elif arm == "arm3_concise_think_lora":
        if not lora_loaded:
            return {}, None, "b4c:lora_adapter_not_loaded_fallback_active"
        if int(cfg.get("think_budget", -1)) != int(think_budget):
            return {}, None, f"b4c:think_budget_mismatch({cfg.get('think_budget')}!={think_budget})"
        if int(cfg.get("answer_budget", -1)) != int(answer_budget):
            return {}, None, f"b4c:answer_budget_mismatch({cfg.get('answer_budget')}!={answer_budget})"
        rec_ckpt = (
            (b4c_data.get("part2_train") or {}).get("lora_ckpt")
            or (b4c_data.get("summary") or {}).get("lora_ckpt")
        )
        if rec_ckpt and os.path.basename(str(rec_ckpt)) != os.path.basename(str(lora_ckpt_path)):
            return {}, None, f"b4c:lora_ckpt_mismatch({rec_ckpt}!={lora_ckpt_path})"
        arm_prefix = "arm3"
        summary_key = "arm3_trained_concise_think_lora"
    else:
        return {}, None, f"b4c:unsupported_arm({arm})"

    rows_raw = sdata["rows"]
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows_raw:
        if not isinstance(r, dict) or "id" not in r or f"{arm_prefix}_ok" not in r:
            return {}, None, "b4c:malformed_row"
        iid = str(r["id"])
        if iid in by_id:
            return {}, None, f"b4c:duplicate_id({iid})"
        nt = int(r.get(f"{arm_prefix}_toks", 0))
        if arm == "arm1_base_direct_2k":
            trunc = bool(nt >= int(direct_max_new) - 8)
            nat_c = False
            frc_c = False
        else:
            nat_c = bool(r.get(f"{arm_prefix}_nat_close", False))
            frc_c = bool(r.get(f"{arm_prefix}_forced", False))
            # Exact conservative indicator when per-item trunc isn't stored; full-suite trunc_rate overrides if 100% match
            trunc = bool(nt >= int(think_budget) + int(answer_budget) - 8)
        by_id[iid] = {
            "id": iid,
            "ok": bool(r[f"{arm_prefix}_ok"]),
            "pred": str(r.get(f"{arm_prefix}_pred", ""))[:48],
            "n_tokens": nt,
            "think_tokens": 0 if arm == "arm1_base_direct_2k" else max(0, min(nt, int(think_budget))),
            "answer_tokens": nt if arm == "arm1_base_direct_2k" else max(0, nt - int(think_budget)),
            "closed_naturally": nat_c,
            "forced_close": frc_c,
            "truncated": trunc,
            "reused_from": "b4c",
        }

    matched = {iid: by_id[iid] for iid in target_ids if iid in by_id}
    if not matched:
        return {}, None, "b4c:zero_id_overlap"

    arm_sum = sdata.get(summary_key) if isinstance(sdata.get(summary_key), dict) else None
    full_meta: dict[str, Any] | None = None
    if len(matched) == len(target_ids) and len(rows_raw) == len(target_ids) and arm_sum is not None:
        # Verify exact ordered ID parity for full-suite aggregate stats reuse
        if [str(r["id"]) for r in rows_raw] == list(target_ids):
            tot_toks = sum(int(matched[iid]["n_tokens"]) for iid in target_ids)
            el_s = float(arm_sum.get("elapsed_s", 0.0) or 0.0)
            full_meta = {
                "trunc_rate": float(arm_sum.get("trunc_rate", 0.0)),
                "natural_close_rate": float(arm_sum.get("natural_close_rate", 0.0)),
                "forced_close_rate": float(arm_sum.get("forced_close_rate", 0.0)),
                "mean_think_tokens": float(arm_sum.get("mean_think_tokens", 0.0)),
                "mean_answer_tokens": float(arm_sum.get("mean_answer_tokens", 0.0)),
                "elapsed_s": el_s,
                "agg_tok_s": round(tot_toks / max(1e-6, el_s), 2) if el_s > 0.0 else 0.0,
                "pct_tokens_gated_t2": 0.0,
            }
    return matched, full_meta, "ok"


def _extract_b4d_arm_rows(
    b4d_data: dict[str, Any],
    *,
    arm: str,
    suite: str,
    target_ids: list[str],
    direct_max_new: int,
    tau_entropy: float,
    bridge_ckpt_path: str,
    bridge_loaded: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None, str]:
    """Validate and extract exact matching rows from Block 4 (`b4d`) JSON for `arm1` or `arm4`."""
    ekey = f"eval_{suite}"
    ev = b4d_data.get(ekey)
    if not isinstance(ev, dict) or not isinstance(ev.get("rows"), list):
        return {}, None, f"b4d:suite_missing({ekey})"

    if int(ev.get("max_new", -1)) != int(direct_max_new):
        return {}, None, f"b4d:max_new_mismatch({ev.get('max_new')}!={direct_max_new})"

    if arm == "arm1_base_direct_2k":
        src_arm = "arm1_t1_base"
    elif arm == "arm4_pingpong_v2_entropy_gated":
        if not bridge_loaded:
            return {}, None, "b4d:bridge_adapter_not_loaded_fallback_active"
        if abs(float(ev.get("tau_entropy", -999.0)) - float(tau_entropy)) > 1e-6:
            return {}, None, f"b4d:tau_entropy_mismatch({ev.get('tau_entropy')}!={tau_entropy})"
        rec_ckpt = (b4d_data.get("bridge_train") or {}).get("ckpt")
        if rec_ckpt and os.path.basename(str(rec_ckpt)) != os.path.basename(str(bridge_ckpt_path)):
            return {}, None, f"b4d:bridge_ckpt_mismatch({rec_ckpt}!={bridge_ckpt_path})"
        src_arm = "arm3_t2_dual_bridge_entropy_gated"
    else:
        return {}, None, f"b4d:unsupported_arm({arm})"

    rows_raw = ev["rows"]
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows_raw:
        if not isinstance(r, dict) or "id" not in r or f"{src_arm}_ok" not in r:
            return {}, None, "b4d:malformed_row"
        iid = str(r["id"])
        if iid in by_id:
            return {}, None, f"b4d:duplicate_id({iid})"
        nt = int(r.get(f"{src_arm}_toks", 0))
        by_id[iid] = {
            "id": iid,
            "ok": bool(r[f"{src_arm}_ok"]),
            "pred": str(r.get(f"{src_arm}_pred", ""))[:48],
            "n_tokens": nt,
            "think_tokens": 0,
            "answer_tokens": nt,
            "closed_naturally": False,
            "forced_close": False,
            "truncated": bool(nt >= int(direct_max_new) - 8),
            "reused_from": "b4d",
        }

    matched = {iid: by_id[iid] for iid in target_ids if iid in by_id}
    if not matched:
        return {}, None, "b4d:zero_id_overlap"

    arm_sum = ev.get(src_arm) if isinstance(ev.get(src_arm), dict) else None
    full_meta: dict[str, Any] | None = None
    if len(matched) == len(target_ids) and arm_sum is not None:
        n_src = max(1, int(arm_sum.get("n", len(rows_raw))))
        scale = float(len(target_ids)) / float(n_src)
        full_meta = {
            "trunc_rate": round(sum(int(matched[iid]["truncated"]) for iid in target_ids) / max(1, len(target_ids)), 4),
            "natural_close_rate": 0.0,
            "forced_close_rate": 0.0,
            "mean_think_tokens": 0.0,
            "mean_answer_tokens": round(sum(int(matched[iid]["n_tokens"]) for iid in target_ids) / max(1, len(target_ids)), 1),
            "elapsed_s": round(float(arm_sum.get("total_elapsed_s", 0.0) or 0.0) * scale, 1),
            "agg_tok_s": float(arm_sum.get("decode_tok_s", 0.0) or 0.0),
            "pct_tokens_gated_t2": float(arm_sum.get("pct_tokens_gated_t2", 0.0) or 0.0),
        }
    return matched, full_meta, "ok"


def validate_and_load_cached_arm_rows(
    *,
    arm: str,
    suite: str,
    target_items: Sequence[dict[str, Any]],
    b4c_data: dict[str, Any] | None = None,
    b4d_data: dict[str, Any] | None = None,
    direct_max_new: int = 2048,
    think_budget: int = 1280,
    answer_budget: int = 512,
    tau_entropy: float = 0.65,
    lora_ckpt_path: str = DEFAULT_LORA_CKPT,
    bridge_ckpt_path: str = DEFAULT_BRIDGE_CKPT,
    lora_loaded: bool = True,
    bridge_loaded: bool = True,
    reuse_cache: bool = True,
) -> dict[str, Any]:
    """Validate cross-run Block 2 (`b4c`) & Block 4 (`b4d`) caches with strict ID + config verification.

    Never reuses rows if `--no-reuse-cache` is active, if `arm == "arm5_unified_stack"`, or if any
    generation parameter / adapter / item ID check fails.
    """
    target_ids = [str(it["id"]) for it in target_items]
    empty_res: dict[str, Any] = {
        "reused_by_id": {},
        "missing_indices": list(range(len(target_ids))),
        "cache_source": "none",
        "full_suite_meta": None,
        "rejection_reasons": [],
    }
    if not reuse_cache or arm == "arm5_unified_stack":
        if not reuse_cache:
            empty_res["rejection_reasons"].append("cache_reuse_disabled")
        return empty_res

    reasons: list[str] = []
    candidates: list[tuple[int, int, str, dict[str, dict[str, Any]], dict[str, Any] | None]] = []

    if arm in ("arm1_base_direct_2k", "arm4_pingpong_v2_entropy_gated") and isinstance(b4d_data, dict) and b4d_data:
        m_d, meta_d, r_d = _extract_b4d_arm_rows(
            b4d_data,
            arm=arm,
            suite=suite,
            target_ids=target_ids,
            direct_max_new=direct_max_new,
            tau_entropy=tau_entropy,
            bridge_ckpt_path=bridge_ckpt_path,
            bridge_loaded=bridge_loaded,
        )
        if m_d:
            # Priority 2 for b4d (records exact decode_tok_s + pct_tokens_gated_t2)
            candidates.append((len(m_d), 2, "b4d", m_d, meta_d))
        else:
            reasons.append(r_d)

    if arm in ("arm1_base_direct_2k", "arm2_base_budget_forced_think", "arm3_concise_think_lora") and isinstance(b4c_data, dict) and b4c_data:
        m_c, meta_c, r_c = _extract_b4c_arm_rows(
            b4c_data,
            arm=arm,
            suite=suite,
            target_ids=target_ids,
            direct_max_new=direct_max_new,
            think_budget=think_budget,
            answer_budget=answer_budget,
            lora_ckpt_path=lora_ckpt_path,
            lora_loaded=lora_loaded,
        )
        if m_c:
            candidates.append((len(m_c), 1, "b4c", m_c, meta_c))
        else:
            reasons.append(r_c)

    if not candidates:
        empty_res["rejection_reasons"] = reasons
        return empty_res

    # Pick the candidate with the most verified matching IDs (breaking ties in favor of b4d's richer perf metrics)
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, best_src, best_matched, best_meta = candidates[0]
    missing_indices = [i for i, iid in enumerate(target_ids) if iid not in best_matched]
    return {
        "reused_by_id": best_matched,
        "missing_indices": missing_indices,
        "cache_source": best_src,
        "full_suite_meta": best_meta if not missing_indices else None,
        "rejection_reasons": reasons,
    }


# =============================================================================
# 3. Unified Generator: UpperLoRA + DualHybridPingPongBridge (Entropy-Gated T=2)
#    INSIDE Hard `</think>` Budget-Forcing (Zero Cache Mutation!)
# =============================================================================

@torch.no_grad()
def generate_unified_budget_pingpong_tensors(
    pp: DualHybridPingPongBridge,
    input_ids: torch.LongTensor,
    *,
    attention_mask: torch.LongTensor | None = None,
    mode: str = "t2_entropy_gated",
    tau_entropy: float | None = None,
    entropy_top_k: int | None = None,
    think_budget: int = 1280,
    answer_budget: int = 512,
    think_end_id: int,
    close_seq_ids: list[int],
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int = 0,
    use_cudagraph: bool = True,
    stop_on_boxed_repeat: int = 0,
    gate_only_in_think: bool = False,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Unified Greedy Generator combining:
      1. Active `UpperLoRA` on `pp.base_model.model.layers[20..31]` (toggled via `set_loras_active`)
      2. `DualHybridPingPongBridge` (`L23 -> L15` + `L31 -> L23`) Entropy-Gated `T=2` Read-Only Shadow Pass
      3. Per-element Hard `</think>` Budget-Forcing State Machine (`think_budget` + `close_seq_ids` + `answer_budget`)

    Guarantees:
      - Zero mutation to `sc_main` GDN (`conv_states`, `recurrent_states`) & Full-Attention (`K/V`) states!
      - Bit-for-bit exact `B=2` left-padded == `B=1` unpadded parity.
      - Bit-for-bit exact zero-init identity (`lora_b=0`, `alpha_1=alpha_2=0` -> matches stock `T=1` budget-forced!).
    """
    valid_modes = ("t1", "t2_entropy_gated")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported unified mode={mode!r}; expected one of {valid_modes}")

    tau = float(pp.cfg.tau_entropy if tau_entropy is None else tau_entropy)
    top_k = int(pp.cfg.entropy_top_k if entropy_top_k is None else entropy_top_k)

    model = pp.base_model
    inner = model.model
    dev = pp.device
    nl = len(inner.layers)
    dst1 = int(pp.cfg.dst1_layer)
    mid = int(pp.cfg.mid_layer)
    src2 = int(pp.cfg.src2_layer)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
    dec_layers = inner.layers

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

    sc_main, is_static = _make_hybrid_cache_local(model, max_cache_len=max_cache_len)

    # --- Prefill (`L0` tokens) ---
    t_pre0 = time.perf_counter()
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
        full_mask_nocache = (torch.arange(L0, device=dev).view(1, 1, 1, L0) <= q_idx).expand(B, 1, L0, L0)
        lin_mask_pre = None
    else:
        lp = left_pad_lens.view(B, 1, 1, 1)
        full_mask_pre = (k_idx <= q_idx) & ((k_idx >= lp) | (q_idx < lp))
        k_nc = torch.arange(L0, device=dev).view(1, 1, 1, L0)
        full_mask_nocache = (k_nc <= q_idx) & ((k_nc >= lp) | (q_idx < lp))
        lin_mask_pre = am_2d
    cpos_pre = torch.arange(L0, dtype=torch.long, device=dev) if is_static else None

    for lid in range(0, dst1):
        h = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)
    h_dst1_in = h
    for lid in range(dst1, mid + 1):
        h = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)
    h_mid_1 = h
    h_src2_1 = h_mid_1
    for lid in range(mid + 1, nl):
        h = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], h, pos_emb, full_mask_pre, lin_mask_pre, pos_pre, sc_main, cpos_pre)
        if lid == src2:
            h_src2_1 = h
    h_p1_final = h

    total_active_steps = 0
    total_gated_steps = 0
    think_active_steps = 0
    think_gated_steps = 0
    ans_active_steps = 0
    ans_gated_steps = 0
    ent_sum = 0.0
    ent_cnt = 0

    z1_pre = model.lm_head(inner.norm(h_p1_final)[:, -1:, :])[:, -1, :]
    pre_needs_pred = not (think_budget == 0 and len(close_seq) > 0)
    if mode == "t2_entropy_gated" and pre_needs_pred:
        ent = compute_top_k_entropy(z1_pre, top_k=top_k)
        gated = ent > tau
        total_active_steps += B
        total_gated_steps += int(gated.sum().item())
        think_active_steps += B
        think_gated_steps += int(gated.sum().item())
        ent_sum += float(ent.sum().item())
        ent_cnt += B
        if bool(gated.any().item()):
            # Stateless read-only Pass 2 during prefill (`use_cache=False`, zero mutation to `sc_main`!)
            h_p2 = pp.bridge1(h_dst1_in, h_mid_1)
            for lid in range(dst1, mid + 1):
                am = full_mask_nocache if layer_types[lid] == "full_attention" else lin_mask_pre
                kw: dict[str, Any] = {"attention_mask": am, "position_ids": pos_pre, "use_cache": False}
                if pos_emb is not None:
                    kw["position_embeddings"] = pos_emb
                out = dec_layers[lid](h_p2, **kw)
                h_p2 = out[0] if isinstance(out, tuple) else out
            h_p2 = pp.bridge2(h_p2, h_src2_1)
            for lid in range(mid + 1, nl):
                am = full_mask_nocache if layer_types[lid] == "full_attention" else lin_mask_pre
                kw = {"attention_mask": am, "position_ids": pos_pre, "use_cache": False}
                if pos_emb is not None:
                    kw["position_embeddings"] = pos_emb
                out = dec_layers[lid](h_p2, **kw)
                h_p2 = out[0] if isinstance(out, tuple) else out
            z2_pre = model.lm_head(inner.norm(h_p2)[:, -1:, :])[:, -1, :]
            next_logits = torch.where(gated.unsqueeze(-1), z2_pre.to(z1_pre.dtype), z1_pre)
        else:
            next_logits = z1_pre
    else:
        next_logits = z1_pre
        if pre_needs_pred:
            total_active_steps += B
            think_active_steps += B

    if dev.type == "cuda":
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0

    # Optional CUDAGraph for Pass 1 on CUDA (captures current LoRA active state cleanly per batch!)
    cg_step = None
    if use_cudagraph and is_static and dev.type == "cuda":
        try:
            cg_step = _create_dual_pp_cudagraph_step(
                pp,
                sc_main,
                None,
                num_passes=1,
                max_cache_len=max_cache_len,
                batch_size=B,
                dtype=h.dtype,
                capture_p1_states=(mode == "t2_entropy_gated"),
            )
        except Exception as exc:
            print(f"  [WARN] Unified CUDAGraph capture failed ({mode}) -> eager decode: {exc}", flush=True)
            cg_step = None

    # Preallocate StaticCache pre-step scratch buffers once on CUDA (zero per-step alloc churn!)
    static_pre_conv: dict[int, torch.Tensor] = {}
    static_pre_rec: dict[int, torch.Tensor] = {}
    static_pre_cum: dict[int, Any] = {}
    if mode == "t2_entropy_gated" and is_static:
        for lid in range(dst1, nl):
            lyr = sc_main.layers[lid]
            cs = _get_static_gdn_tensor(lyr, "conv_states")
            if cs is not None:
                static_pre_conv[lid] = torch.empty_like(cs)
            rs = _get_static_gdn_tensor(lyr, "recurrent_states")
            if rs is not None:
                static_pre_rec[lid] = torch.empty_like(rs)
            if hasattr(lyr, "cumulative_length"):
                static_pre_cum[lid] = (
                    torch.empty_like(lyr.cumulative_length)
                    if isinstance(lyr.cumulative_length, torch.Tensor)
                    else int(lyr.cumulative_length)
                )

    # --- Per-Element Hard `</think>` Budget-Forcing + Entropy-Gated `T=2` Decode Loop ---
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
        cand_cpu = next_logits.argmax(dim=-1).tolist()
        nxt_list = [int(pad_token_id)] * B

        for b in range(B):
            if finished_list[b]:
                nxt_list[b] = int(pad_token_id)
                continue

            # 1. Drain any pending force-injected `\n</think>\n` closing tokens
            if forced_queues[b]:
                nxt_list[b] = int(forced_queues[b].pop(0))
                continue

            # 2. If still inside `<think>` and budget reached -> trigger hard `</think>` injection!
            if in_think[b] and think_steps[b] >= think_budget:
                in_think[b] = False
                was_forced[b] = True
                if close_seq:
                    forced_queues[b] = list(close_seq)
                    nxt_list[b] = int(forced_queues[b].pop(0))
                    continue

            # 3. Normal model-emitted token (pre-budget `<think>` OR post-`</think>` answer)
            tok_b = int(cand_cpu[b])
            nxt_list[b] = tok_b

            if tok_b in eos_set:
                finished_list[b] = True
                hit_eos_list[b] = True
                finish_len[b] = step
                continue

            if in_think[b]:
                if tok_b == int(think_end_id):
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

        # Optional Law #21 repeated `\boxed{}` early-stop ONLY after `</think>` closed & queue drained!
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

        # Determine which rows genuinely need a model prediction on the NEXT step (skip finished & forced-inject steps!)
        need_pred_list = [
            (not finished_list[b])
            and (not forced_queues[b])
            and not (in_think[b] and think_steps[b] >= think_budget and len(close_seq) > 0)
            for b in range(B)
        ]
        elig_t2_list = [
            need_pred_list[b] and (in_think[b] if gate_only_in_think else True)
            for b in range(B)
        ]
        need_pred_mask = torch.tensor(need_pred_list, dtype=torch.bool, device=dev)
        elig_t2_mask = torch.tensor(elig_t2_list, dtype=torch.bool, device=dev)
        n_pred_now = sum(int(x) for x in need_pred_list)
        n_think_now = sum(int(need_pred_list[b] and in_think[b]) for b in range(B))
        n_ans_now = n_pred_now - n_think_now

        cur_pos = cur_pos + 1

        if cg_step is not None and mode == "t1":
            next_logits = cg_step(nxt.unsqueeze(1), cur_pos, cpos, left_pad_lens)
            total_active_steps += n_pred_now
            think_active_steps += n_think_now
            ans_active_steps += n_ans_now
        elif cg_step is not None and mode == "t2_entropy_gated":
            for lid, buf in static_pre_conv.items():
                buf.copy_(_get_static_gdn_tensor(sc_main.layers[lid], "conv_states"))
            for lid, buf in static_pre_rec.items():
                buf.copy_(_get_static_gdn_tensor(sc_main.layers[lid], "recurrent_states"))
            for lid in list(static_pre_cum.keys()):
                cl = sc_main.layers[lid].cumulative_length
                if isinstance(cl, torch.Tensor):
                    static_pre_cum[lid].copy_(cl)
                else:
                    static_pre_cum[lid] = int(cl)
            pre_state: Any = (static_pre_conv, static_pre_rec, static_pre_cum)

            z1, hs_dst1_in, hs_mid_1, hs_src2_1, fm_cg = cg_step(nxt.unsqueeze(1), cur_pos, cpos, left_pad_lens)
            ent = compute_top_k_entropy(z1, top_k=top_k)
            gated = (ent > tau) & elig_t2_mask
            total_active_steps += n_pred_now
            think_active_steps += n_think_now
            ans_active_steps += n_ans_now
            if n_pred_now > 0:
                ent_sum += float(ent[need_pred_mask].sum().item())
                ent_cnt += n_pred_now
                gated_cpu = gated.tolist()
                total_gated_steps += sum(int(x) for x in gated_cpu)
                think_gated_steps += sum(int(gated_cpu[b] and in_think[b]) for b in range(B))
                ans_gated_steps += sum(int(gated_cpu[b] and not in_think[b]) for b in range(B))
            if bool(gated.any().item()):
                pe_g = inner.rotary_emb(hs_dst1_in, cur_pos.unsqueeze(0).expand(3, -1, -1)) if hasattr(inner, "rotary_emb") else None
                z2 = run_readonly_shadow_pass2(
                    pp,
                    hs_dst1_in,
                    hs_mid_1,
                    hs_src2_1,
                    pos_emb=pe_g,
                    full_mask=fm_cg,
                    cur_pos=cur_pos,
                    pkv_1=sc_main,
                    is_static=True,
                    cpos=cpos,
                    pre_state=pre_state,
                    row_indices=None,
                )
                next_logits = torch.where(gated.unsqueeze(-1), z2.to(z1.dtype), z1)
            else:
                next_logits = z1
        else:
            step_ids = nxt.unsqueeze(1)
            hs = inner.embed_tokens(step_ids.to(emb_w.device)).to(dev)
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

            pre_state = None
            if mode == "t2_entropy_gated":
                if is_static:
                    for lid, buf in static_pre_conv.items():
                        buf.copy_(_get_static_gdn_tensor(sc_main.layers[lid], "conv_states"))
                    for lid, buf in static_pre_rec.items():
                        buf.copy_(_get_static_gdn_tensor(sc_main.layers[lid], "recurrent_states"))
                    for lid in list(static_pre_cum.keys()):
                        cl = sc_main.layers[lid].cumulative_length
                        if isinstance(cl, torch.Tensor):
                            static_pre_cum[lid].copy_(cl)
                        else:
                            static_pre_cum[lid] = int(cl)
                    pre_state = (static_pre_conv, static_pre_rec, static_pre_cum)
                else:
                    pre_state = _snapshot_dynamic_pre_step(sc_main, dst1, nl)

            for lid in range(0, dst1):
                hs = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
            hs_dst1_in = hs
            for lid in range(dst1, mid + 1):
                hs = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
            hs_mid_1 = hs
            hs_src2_1 = hs_mid_1
            for lid in range(mid + 1, nl):
                hs = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], hs, pe, fm, None, cur_pos, sc_main, cp_t)
                if lid == src2:
                    hs_src2_1 = hs
            z1 = model.lm_head(inner.norm(hs)[:, -1:, :])[:, -1, :]

            total_active_steps += n_pred_now
            think_active_steps += n_think_now
            ans_active_steps += n_ans_now

            if mode == "t1":
                next_logits = z1
            else:
                ent = compute_top_k_entropy(z1, top_k=top_k)
                gated = (ent > tau) & elig_t2_mask
                if n_pred_now > 0:
                    ent_sum += float(ent[need_pred_mask].sum().item())
                    ent_cnt += n_pred_now
                    gated_cpu = gated.tolist()
                    total_gated_steps += sum(int(x) for x in gated_cpu)
                    think_gated_steps += sum(int(gated_cpu[b] and in_think[b]) for b in range(B))
                    ans_gated_steps += sum(int(gated_cpu[b] and not in_think[b]) for b in range(B))
                if bool(gated.any().item()):
                    if not is_static:
                        g_idx = gated.nonzero(as_tuple=False).squeeze(-1)
                        z2_sub = run_readonly_shadow_pass2(
                            pp,
                            hs_dst1_in,
                            hs_mid_1,
                            hs_src2_1,
                            pos_emb=pe,
                            full_mask=fm,
                            cur_pos=cur_pos,
                            pkv_1=sc_main,
                            is_static=False,
                            cpos=cpos,
                            pre_state=pre_state,
                            row_indices=g_idx,
                        )
                        next_logits = z1.clone()
                        next_logits.index_copy_(0, g_idx, z2_sub.to(z1.dtype))
                    else:
                        z2 = run_readonly_shadow_pass2(
                            pp,
                            hs_dst1_in,
                            hs_mid_1,
                            hs_src2_1,
                            pos_emb=pe,
                            full_mask=fm,
                            cur_pos=cur_pos,
                            pkv_1=sc_main,
                            is_static=True,
                            cpos=cpos,
                            pre_state=pre_state,
                            row_indices=None,
                        )
                        next_logits = torch.where(gated.unsqueeze(-1), z2.to(z1.dtype), z1)
                else:
                    next_logits = z1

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

    pct_gated = 0.0 if mode == "t1" else round(100.0 * total_gated_steps / max(1, total_active_steps), 2)
    pct_think_gated = 0.0 if mode == "t1" else round(100.0 * think_gated_steps / max(1, think_active_steps), 2)
    pct_ans_gated = 0.0 if mode == "t1" else round(100.0 * ans_gated_steps / max(1, ans_active_steps), 2)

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
        "mode": mode,
        "n_generated_total": n_active_total,
        "n_active_steps": total_active_steps,
        "n_tokens_gated_t2": total_gated_steps,
        "pct_tokens_gated_t2": pct_gated,
        "pct_think_tokens_gated_t2": pct_think_gated,
        "pct_answer_tokens_gated_t2": pct_ans_gated,
        "mean_entropy": round(ent_sum / max(1, ent_cnt), 4) if ent_cnt > 0 else None,
        "prefill_s": round(prefill_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(n_active_total / max(1e-6, decode_s), 2),
        "used_cudagraph": bool(cg_step is not None),
        "backend": "cudagraph" if cg_step is not None else "qwen35_eager",
    }


@torch.no_grad()
def generate_batch_unified_budget_pingpong(
    pp: DualHybridPingPongBridge,
    tok: Any,
    prompts: list[str],
    *,
    mode: str = "t2_entropy_gated",
    tau_entropy: float = 0.65,
    think_budget: int = 1280,
    answer_budget: int = 512,
    bs: int = 4,
    eos_list: list[int] | None = None,
    label: str = "Arm5-Unified",
    use_cudagraph: bool = True,
    stop_on_boxed_repeat: int = 2,
    gate_only_in_think: bool = False,
    think_end_id: int | None = None,
    close_seq_ids: list[int] | None = None,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """High-level batched left-padded Unified Stack (`UpperLoRA` + `DualPingPong` + Budget-Forced `<think>`)."""
    if not prompts:
        return [], {"agg_tok_s": 0.0, "pct_tokens_gated_t2": 0.0, "total_decode_s": 0.0, "total_elapsed_s": 0.0}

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
    tot_gen_toks = 0
    tot_dec_s = 0.0
    tot_active_steps = 0
    tot_gated_steps = 0
    cg_batches = 0
    n_batches = 0

    for s0 in range(0, len(order), max(1, int(bs))):
        idxs = order[s0 : s0 + max(1, int(bs))]
        enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"]
        amask = enc["attention_mask"] if len(idxs) > 1 else None

        res = generate_unified_budget_pingpong_tensors(
            pp,
            inp,
            attention_mask=amask,
            mode=mode,
            tau_entropy=float(tau_entropy),
            think_budget=int(think_budget),
            answer_budget=int(answer_budget),
            think_end_id=int(think_end_id),
            close_seq_ids=list(close_seq_ids),
            eos_token_id=eos_list,
            pad_token_id=pad_id,
            use_cudagraph=bool(use_cudagraph),
            stop_on_boxed_repeat=int(stop_on_boxed_repeat),
            gate_only_in_think=bool(gate_only_in_think),
            tokenizer=(tok if int(stop_on_boxed_repeat) > 0 else None),
        )
        spd = float(res["decode_tok_s"])
        pct_g = float(res["pct_tokens_gated_t2"])
        bk = str(res["backend"])
        tot_gen_toks += int(res["n_generated_total"])
        tot_dec_s += float(res["decode_s"])
        tot_active_steps += int(res["n_active_steps"])
        tot_gated_steps += int(res["n_tokens_gated_t2"])
        cg_batches += int(bool(res["used_cudagraph"]))
        n_batches += 1

        for bi, orig_i in enumerate(idxs):
            gen_ids = list(res["per_item_gen_ids"][bi])
            txt = tok.decode(gen_ids, skip_special_tokens=False).strip()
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
                f"  [{label:26s} ({bk:9s}) {done:2d}/{len(prompts)}] spd={spd:5.1f} tok/s | "
                f"gated={pct_g:5.1f}% | el={el_m:.1f}m | vram={_peak_vram_mb_safe():.0f}MB",
                flush=True,
            )

    perf = {
        "mode": mode,
        "agg_tok_s": round(tot_gen_toks / max(1e-6, tot_dec_s), 2),
        "total_decode_s": round(tot_dec_s, 2),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "total_gen_tokens": tot_gen_toks,
        "n_tokens_gated_t2": tot_gated_steps,
        "n_active_steps": tot_active_steps,
        "pct_tokens_gated_t2": 0.0 if mode == "t1" else round(100.0 * tot_gated_steps / max(1, tot_active_steps), 2),
        "cudagraph_batches": f"{cg_batches}/{n_batches}",
    }
    return [out_map[i] for i in range(len(prompts))], perf


# =============================================================================
# 4. Block 1 + Block 2 + Block 4 Synergy: `CenteredSpanOverwriteBank` O(1)
#    Memory-Capped `4,096t` Long-Context Stress Verification Inside Arm 5
# =============================================================================

def _get_dynamic_kv_pair(pkv: Any, idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Read `(K, V)` cleanly from either `Qwen3_5DynamicCache.key_cache` OR `.layers[idx].keys`."""
    if hasattr(pkv, "key_cache") and idx < len(pkv.key_cache):
        return pkv.key_cache[idx], pkv.value_cache[idx]
    layers = getattr(pkv, "layers", None)
    if layers is not None and idx < len(layers):
        return getattr(layers[idx], "keys", None), getattr(layers[idx], "values", None)
    return None, None


def _set_dynamic_kv_pair(pkv: Any, idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
    """Write `(K, V)` cleanly into either `Qwen3_5DynamicCache.key_cache` OR `.layers[idx].keys`."""
    if hasattr(pkv, "key_cache") and idx < len(pkv.key_cache):
        pkv.key_cache[idx] = k.contiguous()
        pkv.value_cache[idx] = v.contiguous()
        return
    layers = getattr(pkv, "layers", None)
    if layers is not None and idx < len(layers):
        layers[idx].keys = k.contiguous()
        layers[idx].values = v.contiguous()


def _dynamic_full_attn_kv_stats(pkv: Any, full_layers: Sequence[int]) -> tuple[int, int]:
    """Return `(max_kv_slots, total_full_attn_kv_bytes)` across all full-attention layers."""
    max_slots = 0
    total_bytes = 0
    for idx in full_layers:
        ks, vs = _get_dynamic_kv_pair(pkv, idx)
        if isinstance(ks, torch.Tensor) and ks.ndim == 4:
            max_slots = max(max_slots, int(ks.shape[-2]))
            total_bytes += int(ks.numel() * ks.element_size())
        if isinstance(vs, torch.Tensor) and vs.ndim == 4:
            total_bytes += int(vs.numel() * vs.element_size())
    return max_slots, total_bytes


def _score_evicted_tokens(kv_bank: Any | None, idx: int, k_ev: torch.Tensor, v_ev: torch.Tensor) -> torch.Tensor:
    """Score evicted tokens `[1, H, C, D] -> [1, H, C]` using `kv_bank` if loaded, else zero-param energy norm."""
    if kv_bank is not None and hasattr(kv_bank, "layers") and str(idx) in kv_bank.layers:
        return kv_bank.layers[str(idx)].score_tokens(k_ev, v_ev)
    # Clean zero-parameter K*V energy salience fallback (CPU smoke / missing bank checkpoint)
    return k_ev.float().norm(dim=-1) * v_ev.float().norm(dim=-1)


@torch.no_grad()
def generate_o1_capped_unified_arm5_single(
    pp: DualHybridPingPongBridge,
    input_ids: torch.LongTensor,
    *,
    enable_o1_cap: bool = True,
    kv_bank: Any | None = None,
    sink: int = 64,
    window: int = 512,
    m_sal: int = 128,
    span_len: int = 32,
    left_ctx: int = 14,
    fold_trigger: int = 128,
    prefill_chunk: int = 512,
    tau_centered: float = 0.65,
    tau_raw: float = 0.86,
    gate_z: float = 0.5,
    score_margin: float = 2.0,
    tau_entropy: float = 0.65,
    entropy_top_k: int = 64,
    think_budget: int = 128,
    answer_budget: int = 48,
    think_end_id: int = -1,
    close_seq_ids: list[int] | None = None,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Run ALL 3 overnight breakthroughs simultaneously on a single long-context prompt (`B=1`):
      1. Chunked prefill with optional `CenteredSpanOverwriteBank` O(1) KV capping (`<= sink + m_sal + window`)
      2. Active `UpperLoRA` on upper layers (`20..31`)
      3. `DualHybridPingPongBridge` Entropy-Gated `T=2` Read-Only Shadow Pass + Hard `</think>` Budget-Forcing!
    """
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
    except ImportError:
        from transformers.cache_utils import DynamicCache as Qwen3_5DynamicCache

    model = pp.base_model
    inner = model.model
    dev = pp.device
    nl = len(inner.layers)
    dst1 = int(pp.cfg.dst1_layer)
    mid = int(pp.cfg.mid_layer)
    src2 = int(pp.cfg.src2_layer)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * nl))
    full_layers = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    dec_layers = inner.layers
    head_dim = int(getattr(model.config, "head_dim", 64))
    rot_dim = min(64, max(0, head_dim // 4)) if head_dim < 256 else 64

    eos_set = (
        {int(eos_token_id)}
        if isinstance(eos_token_id, int)
        else ({int(e) for e in eos_token_id} if eos_token_id else set())
    )
    close_seq = list(close_seq_ids or [])

    pkv = Qwen3_5DynamicCache(config=model.config)
    S, W, M, trig = int(sink), int(window), int(m_sal), max(1, int(fold_trigger))
    banks = {
        idx: CenteredSpanOverwriteBank(
            m_sal=M,
            span_len=int(span_len),
            left_ctx=int(left_ctx),
            tau_centered=float(tau_centered),
            tau_raw=float(tau_raw),
            gate_z=float(gate_z),
            score_margin=float(score_margin),
            enable_key_overwrite=True,
            rot_dim=rot_dim,
        )
        for idx in full_layers
    }
    mem_lens = {idx: 0 for idx in full_layers}
    folds = 0

    def _consolidate(force: bool = False) -> None:
        nonlocal folds
        if not enable_o1_cap:
            return
        did_fold = False
        for idx in full_layers:
            ks, vs = _get_dynamic_kv_pair(pkv, idx)
            if not (isinstance(ks, torch.Tensor) and ks.ndim == 4 and isinstance(vs, torch.Tensor)):
                continue
            cur_len = int(ks.shape[-2])
            s_eff = min(S, cur_len)
            mem_len = mem_lens[idx]
            local_len = cur_len - (s_eff + mem_len)
            if (not force and local_len <= W + trig) or (force and local_len <= W):
                continue
            did_fold = True
            evict_n = local_len - W
            k_sink, v_sink = ks[:, :, :s_eff, :], vs[:, :, :s_eff, :]
            ev_s = s_eff + mem_len
            ev_e = ev_s + evict_n
            k_ev, v_ev = ks[:, :, ev_s:ev_e, :], vs[:, :, ev_s:ev_e, :]
            k_win, v_win = ks[:, :, ev_e:, :], vs[:, :, ev_e:, :]
            s_new = _score_evicted_tokens(kv_bank, idx, k_ev, v_ev)
            k_sal, v_sal = banks[idx].fold_evicted(k_ev, v_ev, s_new)
            mem_lens[idx] = int(k_sal.shape[-2])
            _set_dynamic_kv_pair(
                pkv,
                idx,
                torch.cat([k_sink, k_sal, k_win], dim=-2),
                torch.cat([v_sink, v_sal, v_win], dim=-2),
            )
        if did_fold:
            folds += 1

    # --- 1. Chunked Prefill (`B=1`) with live O(1) `CenteredSpanOverwriteBank` folding ---
    t0 = time.perf_counter()
    ids = input_ids.to(dev)
    assert int(ids.shape[0]) == 1, "O(1) stress helper expects B=1"
    L_in = int(ids.shape[1])
    c_sz = max(1, int(prefill_chunk))
    emb_w = inner.embed_tokens.weight
    pos_seen = 0
    max_kv_slots = 0
    max_kv_bytes = 0
    next_logits: torch.Tensor | None = None

    for s0 in range(0, L_in, c_sz):
        chunk = ids[:, s0 : s0 + c_sz]
        clen = int(chunk.shape[1])
        is_last = (s0 + c_sz >= L_in)
        pos_ids = torch.arange(pos_seen, pos_seen + clen, device=dev, dtype=torch.long).unsqueeze(0)
        cache_len_now = pkv.get_seq_length()
        kv_len = cache_len_now + clen
        q_i = torch.arange(clen, device=dev).view(1, 1, clen, 1)
        k_i = torch.arange(kv_len, device=dev).view(1, 1, 1, kv_len)
        fm_ch = k_i <= (cache_len_now + q_i)

        h = inner.embed_tokens(chunk.to(emb_w.device)).to(dev)
        pe = inner.rotary_emb(h, pos_ids.unsqueeze(0).expand(3, -1, -1)) if hasattr(inner, "rotary_emb") else None
        for lid in range(nl):
            h = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], h, pe, fm_ch, None, pos_ids, pkv, None)
        if is_last:
            next_logits = model.lm_head(inner.norm(h)[:, -1:, :])[:, -1, :]

        pos_seen += clen
        _consolidate(force=is_last)
        sl, kb = _dynamic_full_attn_kv_stats(pkv, full_layers)
        max_kv_slots = max(max_kv_slots, sl)
        max_kv_bytes = max(max_kv_bytes, kb)

    prefill_s = max(1e-6, time.perf_counter() - t0)
    steady_kv_slots, steady_kv_bytes = _dynamic_full_attn_kv_stats(pkv, full_layers)
    assert next_logits is not None

    # --- 2. Unified Decode (`UpperLoRA` + Entropy-Gated `T=2` Shadow Pass + Budget-Forced `<think>`) ---
    in_think = True
    think_steps = 0
    answer_steps = 0
    forced_q: list[int] = []
    closed_naturally = False
    was_forced = False
    hit_eos = False
    gen_ids: list[int] = []
    n_active = 0
    n_gated = 0
    total_steps = max(1, int(think_budget) + len(close_seq) + int(answer_budget))

    t_dec0 = time.perf_counter()
    for step_i in range(total_steps):
        if forced_q:
            tok_i = int(forced_q.pop(0))
        elif in_think and think_steps >= int(think_budget):
            in_think = False
            was_forced = True
            if close_seq:
                forced_q = list(close_seq)
                tok_i = int(forced_q.pop(0))
            else:
                tok_i = int(next_logits[0].argmax().item())
                if tok_i in eos_set:
                    hit_eos = True
                    break
                answer_steps += 1
        else:
            tok_i = int(next_logits[0].argmax().item())
            if tok_i in eos_set:
                hit_eos = True
                break
            if in_think:
                if think_end_id >= 0 and tok_i == int(think_end_id):
                    in_think = False
                    closed_naturally = True
                else:
                    think_steps += 1
            else:
                answer_steps += 1
                if answer_steps > int(answer_budget):
                    break

        gen_ids.append(tok_i)
        if (not in_think and answer_steps >= int(answer_budget)) or step_i == total_steps - 1:
            break

        step_t = torch.tensor([[tok_i]], dtype=torch.long, device=dev)
        cur_pos = torch.tensor([[pos_seen]], dtype=torch.long, device=dev)
        kv_len_now = pkv.get_seq_length() + 1
        fm_dec = torch.ones((1, 1, 1, kv_len_now), dtype=torch.bool, device=dev)
        hs = inner.embed_tokens(step_t.to(emb_w.device)).to(dev)
        pe_dec = inner.rotary_emb(hs, cur_pos.unsqueeze(0).expand(3, -1, -1)) if hasattr(inner, "rotary_emb") else None

        is_v5_layers_cache = (not hasattr(pkv, "conv_states")) and hasattr(pkv, "layers")
        if not is_v5_layers_cache:
            pre_state = _snapshot_dynamic_pre_step(pkv, dst1, nl)
        else:
            pre_v5: dict[int, tuple[Any, Any, Any, Any]] = {}
            for lid in range(dst1, nl):
                lyr = pkv.layers[lid]
                cs = getattr(lyr, "conv_states", None)
                rs = getattr(lyr, "recurrent_states", None)
                cs0 = cs[0].clone() if (isinstance(cs, dict) and cs.get(0) is not None) else None
                rs0 = rs[0].clone() if (isinstance(rs, dict) and rs.get(0) is not None) else None
                ks0 = getattr(lyr, "keys", None)
                vs0 = getattr(lyr, "values", None)
                pre_v5[lid] = (cs0, rs0, ks0, vs0)
        for lid in range(0, dst1):
            hs = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], hs, pe_dec, fm_dec, None, cur_pos, pkv, None)
        hs_dst1_in = hs
        for lid in range(dst1, mid + 1):
            hs = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], hs, pe_dec, fm_dec, None, cur_pos, pkv, None)
        hs_mid_1 = hs
        hs_src2_1 = hs_mid_1
        for lid in range(mid + 1, nl):
            hs = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], hs, pe_dec, fm_dec, None, cur_pos, pkv, None)
            if lid == src2:
                hs_src2_1 = hs
        z1 = model.lm_head(inner.norm(hs)[:, -1:, :])[:, -1, :]

        need_pred = (not forced_q) and not (in_think and think_steps >= int(think_budget) and len(close_seq) > 0)
        if need_pred:
            ent = compute_top_k_entropy(z1, top_k=int(entropy_top_k))
            n_active += 1
            if bool((ent > float(tau_entropy)).item()):
                n_gated += 1
                if not is_v5_layers_cache:
                    z2 = run_readonly_shadow_pass2(
                        pp,
                        hs_dst1_in,
                        hs_mid_1,
                        hs_src2_1,
                        pos_emb=pe_dec,
                        full_mask=fm_dec,
                        cur_pos=cur_pos,
                        pkv_1=pkv,
                        is_static=False,
                        cpos=kv_len_now - 1,
                        pre_state=pre_state,
                        row_indices=None,
                    )
                else:
                    # Save Pass-1 post-step states, swap in pre-step states, run Pass-2 read-only, then restore Pass-1!
                    post_v5: dict[int, tuple[Any, Any, Any, Any]] = {}
                    for lid in range(dst1, nl):
                        lyr = pkv.layers[lid]
                        cs = getattr(lyr, "conv_states", None)
                        rs = getattr(lyr, "recurrent_states", None)
                        post_v5[lid] = (
                            cs[0].clone() if (isinstance(cs, dict) and cs.get(0) is not None) else None,
                            rs[0].clone() if (isinstance(rs, dict) and rs.get(0) is not None) else None,
                            getattr(lyr, "keys", None),
                            getattr(lyr, "values", None),
                        )
                        cs0, rs0, ks0, vs0 = pre_v5[lid]
                        if cs0 is not None and isinstance(cs, dict):
                            cs[0] = cs0
                        if rs0 is not None and isinstance(rs, dict):
                            rs[0] = rs0
                        if ks0 is not None:
                            lyr.keys = ks0
                            lyr.values = vs0
                    h2 = pp.bridge1(hs_dst1_in, hs_mid_1)
                    for lid in range(dst1, mid + 1):
                        h2 = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], h2, pe_dec, fm_dec, None, cur_pos, pkv, None)
                    h2 = pp.bridge2(h2, hs_src2_1)
                    for lid in range(mid + 1, nl):
                        h2 = _run_qwen35_layer_cached(dec_layers[lid], layer_types[lid], h2, pe_dec, fm_dec, None, cur_pos, pkv, None)
                    z2 = model.lm_head(inner.norm(h2)[:, -1:, :])[:, -1, :]
                    for lid in range(dst1, nl):
                        lyr = pkv.layers[lid]
                        cs = getattr(lyr, "conv_states", None)
                        rs = getattr(lyr, "recurrent_states", None)
                        cs1, rs1, ks1, vs1 = post_v5[lid]
                        if cs1 is not None and isinstance(cs, dict):
                            cs[0] = cs1
                        if rs1 is not None and isinstance(rs, dict):
                            rs[0] = rs1
                        if ks1 is not None:
                            lyr.keys = ks1
                            lyr.values = vs1
                next_logits = z2.to(z1.dtype)
            else:
                next_logits = z1
        else:
            next_logits = z1

        pos_seen += 1
        _consolidate(force=False)
        sl, kb = _dynamic_full_attn_kv_stats(pkv, full_layers)
        max_kv_slots = max(max_kv_slots, sl)
        max_kv_bytes = max(max_kv_bytes, kb)

    decode_s = max(1e-6, time.perf_counter() - t_dec0)
    total_ow = sum(b.overwrites_triggered for b in banks.values())
    total_blk_c = sum(b.overwrites_blocked_by_centering for b in banks.values())
    total_blk_g = sum(b.overwrites_blocked_by_salience_gate for b in banks.values())

    return {
        "gen_ids": gen_ids,
        "n_tokens": len(gen_ids),
        "think_steps": think_steps,
        "answer_steps": answer_steps,
        "closed_naturally": closed_naturally,
        "forced_close": was_forced,
        "hit_eos": hit_eos,
        "enable_o1_cap": bool(enable_o1_cap),
        "input_tokens": L_in,
        "steady_kv_slots": steady_kv_slots,
        "max_kv_slots": max_kv_slots,
        "steady_kv_mib": round(steady_kv_bytes / (1024.0 ** 2), 3),
        "max_kv_mib": round(max_kv_bytes / (1024.0 ** 2), 3),
        "folds": folds,
        "overwrites_triggered": total_ow,
        "blocked_by_centering": total_blk_c,
        "blocked_by_salience_gate": total_blk_g,
        "n_active_steps": n_active,
        "n_tokens_gated_t2": n_gated,
        "pct_tokens_gated_t2": round(100.0 * n_gated / max(1, n_active), 2),
        "prefill_tok_s": round(L_in / prefill_s, 1),
        "decode_tok_s": round(len(gen_ids) / decode_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def run_o1_memory_stress_subset_4096t(
    pp: DualHybridPingPongBridge,
    tok: Any,
    eos_list: list[int],
    *,
    kv_bank: Any | None = None,
    n_tasks: int = 4,
    context_len: int = 4096,
    tau_entropy: float = 0.65,
    think_budget: int = 192,
    answer_budget: int = 48,
    data_path: str | None = None,
) -> dict[str, Any]:
    """Run paired `4,096t` Long-Context Stress Subset inside Arm 5 (`UpperLoRA` + `DualPingPong` + `<think>`):
    compares Uncapped `4,096t` KV vs `CenteredSpanOverwriteBank` O(1) Capped KV (`<= 704` slots = `22.0 MiB`),
    verifying ZERO degradation under strict O(1) KV capping!
    """
    from eval_qwen35_5x_overwrite_audit import (
        OVERWRITE_TASKS_SPEC,
        _load_authentic_filler_tokens,
        build_5x_overwrite_prompt_ids,
    )

    t0 = time.perf_counter()
    dp = data_path or os.path.join(ROOT, "data", "authentic_mix.jsonl")
    filler_pool = _load_authentic_filler_tokens(tok, dp, min_tokens=max(8192, int(context_len) * 2))
    tasks = list(OVERWRITE_TASKS_SPEC[: max(1, int(n_tasks))])
    think_end_id, close_seq = resolve_think_close_tokens(tok)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_list[0] if eos_list else 0))

    print(
        f"\n=== [Arm 5 O(1) Memory Stress Subset: CenteredSpanOverwriteBank @ {context_len}t "
        f"(n={len(tasks)}, sink=64 + m_sal=128 + win=512 = 704 slots, Unified LoRA + DualPP T=2 + <think>)] ===",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    uncapped_ok = uncapped_d4 = 0
    capped_ok = capped_d4 = 0
    unc_kv_mibs: list[float] = []
    cap_kv_mibs: list[float] = []
    cap_steady_slots: list[int] = []
    cap_gated_pcts: list[float] = []
    cap_ows: list[int] = []

    for idx, task in enumerate(tasks):
        inp_ids, meta = build_5x_overwrite_prompt_ids(
            tok, filler_pool, task=task, context_len=int(context_len), task_offset_idx=idx
        )
        # Ensure assistant turn opens cleanly with `<think>\n` so Arm 5 exercises unified budget-forced `<think>`
        think_open = tok.encode("<think>\n", add_special_tokens=False)
        if think_open:
            # Remove trailing `<think>\n</think>\n` if present in template by appending fresh `<think>` only if not closed
            tail_txt = tok.decode(inp_ids[0, -16:].tolist(), skip_special_tokens=False)
            if tail_txt.endswith("<think>\n</think>\n"):
                close_len = len(tok.encode("</think>\n", add_special_tokens=False))
                if close_len > 0 and int(inp_ids.shape[1]) > close_len + 8:
                    inp_ids = inp_ids[:, :-close_len]

        _cleanup_cuda_safe()
        r_unc = generate_o1_capped_unified_arm5_single(
            pp,
            inp_ids,
            enable_o1_cap=False,
            kv_bank=None,
            tau_entropy=float(tau_entropy),
            think_budget=int(think_budget),
            answer_budget=int(answer_budget),
            think_end_id=think_end_id,
            close_seq_ids=close_seq,
            eos_token_id=eos_list,
            pad_token_id=pad_id,
        )
        txt_unc = _strip_think_for_grading(tok.decode(r_unc["gen_ids"], skip_special_tokens=False).strip())
        g_unc = classify_overwrite_answer_dual(txt_unc, tuple(task["values"]))

        _cleanup_cuda_safe()
        r_cap = generate_o1_capped_unified_arm5_single(
            pp,
            inp_ids,
            enable_o1_cap=True,
            kv_bank=kv_bank,
            sink=64,
            window=512,
            m_sal=128,
            span_len=32,
            left_ctx=14,
            fold_trigger=128,
            prefill_chunk=512,
            tau_entropy=float(tau_entropy),
            think_budget=int(think_budget),
            answer_budget=int(answer_budget),
            think_end_id=think_end_id,
            close_seq_ids=close_seq,
            eos_token_id=eos_list,
            pad_token_id=pad_id,
        )
        txt_cap = _strip_think_for_grading(tok.decode(r_cap["gen_ids"], skip_special_tokens=False).strip())
        g_cap = classify_overwrite_answer_dual(txt_cap, tuple(task["values"]))

        uncapped_ok += int(g_unc["correct"])
        uncapped_d4 += int(g_unc["digit4_correct"])
        capped_ok += int(g_cap["correct"])
        capped_d4 += int(g_cap["digit4_correct"])
        unc_kv_mibs.append(float(r_unc["max_kv_mib"]))
        cap_kv_mibs.append(float(r_cap["steady_kv_mib"]))
        cap_steady_slots.append(int(r_cap["steady_kv_slots"]))
        cap_gated_pcts.append(float(r_cap["pct_tokens_gated_t2"]))
        cap_ows.append(int(r_cap["overwrites_triggered"]))

        rows.append({
            "task_id": str(meta.get("task_id", f"stress-{idx}")),
            "entity": str(task["entity"]),
            "gold": str(task["values"][-1]),
            "input_tokens": int(inp_ids.shape[1]),
            "uncapped_ok": bool(g_unc["correct"]),
            "uncapped_digit4_ok": bool(g_unc["digit4_correct"]),
            "uncapped_bucket": str(g_unc["bucket"]),
            "uncapped_kv_mib": float(r_unc["max_kv_mib"]),
            "uncapped_pct_t2_gated": float(r_unc["pct_tokens_gated_t2"]),
            "capped_ok": bool(g_cap["correct"]),
            "capped_digit4_ok": bool(g_cap["digit4_correct"]),
            "capped_bucket": str(g_cap["bucket"]),
            "capped_steady_slots": int(r_cap["steady_kv_slots"]),
            "capped_steady_kv_mib": float(r_cap["steady_kv_mib"]),
            "capped_folds": int(r_cap["folds"]),
            "capped_overwrites": int(r_cap["overwrites_triggered"]),
            "capped_pct_t2_gated": float(r_cap["pct_tokens_gated_t2"]),
        })
        print(
            f"  [O(1) Stress {idx+1}/{len(tasks)} | {task['entity']:16s}] "
            f"Uncapped={g_unc['correct']} ({r_unc['max_kv_mib']:.1f}MiB) | "
            f"O(1)-Capped={g_cap['correct']} ({r_cap['steady_kv_slots']} slots, {r_cap['steady_kv_mib']:.1f}MiB, "
            f"OW={r_cap['overwrites_triggered']}, T2-gate={r_cap['pct_tokens_gated_t2']:.1f}%)",
            flush=True,
        )

    n = max(1, len(tasks))
    unc_acc = round(100.0 * uncapped_ok / n, 1)
    cap_acc = round(100.0 * capped_ok / n, 1)
    unc_d4_acc = round(100.0 * uncapped_d4 / n, 1)
    cap_d4_acc = round(100.0 * capped_d4 / n, 1)
    mean_unc_mib = round(sum(unc_kv_mibs) / n, 2)
    mean_cap_mib = round(sum(cap_kv_mibs) / n, 2)
    kv_compression = round(mean_unc_mib / max(1e-6, mean_cap_mib), 2)

    return {
        "context_len": int(context_len),
        "n_tasks": len(tasks),
        "o1_slot_budget": 64 + 128 + 512,
        "kv_bank_used": bool(kv_bank is not None),
        "uncapped_ok": uncapped_ok,
        "uncapped_acc_pct": unc_acc,
        "uncapped_digit4_acc_pct": unc_d4_acc,
        "capped_ok": capped_ok,
        "capped_acc_pct": cap_acc,
        "capped_digit4_acc_pct": cap_d4_acc,
        "accuracy_delta_pp": round(cap_acc - unc_acc, 1),
        "zero_degradation_verified": bool(capped_ok >= uncapped_ok),
        "mean_uncapped_kv_mib": mean_unc_mib,
        "mean_capped_kv_mib": mean_cap_mib,
        "kv_compression_ratio": kv_compression,
        "max_capped_steady_slots": max(cap_steady_slots) if cap_steady_slots else 0,
        "mean_capped_pct_t2_gated": round(sum(cap_gated_pcts) / n, 2),
        "total_overwrites_triggered": sum(cap_ows),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }


# =============================================================================
# 5. Summary, Exact Two-Sided McNemar Builder & Markdown Table Formatter
# =============================================================================

def paired_mcnemar_vs_ref(
    ref_rows: Sequence[dict[str, Any]],
    cand_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact two-sided McNemar `p` pairing by item `id` (`wins` = cand ok & ref wrong)."""
    ref_map = {str(r["id"]): bool(r["ok"]) for r in ref_rows}
    cand_map = {str(r["id"]): bool(r["ok"]) for r in cand_rows}
    shared_ids = [str(r["id"]) for r in ref_rows if str(r["id"]) in cand_map]
    wins = sum(1 for iid in shared_ids if cand_map[iid] and not ref_map[iid])
    losses = sum(1 for iid in shared_ids if ref_map[iid] and not cand_map[iid])
    n = max(1, len(shared_ids))
    ref_ok = sum(int(ref_map[iid]) for iid in shared_ids)
    cand_ok = sum(int(cand_map[iid]) for iid in shared_ids)
    return {
        "n_paired": len(shared_ids),
        "wins": wins,
        "losses": losses,
        "net_gain": wins - losses,
        "delta_pp": round(100.0 * (cand_ok - ref_ok) / n, 2),
        "mcnemar_p": round(_exact_mcnemar_p(wins, losses), 4),
    }


def summarize_arm_suite_rows(
    arm: str,
    suite: str,
    rows: list[dict[str, Any]],
    *,
    agg_tok_s: float = 0.0,
    pct_tokens_gated_t2: float = 0.0,
    elapsed_s: float = 0.0,
    cache_provenance: dict[str, Any] | None = None,
    full_cache_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standardized per-(arm, suite) summary dict from exact ordered per-item rows."""
    n = max(1, len(rows))
    ok_cnt = sum(int(bool(r["ok"])) for r in rows)
    toks = [int(r.get("n_tokens", 0)) for r in rows]
    th_toks = [int(r.get("think_tokens", 0)) for r in rows]
    ans_toks = [int(r.get("answer_tokens", 0)) for r in rows]
    nat_cnt = sum(int(bool(r.get("closed_naturally", False))) for r in rows)
    frc_cnt = sum(int(bool(r.get("forced_close", False))) for r in rows)
    tr_cnt = sum(int(bool(r.get("truncated", False))) for r in rows)

    summary: dict[str, Any] = {
        "arm": arm,
        "suite": suite,
        "n": len(rows),
        "ok": ok_cnt,
        "pass1": round(ok_cnt / n, 4),
        "mean_tokens": round(sum(toks) / n, 1),
        "mean_think_tokens": round(sum(th_toks) / n, 1),
        "mean_answer_tokens": round(sum(ans_toks) / n, 1),
        "natural_close_rate": round(nat_cnt / n, 4),
        "forced_close_rate": round(frc_cnt / n, 4),
        "trunc_rate": round(tr_cnt / n, 4),
        "agg_tok_s": round(float(agg_tok_s), 2),
        "pct_tokens_gated_t2": round(float(pct_tokens_gated_t2), 2),
        "elapsed_s": round(float(elapsed_s), 1),
        "cache_provenance": cache_provenance or {"reused_count": 0, "fresh_count": len(rows), "source": "fresh"},
        "rows": rows,
    }
    if full_cache_meta:
        for k in ("trunc_rate", "natural_close_rate", "forced_close_rate", "mean_think_tokens", "mean_answer_tokens", "agg_tok_s", "pct_tokens_gated_t2", "elapsed_s"):
            if k in full_cache_meta and full_cache_meta[k] is not None:
                summary[k] = round(float(full_cache_meta[k]), 4 if k.endswith("_rate") else 2)
    return summary


def build_unified_showdown_summary(
    arm_results: dict[str, dict[str, dict[str, Any]]],
    *,
    arms: Sequence[str] = ALL_ARMS,
    suites: Sequence[str] = DEFAULT_SUITES,
    peak_vram_mb: float = 0.0,
    elapsed_min: float = 0.0,
    o1_stress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build complete paired showdown table across all suites + overall `n=140` macro/micro + exact McNemar `p`."""
    ref_arm = "arm1_base_direct_2k"
    per_suite_table: dict[str, dict[str, Any]] = {}
    overall_by_arm: dict[str, dict[str, Any]] = {}

    for suite in suites:
        s_block: dict[str, Any] = {}
        ref_rows = (arm_results.get(ref_arm, {}).get(suite) or {}).get("rows", [])
        for arm in arms:
            entry = arm_results.get(arm, {}).get(suite)
            if not entry:
                continue
            rows = entry.get("rows", [])
            vs_a1 = paired_mcnemar_vs_ref(ref_rows, rows) if (ref_rows and arm != ref_arm) else None
            s_block[arm] = {
                "n": int(entry["n"]),
                "ok": int(entry["ok"]),
                "pass1": float(entry["pass1"]),
                "mean_tokens": float(entry["mean_tokens"]),
                "trunc_rate": float(entry["trunc_rate"]),
                "natural_close_rate": float(entry.get("natural_close_rate", 0.0)),
                "forced_close_rate": float(entry.get("forced_close_rate", 0.0)),
                "agg_tok_s": float(entry.get("agg_tok_s", 0.0)),
                "pct_tokens_gated_t2": float(entry.get("pct_tokens_gated_t2", 0.0)),
                "vs_arm1": vs_a1,
                "cache_provenance": entry.get("cache_provenance", {}),
            }
        per_suite_table[suite] = s_block

    # Collect overall paired rows per arm across all completed suites
    all_rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        rows_all: list[dict[str, Any]] = []
        suite_pass1s: list[float] = []
        tot_toks = 0
        tot_trunc = 0.0
        tok_s_w_num = 0.0
        tok_s_w_den = 0.0
        t2_w_num = 0.0
        t2_w_den = 0.0

        for suite in suites:
            entry = arm_results.get(arm, {}).get(suite)
            if not entry:
                continue
            s_rows = entry.get("rows", [])
            for r in s_rows:
                rows_all.append({"id": f"{suite}::{r['id']}", "ok": bool(r["ok"]), "n_tokens": int(r.get("n_tokens", 0))})
            suite_pass1s.append(float(entry["pass1"]))
            s_toks = sum(int(r.get("n_tokens", 0)) for r in s_rows)
            tot_toks += s_toks
            tot_trunc += float(entry.get("trunc_rate", 0.0)) * len(s_rows)
            if float(entry.get("agg_tok_s", 0.0)) > 0.0 and s_toks > 0:
                tok_s_w_num += float(s_toks)
                tok_s_w_den += float(s_toks) / float(entry["agg_tok_s"])
            if s_toks > 0:
                t2_w_num += float(entry.get("pct_tokens_gated_t2", 0.0)) * float(s_toks)
                t2_w_den += float(s_toks)

        if not rows_all:
            continue
        all_rows_by_arm[arm] = rows_all
        n_tot = len(rows_all)
        ok_tot = sum(int(r["ok"]) for r in rows_all)
        overall_by_arm[arm] = {
            "n_total": n_tot,
            "ok_total": ok_tot,
            "micro_acc": round(ok_tot / max(1, n_tot), 4),
            "macro_acc": round(sum(suite_pass1s) / max(1, len(suite_pass1s)), 4),
            "mean_tokens": round(tot_toks / max(1, n_tot), 1),
            "trunc_rate": round(tot_trunc / max(1, n_tot), 4),
            "agg_tok_s": round(tok_s_w_num / max(1e-6, tok_s_w_den), 2) if tok_s_w_den > 0.0 else 0.0,
            "pct_tokens_gated_t2": round(t2_w_num / max(1e-6, t2_w_den), 2) if t2_w_den > 0.0 else 0.0,
        }

    ref_all = all_rows_by_arm.get(ref_arm, [])
    for arm, rec in overall_by_arm.items():
        if ref_all and arm != ref_arm:
            rec["vs_arm1"] = paired_mcnemar_vs_ref(ref_all, all_rows_by_arm[arm])
        else:
            rec["vs_arm1"] = None

    arm5_pairwise: dict[str, Any] = {}
    if "arm5_unified_stack" in all_rows_by_arm:
        for other in ("arm1_base_direct_2k", "arm2_base_budget_forced_think", "arm3_concise_think_lora", "arm4_pingpong_v2_entropy_gated"):
            if other in all_rows_by_arm:
                arm5_pairwise[f"arm5_vs_{other}"] = paired_mcnemar_vs_ref(
                    all_rows_by_arm[other], all_rows_by_arm["arm5_unified_stack"]
                )

    # Render concise Markdown comparison table
    hdr_suites = " | ".join(f"`{s}`" for s in suites)
    md_lines = [
        f"| Arm | {hdr_suites} | **Overall Micro** | **Macro** | vs Arm1 (`McNemar p`) | Mean Toks | Trunc | Agg tok/s | % T=2 Gated |",
        "|---|" + "---:|" * (len(suites) + 7),
    ]
    for arm in arms:
        if arm not in overall_by_arm:
            continue
        ov = overall_by_arm[arm]
        s_cells = []
        for s in suites:
            e = per_suite_table.get(s, {}).get(arm)
            if e:
                s_cells.append(f"{100*e['pass1']:.1f}% ({e['ok']}/{e['n']})")
            else:
                s_cells.append("—")
        v1 = ov.get("vs_arm1")
        v1_str = "baseline" if v1 is None else f"{v1['delta_pp']:+.1f}pp (+{v1['wins']}/-{v1['losses']}, p={v1['mcnemar_p']:.4f})"
        md_lines.append(
            f"| `{arm}` | "
            + " | ".join(s_cells)
            + f" | **{100*ov['micro_acc']:.1f}%** ({ov['ok_total']}/{ov['n_total']}) "
            + f"| **{100*ov['macro_acc']:.1f}%** "
            + f"| {v1_str} "
            + f"| {ov['mean_tokens']:.0f}t "
            + f"| {100*ov['trunc_rate']:.1f}% "
            + f"| {ov['agg_tok_s']:.1f} "
            + f"| {ov['pct_tokens_gated_t2']:.1f}% |"
        )

    return {
        "benchmark": "Stage N-9 (Track B-4e): Best-of-Both-Worlds Unified Qwen3.5-4B Frontier Showdown",
        "suites": list(suites),
        "arms": list(arms),
        "per_suite": per_suite_table,
        "overall_by_arm": overall_by_arm,
        "arm5_pairwise_vs_constituents": arm5_pairwise,
        "o1_memory_stress_4096t": o1_stress,
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "elapsed_min": round(float(elapsed_min), 2),
        "markdown_table": "\n".join(md_lines),
    }


# =============================================================================
# 6. Graceful Adapter Loaders (UpperLoRA + DualHybridPingPongBridge + KV Bank)
# =============================================================================

def attach_and_load_upper_lora_graceful(
    model: nn.Module,
    ckpt_path: str,
    *,
    default_start_layer: int = 20,
    default_rank: int = 8,
    default_alpha: float = 16.0,
    lora_dtype: torch.dtype | None = None,
) -> tuple[list[UpperLoRALinear], dict[str, Any]]:
    """Attach Upper-LoRA and load Block 2 weights if present, else zero-init graceful fallback."""
    nl = len(model.model.layers)
    start_layer = min(int(default_start_layer), max(0, nl - 1))
    rank = int(default_rank)
    alpha = float(default_alpha)

    if ckpt_path and os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = dict(ckpt.get("meta", {}))
        start_layer = int(meta.get("start_layer", start_layer))
        rank = int(meta.get("rank", rank))
        alpha = float(meta.get("alpha", alpha))
        loras = attach_upper_loras(model, start_layer=start_layer, rank=rank, alpha=alpha, lora_dtype=lora_dtype)
        load_upper_loras(loras, ckpt_path)
        stats = lora_param_stats(loras)
        return loras, {
            "loaded": True,
            "path": ckpt_path,
            "start_layer": start_layer,
            "rank": rank,
            "alpha": alpha,
            "stats": stats,
            "fallback": None,
        }

    print(
        f"  [WARN] Concise-<think> Upper-LoRA checkpoint not found at {ckpt_path!r} -> "
        f"graceful zero-init identity fallback!",
        flush=True,
    )
    loras = attach_upper_loras(model, start_layer=start_layer, rank=rank, alpha=alpha, lora_dtype=lora_dtype)
    return loras, {
        "loaded": False,
        "path": ckpt_path,
        "start_layer": start_layer,
        "rank": rank,
        "alpha": alpha,
        "stats": lora_param_stats(loras),
        "fallback": "zero_init_identity",
    }


def load_dual_pingpong_graceful(
    model: nn.Module,
    ckpt_path: str,
    *,
    tau_entropy: float = 0.65,
    bridge_rank: int = 128,
) -> tuple[DualHybridPingPongBridge, dict[str, Any]]:
    """Load Block 4 `DualHybridPingPongBridge` if present, else zero-init graceful fallback."""
    if ckpt_path and os.path.isfile(ckpt_path):
        pp = DualHybridPingPongBridge.from_pretrained(model, ckpt_path)
        pp.cfg.tau_entropy = float(tau_entropy)
        return pp, {
            "loaded": True,
            "path": ckpt_path,
            "config": pp.cfg.to_dict(),
            "footprint": pp.footprint_mb(),
            "fallback": None,
        }

    print(
        f"  [WARN] DualHybridPingPongBridge checkpoint not found at {ckpt_path!r} -> "
        f"graceful zero-init identity fallback!",
        flush=True,
    )
    nl = len(model.model.layers)
    hidden = int(getattr(model.config, "hidden_size", 2560))
    if nl >= 32:
        cfg = DualHybridPingPongConfig(
            hidden_size=hidden, dst1_layer=15, mid_layer=23, src2_layer=31,
            bridge_rank=int(bridge_rank), num_passes=2, init_alpha=0.0, tau_entropy=float(tau_entropy),
        )
    else:
        cfg = DualHybridPingPongConfig(
            hidden_size=hidden,
            dst1_layer=max(0, nl // 3),
            mid_layer=max(1, (2 * nl) // 3),
            src2_layer=nl - 1,
            bridge_rank=min(int(bridge_rank), max(16, hidden // 2)),
            num_passes=2,
            init_alpha=0.0,
            tau_entropy=float(tau_entropy),
        )
    pp = DualHybridPingPongBridge(model, cfg=cfg)
    return pp, {
        "loaded": False,
        "path": ckpt_path,
        "config": pp.cfg.to_dict(),
        "footprint": pp.footprint_mb(),
        "fallback": "zero_init_identity",
    }


# =============================================================================
# 7. Arm Execution Driver (Per-Arm, Per-Suite with Verified Cache Reuse)
# =============================================================================

@torch.no_grad()
def _run_fresh_arm_items(
    *,
    arm: str,
    suite: str,
    items: list[dict[str, Any]],
    model: nn.Module,
    pp: DualHybridPingPongBridge,
    loras: list[UpperLoRALinear],
    tok: Any,
    eos_list: list[int],
    direct_max_new: int,
    think_budget: int,
    answer_budget: int,
    tau_entropy: float,
    bs: int,
    think_end_id: int,
    close_seq: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run fresh generation + exact grading for a list of items under one showdown arm."""
    if not items:
        return [], {"agg_tok_s": 0.0, "pct_tokens_gated_t2": 0.0, "total_decode_s": 0.0, "total_elapsed_s": 0.0}

    stop_boxed = 0 if suite == "code_live" else 2
    t0 = time.perf_counter()

    if arm == "arm1_base_direct_2k":
        set_loras_active(loras, False)
        prompts = [direct_prompt_for_suite_v2(tok, it, suite) for it in items]
        from eval_track_b4d_scaled_pingpong_v2 import _batch_gen_arm

        raw_outs, perf_raw = _batch_gen_arm(
            pp, tok, prompts, mode="t1", tau_entropy=float(tau_entropy),
            max_new=int(direct_max_new), bs=int(bs), eos_list=eos_list, label=f"Arm1-Dir {suite}",
        )
        outs = [
            {
                "text": txt,
                "n_tokens": int(nt),
                "think_tokens": 0,
                "answer_tokens": int(nt),
                "closed_naturally": False,
                "forced_close": False,
                "truncated": bool((not hit_eos) and int(nt) >= int(direct_max_new) - 8),
            }
            for (txt, nt, hit_eos) in raw_outs
        ]
        perf = {
            "agg_tok_s": float(perf_raw.get("decode_tok_s", 0.0)),
            "pct_tokens_gated_t2": 0.0,
            "total_decode_s": float(perf_raw.get("total_decode_s", 0.0)),
            "total_elapsed_s": float(perf_raw.get("total_elapsed_s", time.perf_counter() - t0)),
        }

    elif arm in ("arm2_base_budget_forced_think", "arm3_concise_think_lora"):
        set_loras_active(loras, arm == "arm3_concise_think_lora")
        prompts = [think_prompt_for_suite_v2(tok, it, suite) for it in items]
        lbl = f"Arm2-BaseBF {suite}" if arm == "arm2_base_budget_forced_think" else f"Arm3-LoRABF {suite}"
        t_g0 = time.perf_counter()
        outs = generate_batch_budget_forced_think(
            model,
            tok,
            prompts,
            think_budget=int(think_budget),
            answer_budget=int(answer_budget),
            bs=int(bs),
            eos_list=eos_list,
            label=lbl,
            temperature=0.0,
            seed=9201 if arm == "arm2_base_budget_forced_think" else 9301,
            use_cudagraph=True,
            stop_on_boxed_repeat=stop_boxed,
            think_end_id=think_end_id,
            close_seq_ids=close_seq,
            verbose=True,
        )
        el_s = max(1e-6, time.perf_counter() - t_g0)
        tot_toks = sum(int(o.get("n_tokens", 0)) for o in outs)
        perf = {
            "agg_tok_s": round(tot_toks / el_s, 2),
            "pct_tokens_gated_t2": 0.0,
            "total_decode_s": round(el_s, 2),
            "total_elapsed_s": round(el_s, 2),
        }

    elif arm == "arm4_pingpong_v2_entropy_gated":
        set_loras_active(loras, False)
        prompts = [direct_prompt_for_suite_v2(tok, it, suite) for it in items]
        from eval_track_b4d_scaled_pingpong_v2 import _batch_gen_arm

        raw_outs, perf_raw = _batch_gen_arm(
            pp, tok, prompts, mode="t2_entropy_gated", tau_entropy=float(tau_entropy),
            max_new=int(direct_max_new), bs=int(bs), eos_list=eos_list, label=f"Arm4-PPv2 {suite}",
        )
        outs = [
            {
                "text": txt,
                "n_tokens": int(nt),
                "think_tokens": 0,
                "answer_tokens": int(nt),
                "closed_naturally": False,
                "forced_close": False,
                "truncated": bool((not hit_eos) and int(nt) >= int(direct_max_new) - 8),
            }
            for (txt, nt, hit_eos) in raw_outs
        ]
        perf = {
            "agg_tok_s": float(perf_raw.get("decode_tok_s", 0.0)),
            "pct_tokens_gated_t2": float(perf_raw.get("pct_tokens_gated_t2", 0.0)),
            "total_decode_s": float(perf_raw.get("total_decode_s", 0.0)),
            "total_elapsed_s": float(perf_raw.get("total_elapsed_s", time.perf_counter() - t0)),
        }

    elif arm == "arm5_unified_stack":
        set_loras_active(loras, True)
        prompts = [think_prompt_for_suite_v2(tok, it, suite) for it in items]
        outs, perf = generate_batch_unified_budget_pingpong(
            pp,
            tok,
            prompts,
            mode="t2_entropy_gated",
            tau_entropy=float(tau_entropy),
            think_budget=int(think_budget),
            answer_budget=int(answer_budget),
            bs=int(bs),
            eos_list=eos_list,
            label=f"Arm5-Unified {suite}",
            use_cudagraph=True,
            stop_on_boxed_repeat=stop_boxed,
            think_end_id=think_end_id,
            close_seq_ids=close_seq,
            verbose=True,
        )
    else:
        raise ValueError(f"Unknown arm: {arm!r}")

    graded_rows: list[dict[str, Any]] = []
    for it, o in zip(items, outs):
        ok, pred = grade_lockbox_v2_item_unified(it, suite, o["text"])
        graded_rows.append({
            "id": str(it["id"]),
            "ok": bool(ok),
            "pred": str(pred)[:48],
            "n_tokens": int(o.get("n_tokens", 0)),
            "think_tokens": int(o.get("think_tokens", 0)),
            "answer_tokens": int(o.get("answer_tokens", 0)),
            "closed_naturally": bool(o.get("closed_naturally", False)),
            "forced_close": bool(o.get("forced_close", False)),
            "truncated": bool(o.get("truncated", False)),
            "reused_from": "fresh",
        })
    return graded_rows, perf


# =============================================================================
# 8. 100% Pure CPU-Only End-to-End Smoke Test (`--cpu-smoke`, zero GPU touch!)
# =============================================================================

def run_cpu_smoke_test() -> None:
    """100% Pure CPU-Only Verification (`--cpu-smoke`, zero GPU touch!)."""
    import tempfile

    print("=== [Stage N-9 (Track B-4e) Unified Showdown Pure CPU-Only Smoke Test] ===", flush=True)
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"), (
        "Run --cpu-smoke strictly on CPU with CUDA_VISIBLE_DEVICES='-1'!"
    )

    # 1. Verify Sealed Lockbox V2 SHA-256 + all 4 target showdown suites + `code_live` execution grader
    by_suite = load_lockbox_v2_explicit(LOCKBOX_JSONL, LOCKBOX_MANIFEST, verify_seal=True)
    for sw, lim in DEFAULT_SUITE_LIMITS.items():
        assert sw in by_suite and len(by_suite[sw]) >= lim, f"Lockbox suite {sw} missing or short"
    ok_dummy, _ = grade_lockbox_v2_item_unified(by_suite["code_live"][0], "code_live", "```python\nprint(0)\n```")
    assert isinstance(ok_dummy, bool)
    print(
        f"[PASS] Lockbox V2 SHA-256 verified: math_l5={len(by_suite['math_l5'])}, "
        f"aime_24_25={len(by_suite['aime_24_25'])}, code_live={len(by_suite['code_live'])}, "
        f"olympiad_physics={len(by_suite['olympiad_physics'])} | code_live grader OK",
        flush=True,
    )

    # 2. Combined `UpperLoRA` + `DualHybridPingPongBridge` + Budget-Forced `<think>` on tiny real `Qwen3_5ForCausalLM`
    tiny_m = _make_tiny_qwen35_cpu(20269)
    loras, l_status = attach_and_load_upper_lora_graceful(
        tiny_m, ckpt_path="", default_start_layer=4, default_rank=4, default_alpha=8.0, lora_dtype=torch.float32
    )
    assert l_status["loaded"] is False and l_status["fallback"] == "zero_init_identity"
    pp_cfg = DualHybridPingPongConfig(
        hidden_size=64, dst1_layer=3, mid_layer=5, src2_layer=7, bridge_rank=16, num_passes=2, init_alpha=0.0, tau_entropy=0.65
    )
    pp = DualHybridPingPongBridge(tiny_m, cfg=pp_cfg)

    close_seq = [100, 101, 100]
    q0 = torch.randint(3, 90, (1, 10))
    q1 = torch.randint(3, 90, (1, 14))

    # 2a. Zero-init exact identity: unified `t2_entropy_gated` == `t1` AND `B=2` left-padded == `B=1`!
    with torch.no_grad():
        g_t1 = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t1", think_budget=4, answer_budget=4, think_end_id=101, close_seq_ids=close_seq,
            eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        g_u0 = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=4, answer_budget=4,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        assert g_u0["per_item_gen_ids"][0] == g_t1["per_item_gen_ids"][0], "Zero-init unified != T=1!"
        assert g_u0["pct_tokens_gated_t2"] == 100.0

        # Activate BOTH UpperLoRA (non-zero lora_b) AND DualHybridPingPongBridge (non-zero alpha_1, alpha_2)!
        for w in loras:
            w.lora_b.normal_(0.0, 0.05)
        pp.bridge1.alpha.fill_(0.25)
        pp.bridge2.alpha.fill_(-0.20)
        set_loras_active(loras, True)

        ga = generate_unified_budget_pingpong_tensors(
            pp, q0, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=4, answer_budget=4,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        gb = generate_unified_budget_pingpong_tensors(
            pp, q1, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=4, answer_budget=4,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        q_b2 = torch.cat([torch.cat([torch.zeros((1, 4), dtype=torch.long), q0], dim=1), q1], dim=0)
        m_b2 = torch.ones((2, 14), dtype=torch.long)
        m_b2[0, :4] = 0
        gb2 = generate_unified_budget_pingpong_tensors(
            pp, q_b2, attention_mask=m_b2, mode="t2_entropy_gated", tau_entropy=-1.0, think_budget=4, answer_budget=4,
            think_end_id=101, close_seq_ids=close_seq, eos_token_id=2, pad_token_id=0, use_cudagraph=False,
        )
        assert gb2["per_item_gen_ids"][0] == ga["per_item_gen_ids"][0], "Active unified B=2 row 0 != B=1!"
        assert gb2["per_item_gen_ids"][1] == gb["per_item_gen_ids"][0], "Active unified B=2 row 1 != B=1!"
        assert gb2["forced_close"][0] or gb2["closed_naturally"][0]

    print(
        f"[PASS] Unified Stack (UpperLoRA + DualPingPong T=2 + Budget-Forced <think>) CPU E2E: "
        f"zero_init==T1=EXACT | active B=2==B=1=EXACT | gated={gb2['pct_tokens_gated_t2']}%",
        flush=True,
    )

    # 3. `CenteredSpanOverwriteBank` O(1) memory-capped unified long-context stress on tiny Qwen3_5ForCausalLM
    long_inp = torch.randint(3, 90, (1, 192))
    r_o1 = generate_o1_capped_unified_arm5_single(
        pp,
        long_inp,
        enable_o1_cap=True,
        kv_bank=None,
        sink=16,
        window=48,
        m_sal=32,
        span_len=16,
        left_ctx=6,
        fold_trigger=16,
        prefill_chunk=64,
        tau_entropy=-1.0,
        think_budget=4,
        answer_budget=4,
        think_end_id=101,
        close_seq_ids=close_seq,
        eos_token_id=2,
        pad_token_id=0,
    )
    assert r_o1["folds"] >= 1
    assert r_o1["steady_kv_slots"] <= 16 + 32 + 48, f"O(1) KV cap exceeded: {r_o1['steady_kv_slots']}"
    assert r_o1["pct_tokens_gated_t2"] == 100.0
    print(
        f"[PASS] O(1) CenteredSpanOverwriteBank + Unified Arm 5 Stress: in=192t -> steady_slots={r_o1['steady_kv_slots']} "
        f"(<=96), folds={r_o1['folds']}, T2-gated={r_o1['pct_tokens_gated_t2']}%",
        flush=True,
    )

    # 4. Cache validator + McNemar summary builder + atomic JSON save/load
    with tempfile.TemporaryDirectory() as td:
        out_p = os.path.join(td, "b4e_smoke.json")
        fake_items = [{"id": f"m-{i}"} for i in range(4)]
        fake_b4d = {
            "bridge_train": {"ckpt": "adapters/qwen35_scaled_pingpong_v2_b4d.pt"},
            "eval_math_l5": {
                "max_new": 2048,
                "tau_entropy": 0.65,
                "n": 4,
                "arm1_t1_base": {"n": 4, "decode_tok_s": 72.0, "total_elapsed_s": 12.0, "pct_tokens_gated_t2": 0.0},
                "arm3_t2_dual_bridge_entropy_gated": {"n": 4, "decode_tok_s": 61.0, "total_elapsed_s": 15.0, "pct_tokens_gated_t2": 24.5},
                "rows": [
                    {"id": f"m-{i}", "arm1_t1_base_ok": i < 2, "arm1_t1_base_pred": "1", "arm1_t1_base_toks": 500,
                     "arm3_t2_dual_bridge_entropy_gated_ok": i < 3, "arm3_t2_dual_bridge_entropy_gated_pred": "1", "arm3_t2_dual_bridge_entropy_gated_toks": 520}
                    for i in range(4)
                ],
            },
        }
        cv = validate_and_load_cached_arm_rows(
            arm="arm4_pingpong_v2_entropy_gated", suite="math_l5", target_items=fake_items,
            b4d_data=fake_b4d, direct_max_new=2048, tau_entropy=0.65,
            bridge_ckpt_path=DEFAULT_BRIDGE_CKPT, bridge_loaded=True, reuse_cache=True,
        )
        assert len(cv["reused_by_id"]) == 4 and cv["missing_indices"] == [] and cv["cache_source"] == "b4d"

        arm_res = {
            "arm1_base_direct_2k": {"math_l5": summarize_arm_suite_rows("arm1_base_direct_2k", "math_l5", [{"id": f"m-{i}", "ok": i < 2, "n_tokens": 500} for i in range(4)], agg_tok_s=72.0)},
            "arm5_unified_stack": {"math_l5": summarize_arm_suite_rows("arm5_unified_stack", "math_l5", [{"id": f"m-{i}", "ok": True, "n_tokens": 420} for i in range(4)], agg_tok_s=64.0, pct_tokens_gated_t2=26.0)},
        }
        summ = build_unified_showdown_summary(arm_res, arms=("arm1_base_direct_2k", "arm5_unified_stack"), suites=("math_l5",))
        assert summ["overall_by_arm"]["arm5_unified_stack"]["vs_arm1"]["wins"] == 2
        _save_atomic_json(out_p, {"summary": summ})
        assert _load_json_safe(out_p)["summary"]["overall_by_arm"]["arm5_unified_stack"]["ok_total"] == 4

    print("\nALL STAGE N-9 (TRACK B-4e) UNIFIED SHOWDOWN PURE CPU-ONLY SMOKE CHECKS PASSED!", flush=True)


# =============================================================================
# 9. Main Live GPU Showdown Entrypoint (`< 5.2 GB` Peak VRAM, `~1.0-1.25h`)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage N-9 (Track B-4e): Unified Qwen3.5-4B 5-Arm Sealed Lockbox V2 Showdown"
    )
    ap.add_argument("--cpu-smoke", action="store_true", help="Run 100% pure CPU-only smoke test and exit.")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--lora-ckpt", default=DEFAULT_LORA_CKPT)
    ap.add_argument("--bridge-ckpt", default=DEFAULT_BRIDGE_CKPT)
    ap.add_argument("--kv-bank-ckpt", default=DEFAULT_KV_BANK_CKPT)
    ap.add_argument("--b4c-results", default=DEFAULT_B4C_JSON)
    ap.add_argument("--b4d-results", default=DEFAULT_B4D_JSON)
    ap.add_argument("--arms", default="all", help="Comma-separated subset of arms or 'all'.")
    ap.add_argument("--suites", default=",".join(DEFAULT_SUITES), help="Comma-separated Lockbox V2 suites.")
    ap.add_argument("--think-budget", type=int, default=0, help="0 = auto-read winning best_think_budget from b4c JSON (fallback 1280).")
    ap.add_argument("--answer-budget", type=int, default=512)
    ap.add_argument("--direct-max-new", type=int, default=2048)
    ap.add_argument("--tau-entropy", type=float, default=0.65)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--no-reuse-cache", action="store_true", help="Disable cross-run cache reuse from b4c/b4d JSONs.")
    ap.add_argument("--skip-o1-stress", action="store_true", help="Skip the 4,096t O(1) CenteredSpanOverwriteBank stress subset inside Arm 5.")
    ap.add_argument("--stress-n", type=int, default=4, help="Number of 4,096t O(1) stress tasks inside Arm 5.")
    ap.add_argument("--stress-ctx", type=int, default=4096, help="Context length for O(1) memory stress subset.")
    ap.add_argument("--resume", action="store_true", help="Resume from atomic checkpoint JSON at --out.")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    if args.cpu_smoke:
        run_cpu_smoke_test()
        return

    selected_arms = (
        list(ALL_ARMS)
        if str(args.arms).strip().lower() == "all"
        else [a.strip() for a in str(args.arms).split(",") if a.strip()]
    )
    bad_arms = [a for a in selected_arms if a not in ALL_ARMS]
    if bad_arms:
        raise ValueError(f"Unknown --arms: {bad_arms}; valid: {list(ALL_ARMS)}")

    selected_suites = [s.strip() for s in str(args.suites).split(",") if s.strip()]
    bad_suites = [s for s in selected_suites if s not in DEFAULT_SUITE_LIMITS]
    if bad_suites:
        raise ValueError(f"Unknown --suites: {bad_suites}; valid: {list(DEFAULT_SUITE_LIMITS.keys())}")

    t_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Lazy GPU/engine imports ONLY during live GPU run!
    from eval_qwen35_deep_landing_i12 import _get_eos_list, _verify_left_pad_cudagraph_parity
    from fast_qwen35_engine import load_fast_qwen35_marlin

    think_budget, tb_src = resolve_best_think_budget(
        args.b4c_results, cli_override=int(args.think_budget), fallback=1280
    )
    reuse_cache = not bool(args.no_reuse_cache)
    b4c_data = _load_json_safe(args.b4c_results) if reuse_cache else {}
    b4d_data = _load_json_safe(args.b4d_results) if reuse_cache else {}

    state: dict[str, Any] = _load_json_safe(args.out) if args.resume else {}
    arm_results: dict[str, dict[str, dict[str, Any]]] = dict(state.get("arm_results", {}))

    # 1. Load SHA-256 Sealed Lockbox V2 with EXPLICIT paths!
    by_suite = load_lockbox_v2_explicit(LOCKBOX_JSONL, LOCKBOX_MANIFEST, verify_seal=True)
    suite_items: dict[str, list[dict[str, Any]]] = {
        sw: by_suite[sw][: int(DEFAULT_SUITE_LIMITS[sw])] for sw in selected_suites
    }
    print(
        f"[Stage N-9 Init] suites={ {k: len(v) for k, v in suite_items.items()} } | "
        f"arms={selected_arms} | think_budget={think_budget} ({tb_src}) | answer_budget={args.answer_budget} | "
        f"reuse_cache={reuse_cache} | resume={args.resume}",
        flush=True,
    )

    # 2. Load W4 Marlin Qwen3.5-4B (`BF16 lm_head` + `CPU embed_tokens`, `< 5.2 GB` peak VRAM!)
    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode="bf16",
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    eos_list = _get_eos_list(tok)
    left_pad_ok = _verify_left_pad_cudagraph_parity(model, tok, eos_list)
    bs_gen = int(args.bs) if left_pad_ok else 1
    think_end_id, close_seq = resolve_think_close_tokens(tok)

    # 3. Attach Block 2 Upper-LoRA + Block 4 DualHybridPingPongBridge (graceful fallbacks if missing!)
    loras, lora_status = attach_and_load_upper_lora_graceful(
        model, args.lora_ckpt, default_start_layer=20, default_rank=8, default_alpha=16.0, lora_dtype=torch.bfloat16
    )
    set_loras_active(loras, False)
    pp, bridge_status = load_dual_pingpong_graceful(
        model, args.bridge_ckpt, tau_entropy=float(args.tau_entropy), bridge_rank=128
    )

    kv_bank: Any = None
    kv_bank_status: dict[str, Any] = {"loaded": False, "path": args.kv_bank_ckpt, "fallback": "energy_norm"}
    if os.path.isfile(args.kv_bank_ckpt):
        try:
            from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

            kv_bank = Qwen35LearnedKVBank.load(args.kv_bank_ckpt, device=pp.device)
            kv_bank_status = {"loaded": True, "path": args.kv_bank_ckpt, "fallback": None}
        except Exception as exc:
            print(f"  [WARN] Could not load kv_bank {args.kv_bank_ckpt}: {exc} -> energy_norm fallback", flush=True)

    state["config"] = {
        "model_dir": args.model_dir,
        "arms": selected_arms,
        "suites": {sw: len(suite_items[sw]) for sw in selected_suites},
        "think_budget": int(think_budget),
        "think_budget_source": tb_src,
        "answer_budget": int(args.answer_budget),
        "direct_max_new": int(args.direct_max_new),
        "tau_entropy": float(args.tau_entropy),
        "bs": bs_gen,
        "left_pad_ok": bool(left_pad_ok),
        "reuse_cache": reuse_cache,
        "adapter_status": {
            "concise_think_lora": lora_status,
            "pingpong_v2_bridge": bridge_status,
            "kv_salience_bank": kv_bank_status,
        },
    }
    state["arm_results"] = arm_results
    state["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_atomic_json(args.out, state)

    # 4. Run Every (Arm, Suite) with Smart Zero-Redundancy Cache Reuse & Atomic Checkpointing
    for arm in selected_arms:
        arm_results.setdefault(arm, {})
        for suite in selected_suites:
            items = suite_items[suite]
            target_ids = [str(it["id"]) for it in items]

            # Resume check against `--out`
            existing = arm_results[arm].get(suite)
            if (
                args.resume
                and isinstance(existing, dict)
                and isinstance(existing.get("rows"), list)
                and [str(r.get("id")) for r in existing["rows"]] == target_ids
            ):
                print(
                    f"  [RESUME] Skipping completed ({arm}, {suite}) -> {existing['ok']}/{existing['n']} "
                    f"({100*existing['pass1']:.1f}%)",
                    flush=True,
                )
                continue

            # Verified cross-run cache lookup (b4c / b4d)
            c_info = validate_and_load_cached_arm_rows(
                arm=arm,
                suite=suite,
                target_items=items,
                b4c_data=b4c_data,
                b4d_data=b4d_data,
                direct_max_new=int(args.direct_max_new),
                think_budget=int(think_budget),
                answer_budget=int(args.answer_budget),
                tau_entropy=float(args.tau_entropy),
                lora_ckpt_path=args.lora_ckpt,
                bridge_ckpt_path=args.bridge_ckpt,
                lora_loaded=bool(lora_status["loaded"]),
                bridge_loaded=bool(bridge_status["loaded"]),
                reuse_cache=reuse_cache,
            )
            reused_map = c_info["reused_by_id"]
            miss_idx = c_info["missing_indices"]

            if not miss_idx:
                ordered_rows = [reused_map[iid] for iid in target_ids]
                prov = {"reused_count": len(ordered_rows), "fresh_count": 0, "source": c_info["cache_source"]}
                fmeta = c_info["full_suite_meta"] or {}
                srec = summarize_arm_suite_rows(
                    arm,
                    suite,
                    ordered_rows,
                    agg_tok_s=float(fmeta.get("agg_tok_s", 0.0)),
                    pct_tokens_gated_t2=float(fmeta.get("pct_tokens_gated_t2", 0.0)),
                    elapsed_s=float(fmeta.get("elapsed_s", 0.0)),
                    cache_provenance=prov,
                    full_cache_meta=fmeta,
                )
                print(
                    f"  [CACHE-HIT ({c_info['cache_source']})] ({arm}, {suite}) n={len(ordered_rows)} verified IDs -> "
                    f"{srec['ok']}/{srec['n']} ({100*srec['pass1']:.1f}%, {srec['mean_tokens']}t, "
                    f"T2-gate={srec['pct_tokens_gated_t2']}%)",
                    flush=True,
                )
            else:
                fresh_items = [items[i] for i in miss_idx]
                print(
                    f"\n=== [Stage N-9 Showdown: {arm} | {suite} "
                    f"(fresh={len(fresh_items)}, reused={len(reused_map)} from {c_info['cache_source']}, bs={bs_gen})] ===",
                    flush=True,
                )
                fresh_rows, perf = _run_fresh_arm_items(
                    arm=arm,
                    suite=suite,
                    items=fresh_items,
                    model=model,
                    pp=pp,
                    loras=loras,
                    tok=tok,
                    eos_list=eos_list,
                    direct_max_new=int(args.direct_max_new),
                    think_budget=int(think_budget),
                    answer_budget=int(args.answer_budget),
                    tau_entropy=float(args.tau_entropy),
                    bs=bs_gen,
                    think_end_id=think_end_id,
                    close_seq=close_seq,
                )
                fresh_map = {str(r["id"]): r for r in fresh_rows}
                ordered_rows = [reused_map[iid] if iid in reused_map else fresh_map[iid] for iid in target_ids]
                prov = {
                    "reused_count": len(reused_map),
                    "fresh_count": len(fresh_rows),
                    "source": (f"hybrid_{c_info['cache_source']}+fresh" if reused_map else "fresh"),
                }
                srec = summarize_arm_suite_rows(
                    arm,
                    suite,
                    ordered_rows,
                    agg_tok_s=float(perf.get("agg_tok_s", 0.0)),
                    pct_tokens_gated_t2=float(perf.get("pct_tokens_gated_t2", 0.0)),
                    elapsed_s=float(perf.get("total_elapsed_s", 0.0)),
                    cache_provenance=prov,
                )
                print(
                    f"  ==> [{arm} | {suite}] {srec['ok']}/{srec['n']} ({100*srec['pass1']:.1f}%) | "
                    f"mean={srec['mean_tokens']}t | trunc={100*srec['trunc_rate']:.1f}% | "
                    f"spd={srec['agg_tok_s']} tok/s | T2-gate={srec['pct_tokens_gated_t2']}% | "
                    f"vram={_peak_vram_mb_safe():.0f}MB",
                    flush=True,
                )

            arm_results[arm][suite] = srec
            state["arm_results"] = arm_results
            state["peak_vram_mb"] = _peak_vram_mb_safe()
            state["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _save_atomic_json(args.out, state)
            _cleanup_cuda_safe()

    # 5. Explicit `CenteredSpanOverwriteBank` O(1) Memory-Capped `4,096t` Long-Context Stress Subset inside Arm 5
    o1_stress = state.get("o1_memory_stress_4096t")
    if "arm5_unified_stack" in selected_arms and not args.skip_o1_stress:
        if args.resume and isinstance(o1_stress, dict) and int(o1_stress.get("n_tasks", 0)) == int(args.stress_n):
            print(
                f"  [RESUME] Skipping completed O(1) 4,096t stress subset: "
                f"uncapped={o1_stress['uncapped_ok']}/{o1_stress['n_tasks']} vs "
                f"capped={o1_stress['capped_ok']}/{o1_stress['n_tasks']}",
                flush=True,
            )
        else:
            set_loras_active(loras, True)
            o1_stress = run_o1_memory_stress_subset_4096t(
                pp,
                tok,
                eos_list,
                kv_bank=kv_bank,
                n_tasks=int(args.stress_n),
                context_len=int(args.stress_ctx),
                tau_entropy=float(args.tau_entropy),
                think_budget=192,
                answer_budget=48,
            )
            state["o1_memory_stress_4096t"] = o1_stress
            state["peak_vram_mb"] = _peak_vram_mb_safe()
            state["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _save_atomic_json(args.out, state)
            _cleanup_cuda_safe()

    # 6. Final Paired Summary Table + Exact McNemar `p` across all 4 suites + Overall `n=140`
    summary = build_unified_showdown_summary(
        arm_results,
        arms=selected_arms,
        suites=selected_suites,
        peak_vram_mb=_peak_vram_mb_safe(),
        elapsed_min=(time.perf_counter() - t_all) / 60.0,
        o1_stress=o1_stress,
    )
    state["summary"] = summary
    state["peak_vram_mb"] = summary["peak_vram_mb"]
    state["elapsed_min"] = summary["elapsed_min"]
    state["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_atomic_json(args.out, state)

    print("\n" + "=" * 96, flush=True)
    print("STAGE N-9 (TRACK B-4e) UNIFIED SHOWDOWN SUMMARY TABLE:", flush=True)
    print(summary["markdown_table"], flush=True)
    if o1_stress:
        print(
            f"\n[Arm 5 O(1) Memory Stress @ {o1_stress['context_len']}t] "
            f"Uncapped={o1_stress['uncapped_ok']}/{o1_stress['n_tasks']} ({o1_stress['uncapped_acc_pct']}%, "
            f"{o1_stress['mean_uncapped_kv_mib']}MiB) vs "
            f"CenteredSpanOverwriteBank O(1)={o1_stress['capped_ok']}/{o1_stress['n_tasks']} "
            f"({o1_stress['capped_acc_pct']}%, {o1_stress['mean_capped_kv_mib']}MiB, "
            f"{o1_stress['kv_compression_ratio']}x KV compression, zero_degradation={o1_stress['zero_degradation_verified']})",
            flush=True,
        )
    print(
        f"\n[Stage N-9 (Track B-4e)] COMPLETE! Peak VRAM={summary['peak_vram_mb']:.0f}MB | "
        f"Elapsed={summary['elapsed_min']:.1f}m | Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
