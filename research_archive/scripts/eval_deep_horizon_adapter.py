"""Track I-8: Generalized Two-Stage Selective Deep-Horizon Continuation (`2,048t -> 4,096t -> 6,144t`)
& Cross-Architecture Zero-Oracle Cascade (`eval_deep_horizon_adapter.py`).

Reusable, zero-waste evaluator for ANY trained looped adapter (`multi_loop_qwen3` such as
`adapters/multiloop_nested_cross_rlvr/final` in Track I-8, or `pingpong_looped_qwen3` such as
`adapters/coda_pp_v3_antirush_concise/final` in Track I-9) starting from its cached `2,048t`
Lockbox V2 predictions JSONLs:

  1. **Stage 1 (`2,048t -> 4,096t`):**
     - Verifies strict `50/50` exact ID alignment & `0` regrade mismatches on the cached `2,048t`
       JSONLs BEFORE loading any GPU model.
     - Continues ONLY items with `n_tokens >= 2046` (skipping all already-finished items at ZERO
       GPU cost!) for up to `--stage1-extra` (default `2,048`) additional tokens.
     - Saves atomic per-item `*_4096.ckpt.jsonl` + final `*_4096_preds.jsonl`.
  2. **Stage 2 (`4,096t -> 6,144t`):**
     - Continues ONLY items still truncated at `n_tokens >= 4094` (and not `hit_eos`) for up to
       `--stage2-extra` (default `2,048`) more tokens (reaching `6,144t` total horizon).
     - Saves atomic per-item `*_6144.ckpt.jsonl` + final `*_6144_preds.jsonl`.
  3. **Auto-Dispatching VRAM-Safe Decoding Engine (`< 6.0 GiB` ceiling on RTX 4070 8 GB):**
     - Reads `loop_config.json` from `--loop-adapter`:
       * `arch == "multi_loop_qwen3"`: wraps via `wrap_with_multiloop_adapter`, decodes with
         `model.generate(..., num_passes=T, loop_cd_omega=omega, temperature=0.0, use_cudagraph=True)`
         and automatic CUDA OOM fallback to `use_cudagraph=False` (`LoopedDynamicCache`).
       * `arch == "pingpong_looped_qwen3"`: wraps via `wrap_with_pingpong_adapter`, decodes with
         lossless `generate_self_speculative(..., num_passes=T, spec_k=K, loop_cd_omega=omega,
         use_cudagraph=True)` and automatic CUDA OOM fallback to `use_cudagraph=False`.
     - Reuses exact unprompted prefill (`build_continuation_prefix_ids`) and boundary-preserving
       stitching (`stitch_continuation_response`) from `eval_selective_continuation_4096.py`.
     - Strict `B=1` + explicit `gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()`
       after EVERY continued item + per-item `peak_vram_mb` and `post_gc_vram_mb` logging.
  4. **Cross-Architecture Zero-Oracle Cascade & Head-to-Head Analysis:**
     - Optionally loads cached Track I-5 `6,144t` baselines (`coda_pp_v1@6144` and `base_t1@6144`)
       and computes:
       * Standalone adapter trajectory `2,048t -> 4,096t -> 6,144t` (`acc`, `+W/-L`, McNemar `p`,
         `trunc`, `fin_prec`, `cost_vs_2048`).
       * Head-to-head vs `Coda-PP-v1@6144` and `Base@6144` (`+W/-L`, McNemar `p`, `Union Oracle`).
       * Zero-Oracle Cascades (reusing `extract_valid_final_answer` & `route_coda_to_base_item`
         from `eval_cascade_6144.py`):
           - `Coda-PP-v1@6144 -> ThisAdapter@6144`
           - `ThisAdapter@6144 -> Coda-PP-v1@6144`
           - `ThisAdapter@6144 -> Base@6144`
           - Plus `Union Oracle` ceilings and exact pooled `combined` metrics!

Usage:
  # 0-GPU CPU end-to-end smoke verification (< 15s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_deep_horizon_adapter.py \\
      --tiny-smoke --out /tmp/deep_horizon_smoke.json

  # Full RTX 4070 8 GB Track I-8 evaluation (Nested Cross-Loop 2k -> 4k -> 6k, resumable):
  /home/rdcdt/vllm-venv/bin/python -u eval_deep_horizon_adapter.py \\
      --loop-adapter adapters/multiloop_nested_cross_rlvr/final \\
      --preds-math-l5 results/intelligence/lockbox_v2_evals/multiloop_nested_cross_t3_w015_2048_n50_math_l5_preds.jsonl \\
      --preds-mmlu-pro-stem results/intelligence/lockbox_v2_evals/multiloop_nested_cross_t3_w015_2048_n50_mmlu_pro_stem_preds.jsonl \\
      --suites math_l5,mmlu_pro_stem --n-test 50 --num-passes 3 --omega 0.15 \\
      --stage1-extra 2048 --stage2-extra 2048 --resume \\
      --out results/intelligence/deep_horizon_nested_cross_6144_n50.json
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
    _atomic_write_json,
    _atomic_write_jsonl,
    _cleanup_cuda,
    _cur_vram_mb,
    _peak_vram_mb,
    _reset_peak_vram,
    build_continuation_prefix_ids,
    is_truncated_row,
    load_and_verify_cached_2048_baseline,
    stitch_continuation_response,
)
from eval_verified_skill_compilation import (
    _eos_and_pad,
    _get_device,
    mcnemar_exact_two_sided,
)
from looped_qwen3 import load_raw_4bit_base
from multi_loop_qwen3 import MultiLoopConfig, MultiLoopPingPongQwen3, wrap_with_multiloop_adapter
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3, wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


SUPPORTED_ARCHES = ("multi_loop_qwen3", "pingpong_looped_qwen3")

DEFAULT_BASE_MODEL = "marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507"
DEFAULT_LOOP_ADAPTER = os.path.join("adapters", "multiloop_nested_cross_rlvr", "final")
DEFAULT_PREDS_MATH_L5 = os.path.join(
    "results",
    "intelligence",
    "lockbox_v2_evals",
    "multiloop_nested_cross_t3_w015_2048_n50_math_l5_preds.jsonl",
)
DEFAULT_PREDS_MMLU_PRO_STEM = os.path.join(
    "results",
    "intelligence",
    "lockbox_v2_evals",
    "multiloop_nested_cross_t3_w015_2048_n50_mmlu_pro_stem_preds.jsonl",
)
DEFAULT_OUT_JSON = os.path.join("results", "intelligence", "deep_horizon_nested_cross_6144_n50.json")

DEFAULT_BASELINE_6144_PATHS: dict[str, dict[str, str]] = {
    "coda_pp_v1": {
        "math_l5": os.path.join("results", "intelligence", "cascade_6144_n50_coda_t3_math_l5_6144_preds.jsonl"),
        "mmlu_pro_stem": os.path.join(
            "results", "intelligence", "cascade_6144_n50_coda_t3_mmlu_pro_stem_6144_preds.jsonl"
        ),
    },
    "base_t1": {
        "math_l5": os.path.join("results", "intelligence", "cascade_6144_n50_base_t1_math_l5_6144_preds.jsonl"),
        "mmlu_pro_stem": os.path.join(
            "results", "intelligence", "cascade_6144_n50_base_t1_mmlu_pro_stem_6144_preds.jsonl"
        ),
    },
}


# ---------------------------------------------------------------------------
# 1. Adapter Architecture Detection & Auto-Dispatch Loader
# ---------------------------------------------------------------------------
def detect_adapter_arch(loop_adapter_dir: str) -> dict[str, Any]:
    """Read `loop_config.json` from `loop_adapter_dir` and return validated architecture metadata."""
    cfg_p = os.path.join(loop_adapter_dir, "loop_config.json")
    if not os.path.exists(cfg_p):
        raise FileNotFoundError(f"Missing loop_config.json in adapter directory: {loop_adapter_dir}")
    with open(cfg_p, encoding="utf-8") as f:
        meta = json.load(f)
    arch = str(meta.get("arch", "")).strip()
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(
            f"Unsupported adapter arch={arch!r} in {cfg_p}. Expected one of {SUPPORTED_ARCHES}"
        )
    lc = meta.get("loop_config", {})
    topology = str(meta.get("topology") or lc.get("topology") or ("pingpong" if arch == "pingpong_looped_qwen3" else ""))
    return {
        "arch": arch,
        "topology": topology,
        "config_path": cfg_p,
        "meta": meta,
    }


def load_looped_adapter_auto(
    base_model: Any,
    loop_adapter_dir: str,
    *,
    num_passes: int = 3,
    omega: float = 0.15,
) -> tuple[Any, dict[str, Any]]:
    """Auto-dispatch adapter wrapping by `loop_config.json` `arch` (`multi_loop_qwen3` vs `pingpong_looped_qwen3`)."""
    info = detect_adapter_arch(loop_adapter_dir)
    arch = info["arch"]
    if arch == "multi_loop_qwen3":
        model = wrap_with_multiloop_adapter(
            base_model,
            loop_adapter_dir=loop_adapter_dir,
            num_passes=int(num_passes),
            loop_cd_omega=float(omega),
            topology=info["topology"] or "nested_cross",
        )
    elif arch == "pingpong_looped_qwen3":
        model = wrap_with_pingpong_adapter(
            base_model,
            loop_adapter_dir=loop_adapter_dir,
            num_passes=int(num_passes),
            loop_cd_omega=float(omega),
        )
    else:
        raise ValueError(f"Unsupported adapter arch={arch!r}")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, info


# ---------------------------------------------------------------------------
# 2. Truncation Predicates & Baseline Loaders
# ---------------------------------------------------------------------------
def is_stage1_truncated(row: dict[str, Any], stage1_trunc_threshold: int = 2046) -> bool:
    """Return True iff a cached `2,048t` row should be continued in Stage 1 (`n_tokens >= 2046`)."""
    return is_truncated_row(row, trunc_threshold=int(stage1_trunc_threshold))


def is_stage2_truncated(row: dict[str, Any], stage2_trunc_threshold: int = 4094) -> bool:
    """Return True iff a Stage-1 (`4,096t`) row is still truncated and should be continued in Stage 2."""
    if "hit_eos" in row and bool(row["hit_eos"]):
        return False
    if bool(row.get("still_truncated_4096", False)):
        return True
    return int(row.get("n_tokens", 0)) >= int(stage2_trunc_threshold)


def load_and_verify_cached_6144_baseline(
    jsonl_path: str,
    test_items: list[dict[str, Any]],
    *,
    suite: str,
    trunc_threshold: int = 6142,
    verify_regrade: bool = True,
) -> dict[str, Any]:
    """Load a cached Track I-5 `6,144t` baseline JSONL, enforcing exact ID alignment & 0 regrade mismatches."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Cached 6,144t baseline not found for suite='{suite}': {jsonl_path}")

    rows: list[dict[str, Any]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))

    by_id: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rows):
        rid = str(r.get("id", ""))
        if not rid:
            raise ValueError(f"Cached 6,144t row {idx} missing 'id' in {jsonl_path}")
        if rid in by_id:
            raise ValueError(f"Duplicate item id '{rid}' in cached 6,144t baseline: {jsonl_path}")
        suite_val = r.get("suite")
        if suite_val is not None and str(suite_val) != str(suite):
            raise ValueError(
                f"Cached 6,144t row '{rid}' has suite='{suite_val}', expected '{suite}' in {jsonl_path}"
            )
        by_id[rid] = r

    expected_ids = [str(it["id"]) for it in test_items]
    missing = [eid for eid in expected_ids if eid not in by_id]
    if missing:
        raise ValueError(
            f"Cached 6,144t baseline ({jsonl_path}) missing {len(missing)}/{len(expected_ids)} "
            f"IDs for suite '{suite}' (first 5: {missing[:5]})"
        )

    aligned_rows = [by_id[eid] for eid in expected_ids]
    regrade_mismatches: list[dict[str, Any]] = []
    vec_6144: list[int] = []
    vec_4096: list[int] = []
    vec_2048: list[int] = []
    has_4096 = True
    has_2048 = True
    tot_tok_6144 = 0
    tot_tok_2048 = 0
    n_trunc = 0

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
        tot_tok_6144 += nt
        tot_tok_2048 += int(r.get("tokens_2048", r.get("orig_tokens", nt)))
        if nt >= int(trunc_threshold):
            n_trunc += 1
        vec_6144.append(1 if cached_ok else 0)
        if "correct_4096" in r:
            vec_4096.append(1 if bool(r["correct_4096"]) else 0)
        else:
            has_4096 = False
        if "correct_2048" in r:
            vec_2048.append(1 if bool(r["correct_2048"]) else 0)
        else:
            has_2048 = False

    if verify_regrade and regrade_mismatches:
        raise ValueError(
            f"Re-grade mismatch on {len(regrade_mismatches)}/{len(aligned_rows)} cached 6,144t rows "
            f"for suite='{suite}' ({jsonl_path}): first={regrade_mismatches[0]}"
        )

    n = max(1, len(aligned_rows))
    ok_6144 = int(sum(vec_6144))
    return {
        "suite": suite,
        "cache_path": jsonl_path,
        "n": len(aligned_rows),
        "ok_6144": ok_6144,
        "acc_6144": round(ok_6144 / n, 4),
        "n_truncated_6144": int(n_trunc),
        "total_tokens_6144": int(tot_tok_6144),
        "avg_tokens_6144": round(tot_tok_6144 / n, 1),
        "total_tokens_2048": int(tot_tok_2048),
        "regrade_mismatches": len(regrade_mismatches),
        "correct_vec_6144": vec_6144,
        "correct_vec_4096": vec_4096 if has_4096 else None,
        "correct_vec_2048": vec_2048 if has_2048 else None,
        "aligned_rows": aligned_rows,
    }


# ---------------------------------------------------------------------------
# 3. Auto-Dispatching VRAM-Safe B=1 Decoding Engine (OOM -> Dynamic Fallback)
# ---------------------------------------------------------------------------
@torch.no_grad()
def decode_continuation_vram_safe(
    model: Any,
    prefix_ids: list[int],
    *,
    arch: str,
    extra_tokens: int,
    num_passes: int,
    omega: float,
    spec_k: int,
    eos_ids: list[int],
    pad_id: int,
    use_cudagraph: bool,
    item_id: str = "",
    stage_label: str = "stage1",
    _force_cudagraph_flag: bool | None = None,
) -> dict[str, Any]:
    """Run B=1 greedy continuation dispatched by `arch` with CUDA OOM -> dynamic fallback and strict GC."""
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch={arch!r}. Expected one of {SUPPORTED_ARCHES}")

    dev = _get_device(model)
    prefix_len = len(prefix_ids)
    # Multi-Loop allocates 5-6 pass caches; StaticCache allocates all 36 layers per pass cache
    # (~3.6 GB at 6,900t -> OOM on 8 GB RTX 4070). Use LoopedDynamicCache directly above 5,200t!
    if _force_cudagraph_flag is None:
        use_cg = bool(use_cudagraph and dev.type == "cuda")
        if arch == "multi_loop_qwen3" and (prefix_len + int(extra_tokens)) > 5200:
            use_cg = False
    else:
        use_cg = bool(_force_cudagraph_flag)

    def _run_once(enable_cg: bool) -> dict[str, Any]:
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
        _reset_peak_vram()
        ti = time.perf_counter()
        try:
            if arch == "pingpong_looped_qwen3":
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
                engine = "self_speculative"
                del res
            else:
                out_ids = model.generate(
                    input_ids=inp,
                    max_new_tokens=int(extra_tokens),
                    num_passes=int(num_passes),
                    loop_cd_omega=float(omega),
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
                engine = "multiloop_generate"
                del out_ids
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
            "decode_engine": engine,
            "peak_vram_mb": item_peak,
        }

    ctx = f"arch={arch} stage={stage_label} id={item_id} prefix_len={prefix_len} extra={extra_tokens}"
    gen_out, oom_fallback = _call_with_oom_fallback(_run_once, use_cudagraph=use_cg, context_label=ctx)
    _cleanup_cuda()
    gen_out["post_gc_vram_mb"] = _cur_vram_mb()
    gen_out["oom_fallback_to_dynamic"] = bool(oom_fallback)
    return gen_out


# ---------------------------------------------------------------------------
# 4. Stage 1 (`2k -> 4k`) & Stage 2 (`4k -> 6k`) Selective Executors
# ---------------------------------------------------------------------------
def _load_ckpt_map(ckpt_jsonl: str, resume: bool) -> dict[str, dict[str, Any]]:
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
    return resumed_by_id


@torch.no_grad()
def run_stage1_2048_to_4096_suite(
    model: Any,
    tok: Any,
    *,
    arch: str,
    topology: str,
    suite: str,
    items: list[dict[str, Any]],
    cached_2048: dict[str, Any],
    stage1_trunc_threshold: int = 2046,
    stage1_extra: int = 2048,
    num_passes: int = 3,
    omega: float = 0.15,
    spec_k: int = 6,
    use_cudagraph: bool = True,
    ckpt_jsonl: str,
    preds_4096_jsonl: str,
    resume: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Stage 1 (`2,048t -> 4,096t`): continue ONLY items with `n_tokens >= stage1_trunc_threshold`."""
    t0 = time.perf_counter()
    eos_ids, pad_id = _eos_and_pad(tok)
    aligned_rows: list[dict[str, Any]] = list(cached_2048["aligned_rows"])
    resumed_by_id = _load_ckpt_map(ckpt_jsonl, resume=resume)
    if resumed_by_id:
        print(
            f"  [Stage1 {suite}] Resuming from {ckpt_jsonl}: {len(resumed_by_id)}/{len(items)} items cached",
            flush=True,
        )

    ckpt_records: list[dict[str, Any]] = []
    max_peak_vram = 0.0
    max_post_gc_vram = 0.0

    for idx, (it, crow) in enumerate(zip(items, aligned_rows)):
        rid = str(it["id"])
        sf = str(crow.get("subfamily") or it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        tok_2048 = int(crow.get("n_tokens", 0))
        ok_2048 = bool(crow.get("correct", False))
        ak_2048 = str(crow.get("ans_key", ""))
        cached_resp = str(crow.get("response", ""))
        was_trunc = is_stage1_truncated(crow, stage1_trunc_threshold=stage1_trunc_threshold)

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
                f"  [S1 {suite} {idx + 1:2d}/{len(items)} RESUMED] id={rid} "
                f"2k={rec['tokens_2048']:4d} +extra={rec['extra_tokens_4096']:4d} -> 4k={rec['n_tokens']:4d} | "
                f"{rec['correct_2048']}->{rec['correct']} | {tps_val:5.1f} tok/s | "
                f"peak_vram={item_peak:.0f} MB (post_gc={item_post:.0f} MB)",
                flush=True,
            )
            continue

        if not was_trunc:
            cur_v = _cur_vram_mb()
            rec = {
                "id": rid,
                "suite": suite,
                "subfamily": sf,
                "arch": arch,
                "topology": topology,
                "tokens_2048": tok_2048,
                "extra_tokens_4096": 0,
                "n_tokens": tok_2048,
                "was_truncated_2048": False,
                "still_truncated_4096": False,
                "was_continued": False,
                "hit_eos": True,
                "correct_2048": ok_2048,
                "correct": ok_2048,
                "ans_key_2048": ak_2048,
                "ans_key": ak_2048,
                "n_drafted": 0,
                "n_accepted_draft": 0,
                "n_verify_calls": 0,
                "acceptance_rate": None,
                "tok_per_s": None,
                "wall_s": 0.0,
                "used_cudagraph": False,
                "decode_engine": "skip_finished",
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
                f"  [S1 {suite} {idx + 1:2d}/{len(items)} SKIP-FIN] id={rid} "
                f"2k={tok_2048:4d} +extra=   0 -> 4k={tok_2048:4d} | "
                f"{ok_2048}->{ok_2048} | peak_vram={cur_v:.0f} MB (post_gc={cur_v:.0f} MB)",
                flush=True,
            )
            continue

        prefix_ids, prompt_len, resp_len = build_continuation_prefix_ids(
            tok, it, suite, cached_resp, eos_ids=eos_ids
        )
        gen = decode_continuation_vram_safe(
            model,
            prefix_ids,
            arch=arch,
            extra_tokens=int(stage1_extra),
            num_passes=int(num_passes),
            omega=float(omega),
            spec_k=int(spec_k),
            eos_ids=eos_ids,
            pad_id=pad_id,
            use_cudagraph=use_cudagraph,
            item_id=rid,
            stage_label="stage1_4096",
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
        tot_tok = tok_2048 + extra_tok
        still_trunc = bool((not hit_eos) and (extra_tok >= int(stage1_extra)))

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
            "arch": arch,
            "topology": topology,
            "prompt_tokens": int(prompt_len),
            "cached_resp_tokens": int(resp_len),
            "tokens_2048": tok_2048,
            "extra_tokens_4096": extra_tok,
            "n_tokens": tot_tok,
            "was_truncated_2048": True,
            "still_truncated_4096": still_trunc,
            "was_continued": True,
            "hit_eos": hit_eos,
            "correct_2048": ok_2048,
            "correct": bool(new_ok),
            "ans_key_2048": ak_2048,
            "ans_key": str(new_ak),
            "n_drafted": int(gen["n_drafted"]),
            "n_accepted_draft": int(gen["n_accepted_draft"]),
            "n_verify_calls": int(gen["n_verify_calls"]),
            "acceptance_rate": gen["acceptance_rate"],
            "tok_per_s": item_tps,
            "wall_s": float(gen["wall_s"]),
            "used_cudagraph": bool(gen["used_cudagraph"]),
            "decode_engine": str(gen["decode_engine"]),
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
            if gen["acceptance_rate"] is not None
            else f"{gen['decode_engine']}"
        )
        oom_tag = " [OOM->DYN]" if gen["oom_fallback_to_dynamic"] else ""
        tag = "RESCUED" if ((not ok_2048) and new_ok) else ("REGRESS" if (ok_2048 and not new_ok) else "CONT")
        print(
            f"  [S1 {suite} {idx + 1:2d}/{len(items)} {tag:7s}] id={rid} "
            f"2k={tok_2048:4d} +extra={extra_tok:4d} -> 4k={tot_tok:4d} | "
            f"{ok_2048}->{new_ok} | {acc_str} | {item_tps:5.1f} tok/s | "
            f"peak_vram={item_peak:.0f} MB (post_gc={item_post:.0f} MB){oom_tag}",
            flush=True,
        )

    preds_4096_rows = [
        {
            "id": r["id"],
            "suite": r["suite"],
            "subfamily": r["subfamily"],
            "arch": r["arch"],
            "topology": r["topology"],
            "correct": bool(r["correct"]),
            "ans_key": str(r["ans_key"]),
            "n_tokens": int(r["n_tokens"]),
            "orig_tokens": int(r["tokens_2048"]),
            "tokens_2048": int(r["tokens_2048"]),
            "extra_tokens": int(r["extra_tokens_4096"]),
            "extra_tokens_4096": int(r["extra_tokens_4096"]),
            "orig_correct": bool(r["correct_2048"]),
            "correct_2048": bool(r["correct_2048"]),
            "was_truncated_2048": bool(r["was_truncated_2048"]),
            "still_truncated_4096": bool(r["still_truncated_4096"]),
            "was_continued": bool(r["was_continued"]),
            "hit_eos": bool(r["hit_eos"]),
            "oom_fallback_to_dynamic": bool(r.get("oom_fallback_to_dynamic", False)),
            "response": str(r["response"]),
        }
        for r in ckpt_records
    ]
    _atomic_write_jsonl(preds_4096_jsonl, preds_4096_rows)

    meta = {
        "wall_s": round(max(1e-6, time.perf_counter() - t0), 2),
        "peak_vram_mb": round(max_peak_vram, 1),
        "max_post_gc_vram_mb": round(max_post_gc_vram, 1),
        "ckpt_jsonl": ckpt_jsonl,
        "preds_4096_jsonl": preds_4096_jsonl,
    }
    return ckpt_records, preds_4096_rows, meta


@torch.no_grad()
def run_stage2_4096_to_6144_suite(
    model: Any,
    tok: Any,
    *,
    arch: str,
    topology: str,
    suite: str,
    items: list[dict[str, Any]],
    stage1_records: list[dict[str, Any]],
    stage2_trunc_threshold: int = 4094,
    stage2_extra: int = 2048,
    num_passes: int = 3,
    omega: float = 0.15,
    spec_k: int = 6,
    use_cudagraph: bool = True,
    ckpt_jsonl: str,
    preds_6144_jsonl: str,
    resume: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Stage 2 (`4,096t -> 6,144t`): continue ONLY items still truncated at `>= stage2_trunc_threshold`."""
    t0 = time.perf_counter()
    eos_ids, pad_id = _eos_and_pad(tok)
    resumed_by_id = _load_ckpt_map(ckpt_jsonl, resume=resume)
    if resumed_by_id:
        print(
            f"  [Stage2 {suite}] Resuming from {ckpt_jsonl}: {len(resumed_by_id)}/{len(items)} items cached",
            flush=True,
        )

    ckpt_records: list[dict[str, Any]] = []
    max_peak_vram = 0.0
    max_post_gc_vram = 0.0

    for idx, (it, s1) in enumerate(zip(items, stage1_records)):
        rid = str(it["id"])
        assert rid == str(s1["id"]), f"Stage 1->2 ID mismatch: {rid} vs {s1['id']}"
        sf = str(s1.get("subfamily") or it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        tok_2048 = int(s1["tokens_2048"])
        extra_4096 = int(s1["extra_tokens_4096"])
        tok_4096 = int(s1["n_tokens"])
        ok_2048 = bool(s1["correct_2048"])
        ok_4096 = bool(s1["correct"])
        ak_4096 = str(s1.get("ans_key", ""))
        resp_4096 = str(s1.get("response", ""))
        was_trunc_2048 = bool(s1["was_truncated_2048"])
        was_trunc_4096 = is_stage2_truncated(s1, stage2_trunc_threshold=stage2_trunc_threshold)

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
                f"  [S2 {suite} {idx + 1:2d}/{len(items)} RESUMED] id={rid} "
                f"4k={rec['tokens_4096']:4d} +extra={rec['extra_tokens_6144']:4d} -> 6k={rec['n_tokens']:4d} | "
                f"{rec['correct_4096']}->{rec['correct']} | {tps_val:5.1f} tok/s | "
                f"peak_vram={item_peak:.0f} MB (post_gc={item_post:.0f} MB)",
                flush=True,
            )
            continue

        if not was_trunc_4096:
            cur_v = _cur_vram_mb()
            rec = {
                "id": rid,
                "suite": suite,
                "subfamily": sf,
                "arch": arch,
                "topology": topology,
                "tokens_2048": tok_2048,
                "extra_tokens_4096": extra_4096,
                "tokens_4096": tok_4096,
                "extra_tokens_6144": 0,
                "n_tokens": tok_4096,
                "was_truncated_2048": was_trunc_2048,
                "was_truncated_4096": False,
                "still_truncated_6144": False,
                "was_continued_stage1": bool(s1.get("was_continued", False)),
                "was_continued_stage2": False,
                "was_continued": False,
                "hit_eos": bool(s1.get("hit_eos", True)),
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
                "decode_engine": "skip_finished",
                "oom_fallback_to_dynamic": False,
                "peak_vram_mb": cur_v,
                "post_gc_vram_mb": cur_v,
                "resumed": False,
                "response": resp_4096,
                "continued_text": "",
            }
            max_peak_vram = max(max_peak_vram, cur_v)
            max_post_gc_vram = max(max_post_gc_vram, cur_v)
            ckpt_records.append(rec)
            _atomic_write_jsonl(ckpt_jsonl, ckpt_records)
            print(
                f"  [S2 {suite} {idx + 1:2d}/{len(items)} SKIP-FIN] id={rid} "
                f"4k={tok_4096:4d} +extra=   0 -> 6k={tok_4096:4d} | "
                f"{ok_4096}->{ok_4096} | peak_vram={cur_v:.0f} MB (post_gc={cur_v:.0f} MB)",
                flush=True,
            )
            continue

        prefix_ids, prompt_len, resp_len = build_continuation_prefix_ids(
            tok, it, suite, resp_4096, eos_ids=eos_ids
        )
        gen = decode_continuation_vram_safe(
            model,
            prefix_ids,
            arch=arch,
            extra_tokens=int(stage2_extra),
            num_passes=int(num_passes),
            omega=float(omega),
            spec_k=int(spec_k),
            eos_ids=eos_ids,
            pad_id=pad_id,
            use_cudagraph=use_cudagraph,
            item_id=rid,
            stage_label="stage2_6144",
        )
        stitched = stitch_continuation_response(
            resp_4096,
            gen["raw_new_ids"],
            tok,
            eos_ids=eos_ids,
            pad_id=pad_id,
        )
        full_response = stitched["full_response"]
        extra_tok = int(stitched["extra_tokens"])
        hit_eos = bool(stitched["hit_eos"])
        tot_tok = tok_4096 + extra_tok
        still_trunc = bool((not hit_eos) and (extra_tok >= int(stage2_extra)))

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
            "arch": arch,
            "topology": topology,
            "prompt_tokens": int(prompt_len),
            "cached_resp_tokens": int(resp_len),
            "tokens_2048": tok_2048,
            "extra_tokens_4096": extra_4096,
            "tokens_4096": tok_4096,
            "extra_tokens_6144": extra_tok,
            "n_tokens": tot_tok,
            "was_truncated_2048": was_trunc_2048,
            "was_truncated_4096": True,
            "still_truncated_6144": still_trunc,
            "was_continued_stage1": bool(s1.get("was_continued", False)),
            "was_continued_stage2": True,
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
            "decode_engine": str(gen["decode_engine"]),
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
            if gen["acceptance_rate"] is not None
            else f"{gen['decode_engine']}"
        )
        oom_tag = " [OOM->DYN]" if gen["oom_fallback_to_dynamic"] else ""
        tag = "RESCUED" if ((not ok_4096) and new_ok) else ("REGRESS" if (ok_4096 and not new_ok) else "CONT")
        print(
            f"  [S2 {suite} {idx + 1:2d}/{len(items)} {tag:7s}] id={rid} "
            f"4k={tok_4096:4d} +extra={extra_tok:4d} -> 6k={tot_tok:4d} | "
            f"{ok_4096}->{new_ok} | {acc_str} | {item_tps:5.1f} tok/s | "
            f"peak_vram={item_peak:.0f} MB (post_gc={item_post:.0f} MB){oom_tag}",
            flush=True,
        )

    preds_6144_rows = [
        {
            "id": r["id"],
            "suite": r["suite"],
            "subfamily": r["subfamily"],
            "arch": r["arch"],
            "topology": r["topology"],
            "correct": bool(r["correct"]),
            "ans_key": str(r["ans_key"]),
            "n_tokens": int(r["n_tokens"]),
            "tokens_2048": int(r["tokens_2048"]),
            "tokens_4096": int(r["tokens_4096"]),
            "extra_tokens_4096": int(r["extra_tokens_4096"]),
            "extra_tokens_6144": int(r["extra_tokens_6144"]),
            "correct_2048": bool(r["correct_2048"]),
            "correct_4096": bool(r["correct_4096"]),
            "was_truncated_2048": bool(r["was_truncated_2048"]),
            "was_truncated_4096": bool(r["was_truncated_4096"]),
            "still_truncated_6144": bool(r["still_truncated_6144"]),
            "was_continued_stage1": bool(r["was_continued_stage1"]),
            "was_continued_stage2": bool(r["was_continued_stage2"]),
            "was_continued": bool(r["was_continued_stage2"]),
            "hit_eos": bool(r["hit_eos"]),
            "oom_fallback_to_dynamic": bool(r.get("oom_fallback_to_dynamic", False)),
            "response": str(r["response"]),
        }
        for r in ckpt_records
    ]
    _atomic_write_jsonl(preds_6144_jsonl, preds_6144_rows)

    meta = {
        "wall_s": round(max(1e-6, time.perf_counter() - t0), 2),
        "peak_vram_mb": round(max_peak_vram, 1),
        "max_post_gc_vram_mb": round(max_post_gc_vram, 1),
        "ckpt_jsonl": ckpt_jsonl,
        "preds_6144_jsonl": preds_6144_jsonl,
    }
    return ckpt_records, preds_6144_rows, meta


# ---------------------------------------------------------------------------
# 5. Pure Two-Stage Trajectory, Head-to-Head & Cross-Arch Cascade Analytics
# ---------------------------------------------------------------------------
def compute_two_stage_suite_trajectory(
    *,
    suite: str,
    arch: str,
    topology: str,
    items: list[dict[str, Any]],
    stage1_records: list[dict[str, Any]],
    stage2_records: list[dict[str, Any]],
    stage1_trunc_threshold: int,
    stage1_extra: int,
    stage2_trunc_threshold: int,
    stage2_extra: int,
    regrade_mismatches_2048: int = 0,
    stage1_meta: dict[str, Any] | None = None,
    stage2_meta: dict[str, Any] | None = None,
    cache_2048_path: str | None = None,
) -> dict[str, Any]:
    """Aggregate complete `2,048t -> 4,096t -> 6,144t` trajectory metrics for one suite."""
    if not (len(items) == len(stage1_records) == len(stage2_records)):
        raise ValueError(
            f"Length mismatch on {suite}: items={len(items)}, s1={len(stage1_records)}, s2={len(stage2_records)}"
        )

    n = len(items)
    n_safe = max(1, n)
    ids: list[str] = []
    vec_2k: list[int] = []
    vec_4k: list[int] = []
    vec_6k: list[int] = []

    tot_2k = 0
    tot_4k = 0
    tot_6k = 0
    tot_ex1 = 0
    tot_ex2 = 0

    n_trunc_2k = 0
    n_trunc_ok_2k = 0
    n_fin_2k = 0
    n_fin_ok_2k = 0

    n_trunc_4k = 0
    n_trunc_ok_4k = 0
    n_fin_4k = 0
    n_fin_ok_4k = 0

    n_trunc_6k = 0
    n_fin_6k = 0
    n_fin_ok_6k = 0

    n_rescued_s1 = 0
    n_rescued_s2 = 0
    n_rescued_tot = 0

    s1_cont = s1_resumed = s1_oom = s1_dr = s1_ac = 0
    s1_gen_wall = 0.0
    s2_cont = s2_resumed = s2_oom = s2_dr = s2_ac = 0
    s2_gen_wall = 0.0

    per_item_compact: list[dict[str, Any]] = []
    for it, r1, r2 in zip(items, stage1_records, stage2_records):
        rid = str(it["id"])
        assert rid == str(r1["id"]) == str(r2["id"]), f"ID mismatch: {rid}, {r1['id']}, {r2['id']}"
        ids.append(rid)

        ok2 = bool(r2["correct_2048"])
        ok4 = bool(r2["correct_4096"])
        ok6 = bool(r2["correct"])
        t2 = int(r2["tokens_2048"])
        t4 = int(r2["tokens_4096"])
        t6 = int(r2["n_tokens"])
        ex1 = int(r2["extra_tokens_4096"])
        ex2 = int(r2["extra_tokens_6144"])

        wt2 = bool(r2["was_truncated_2048"])
        wt4 = bool(r2["was_truncated_4096"])
        st6 = bool(r2["still_truncated_6144"])

        vec_2k.append(1 if ok2 else 0)
        vec_4k.append(1 if ok4 else 0)
        vec_6k.append(1 if ok6 else 0)
        tot_2k += t2
        tot_4k += t4
        tot_6k += t6
        tot_ex1 += ex1
        tot_ex2 += ex2

        if wt2:
            n_trunc_2k += 1
            n_trunc_ok_2k += int(ok2)
            if (not ok2) and ok4:
                n_rescued_s1 += 1
            if (not ok2) and ok6:
                n_rescued_tot += 1
        else:
            n_fin_2k += 1
            n_fin_ok_2k += int(ok2)

        if wt4:
            n_trunc_4k += 1
            n_trunc_ok_4k += int(ok4)
            if (not ok4) and ok6:
                n_rescued_s2 += 1
        else:
            n_fin_4k += 1
            n_fin_ok_4k += int(ok4)

        if st6:
            n_trunc_6k += 1
        else:
            n_fin_6k += 1
            n_fin_ok_6k += int(ok6)

        if bool(r1.get("was_continued", False)):
            s1_cont += 1
            s1_gen_wall += float(r1.get("wall_s", 0.0))
            s1_dr += int(r1.get("n_drafted", 0))
            s1_ac += int(r1.get("n_accepted_draft", 0))
        if bool(r1.get("resumed", False)):
            s1_resumed += 1
        if bool(r1.get("oom_fallback_to_dynamic", False)):
            s1_oom += 1

        if bool(r2.get("was_continued_stage2", r2.get("was_continued", False))):
            s2_cont += 1
            s2_gen_wall += float(r2.get("wall_s", 0.0))
            s2_dr += int(r2.get("n_drafted", 0))
            s2_ac += int(r2.get("n_accepted_draft", 0))
        if bool(r2.get("resumed", False)):
            s2_resumed += 1
        if bool(r2.get("oom_fallback_to_dynamic", False)):
            s2_oom += 1

        per_item_compact.append({
            "id": rid,
            "subfamily": str(r2.get("subfamily", suite)),
            "tokens_2048": t2,
            "extra_tokens_4096": ex1,
            "tokens_4096": t4,
            "extra_tokens_6144": ex2,
            "n_tokens": t6,
            "was_truncated_2048": wt2,
            "was_truncated_4096": wt4,
            "still_truncated_6144": st6,
            "was_continued_stage1": bool(r1.get("was_continued", False)),
            "was_continued_stage2": bool(r2.get("was_continued_stage2", False)),
            "hit_eos": bool(r2.get("hit_eos", False)),
            "correct_2048": ok2,
            "correct_4096": ok4,
            "correct": ok6,
            "ans_key": str(r2.get("ans_key", "")),
            "stage1_oom_fallback": bool(r1.get("oom_fallback_to_dynamic", False)),
            "stage2_oom_fallback": bool(r2.get("oom_fallback_to_dynamic", False)),
            "stage1_peak_vram_mb": r1.get("peak_vram_mb"),
            "stage2_peak_vram_mb": r2.get("peak_vram_mb"),
            "stage2_post_gc_vram_mb": r2.get("post_gc_vram_mb"),
        })

    mc_2_4 = _pack_mcnemar(vec_2k, vec_4k, ids)
    mc_4_6 = _pack_mcnemar(vec_4k, vec_6k, ids)
    mc_2_6 = _pack_mcnemar(vec_2k, vec_6k, ids)

    ok_2k = int(sum(vec_2k))
    ok_4k = int(sum(vec_4k))
    ok_6k = int(sum(vec_6k))

    s1m = stage1_meta or {}
    s2m = stage2_meta or {}
    s1_peak = float(s1m.get("peak_vram_mb", 0.0))
    s2_peak = float(s2m.get("peak_vram_mb", 0.0))
    s1_post = float(s1m.get("max_post_gc_vram_mb", 0.0))
    s2_post = float(s2m.get("max_post_gc_vram_mb", 0.0))
    s1_wall = float(s1m.get("wall_s", 0.0))
    s2_wall = float(s2m.get("wall_s", 0.0))

    n_trunc_wrong_2k = n_trunc_2k - n_trunc_ok_2k
    n_trunc_wrong_4k = n_trunc_4k - n_trunc_ok_4k

    return {
        "suite": suite,
        "arch": arch,
        "topology": topology,
        "n": n,
        "regrade_mismatches_2048": int(regrade_mismatches_2048),
        "stage1_trunc_threshold": int(stage1_trunc_threshold),
        "stage1_extra_cap": int(stage1_extra),
        "stage2_trunc_threshold": int(stage2_trunc_threshold),
        "stage2_extra_cap": int(stage2_extra),
        "ok_2048": ok_2k,
        "acc_2048": round(ok_2k / n_safe, 4),
        "ok_4096": ok_4k,
        "acc_4096": round(ok_4k / n_safe, 4),
        "ok_6144": ok_6k,
        "acc_6144": round(ok_6k / n_safe, 4),
        "delta_pp_2048_to_4096": mc_2_4["delta_pp"],
        "wins_2048_to_4096": mc_2_4["wins"],
        "losses_2048_to_4096": mc_2_4["losses"],
        "mcnemar_p_2048_to_4096": mc_2_4["p_value"],
        "mcnemar_2048_to_4096": mc_2_4,
        "delta_pp_4096_to_6144": mc_4_6["delta_pp"],
        "wins_4096_to_6144": mc_4_6["wins"],
        "losses_4096_to_6144": mc_4_6["losses"],
        "mcnemar_p_4096_to_6144": mc_4_6["p_value"],
        "mcnemar_4096_to_6144": mc_4_6,
        "delta_pp_2048_to_6144": mc_2_6["delta_pp"],
        "wins_2048_to_6144": mc_2_6["wins"],
        "losses_2048_to_6144": mc_2_6["losses"],
        "mcnemar_p_2048_to_6144": mc_2_6["p_value"],
        "mcnemar_2048_to_6144": mc_2_6,
        "n_truncated_2048": int(n_trunc_2k),
        "n_trunc_ok_2048": int(n_trunc_ok_2k),
        "n_trunc_wrong_2048": int(n_trunc_wrong_2k),
        "n_finished_2048": int(n_fin_2k),
        "finished_ok_2048": int(n_fin_ok_2k),
        "finished_precision_2048": round(n_fin_ok_2k / n_fin_2k, 4) if n_fin_2k > 0 else None,
        "n_truncated_4096": int(n_trunc_4k),
        "n_still_truncated_4096": int(n_trunc_4k),
        "n_trunc_ok_4096": int(n_trunc_ok_4k),
        "n_trunc_wrong_4096": int(n_trunc_wrong_4k),
        "n_finished_4096": int(n_fin_4k),
        "finished_ok_4096": int(n_fin_ok_4k),
        "finished_precision_4096": round(n_fin_ok_4k / n_fin_4k, 4) if n_fin_4k > 0 else None,
        "n_rescued_stage1": int(n_rescued_s1),
        "rescue_rate_stage1": round(n_rescued_s1 / n_trunc_wrong_2k, 4) if n_trunc_wrong_2k > 0 else None,
        "n_still_truncated_6144": int(n_trunc_6k),
        "n_finished_6144": int(n_fin_6k),
        "finished_ok_6144": int(n_fin_ok_6k),
        "finished_precision_6144": round(n_fin_ok_6k / n_fin_6k, 4) if n_fin_6k > 0 else None,
        "n_rescued_stage2": int(n_rescued_s2),
        "rescue_rate_stage2": round(n_rescued_s2 / n_trunc_wrong_4k, 4) if n_trunc_wrong_4k > 0 else None,
        "n_rescued_total_from_2048_trunc": int(n_rescued_tot),
        "total_tokens_2048": int(tot_2k),
        "avg_tokens_2048": round(tot_2k / n_safe, 1),
        "total_extra_tokens_4096": int(tot_ex1),
        "total_tokens_4096": int(tot_4k),
        "avg_tokens_4096": round(tot_4k / n_safe, 1),
        "cost_4096_vs_2048": round(tot_4k / max(1, tot_2k), 4),
        "total_extra_tokens_6144": int(tot_ex2),
        "total_tokens_6144": int(tot_6k),
        "avg_tokens_6144": round(tot_6k / n_safe, 1),
        "cost_vs_2048": round(tot_6k / max(1, tot_2k), 4),
        "cost_6144_vs_4096": round(tot_6k / max(1, tot_4k), 4),
        "stage1_continued_items": int(s1_cont),
        "stage1_skipped_items": int(n - s1_cont),
        "stage1_resumed_items": int(s1_resumed),
        "stage1_oom_fallbacks": int(s1_oom),
        "stage1_agg_tok_per_s": round(tot_ex1 / max(1e-6, s1_gen_wall), 2) if (tot_ex1 > 0 and s1_gen_wall > 0.0) else None,
        "stage1_micro_acceptance_rate": round(s1_ac / s1_dr, 4) if s1_dr > 0 else None,
        "stage1_peak_vram_mb": round(s1_peak, 1),
        "stage1_max_post_gc_vram_mb": round(s1_post, 1),
        "stage1_wall_s": round(s1_wall, 2),
        "stage2_continued_items": int(s2_cont),
        "stage2_skipped_items": int(n - s2_cont),
        "stage2_resumed_items": int(s2_resumed),
        "stage2_oom_fallbacks": int(s2_oom),
        "stage2_agg_tok_per_s": round(tot_ex2 / max(1e-6, s2_gen_wall), 2) if (tot_ex2 > 0 and s2_gen_wall > 0.0) else None,
        "stage2_micro_acceptance_rate": round(s2_ac / s2_dr, 4) if s2_dr > 0 else None,
        "stage2_peak_vram_mb": round(s2_peak, 1),
        "stage2_max_post_gc_vram_mb": round(s2_post, 1),
        "stage2_wall_s": round(s2_wall, 2),
        "total_oom_fallbacks": int(s1_oom + s2_oom),
        "peak_vram_mb": round(max(s1_peak, s2_peak), 1),
        "max_post_gc_vram_mb": round(max(s1_post, s2_post), 1),
        "wall_s": round(s1_wall + s2_wall, 2),
        "cache_2048_path": cache_2048_path,
        "stage1_ckpt_jsonl": s1m.get("ckpt_jsonl"),
        "preds_4096_jsonl": s1m.get("preds_4096_jsonl"),
        "stage2_ckpt_jsonl": s2m.get("ckpt_jsonl"),
        "preds_6144_jsonl": s2m.get("preds_6144_jsonl"),
        "correct_vec_2048": vec_2k,
        "correct_vec_4096": vec_4k,
        "correct_vec_6144": vec_6k,
        "per_item": per_item_compact,
    }


def pool_two_stage_trajectories(
    per_suite: dict[str, dict[str, Any]],
    suites: list[str],
) -> dict[str, Any]:
    """Pool `2,048t -> 4,096t -> 6,144t` standalone trajectory metrics across all evaluated suites."""
    vec_2k: list[int] = []
    vec_4k: list[int] = []
    vec_6k: list[int] = []
    tot_2k = tot_4k = tot_6k = tot_ex1 = tot_ex2 = 0
    n_t2 = n_t4 = n_t6 = 0
    n_f2 = n_fo2 = n_f4 = n_fo4 = n_f6 = n_fo6 = 0
    s1_cont = s2_cont = tot_oom = 0
    peak_v = post_v = tot_wall = 0.0

    for s in suites:
        r = per_suite[s]
        vec_2k.extend(r["correct_vec_2048"])
        vec_4k.extend(r["correct_vec_4096"])
        vec_6k.extend(r["correct_vec_6144"])
        tot_2k += int(r["total_tokens_2048"])
        tot_4k += int(r["total_tokens_4096"])
        tot_6k += int(r["total_tokens_6144"])
        tot_ex1 += int(r["total_extra_tokens_4096"])
        tot_ex2 += int(r["total_extra_tokens_6144"])
        n_t2 += int(r["n_truncated_2048"])
        n_t4 += int(r["n_truncated_4096"])
        n_t6 += int(r["n_still_truncated_6144"])
        n_f2 += int(r["n_finished_2048"])
        n_fo2 += int(r["finished_ok_2048"])
        n_f4 += int(r["n_finished_4096"])
        n_fo4 += int(r["finished_ok_4096"])
        n_f6 += int(r["n_finished_6144"])
        n_fo6 += int(r["finished_ok_6144"])
        s1_cont += int(r["stage1_continued_items"])
        s2_cont += int(r["stage2_continued_items"])
        tot_oom += int(r["total_oom_fallbacks"])
        peak_v = max(peak_v, float(r["peak_vram_mb"]))
        post_v = max(post_v, float(r["max_post_gc_vram_mb"]))
        tot_wall += float(r["wall_s"])

    n = len(vec_6k)
    n_safe = max(1, n)
    mc_2_4 = _pack_mcnemar(vec_2k, vec_4k)
    mc_4_6 = _pack_mcnemar(vec_4k, vec_6k)
    mc_2_6 = _pack_mcnemar(vec_2k, vec_6k)
    ok2, ok4, ok6 = int(sum(vec_2k)), int(sum(vec_4k)), int(sum(vec_6k))

    return {
        "suites": list(suites),
        "n": n,
        "ok_2048": ok2,
        "acc_2048": round(ok2 / n_safe, 4),
        "ok_4096": ok4,
        "acc_4096": round(ok4 / n_safe, 4),
        "ok_6144": ok6,
        "acc_6144": round(ok6 / n_safe, 4),
        "delta_pp_2048_to_4096": mc_2_4["delta_pp"],
        "wins_2048_to_4096": mc_2_4["wins"],
        "losses_2048_to_4096": mc_2_4["losses"],
        "mcnemar_p_2048_to_4096": mc_2_4["p_value"],
        "mcnemar_2048_to_4096": mc_2_4,
        "delta_pp_4096_to_6144": mc_4_6["delta_pp"],
        "wins_4096_to_6144": mc_4_6["wins"],
        "losses_4096_to_6144": mc_4_6["losses"],
        "mcnemar_p_4096_to_6144": mc_4_6["p_value"],
        "mcnemar_4096_to_6144": mc_4_6,
        "delta_pp_2048_to_6144": mc_2_6["delta_pp"],
        "wins_2048_to_6144": mc_2_6["wins"],
        "losses_2048_to_6144": mc_2_6["losses"],
        "mcnemar_p_2048_to_6144": mc_2_6["p_value"],
        "mcnemar_2048_to_6144": mc_2_6,
        "n_truncated_2048": n_t2,
        "n_truncated_4096": n_t4,
        "n_still_truncated_6144": n_t6,
        "finished_precision_2048": round(n_fo2 / n_f2, 4) if n_f2 > 0 else None,
        "finished_precision_4096": round(n_fo4 / n_f4, 4) if n_f4 > 0 else None,
        "finished_precision_6144": round(n_fo6 / n_f6, 4) if n_f6 > 0 else None,
        "total_tokens_2048": tot_2k,
        "total_extra_tokens_4096": tot_ex1,
        "total_tokens_4096": tot_4k,
        "total_extra_tokens_6144": tot_ex2,
        "total_tokens_6144": tot_6k,
        "avg_tokens_2048": round(tot_2k / n_safe, 1),
        "avg_tokens_4096": round(tot_4k / n_safe, 1),
        "avg_tokens_6144": round(tot_6k / n_safe, 1),
        "cost_4096_vs_2048": round(tot_4k / max(1, tot_2k), 4),
        "cost_vs_2048": round(tot_6k / max(1, tot_2k), 4),
        "cost_6144_vs_4096": round(tot_6k / max(1, tot_4k), 4),
        "stage1_continued_items": s1_cont,
        "stage2_continued_items": s2_cont,
        "total_oom_fallbacks": tot_oom,
        "peak_vram_mb": round(peak_v, 1),
        "max_post_gc_vram_mb": round(post_v, 1),
        "wall_s": round(tot_wall, 2),
    }


def compute_head_to_head_vs_baseline(
    *,
    suite: str,
    baseline_name: str,
    baseline_rows: list[dict[str, Any]],
    adapter_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact paired head-to-head `ThisAdapter@6144` vs `baseline@6144` (`+W/-L`, McNemar `p`, Union Oracle)."""
    b_ids = [str(r["id"]) for r in baseline_rows]
    a_ids = [str(r["id"]) for r in adapter_rows]
    if b_ids != a_ids:
        raise ValueError(f"Head-to-head ID mismatch ({baseline_name}/{suite}): {b_ids[:3]} vs {a_ids[:3]}")

    bv = [1 if bool(r["correct"]) else 0 for r in baseline_rows]
    av = [1 if bool(r["correct"]) else 0 for r in adapter_rows]
    n = max(1, len(b_ids))
    mc = _pack_mcnemar(bv, av, b_ids)
    union_vec = [1 if (b or a) else 0 for b, a in zip(bv, av)]
    union_ok = int(sum(union_vec))
    b_tok = sum(int(r.get("n_tokens", 0)) for r in baseline_rows)
    a_tok = sum(int(r.get("n_tokens", 0)) for r in adapter_rows)

    return {
        "suite": suite,
        "baseline_name": baseline_name,
        "n": len(b_ids),
        "baseline_ok": mc["before_ok"],
        "baseline_acc": round(mc["before_ok"] / n, 4),
        "adapter_ok": mc["after_ok"],
        "adapter_acc": round(mc["after_ok"] / n, 4),
        "union_oracle_ok": union_ok,
        "union_oracle_acc": round(union_ok / n, 4),
        "delta_pp": mc["delta_pp"],
        "wins": mc["wins"],
        "losses": mc["losses"],
        "net_gain": mc["net_gain"],
        "mcnemar_p": mc["p_value"],
        "mcnemar": mc,
        "baseline_avg_tokens": round(b_tok / n, 1),
        "adapter_avg_tokens": round(a_tok / n, 1),
        "baseline_total_tokens": int(b_tok),
        "adapter_total_tokens": int(a_tok),
        "baseline_correct_vec": bv,
        "adapter_correct_vec": av,
        "union_oracle_correct_vec": union_vec,
    }


def pool_head_to_head_vs_baseline(
    per_suite: dict[str, dict[str, Any]],
    suites: list[str],
    *,
    baseline_name: str,
) -> dict[str, Any]:
    bv: list[int] = []
    av: list[int] = []
    uv: list[int] = []
    b_tok = 0
    a_tok = 0
    for s in suites:
        r = per_suite[s]
        bv.extend(r["baseline_correct_vec"])
        av.extend(r["adapter_correct_vec"])
        uv.extend(r["union_oracle_correct_vec"])
        b_tok += int(r["baseline_total_tokens"])
        a_tok += int(r["adapter_total_tokens"])

    n = max(1, len(bv))
    mc = _pack_mcnemar(bv, av)
    union_ok = int(sum(uv))
    return {
        "suites": list(suites),
        "baseline_name": baseline_name,
        "n": len(bv),
        "baseline_ok": mc["before_ok"],
        "baseline_acc": round(mc["before_ok"] / n, 4),
        "adapter_ok": mc["after_ok"],
        "adapter_acc": round(mc["after_ok"] / n, 4),
        "union_oracle_ok": union_ok,
        "union_oracle_acc": round(union_ok / n, 4),
        "delta_pp": mc["delta_pp"],
        "wins": mc["wins"],
        "losses": mc["losses"],
        "net_gain": mc["net_gain"],
        "mcnemar_p": mc["p_value"],
        "mcnemar": mc,
        "baseline_avg_tokens": round(b_tok / n, 1),
        "adapter_avg_tokens": round(a_tok / n, 1),
    }


def evaluate_directional_cascade(
    *,
    suite: str,
    items: list[dict[str, Any]],
    primary_name: str,
    fallback_name: str,
    primary_rows: list[dict[str, Any]],
    fallback_rows: list[dict[str, Any]],
    budget_tokens: int,
    label: str,
) -> dict[str, Any]:
    """Evaluate zero-oracle `Primary@6144 -> Fallback@6144` cascade via `route_coda_to_base_item`.

    Rule (strictly zero-oracle, 100% deployable):
      1. If Primary finishes (`primary_tokens < budget_tokens`): keep Primary, pay `0` Fallback tokens.
      2. Else if Primary emitted an explicit valid final answer (`extract_valid_final_answer`): keep Primary.
      3. Else (Primary still truncated AND no valid extracted answer): fall back to Fallback, paying
         `primary_tokens + fallback_tokens`.
    """
    if not (len(items) == len(primary_rows) == len(fallback_rows)):
        raise ValueError(
            f"Length mismatch in {label}/{suite}: items={len(items)}, primary={len(primary_rows)}, fallback={len(fallback_rows)}"
        )

    ids: list[str] = []
    p_vec: list[int] = []
    f_vec: list[int] = []
    c_vec: list[int] = []
    u_vec: list[int] = []
    p2k_vec: list[int] = []

    tot_p_tok = 0
    tot_fb_paid = 0
    tot_casc_tok = 0
    tot_p2k_tok = 0
    n_p_fin = 0
    n_p_trunc_valid = 0
    n_fb = 0
    per_item: list[dict[str, Any]] = []

    for it, prow, frow in zip(items, primary_rows, fallback_rows):
        rid = str(it["id"])
        if str(prow["id"]) != rid or str(frow["id"]) != rid:
            raise ValueError(f"Cascade ID alignment error in {label}/{suite}: {rid}, {prow['id']}, {frow['id']}")
        r = route_coda_to_base_item(
            coda_row=prow,
            base_row=frow,
            suite=suite,
            item=it,
            budget_tokens=int(budget_tokens),
        )
        # Re-label source fields with architecture-neutral names while preserving exact math
        src_map = {
            "coda_finished": "primary_finished",
            "coda_trunc_valid_ans": "primary_trunc_valid_ans",
            "base_fallback": "fallback",
        }
        rec = {
            "id": rid,
            "suite": suite,
            "source": src_map[r["source"]],
            "used_fallback": bool(r["used_fallback"]),
            "primary_truncated": bool(r["coda_truncated"]),
            "primary_extracted_ans": str(r["coda_extracted_ans"]),
            "primary_tokens": int(r["coda_tokens"]),
            "fallback_tokens": int(r["base_tokens"]),
            "fallback_tokens_paid": int(r["base_tokens_paid"]),
            "total_tokens": int(r["total_tokens"]),
            "primary_correct": bool(r["coda_correct"]),
            "fallback_correct": bool(r["base_correct"]),
            "cascade_correct": bool(r["cascade_correct"]),
            "union_oracle_correct": bool(r["union_oracle_correct"]),
            "ans_key": str(r["ans_key"]),
        }
        per_item.append(rec)
        ids.append(rid)
        p_vec.append(1 if rec["primary_correct"] else 0)
        f_vec.append(1 if rec["fallback_correct"] else 0)
        c_vec.append(1 if rec["cascade_correct"] else 0)
        u_vec.append(1 if rec["union_oracle_correct"] else 0)
        p2k_ok = bool(prow.get("correct_2048", prow.get("orig_correct", prow["correct"])))
        p2k_tok = int(prow.get("tokens_2048", prow.get("orig_tokens", prow["n_tokens"])))
        p2k_vec.append(1 if p2k_ok else 0)
        tot_p2k_tok += p2k_tok

        tot_p_tok += rec["primary_tokens"]
        tot_fb_paid += rec["fallback_tokens_paid"]
        tot_casc_tok += rec["total_tokens"]

        if rec["source"] == "primary_finished":
            n_p_fin += 1
        elif rec["source"] == "primary_trunc_valid_ans":
            n_p_trunc_valid += 1
        else:
            n_fb += 1

    n = len(per_item)
    n_safe = max(1, n)
    ok = int(sum(c_vec))
    p_ok = int(sum(p_vec))
    f_ok = int(sum(f_vec))
    u_ok = int(sum(u_vec))
    headroom = u_ok - p_ok
    comp_gain = ok - p_ok

    return {
        "label": label,
        "primary_name": primary_name,
        "fallback_name": fallback_name,
        "suite": suite,
        "budget_tokens": int(budget_tokens),
        "n": n,
        "ok": ok,
        "acc": round(ok / n_safe, 4),
        "primary_ok": p_ok,
        "primary_acc": round(p_ok / n_safe, 4),
        "fallback_ok": f_ok,
        "fallback_acc": round(f_ok / n_safe, 4),
        "union_oracle_ok": u_ok,
        "union_oracle_acc": round(u_ok / n_safe, 4),
        "complementarity_gain_vs_primary": int(comp_gain),
        "oracle_headroom_vs_primary": int(headroom),
        "oracle_capture_rate": round(comp_gain / headroom, 4) if headroom > 0 else None,
        "n_primary_finished": int(n_p_fin),
        "n_primary_trunc_valid_ans": int(n_p_trunc_valid),
        "n_fallback": int(n_fb),
        "fallback_rate": round(n_fb / n_safe, 4),
        "total_primary_tokens": int(tot_p_tok),
        "total_fallback_tokens_paid": int(tot_fb_paid),
        "total_cascade_tokens": int(tot_casc_tok),
        "avg_cascade_tokens": round(tot_casc_tok / n_safe, 1),
        "total_primary_2048_tokens": int(tot_p2k_tok),
        "cost_vs_primary_2048": round(tot_casc_tok / max(1, tot_p2k_tok), 4),
        "cost_vs_primary_at_budget": round(tot_casc_tok / max(1, tot_p_tok), 4),
        "vs_primary_6144": _pack_mcnemar(p_vec, c_vec, ids),
        "vs_fallback_6144": _pack_mcnemar(f_vec, c_vec, ids),
        "vs_primary_2048": _pack_mcnemar(p2k_vec, c_vec, ids),
        "correct_vec": c_vec,
        "primary_correct_vec": p_vec,
        "fallback_correct_vec": f_vec,
        "union_oracle_correct_vec": u_vec,
        "primary_2048_correct_vec": p2k_vec,
        "per_item": per_item,
    }


def pool_directional_cascade(
    per_suite: dict[str, dict[str, Any]],
    suites: list[str],
    *,
    label: str,
) -> dict[str, Any]:
    c_vec: list[int] = []
    p_vec: list[int] = []
    f_vec: list[int] = []
    u_vec: list[int] = []
    p2k_vec: list[int] = []
    tot_p_tok = tot_fb_paid = tot_casc_tok = tot_p2k_tok = 0
    n_p_fin = n_p_trunc_valid = n_fb = 0
    budget_tokens = 0
    primary_name = ""
    fallback_name = ""

    for s in suites:
        r = per_suite[s]
        budget_tokens = int(r["budget_tokens"])
        primary_name = str(r["primary_name"])
        fallback_name = str(r["fallback_name"])
        c_vec.extend(r["correct_vec"])
        p_vec.extend(r["primary_correct_vec"])
        f_vec.extend(r["fallback_correct_vec"])
        u_vec.extend(r["union_oracle_correct_vec"])
        p2k_vec.extend(r["primary_2048_correct_vec"])
        tot_p_tok += int(r["total_primary_tokens"])
        tot_fb_paid += int(r["total_fallback_tokens_paid"])
        tot_casc_tok += int(r["total_cascade_tokens"])
        tot_p2k_tok += int(r["total_primary_2048_tokens"])
        n_p_fin += int(r["n_primary_finished"])
        n_p_trunc_valid += int(r["n_primary_trunc_valid_ans"])
        n_fb += int(r["n_fallback"])

    n = len(c_vec)
    n_safe = max(1, n)
    ok = int(sum(c_vec))
    p_ok = int(sum(p_vec))
    f_ok = int(sum(f_vec))
    u_ok = int(sum(u_vec))
    headroom = u_ok - p_ok
    comp_gain = ok - p_ok

    return {
        "label": label,
        "primary_name": primary_name,
        "fallback_name": fallback_name,
        "suites": list(suites),
        "budget_tokens": budget_tokens,
        "n": n,
        "ok": ok,
        "acc": round(ok / n_safe, 4),
        "primary_ok": p_ok,
        "primary_acc": round(p_ok / n_safe, 4),
        "fallback_ok": f_ok,
        "fallback_acc": round(f_ok / n_safe, 4),
        "union_oracle_ok": u_ok,
        "union_oracle_acc": round(u_ok / n_safe, 4),
        "complementarity_gain_vs_primary": int(comp_gain),
        "oracle_headroom_vs_primary": int(headroom),
        "oracle_capture_rate": round(comp_gain / headroom, 4) if headroom > 0 else None,
        "n_primary_finished": n_p_fin,
        "n_primary_trunc_valid_ans": n_p_trunc_valid,
        "n_fallback": n_fb,
        "fallback_rate": round(n_fb / n_safe, 4),
        "total_primary_tokens": tot_p_tok,
        "total_fallback_tokens_paid": tot_fb_paid,
        "total_cascade_tokens": tot_casc_tok,
        "avg_cascade_tokens": round(tot_casc_tok / n_safe, 1),
        "total_primary_2048_tokens": tot_p2k_tok,
        "cost_vs_primary_2048": round(tot_casc_tok / max(1, tot_p2k_tok), 4),
        "cost_vs_primary_at_budget": round(tot_casc_tok / max(1, tot_p_tok), 4),
        "vs_primary_6144": _pack_mcnemar(p_vec, c_vec),
        "vs_fallback_6144": _pack_mcnemar(f_vec, c_vec),
        "vs_primary_2048": _pack_mcnemar(p2k_vec, c_vec),
    }


def build_cross_architecture_analysis(
    *,
    suites: list[str],
    suite_items: dict[str, list[dict[str, Any]]],
    adapter_preds_6144: dict[str, list[dict[str, Any]]],
    adapter_name: str,
    budget_6144_trunc: int,
    coda_pp_v1_baselines: dict[str, dict[str, Any]] | None = None,
    base_t1_baselines: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute head-to-head + all 3 cross-architecture zero-oracle cascades + Union Oracles."""
    h2h_coda: dict[str, Any] = {}
    h2h_base: dict[str, Any] = {}
    casc_coda_to_adp: dict[str, Any] = {}
    casc_adp_to_coda: dict[str, Any] = {}
    casc_adp_to_base: dict[str, Any] = {}

    coda_suites: list[str] = []
    base_suites: list[str] = []

    for s in suites:
        adp_rows = adapter_preds_6144[s]
        if coda_pp_v1_baselines and s in coda_pp_v1_baselines:
            coda_suites.append(s)
            coda_rows = coda_pp_v1_baselines[s]["aligned_rows"]
            h2h_coda[s] = compute_head_to_head_vs_baseline(
                suite=s,
                baseline_name="coda_pp_v1@6144",
                baseline_rows=coda_rows,
                adapter_rows=adp_rows,
            )
            casc_coda_to_adp[s] = evaluate_directional_cascade(
                suite=s,
                items=suite_items[s],
                primary_name="coda_pp_v1@6144",
                fallback_name=f"{adapter_name}@6144",
                primary_rows=coda_rows,
                fallback_rows=adp_rows,
                budget_tokens=int(budget_6144_trunc),
                label="coda_pp_v1_to_adapter",
            )
            casc_adp_to_coda[s] = evaluate_directional_cascade(
                suite=s,
                items=suite_items[s],
                primary_name=f"{adapter_name}@6144",
                fallback_name="coda_pp_v1@6144",
                primary_rows=adp_rows,
                fallback_rows=coda_rows,
                budget_tokens=int(budget_6144_trunc),
                label="adapter_to_coda_pp_v1",
            )

        if base_t1_baselines and s in base_t1_baselines:
            base_suites.append(s)
            base_rows = base_t1_baselines[s]["aligned_rows"]
            h2h_base[s] = compute_head_to_head_vs_baseline(
                suite=s,
                baseline_name="base_t1@6144",
                baseline_rows=base_rows,
                adapter_rows=adp_rows,
            )
            casc_adp_to_base[s] = evaluate_directional_cascade(
                suite=s,
                items=suite_items[s],
                primary_name=f"{adapter_name}@6144",
                fallback_name="base_t1@6144",
                primary_rows=adp_rows,
                fallback_rows=base_rows,
                budget_tokens=int(budget_6144_trunc),
                label="adapter_to_base",
            )

    if len(coda_suites) > 1:
        h2h_coda["combined"] = pool_head_to_head_vs_baseline(
            h2h_coda, coda_suites, baseline_name="coda_pp_v1@6144"
        )
        casc_coda_to_adp["combined"] = pool_directional_cascade(
            casc_coda_to_adp, coda_suites, label="coda_pp_v1_to_adapter"
        )
        casc_adp_to_coda["combined"] = pool_directional_cascade(
            casc_adp_to_coda, coda_suites, label="adapter_to_coda_pp_v1"
        )

    if len(base_suites) > 1:
        h2h_base["combined"] = pool_head_to_head_vs_baseline(
            h2h_base, base_suites, baseline_name="base_t1@6144"
        )
        casc_adp_to_base["combined"] = pool_directional_cascade(
            casc_adp_to_base, base_suites, label="adapter_to_base"
        )

    return {
        "head_to_head_vs_coda_pp_v1_6144": h2h_coda if h2h_coda else None,
        "head_to_head_vs_base_t1_6144": h2h_base if h2h_base else None,
        "cascade_coda_pp_v1_to_adapter": casc_coda_to_adp if casc_coda_to_adp else None,
        "cascade_adapter_to_coda_pp_v1": casc_adp_to_coda if casc_adp_to_coda else None,
        "cascade_adapter_to_base": casc_adp_to_base if casc_adp_to_base else None,
    }


# ---------------------------------------------------------------------------
# 6. 0-GPU CPU Tiny-Smoke Model & Synthetic Caches Builder
# ---------------------------------------------------------------------------
def build_tiny_smoke_adapter_model(
    *,
    arch: str = "multi_loop_qwen3",
    topology: str = "nested_cross",
    seed: int = 2026,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build a tiny 6-layer CPU Qwen3 wrapped in `MultiLoopPingPongQwen3` or `PingPongLoopedQwen3`."""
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
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=2048,
        )
    ).eval()

    if arch == "multi_loop_qwen3":
        cfg = MultiLoopConfig(
            topology=topology,
            outer_start=1,
            outer_end=5,
            inner_start=2,
            inner_end=4,
            early_start=1,
            early_end=2,
            late_start=3,
            late_end=5,
            num_passes=3,
            max_passes=5,
            t_max=5,
            entry_rank=4,
            mixer_rank=4,
            rev_mixer_rank=4,
            inner_entry_rank=4,
            inner_mixer_rank=4,
            early_entry_rank=4,
            early_mixer_rank=4,
            early_rev_mixer_rank=4,
            late_mixer_rank=4,
            late_rev_mixer_rank=4,
            cross_bridge_rank=4,
            coda_feedback=True,
            coda_fb_rank=4,
            lora_rank=4,
            inner_lora_rank=4,
            early_lora_rank=4,
            late_lora_rank=4,
            coda_lora_rank=4,
            coda_lora_layers=1,
            grad_checkpoint=False,
        )
        model: Any = MultiLoopPingPongQwen3(base_m, cfg).eval()
    elif arch == "pingpong_looped_qwen3":
        pp_cfg = PingPongConfig(
            core_start=1,
            core_end=5,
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
        topology = "pingpong"
    else:
        raise ValueError(f"Unsupported tiny-smoke arch={arch!r}")

    return model, tok, {"arch": arch, "topology": topology}


def _build_tiny_smoke_2048_jsonl(
    out_dir: str,
    suite: str,
    items: list[dict[str, Any]],
    *,
    stage1_trunc_eff: int = 20,
) -> str:
    """Create a deterministic synthetic `2,048t` JSONL with both finished (`< thr`) & truncated (`>= thr`) items."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"smoke_2048_{suite}_preds.jsonl")
    rows: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        sf = str(it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        gold = str(it.get("gold", "0" if suite == "math_l5" else "A"))
        if idx % 3 == 0:
            resp = f"Direct derivation yields \\boxed{{{gold}}}." if suite == "math_l5" else f"Final Answer: {gold}"
            nt = max(4, stage1_trunc_eff - 6)
        elif idx % 3 == 1:
            # Truncated at Stage 1 (>= stage1_trunc_eff) -> continued in Stage 1 AND Stage 2!
            resp = "Step 1: Let us carefully decompose the constraints and solve for the unknown x ="
            nt = stage1_trunc_eff + 2  # mimics 2048 >= 2046
        else:
            resp = "We estimate \\boxed{999999}." if suite == "math_l5" else "Final Answer: Z"
            nt = max(4, stage1_trunc_eff - 4)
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


def _build_tiny_smoke_6144_baseline_jsonl(
    out_dir: str,
    baseline_name: str,
    suite: str,
    items: list[dict[str, Any]],
    *,
    stage1_trunc_eff: int = 20,
    budget_6144_eff: int = 34,
) -> str:
    """Create deterministic synthetic `6,144t` baseline JSONLs (`coda_pp_v1` / `base_t1`) for smoke cascades."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"smoke_6144_{baseline_name}_{suite}_preds.jsonl")
    rows: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        sf = str(it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        gold = str(it.get("gold", "0" if suite == "math_l5" else "A"))
        if baseline_name == "coda_pp_v1":
            if idx % 3 == 0:
                # Truncated in Coda so `Coda -> ThisAdapter` fallback is exercised!
                resp = "Step 1: Exploring the invariant..."
                nt = budget_6144_eff
            elif idx % 3 == 1:
                # Correct in Coda so `ThisAdapter -> Coda` fallback rescues item 1!
                resp = f"Clean proof yields \\boxed{{{gold}}}." if suite == "math_l5" else f"Final Answer: {gold}"
                nt = stage1_trunc_eff + 4
            else:
                resp = f"Verified result: \\boxed{{{gold}}}." if suite == "math_l5" else f"Final Answer: {gold}"
                nt = max(4, stage1_trunc_eff - 5)
        else:
            if idx % 3 == 1:
                resp = f"Base derivation gives \\boxed{{{gold}}}." if suite == "math_l5" else f"Final Answer: {gold}"
                nt = stage1_trunc_eff + 3
            else:
                resp = "Base guess \\boxed{888888}." if suite == "math_l5" else "Final Answer: Z"
                nt = max(4, stage1_trunc_eff - 3)
        ok, ak = grade_item_v2(it, suite, resp)
        rows.append({
            "id": str(it["id"]),
            "suite": suite,
            "subfamily": sf,
            "arm": baseline_name,
            "correct": bool(ok),
            "ans_key": str(ak),
            "n_tokens": int(nt),
            "tokens_2048": min(int(nt), stage1_trunc_eff + 2),
            "correct_2048": bool(ok) if nt <= stage1_trunc_eff + 2 else False,
            "correct_4096": bool(ok),
            "response": resp,
        })
    _atomic_write_jsonl(path, rows)
    return path


# ---------------------------------------------------------------------------
# 7. Summary Printing & CLI Entry Point
# ---------------------------------------------------------------------------
def _print_cascade_block(title: str, block: dict[str, Any], suites: list[str]) -> None:
    print("\n" + "-" * 106, flush=True)
    print(title, flush=True)
    print("-" * 106, flush=True)
    print(
        f"{'Suite':<14} {'Cascade':>14} {'Primary':>10} {'Fallback':>10} {'Union':>10} "
        f"{'FB':>5} {'vsPrimary (+W/-L, p)':>22} {'Cost/P2k':>9}",
        flush=True,
    )
    for k in list(suites) + (["combined"] if "combined" in block else []):
        e = block.get(k)
        if not e:
            continue
        vp = e["vs_primary_6144"]
        ni = e["n"]
        print(
            f"{k:<14} "
            f"{e['ok']:2d}/{ni:2d} ({100*e['acc']:5.1f}%) "
            f"{e['primary_ok']:2d}/{ni:2d}     "
            f"{e['fallback_ok']:2d}/{ni:2d}     "
            f"{e['union_oracle_ok']:2d}/{ni:2d}     "
            f"{e['n_fallback']:2d}    "
            f"+{vp['wins']:2d}/-{vp['losses']:<2d} (p={vp['p_value']:.5f}) "
            f"{e['cost_vs_primary_2048']:8.2f}x",
            flush=True,
        )


def _print_summary(report: dict[str, Any]) -> None:
    suites = report["suites"]
    print("\n" + "=" * 106, flush=True)
    print(
        f"TRACK I-8: TWO-STAGE DEEP-HORIZON CONTINUATION (2k->4k->6k) | "
        f"arch={report['arch']} ({report['topology']})",
        flush=True,
    )
    print("=" * 106, flush=True)
    print(
        f"{'Suite':<14} {'2048t':>9} {'4096t':>9} {'6144t':>9} "
        f"{'2k->6k (+W/-L, p)':>22} {'Trunc 2->4->6':>14} {'FinP6k':>7} {'Cost/2k':>8} {'OOM':>4}",
        flush=True,
    )
    print("-" * 106, flush=True)
    for key in list(suites) + (["combined"] if "combined" in report["trajectory"] else []):
        r = report["trajectory"].get(key)
        if not r:
            continue
        fp6 = f"{100*r['finished_precision_6144']:5.1f}%" if r["finished_precision_6144"] is not None else "  N/A "
        print(
            f"{key:<14} "
            f"{r['ok_2048']:2d}/{r['n']:2d}    "
            f"{r['ok_4096']:2d}/{r['n']:2d}    "
            f"{r['ok_6144']:2d}/{r['n']:2d}    "
            f"+{r['wins_2048_to_6144']:2d}/-{r['losses_2048_to_6144']:<2d} (p={r['mcnemar_p_2048_to_6144']:.5f}) "
            f"{r['n_truncated_2048']:2d}->{r['n_truncated_4096']:2d}->{r['n_still_truncated_6144']:2d}     "
            f"{fp6:>7} {r['cost_vs_2048']:7.2f}x {r['total_oom_fallbacks']:4d}",
            flush=True,
        )

    ca = report.get("cross_architecture") or {}
    for label, blk_key in (
        ("HEAD-TO-HEAD: ThisAdapter@6144 vs Coda-PP-v1@6144", "head_to_head_vs_coda_pp_v1_6144"),
        ("HEAD-TO-HEAD: ThisAdapter@6144 vs Base@6144", "head_to_head_vs_base_t1_6144"),
    ):
        blk = ca.get(blk_key)
        if not blk:
            continue
        print("\n" + "-" * 106, flush=True)
        print(label, flush=True)
        print("-" * 106, flush=True)
        for key in list(suites) + (["combined"] if "combined" in blk else []):
            e = blk.get(key)
            if not e:
                continue
            print(
                f"  {key:<14} Baseline={e['baseline_ok']:2d}/{e['n']:2d} ({100*e['baseline_acc']:5.1f}%) | "
                f"Adapter={e['adapter_ok']:2d}/{e['n']:2d} ({100*e['adapter_acc']:5.1f}%) | "
                f"delta={e['delta_pp']:+6.2f}pp (+{e['wins']}/-{e['losses']}, p={e['mcnemar_p']:.5f}) | "
                f"Union={e['union_oracle_ok']:2d}/{e['n']:2d} ({100*e['union_oracle_acc']:5.1f}%)",
                flush=True,
            )

    for title, blk_key in (
        ("ZERO-ORACLE CASCADE: Coda-PP-v1@6144 -> ThisAdapter@6144", "cascade_coda_pp_v1_to_adapter"),
        ("ZERO-ORACLE CASCADE: ThisAdapter@6144 -> Coda-PP-v1@6144", "cascade_adapter_to_coda_pp_v1"),
        ("ZERO-ORACLE CASCADE: ThisAdapter@6144 -> Base@6144", "cascade_adapter_to_base"),
    ):
        blk = ca.get(blk_key)
        if blk:
            _print_cascade_block(title, blk, suites)
    print("=" * 106, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track I-8: Generalized Two-Stage Selective Deep-Horizon Continuation (2k -> 4k -> 6k) & Cross-Arch Cascade"
    )
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--loop-adapter", default=DEFAULT_LOOP_ADAPTER)
    ap.add_argument("--preds-math-l5", default=DEFAULT_PREDS_MATH_L5)
    ap.add_argument("--preds-mmlu-pro-stem", default=DEFAULT_PREDS_MMLU_PRO_STEM)
    ap.add_argument("--suites", default="math_l5,mmlu_pro_stem")
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--spec-k", type=int, default=6)
    ap.add_argument("--stage1-extra", type=int, default=2048)
    ap.add_argument("--stage2-extra", type=int, default=2048)
    ap.add_argument("--stage1-trunc-threshold", type=int, default=2046)
    ap.add_argument("--stage2-trunc-threshold", type=int, default=None)
    ap.add_argument(
        "--use-cudagraph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDAGraph acceleration on CUDA (auto-falls back to LoopedDynamicCache on OOM)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume atomically from per-stage .ckpt.jsonl files")
    ap.add_argument("--baseline-coda-math-l5", default=DEFAULT_BASELINE_6144_PATHS["coda_pp_v1"]["math_l5"])
    ap.add_argument("--baseline-coda-mmlu-pro-stem", default=DEFAULT_BASELINE_6144_PATHS["coda_pp_v1"]["mmlu_pro_stem"])
    ap.add_argument("--baseline-base-math-l5", default=DEFAULT_BASELINE_6144_PATHS["base_t1"]["math_l5"])
    ap.add_argument("--baseline-base-mmlu-pro-stem", default=DEFAULT_BASELINE_6144_PATHS["base_t1"]["mmlu_pro_stem"])
    ap.add_argument("--no-baselines", action="store_true", help="Skip loading optional Track I-5 6,144t baselines")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 0-GPU CPU end-to-end verification (< 15s)")
    ap.add_argument(
        "--tiny-smoke-arch",
        default="multi_loop_qwen3",
        choices=SUPPORTED_ARCHES,
        help="Architecture to use in --tiny-smoke (default: multi_loop_qwen3 / nested_cross)",
    )
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_abs = os.path.abspath(args.out)
    out_base = os.path.splitext(out_abs)[0]
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    suites = [s.strip() for s in str(args.suites).split(",") if s.strip()]
    if not suites:
        raise ValueError("No suites specified in --suites")

    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    for s in suites:
        if s not in by_suite:
            raise ValueError(f"Unknown Lockbox V2 suite '{s}'. Available: {sorted(by_suite.keys())}")

    preds_2048_paths: dict[str, str] = {
        "math_l5": args.preds_math_l5,
        "mmlu_pro_stem": args.preds_mmlu_pro_stem,
    }
    coda_bl_paths: dict[str, str] = {
        "math_l5": args.baseline_coda_math_l5,
        "mmlu_pro_stem": args.baseline_coda_mmlu_pro_stem,
    }
    base_bl_paths: dict[str, str] = {
        "math_l5": args.baseline_base_math_l5,
        "mmlu_pro_stem": args.baseline_base_mmlu_pro_stem,
    }

    model: Any = None
    tok: Any = None
    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok, arch_info = build_tiny_smoke_adapter_model(
            arch=args.tiny_smoke_arch, topology="nested_cross", seed=int(args.seed)
        )
        n_test_eff = min(int(args.n_test), 3)
        s1_trunc_eff = min(int(args.stage1_trunc_threshold), 20)
        s1_extra_eff = min(int(args.stage1_extra), 6)
        s2_trunc_eff = s1_trunc_eff + s1_extra_eff
        s2_extra_eff = min(int(args.stage2_extra), 6)
        budget_6144_eff = s2_trunc_eff + s2_extra_eff
        spec_k_eff = min(int(args.spec_k), 4)
        use_cg_eff = False
        adapter_name = f"tiny_smoke_{arch_info['topology']}"

        smoke_dir = out_base + "_smoke_caches"
        suite_items = {s: list(by_suite[s])[:n_test_eff] for s in suites}
        for s in suites:
            preds_2048_paths[s] = _build_tiny_smoke_2048_jsonl(
                smoke_dir, s, suite_items[s], stage1_trunc_eff=s1_trunc_eff
            )
            coda_bl_paths[s] = _build_tiny_smoke_6144_baseline_jsonl(
                smoke_dir, "coda_pp_v1", s, suite_items[s],
                stage1_trunc_eff=s1_trunc_eff, budget_6144_eff=budget_6144_eff,
            )
            base_bl_paths[s] = _build_tiny_smoke_6144_baseline_jsonl(
                smoke_dir, "base_t1", s, suite_items[s],
                stage1_trunc_eff=s1_trunc_eff, budget_6144_eff=budget_6144_eff,
            )
    else:
        arch_info = detect_adapter_arch(args.loop_adapter)
        n_test_eff = int(args.n_test)
        s1_trunc_eff = int(args.stage1_trunc_threshold)
        s1_extra_eff = int(args.stage1_extra)
        s2_trunc_eff = (
            int(args.stage2_trunc_threshold)
            if args.stage2_trunc_threshold is not None
            else int(s1_trunc_eff + s1_extra_eff)
        )
        s2_extra_eff = int(args.stage2_extra)
        budget_6144_eff = int(s2_trunc_eff + s2_extra_eff)
        spec_k_eff = int(args.spec_k)
        use_cg_eff = bool(args.use_cudagraph)
        adapter_name = os.path.basename(os.path.dirname(os.path.normpath(args.loop_adapter))) or arch_info["topology"]
        suite_items = {s: list(by_suite[s])[: min(n_test_eff, len(by_suite[s]))] for s in suites}

    arch = str(arch_info["arch"])
    topology = str(arch_info["topology"])

    # 1. Verify ALL cached 2,048t predictions BEFORE loading any GPU model!
    cached_2048_by_suite: dict[str, dict[str, Any]] = {}
    total_trunc_2048 = 0
    for s in suites:
        cp = preds_2048_paths.get(s, "")
        if not cp:
            raise ValueError(f"No cached 2,048t predictions path provided for suite='{s}'")
        cbl = load_and_verify_cached_2048_baseline(
            cp,
            suite_items[s],
            suite=s,
            trunc_threshold=s1_trunc_eff,
            verify_regrade=True,
        )
        cached_2048_by_suite[s] = cbl
        total_trunc_2048 += int(cbl["n_truncated"])

    # 2. Optionally load & verify Track I-5 6,144t baselines BEFORE loading GPU model
    coda_bl_by_suite: dict[str, dict[str, Any]] = {}
    base_bl_by_suite: dict[str, dict[str, Any]] = {}
    if not args.no_baselines:
        for s in suites:
            cp_c = coda_bl_paths.get(s, "")
            if cp_c and os.path.exists(cp_c):
                coda_bl_by_suite[s] = load_and_verify_cached_6144_baseline(
                    cp_c, suite_items[s], suite=s, trunc_threshold=budget_6144_eff, verify_regrade=True
                )
            cp_b = base_bl_paths.get(s, "")
            if cp_b and os.path.exists(cp_b):
                base_bl_by_suite[s] = load_and_verify_cached_6144_baseline(
                    cp_b, suite_items[s], suite=s, trunc_threshold=budget_6144_eff, verify_regrade=True
                )

    report: dict[str, Any] = {
        "experiment": "Track_I8_Deep_Horizon_Adapter_6144",
        "tiny_smoke": bool(args.tiny_smoke),
        "base_model": "tiny_smoke_6L" if args.tiny_smoke else args.base_model,
        "loop_adapter": f"tiny_smoke_{arch}" if args.tiny_smoke else args.loop_adapter,
        "adapter_name": adapter_name,
        "arch": arch,
        "topology": topology,
        "suites": suites,
        "n_test_per_suite": {s: len(its) for s, its in suite_items.items()},
        "num_passes": int(args.num_passes),
        "omega": float(args.omega),
        "spec_k": spec_k_eff,
        "stage1_trunc_threshold": s1_trunc_eff,
        "stage1_extra": s1_extra_eff,
        "stage2_trunc_threshold": s2_trunc_eff,
        "stage2_extra": s2_extra_eff,
        "budget_6144_trunc": budget_6144_eff,
        "use_cudagraph": use_cg_eff,
        "total_truncated_items_at_2048": int(total_trunc_2048),
        "total_truncated_items_at_4096": 0,
        "total_still_truncated_at_6144": 0,
        "trajectory": {},
        "cross_architecture": None,
    }

    def _flush() -> None:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        _atomic_write_json(out_abs, report)

    if not args.tiny_smoke:
        print(f"[load] Loading base model: {args.base_model}", flush=True)
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=False, load_in_4bit=True)
        print(
            f"[load] Auto-wrapping adapter ({arch} / {topology}): {args.loop_adapter}",
            flush=True,
        )
        model, _ = load_looped_adapter_auto(
            base_m,
            args.loop_adapter,
            num_passes=int(args.num_passes),
            omega=float(args.omega),
        )

    adapter_preds_6144: dict[str, list[dict[str, Any]]] = {}
    tot_trunc_4096 = 0
    tot_trunc_6144 = 0

    for s in suites:
        cbl = cached_2048_by_suite[s]
        print(
            f"\n=== [SUITE={s} | arch={arch}/{topology}] Cached 2,048t: {cbl['ok']}/{cbl['n']} "
            f"({cbl['acc']*100:.1f}%) | truncated(>={s1_trunc_eff})={cbl['n_truncated']} "
            f"(wrong={cbl['n_trunc_wrong']}, ok={cbl['n_trunc_ok']}) | "
            f"finished={cbl['n_finished']} (prec={cbl['finished_precision']}) | "
            f"regrade_mismatches={cbl['regrade_mismatches']} ===",
            flush=True,
        )

        s1_ckpt = f"{out_base}_{s}_4096.ckpt.jsonl"
        s1_preds_p = f"{out_base}_{s}_4096_preds.jsonl"
        s1_recs, _s1_rows, s1_meta = run_stage1_2048_to_4096_suite(
            model,
            tok,
            arch=arch,
            topology=topology,
            suite=s,
            items=suite_items[s],
            cached_2048=cbl,
            stage1_trunc_threshold=s1_trunc_eff,
            stage1_extra=s1_extra_eff,
            num_passes=int(args.num_passes),
            omega=float(args.omega),
            spec_k=spec_k_eff,
            use_cudagraph=use_cg_eff,
            ckpt_jsonl=s1_ckpt,
            preds_4096_jsonl=s1_preds_p,
            resume=bool(args.resume),
        )

        n_s2_todo = sum(1 for r in s1_recs if is_stage2_truncated(r, stage2_trunc_threshold=s2_trunc_eff))
        print(
            f"  [STAGE 1 -> STAGE 2 {s}] Still truncated (>={s2_trunc_eff}): {n_s2_todo}/{len(s1_recs)} "
            f"(skipping {len(s1_recs) - n_s2_todo} finished items at zero GPU cost!)",
            flush=True,
        )

        s2_ckpt = f"{out_base}_{s}_6144.ckpt.jsonl"
        s2_preds_p = f"{out_base}_{s}_6144_preds.jsonl"
        s2_recs, s2_rows, s2_meta = run_stage2_4096_to_6144_suite(
            model,
            tok,
            arch=arch,
            topology=topology,
            suite=s,
            items=suite_items[s],
            stage1_records=s1_recs,
            stage2_trunc_threshold=s2_trunc_eff,
            stage2_extra=s2_extra_eff,
            num_passes=int(args.num_passes),
            omega=float(args.omega),
            spec_k=spec_k_eff,
            use_cudagraph=use_cg_eff,
            ckpt_jsonl=s2_ckpt,
            preds_6144_jsonl=s2_preds_p,
            resume=bool(args.resume),
        )

        traj = compute_two_stage_suite_trajectory(
            suite=s,
            arch=arch,
            topology=topology,
            items=suite_items[s],
            stage1_records=s1_recs,
            stage2_records=s2_recs,
            stage1_trunc_threshold=s1_trunc_eff,
            stage1_extra=s1_extra_eff,
            stage2_trunc_threshold=s2_trunc_eff,
            stage2_extra=s2_extra_eff,
            regrade_mismatches_2048=int(cbl["regrade_mismatches"]),
            stage1_meta=s1_meta,
            stage2_meta=s2_meta,
            cache_2048_path=str(cbl["cache_path"]),
        )
        report["trajectory"][s] = traj
        adapter_preds_6144[s] = s2_rows
        tot_trunc_4096 += int(traj["n_truncated_4096"])
        tot_trunc_6144 += int(traj["n_still_truncated_6144"])
        report["total_truncated_items_at_4096"] = int(tot_trunc_4096)
        report["total_still_truncated_at_6144"] = int(tot_trunc_6144)
        _flush()
        print(
            f"  [DONE {s}] 2k={traj['ok_2048']}/{traj['n']} -> 4k={traj['ok_4096']}/{traj['n']} -> "
            f"6k={traj['ok_6144']}/{traj['n']} ({traj['acc_6144']*100:.1f}%) | "
            f"2k->6k: +{traj['wins_2048_to_6144']}/-{traj['losses_2048_to_6144']} "
            f"(p={traj['mcnemar_p_2048_to_6144']:.5f}) | "
            f"trunc={traj['n_truncated_2048']}->{traj['n_truncated_4096']}->{traj['n_still_truncated_6144']} | "
            f"cost/2k={traj['cost_vs_2048']:.2f}x | peak_vram={traj['peak_vram_mb']:.0f} MB "
            f"(max_post_gc={traj['max_post_gc_vram_mb']:.0f} MB, oom_fb={traj['total_oom_fallbacks']})",
            flush=True,
        )

    if len(suites) > 1:
        report["trajectory"]["combined"] = pool_two_stage_trajectories(report["trajectory"], suites)

    if coda_bl_by_suite or base_bl_by_suite:
        report["cross_architecture"] = build_cross_architecture_analysis(
            suites=suites,
            suite_items=suite_items,
            adapter_preds_6144=adapter_preds_6144,
            adapter_name=adapter_name,
            budget_6144_trunc=budget_6144_eff,
            coda_pp_v1_baselines=coda_bl_by_suite or None,
            base_t1_baselines=base_bl_by_suite or None,
        )

    _flush()
    _print_summary(report)
    print(f"\n[Track I-8] Saved report -> {out_abs}", flush=True)


if __name__ == "__main__":
    main()
