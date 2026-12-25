"""Track I-1: Recursive Bootstrapped Self-Improvement (`Verified-Compiled T=1` + `Coda-PP-v1 T=3` PingPong).

Scientifically tests the recursive self-improvement loop on Sealed Lockbox V2 (`math_l5` & `mmlu_pro_stem`):
  1. **Step 1 — Verified Pivot Compilation into Active BF16 `LivingPlasticOverlay` (~5 min GPU):**
     - Reuses `filter_verified_traces`, `extract_t1_disagreement_pivots`, and `compile_pivots_into_overlay`
       from `eval_verified_skill_compilation.py` on the cached disjoint `authentic_math` `T=3` harvest
       (zero overlap with Sealed Lockbox V2, audited via `assert_zero_overlap`).
     - Supports `--keep-bf16` (default True: keeps compiled plastic weights in full 16-bit BF16 precision,
       only ~5.18 MB for `r=8`, avoiding INT8 quantization loss) or `--no-keep-bf16` (INT8 roundtrip),
       plus configurable `--rank` (default `8`, e.g. `16`) and `--save-overlay` / `--load-overlay`.
     - Optional `--extra-harvest-n` scale-up mode: harvests additional disjoint `authentic_math` problems
       (skipping the first 50 already cached) via fast lossless `generate_self_speculative` (`T=1 -> T=3`)
       to scale the outcome-verified training pool from `13` -> `40+` problems!
  2. **Step 2 — Recursive Boost Test on Sealed Lockbox V2 `math_l5` (`n=50 @ 2,048t`):**
     - Activates the verified-compiled plastic overlay (`overlay.set_active(True)`) AND runs
       `Coda-PP-v1` `T=3` (`omega=0.15`) ON TOP OF IT via lossless shared-stem `generate_self_speculative`
       (`T=1 -> T=3`, `spec_k=6`, `~35-40 tok/s`, bit-exact greedy `T=3` with plastic weights active!).
     - Compares head-to-head against the cached `Coda-PP-v1 T=3` champion baseline (`31/50 = 62.0%`)
       with strict 50/50 ID-order verification, incremental `.ckpt.jsonl` checkpointing after every item,
       exact two-sided McNemar p-value (`+wins / -losses`), truncation rate, mean length, acceptance rate,
       and anchor KL.
  3. **Step 3 — Cross-Domain Generalization & Zero-Regression Check on `mmlu_pro_stem` (`n=50 @ 2,048t`):**
     - Evaluates the EXACT same math-compiled `LivingPlasticOverlay` + `T=3` PingPong on sealed
       `mmlu_pro_stem` against the cached `Coda-PP-v1 T=3` baseline (`29/50 = 58.0%`) to verify
       zero cross-domain forgetting (or positive STEM transfer).

Usage:
  # 0-GPU CPU smoke verification (< 15s):
  CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_recursive_bootstrap_t3.py \
      --tiny-smoke --out /tmp/recursive_boot_smoke.json

  # Full RTX 4070 8 GB evaluation (BF16 r=8 overlay + T=3 self-speculative on math_l5 & mmlu_pro_stem):
  /home/rdcdt/vllm-venv/bin/python -u eval_recursive_bootstrap_t3.py \
      --suites math_l5,mmlu_pro_stem --n-test 50 --max-new-tokens 2048 \
      --rank 8 --keep-bf16 --use-self-spec \
      --save-overlay results/intelligence/verified_plastic_r8_bf16 \
      --out results/intelligence/recursive_bootstrap_t3_n50.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import safetensors.torch as st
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
    ANCHOR_PROBES,
    DEFAULT_TRAIN_CACHE,
    _build_anchor_prompt_ids,
    _detach_plastic_overlay,
    _ensure_t1_loop_disabled,
    _eos_and_pad,
    _get_device,
    _peak_vram_mb,
    build_tiny_smoke_model_and_cache,
    compile_pivots_into_overlay,
    extract_t1_disagreement_pivots,
    filter_verified_traces,
    mcnemar_exact_two_sided,
)
from eval_world_model_copilot_math import (
    assert_zero_overlap,
    load_disjoint_authentic_math_train,
    normalize_question_text,
)
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay
from looped_qwen3 import load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


DEFAULT_OUT_JSON = os.path.join("results", "intelligence", "recursive_bootstrap_t3_n50.json")
DEFAULT_CACHED_T3_BASELINES: dict[str, str] = {
    "math_l5": os.path.join(
        "results", "lockbox_v2_n50", "coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_math_l5_preds.jsonl"
    ),
    "mmlu_pro_stem": os.path.join(
        "results", "lockbox_v2_n50", "coda_pp_rlvr_v1_marlin_t3_w015_2048_n50_mmlu_pro_stem_preds.jsonl"
    ),
}


# ---------------------------------------------------------------------------
# 1. Cached T=3 Baseline Loader with Strict ID-Order Verification
# ---------------------------------------------------------------------------
def load_and_verify_cached_t3_baseline(
    jsonl_path: str,
    test_items: list[dict[str, Any]],
    *,
    suite: str,
    max_new_tokens: int = 2048,
) -> dict[str, Any]:
    """Load cached BEFORE `T=3` predictions JSONL and strictly verify exact item-ID & order alignment."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Cached BEFORE T=3 baseline not found for {suite}: {jsonl_path}")

    rows: list[dict[str, Any]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))

    by_id: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rows):
        rid = str(r.get("id", ""))
        if not rid:
            raise ValueError(f"Cached T=3 row {idx} missing 'id' in {jsonl_path}")
        if rid in by_id:
            raise ValueError(f"Duplicate item id '{rid}' in cached T=3 baseline: {jsonl_path}")
        suite_val = r.get("suite")
        if suite_val is not None and str(suite_val) != str(suite):
            raise ValueError(
                f"Cached T=3 row '{rid}' has suite='{suite_val}', expected '{suite}' in {jsonl_path}"
            )
        by_id[rid] = r

    expected_ids = [str(it["id"]) for it in test_items]
    missing = [eid for eid in expected_ids if eid not in by_id]
    if missing:
        raise ValueError(
            f"Cached T=3 baseline ({jsonl_path}) missing {len(missing)}/{len(expected_ids)} "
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

    correct_vec: list[int] = []
    tok_lens: list[int] = []
    by_sf: dict[str, list[int]] = {}
    per_item: list[dict[str, Any]] = []
    trunc_n = 0

    for it, r in zip(test_items, aligned_rows):
        ok = bool(r.get("correct", False))
        nt = int(r.get("n_tokens", 0))
        sf = str(r.get("subfamily") or it.get("subfamily") or it.get("meta", {}).get("domain") or suite)
        correct_vec.append(1 if ok else 0)
        tok_lens.append(nt)
        trunc_n += int(nt >= int(max_new_tokens) - 2)
        if sf not in by_sf:
            by_sf[sf] = [0, 0]
        by_sf[sf][0] += 1
        by_sf[sf][1] += int(ok)
        per_item.append({
            "id": str(r["id"]),
            "subfamily": sf,
            "correct": ok,
            "ans_key": str(r.get("ans_key", "")),
            "n_tokens": nt,
        })

    n = max(1, len(aligned_rows))
    n_ok = int(sum(correct_vec))
    return {
        "suite": str(suite),
        "n": len(aligned_rows),
        "ok": n_ok,
        "acc": round(n_ok / n, 4),
        "avg_tokens": round(sum(tok_lens) / n, 1),
        "trunc_count": int(trunc_n),
        "trunc_rate": round(trunc_n / n, 4),
        "by_subfamily": {
            k: {"n": v[0], "ok": v[1], "acc": round(v[1] / max(1, v[0]), 4)}
            for k, v in sorted(by_sf.items())
        },
        "reused_cache": True,
        "cache_path": jsonl_path,
        "exact_prefix_order_match": bool(order_exact_prefix),
        "exact_full_order_match": bool(order_exact_full),
        "correct_vec": correct_vec,
        "per_item": per_item,
    }


# ---------------------------------------------------------------------------
# 2. BF16 Overlay Persistence & Verified Pivot Compilation
# ---------------------------------------------------------------------------
@torch.no_grad()
def save_bf16_overlay(overlay: LivingPlasticOverlay, out_dir: str) -> dict[str, Any]:
    """Save active `LivingPlasticOverlay` weights in exact BF16 (`~5.18 MB` for `r=8`, zero INT8 loss)."""
    os.makedirs(out_dir, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    bf16_bytes = 0
    for name, mod in overlay.plastic_modules.items():
        for suffix, param in (("a", mod.plastic_a), ("b", mod.plastic_b)):
            w_bf16 = param.detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"{name}.{suffix}"] = w_bf16
            bf16_bytes += int(w_bf16.numel() * 2)

    st_path = os.path.join(out_dir, "living_plastic_bf16.safetensors")
    st.save_file(tensors, st_path)
    meta = {
        "format": "living_plastic_bf16_v1",
        "config": overlay.cfg.to_dict(),
        "param_count": overlay.param_count(),
        "bf16_bytes": bf16_bytes,
        "bf16_mb": round(bf16_bytes / 1e6, 4),
        "delta_norm": round(overlay.total_delta_norm(), 5),
    }
    with open(os.path.join(out_dir, "living_plastic_config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


@torch.no_grad()
def load_saved_overlay(
    model: Any,
    tok: Any,
    overlay_dir: str,
) -> tuple[LivingPlasticOverlay, dict[str, Any]]:
    """Attach a `LivingPlasticOverlay` from a saved BF16 or INT8 directory and verify anchor KL."""
    cfg_p = os.path.join(overlay_dir, "living_plastic_config.json")
    if not os.path.exists(cfg_p):
        raise FileNotFoundError(f"Overlay config not found: {cfg_p}")
    meta = json.load(open(cfg_p, encoding="utf-8"))
    pcfg = LivingPlasticConfig.from_dict(meta["config"])

    for p in model.parameters():
        p.requires_grad_(False)
    _ensure_t1_loop_disabled(model)

    overlay = LivingPlasticOverlay(model, cfg=pcfg)
    anchor_ids = [_build_anchor_prompt_ids(tok, q) for q in ANCHOR_PROBES]
    n_anchors = overlay.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)
    kl_before = round(overlay.measure_anchor_kl(), 6)

    bf16_p = os.path.join(overlay_dir, "living_plastic_bf16.safetensors")
    int8_p = os.path.join(overlay_dir, "living_plastic_int8.safetensors")
    if os.path.exists(bf16_p):
        loaded = st.load_file(bf16_p, device="cpu")
        for name, mod in overlay.plastic_modules.items():
            for suffix, param in (("a", mod.plastic_a), ("b", mod.plastic_b)):
                w = loaded[f"{name}.{suffix}"].to(device=param.device, dtype=param.dtype)
                param.copy_(w)
        precision_mode = "bf16"
        size_bytes = int(meta.get("bf16_bytes", overlay.param_count() * 2))
    elif os.path.exists(int8_p):
        overlay.load_int8_archive(overlay_dir)
        precision_mode = "int8"
        size_bytes = int(meta.get("int8_archive_bytes", os.path.getsize(int8_p)))
    else:
        raise FileNotFoundError(f"No BF16 or INT8 safetensors found in {overlay_dir}")

    kl_after = round(overlay.measure_anchor_kl(), 6)
    summary = {
        "loaded_from": overlay_dir,
        "precision": precision_mode,
        "config": pcfg.to_dict(),
        "n_anchor_probes": int(n_anchors),
        "kl_before": kl_before,
        "kl_after": kl_after,
        "max_kl_anchor": float(pcfg.max_kl_anchor),
        "within_safe_kl": bool(kl_after <= float(pcfg.max_kl_anchor)),
        "param_count": overlay.param_count(),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1e6, 4),
        "delta_norm": round(overlay.total_delta_norm(), 5),
    }
    return overlay, summary


def compile_verified_plastic_overlay(
    model: Any,
    tok: Any,
    harvested_traces: list[dict[str, Any]],
    *,
    tiny_smoke: bool,
    rank: int = 8,
    keep_bf16: bool = True,
    layer_start: int | None = None,
    layer_end: int | None = None,
    max_compile_len: int = 512,
    max_pivots_per_trace: int = 48,
    steps: int = 3,
    lr: float = 2e-4,
    beta_kl: float = 2.0,
    max_kl_anchor: float = 0.035,
    svd_energy: float = 0.98,
    save_overlay_dir: str | None = None,
) -> tuple[LivingPlasticOverlay, dict[str, Any]]:
    """Compile verified `T=3` pivots into `LivingPlasticOverlay` (BF16 full precision or INT8 roundtrip).

    Delegates directly to `eval_verified_skill_compilation.compile_pivots_into_overlay` when using
    standard INT8 roundtrip at the default rank & layer span (`r=8` full / `r=4` tiny-smoke), and runs the exact
    same KL-guarded pivot compilation + QR-SVD sleep compaction while keeping exact BF16 precision
    (no INT8 quantization loss!) when `keep_bf16=True` or using a custom `--rank` or `--layer-start/--layer-end`.
    """
    default_rank = 4 if tiny_smoke else 8
    eff_rank = int(rank) if not tiny_smoke else min(int(rank), 4)
    has_custom_layers = (layer_start is not None) or (layer_end is not None)

    if (not keep_bf16) and (eff_rank == default_rank) and (not has_custom_layers):
        overlay, comp = compile_pivots_into_overlay(
            model,
            tok,
            harvested_traces,
            tiny_smoke=tiny_smoke,
            max_compile_len=max_compile_len,
            max_pivots_per_trace=max_pivots_per_trace,
            steps=steps,
            lr=lr,
            beta_kl=beta_kl,
            max_kl_anchor=max_kl_anchor,
            svd_energy=svd_energy,
            save_archive_dir=save_overlay_dir,
        )
        comp = dict(comp)
        comp["precision"] = "int8"
        comp["kl_after"] = comp["kl_after_int8"]
        comp["size_bytes"] = int(comp["archive_bytes"])
        comp["size_mb"] = float(comp["archive_mb"])
        comp["param_count"] = overlay.param_count()
        return overlay, comp

    t0 = time.perf_counter()
    for p in model.parameters():
        p.requires_grad_(False)
    _ensure_t1_loop_disabled(model)

    is_looped = hasattr(model, "qwen_model")
    n_layers = len(model.qwen_model.layers) if is_looped else len(model.model.layers)
    if tiny_smoke:
        eff_layer_start = 1 if layer_start is None else max(0, min(int(layer_start), n_layers - 1))
        eff_layer_end = min(n_layers, 3) if layer_end is None else max(eff_layer_start + 1, min(int(layer_end), n_layers))
    else:
        eff_layer_start = 12 if layer_start is None else max(0, min(int(layer_start), n_layers - 1))
        eff_layer_end = min(n_layers, 28) if layer_end is None else max(eff_layer_start + 1, min(int(layer_end), n_layers))
    layer_start = eff_layer_start
    layer_end = eff_layer_end
    alpha = float(2 * eff_rank)

    pcfg = LivingPlasticConfig(
        rank=eff_rank,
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
    n_accepted = 0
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
            n_accepted += 1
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

    # Exact O(r^2) QR-SVD sleep compaction
    svd_log = overlay.compact_all_svd(energy_threshold=float(svd_energy))

    if keep_bf16:
        # Snap to exact BF16 values while keeping FP32 storage required by LivingPlasticLinear.forward!
        with torch.no_grad():
            for mod in overlay.plastic_modules.values():
                mod.plastic_a.copy_(mod.plastic_a.to(torch.bfloat16).to(mod.plastic_a.dtype))
                mod.plastic_b.copy_(mod.plastic_b.to(torch.bfloat16).to(mod.plastic_b.dtype))
        if save_overlay_dir:
            saved_meta = save_bf16_overlay(overlay, save_overlay_dir)
            size_bytes = int(saved_meta["bf16_bytes"])
        else:
            size_bytes = int(overlay.param_count() * 2)
        precision_mode = "bf16"
    else:
        import tempfile

        if save_overlay_dir:
            arch_meta = overlay.save_int8_archive(save_overlay_dir)
            overlay.reset_plastic_weights()
            overlay.load_int8_archive(save_overlay_dir)
        else:
            with tempfile.TemporaryDirectory() as td:
                arch_meta = overlay.save_int8_archive(td)
                overlay.reset_plastic_weights()
                overlay.load_int8_archive(td)
        size_bytes = int(arch_meta["int8_archive_bytes"])
        precision_mode = "int8"

    kl_after = round(overlay.measure_anchor_kl(), 6)
    size_mb = round(size_bytes / 1e6, 4)

    summary = {
        "precision": precision_mode,
        "config": pcfg.to_dict(),
        "n_anchor_probes": int(n_anchors),
        "max_compile_len": int(max_compile_len),
        "max_pivots_per_trace": int(max_pivots_per_trace),
        "steps_per_trace": int(steps),
        "lr": float(lr),
        "n_traces_attempted": len(compile_logs),
        "n_traces_accepted": int(n_accepted),
        "n_rollbacks": int(n_rollbacks),
        "total_pivots_compiled": int(total_pivots_compiled),
        "kl_before": kl_before,
        "kl_after": kl_after,
        "max_kl_anchor": float(max_kl_anchor),
        "within_safe_kl": bool(kl_after <= float(max_kl_anchor)),
        "svd_rank_before": svd_log["mean_rank_before"],
        "svd_rank_after": svd_log["mean_rank_after"],
        "svd_energy_retained": svd_log["mean_energy_retained"],
        "svd_wall_ms": svd_log["wall_ms"],
        "param_count": overlay.param_count(),
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "delta_norm": round(overlay.total_delta_norm(), 5),
        "saved_overlay_dir": save_overlay_dir,
        "peak_vram_mb": _peak_vram_mb(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "trace_logs": compile_logs,
    }
    return overlay, summary


# ---------------------------------------------------------------------------
# 3. Optional Scale-Up Mode: Fast Self-Speculative Harvesting of Extra Disjoint Math
# ---------------------------------------------------------------------------
@torch.no_grad()
def harvest_extra_disjoint_verified_traces(
    model: Any,
    tok: Any,
    existing_cache_items: list[dict[str, Any]],
    all_lockbox_math: list[dict[str, Any]],
    *,
    extra_n: int,
    max_new_tokens: int = 1280,
    num_passes: int = 3,
    spec_k: int = 6,
    omega: float = 0.15,
    use_cudagraph: bool = True,
    seed: int = 2026,
    ckpt_jsonl: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Harvest extra disjoint `authentic_math` `T=3` traces (skipping the first 50 already cached)."""
    t0 = time.perf_counter()
    dev = _get_device(model)
    eos_ids, _ = _eos_and_pad(tok)
    use_cg = bool(use_cudagraph and dev.type == "cuda")

    skip_base = max(50, len(existing_cache_items))
    existing_ids = {str(it.get("id", "")) for it in existing_cache_items}
    existing_norms = {normalize_question_text(str(it.get("question", ""))) for it in existing_cache_items}

    # Deterministically fetch a pool larger than skip_base + extra_n, then skip all already-cached items
    pool, _ = load_disjoint_authentic_math_train(
        n_train=skip_base + int(extra_n) + 25,
        lockbox_check_items=all_lockbox_math,
        seed=int(seed),
    )
    extra_items: list[dict[str, Any]] = []
    for it in pool[skip_base:]:
        rid = str(it["id"])
        nq = normalize_question_text(str(it["question"]))
        if rid in existing_ids or nq in existing_norms:
            continue
        extra_items.append(it)
        if len(extra_items) >= int(extra_n):
            break

    if len(extra_items) < int(extra_n):
        raise RuntimeError(f"Only found {len(extra_items)} extra disjoint math items, requested {extra_n}")

    audit = assert_zero_overlap(extra_items, all_lockbox_math)

    # Optional resume from existing harvest checkpoint
    cached_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_jsonl and os.path.exists(ckpt_jsonl):
        with open(ckpt_jsonl, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    if rec.get("id"):
                        cached_by_id[str(rec["id"])] = rec

    verified_traces: list[dict[str, Any]] = []
    n_correct = 0
    tot_gen = 0
    tot_drafted = 0
    tot_accepted = 0

    for idx, it in enumerate(extra_items):
        rid = str(it["id"])
        if rid in cached_by_id:
            rec = cached_by_id[rid]
            is_ok = bool(rec["correct"])
            n_toks = int(rec["n_tokens"])
            text = str(rec["response"])
            ak = str(rec.get("ans_key", ""))
            acc_r = float(rec.get("acceptance_rate", 0.0))
            tps = float(rec.get("tok_per_s", 0.0))
        else:
            p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
            inp = torch.tensor([tok.encode(p_str, add_special_tokens=False)], dtype=torch.long, device=dev)
            L0 = int(inp.shape[1])
            res = generate_self_speculative(
                model,
                inp,
                max_new_tokens=int(max_new_tokens),
                num_passes=int(num_passes),
                spec_k=int(spec_k),
                loop_cd_omega=float(omega),
                eos_token_id=eos_ids,
                use_cudagraph=use_cg,
            )
            gen_ids = res["sequences"][0, L0:]
            text = tok.decode(gen_ids, skip_special_tokens=True).strip()
            is_ok, ak = grade_item_v2(it, "math_l5", text)
            n_toks = int(res["n_generated"])
            acc_r = float(res["acceptance_rate"])
            tps = float(res["tok_per_s"])
            tot_gen += n_toks
            tot_drafted += int(res["n_drafted"])
            tot_accepted += int(res["n_accepted_draft"])

            if ckpt_jsonl:
                os.makedirs(os.path.dirname(os.path.abspath(ckpt_jsonl)), exist_ok=True)
                with open(ckpt_jsonl, "a", encoding="utf-8") as cf:
                    cf.write(
                        json.dumps(
                            {
                                "id": rid,
                                "correct": bool(is_ok),
                                "ans_key": str(ak),
                                "n_tokens": n_toks,
                                "acceptance_rate": round(acc_r, 4),
                                "tok_per_s": round(tps, 2),
                                "response": text,
                                "question": it["question"],
                                "gold": it["gold"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            del inp, res
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()

        if is_ok and text:
            n_correct += 1
            verified_traces.append({
                "id": rid,
                "item_idx": skip_base + idx,
                "sample_idx": 0,
                "correct": True,
                "ans_key": ak,
                "n_tokens_cached": n_toks,
                "response": text,
                "item": {
                    "id": rid,
                    "suite": "math_l5",
                    "category": "math_bench",
                    "question": str(it["question"]),
                    "gold": str(it.get("gold", "")),
                },
            })

        print(
            f"  [EXTRA-HARVEST {idx + 1:2d}/{len(extra_items)}] id={rid} ok={is_ok} "
            f"tok={n_toks:4d} accept={acc_r * 100:5.1f}% {tps:5.1f} tok/s | "
            f"verified_so_far={n_correct} | peak_vram={_peak_vram_mb():.0f} MB",
            flush=True,
        )

    wall_s = max(1e-6, time.perf_counter() - t0)
    stats = {
        "n_extra_attempted": len(extra_items),
        "n_extra_verified": n_correct,
        "verified_rate": round(n_correct / max(1, len(extra_items)), 4),
        "micro_acceptance_rate": round(tot_accepted / max(1, tot_drafted), 4) if tot_drafted > 0 else None,
        "total_tokens_generated": int(tot_gen),
        "agg_tok_per_s": round(tot_gen / wall_s, 2) if tot_gen > 0 else None,
        "zero_leakage_audit": audit,
        "wall_s": round(wall_s, 2),
    }
    return verified_traces, stats


# ---------------------------------------------------------------------------
# 4. Fast T=3 Evaluation with Incremental .ckpt.jsonl Checkpointing
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_t3_suite(
    model: Any,
    tok: Any,
    suite: str,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int = 2048,
    num_passes: int = 3,
    omega: float = 0.15,
    use_self_spec: bool = True,
    spec_k: int = 6,
    use_cudagraph: bool = True,
    label: str = "T3-BOOT",
    ckpt_jsonl: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Evaluate `T=3` (`omega=0.15`) on a Sealed Lockbox V2 suite via lossless self-speculative or eager decode.

    Checkpoints EVERY completed item incrementally to `ckpt_jsonl` so long GPU runs are 100% crash-safe.
    """
    t0 = time.perf_counter()
    dev = _get_device(model)
    eos_ids, pad_id = _eos_and_pad(tok)
    eos_set = set(eos_ids)
    use_cg = bool(use_cudagraph and dev.type == "cuda")

    # Optional resume from existing per-item checkpoint JSONL
    resumed_by_id: dict[str, dict[str, Any]] = {}
    if resume and ckpt_jsonl and os.path.exists(ckpt_jsonl):
        with open(ckpt_jsonl, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                rid = str(rec.get("id", ""))
                if rid:
                    resumed_by_id[rid] = rec
        if resumed_by_id:
            print(
                f"  [{label}] Resuming {suite}: loaded {len(resumed_by_id)}/{len(items)} items from {ckpt_jsonl}",
                flush=True,
            )
    elif ckpt_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_jsonl)), exist_ok=True)
        # Fresh run: truncate checkpoint file cleanly
        open(ckpt_jsonl, "w", encoding="utf-8").close()

    correct_vec: list[int] = []
    per_item: list[dict[str, Any]] = []
    by_sf: dict[str, list[int]] = {}
    tok_lens: list[int] = []
    trunc_n = 0
    trunc_exact_n = 0
    tot_drafted = 0
    tot_accepted = 0
    tot_verify_calls = 0
    tot_gen_wall = 0.0
    tot_gen_toks = 0
    acc_rates: list[float] = []
    n_used_cg = 0
    n_resumed = 0

    for idx, it in enumerate(items):
        rid = str(it["id"])
        sf = str(it.get("subfamily") or it.get("meta", {}).get("domain") or suite)

        if rid in resumed_by_id:
            r = resumed_by_id[rid]
            is_ok = bool(r["correct"])
            ak = str(r.get("ans_key", ""))
            n_toks = int(r["n_tokens"])
            n_dr = int(r.get("n_drafted", 0))
            n_ac = int(r.get("n_accepted_draft", 0))
            n_vc = int(r.get("n_verify_calls", 0))
            acc_r = float(r.get("acceptance_rate", 1.0))
            avg_tpv = float(r.get("avg_tokens_per_verify", 1.0))
            tps = float(r.get("tok_per_s", 0.0))
            item_wall = float(r.get("wall_s", 0.0))
            used_cg_i = bool(r.get("used_cudagraph", False))
            n_resumed += 1
        else:
            p_str = _format_chat(tok, item_messages_v2(it, suite), disable_thinking=False)
            inp = torch.tensor([tok.encode(p_str, add_special_tokens=False)], dtype=torch.long, device=dev)
            L0 = int(inp.shape[1])

            ti = time.perf_counter()
            if use_self_spec and int(num_passes) >= 2:
                res = generate_self_speculative(
                    model,
                    inp,
                    max_new_tokens=int(max_new_tokens),
                    num_passes=int(num_passes),
                    spec_k=int(spec_k),
                    loop_cd_omega=float(omega),
                    eos_token_id=eos_ids,
                    use_cudagraph=use_cg,
                )
                gen_ids = res["sequences"][0, L0:].detach().cpu().tolist()
                n_toks = int(res["n_generated"])
                n_dr = int(res["n_drafted"])
                n_ac = int(res["n_accepted_draft"])
                n_vc = int(res["n_verify_calls"])
                acc_r = float(res["acceptance_rate"])
                avg_tpv = float(res["avg_tokens_per_verify"])
                item_wall = float(res["wall_s"])
                tps = float(res["tok_per_s"])
                used_cg_i = bool(res["used_cudagraph"])
                del res
            else:
                out_ids = model.generate(
                    input_ids=inp,
                    max_new_tokens=int(max_new_tokens),
                    num_passes=int(num_passes),
                    loop_cd_omega=float(omega),
                    temperature=0.0,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    use_cudagraph=use_cg,
                )
                raw_new = out_ids[0, L0:].detach().cpu().tolist()
                gen_ids = []
                for tid in raw_new:
                    if tid == pad_id and pad_id not in eos_set:
                        break
                    gen_ids.append(int(tid))
                    if tid in eos_set:
                        break
                n_toks = len(gen_ids)
                n_dr = 0
                n_ac = 0
                n_vc = 0
                acc_r = 1.0
                avg_tpv = 1.0
                item_wall = max(1e-6, time.perf_counter() - ti)
                tps = n_toks / item_wall
                used_cg_i = use_cg
                del out_ids

            raw_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
            is_ok, ak = grade_item_v2(it, suite, raw_text)

            if ckpt_jsonl:
                with open(ckpt_jsonl, "a", encoding="utf-8") as cf:
                    cf.write(
                        json.dumps(
                            {
                                "id": rid,
                                "suite": suite,
                                "subfamily": sf,
                                "correct": bool(is_ok),
                                "ans_key": str(ak),
                                "n_tokens": n_toks,
                                "n_drafted": n_dr,
                                "n_accepted_draft": n_ac,
                                "n_verify_calls": n_vc,
                                "acceptance_rate": round(acc_r, 4),
                                "avg_tokens_per_verify": round(avg_tpv, 3),
                                "tok_per_s": round(tps, 2),
                                "wall_s": round(item_wall, 3),
                                "used_cudagraph": used_cg_i,
                                "response": raw_text,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            del inp
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()

        correct_vec.append(1 if is_ok else 0)
        tok_lens.append(n_toks)
        trunc_n += int(n_toks >= int(max_new_tokens) - 2)
        trunc_exact_n += int(n_toks >= int(max_new_tokens))
        tot_drafted += n_dr
        tot_accepted += n_ac
        tot_verify_calls += n_vc
        tot_gen_wall += item_wall
        tot_gen_toks += n_toks
        acc_rates.append(acc_r)
        n_used_cg += int(used_cg_i)

        if sf not in by_sf:
            by_sf[sf] = [0, 0]
        by_sf[sf][0] += 1
        by_sf[sf][1] += int(is_ok)

        per_item.append({
            "id": rid,
            "subfamily": sf,
            "correct": bool(is_ok),
            "ans_key": str(ak),
            "n_tokens": n_toks,
            "n_drafted": n_dr,
            "n_accepted_draft": n_ac,
            "acceptance_rate": round(acc_r, 4),
            "avg_tokens_per_verify": round(avg_tpv, 3),
            "tok_per_s": round(tps, 2),
            "used_cudagraph": used_cg_i,
        })

        acc_str = f"accept={acc_r * 100:5.1f}%" if use_self_spec else "eager"
        print(
            f"  [{label} {idx + 1:2d}/{len(items)}] suite={suite} id={rid} ok={is_ok} "
            f"tok={n_toks:4d} {acc_str} {tps:5.1f} tok/s peak_vram={_peak_vram_mb():.0f} MB",
            flush=True,
        )

    n = max(1, len(items))
    n_ok = int(sum(correct_vec))
    wall_s = max(1e-6, time.perf_counter() - t0)
    micro_acc = (tot_accepted / tot_drafted) if tot_drafted > 0 else None
    avg_tpv_all = (max(0, tot_gen_toks - len(items)) / tot_verify_calls) if tot_verify_calls > 0 else None
    agg_tps = tot_gen_toks / max(1e-6, tot_gen_wall)

    return {
        "suite": str(suite),
        "n": len(items),
        "ok": n_ok,
        "acc": round(n_ok / n, 4),
        "avg_tokens": round(sum(tok_lens) / n, 1),
        "trunc_count": int(trunc_n),
        "trunc_rate": round(trunc_n / n, 4),
        "trunc_exact_rate": round(trunc_exact_n / n, 4),
        "use_self_spec": bool(use_self_spec),
        "spec_k": int(spec_k) if use_self_spec else None,
        "omega": float(omega),
        "num_passes": int(num_passes),
        "total_drafted": int(tot_drafted),
        "total_accepted_draft": int(tot_accepted),
        "micro_acceptance_rate": round(micro_acc, 4) if micro_acc is not None else None,
        "mean_acceptance_rate": round(sum(acc_rates) / n, 4) if use_self_spec else None,
        "avg_tokens_per_verify": round(avg_tpv_all, 3) if avg_tpv_all is not None else None,
        "agg_tok_per_s": round(agg_tps, 2),
        "used_cudagraph_frac": round(n_used_cg / n, 4),
        "n_resumed": int(n_resumed),
        "ckpt_jsonl": ckpt_jsonl,
        "by_subfamily": {
            k: {"n": v[0], "ok": v[1], "acc": round(v[1] / max(1, v[0]), 4)}
            for k, v in sorted(by_sf.items())
        },
        "peak_vram_mb": _peak_vram_mb(),
        "wall_s": round(wall_s, 2),
        "correct_vec": correct_vec,
        "per_item": per_item,
    }


def summarize_suite_comparison(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    """Build paired McNemar, win/loss ID lists, length & truncation deltas for one suite."""
    mc = mcnemar_exact_two_sided(before["correct_vec"], after["correct_vec"])
    win_ids: list[str] = []
    loss_ids: list[str] = []
    for b_it, a_it in zip(before["per_item"], after["per_item"]):
        assert str(b_it["id"]) == str(a_it["id"]), f"ID mismatch: {b_it['id']} vs {a_it['id']}"
        if (not b_it["correct"]) and a_it["correct"]:
            win_ids.append(str(a_it["id"]))
        elif b_it["correct"] and (not a_it["correct"]):
            loss_ids.append(str(a_it["id"]))

    return {
        "suite": after["suite"],
        "n": after["n"],
        "before_ok": before["ok"],
        "before_acc": before["acc"],
        "after_ok": after["ok"],
        "after_acc": after["acc"],
        "delta_pp": mc["delta_pp"],
        "wins": mc["wins"],
        "losses": mc["losses"],
        "net_gain": mc["net_gain"],
        "mcnemar_p": mc["p_value"],
        "mcnemar": mc,
        "win_ids": win_ids,
        "loss_ids": loss_ids,
        "before_avg_tokens": before["avg_tokens"],
        "after_avg_tokens": after["avg_tokens"],
        "avg_tokens_delta": round(float(after["avg_tokens"]) - float(before["avg_tokens"]), 1),
        "before_trunc_rate": before["trunc_rate"],
        "after_trunc_rate": after["trunc_rate"],
        "trunc_rate_delta_pp": round((float(after["trunc_rate"]) - float(before["trunc_rate"])) * 100.0, 2),
        "micro_acceptance_rate": after.get("micro_acceptance_rate"),
        "avg_tokens_per_verify": after.get("avg_tokens_per_verify"),
        "agg_tok_per_s": after.get("agg_tok_per_s"),
    }


# ---------------------------------------------------------------------------
# 5. Main Experiment Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track I-1: Recursive Bootstrapped Self-Improvement (Verified-Compiled T=1 + Coda-PP-v1 T=3)"
    )
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--train-cache", default=DEFAULT_TRAIN_CACHE)
    ap.add_argument("--suites", default="math_l5,mmlu_pro_stem")
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--spec-k", type=int, default=6)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--layer-start", type=int, default=None, help="Plastic overlay start layer (e.g. 22 for post-loop Coda only)")
    ap.add_argument("--layer-end", type=int, default=None, help="Plastic overlay end layer exclusive (e.g. 36 for post-loop Coda only)")
    ap.add_argument(
        "--keep-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep compiled LivingPlasticOverlay weights in exact BF16 (~5.18 MB for r=8) without INT8 loss",
    )
    ap.add_argument(
        "--use-self-spec",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use lossless shared-stem generate_self_speculative (T=1 -> T=3, ~35-40 tok/s)",
    )
    ap.add_argument(
        "--use-cudagraph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDAGraph acceleration on CUDA devices (auto-falls back to eager on CPU)",
    )
    ap.add_argument("--max-traces", type=int, default=24)
    ap.add_argument("--max-per-problem", type=int, default=2)
    ap.add_argument("--max-compile-len", type=int, default=512)
    ap.add_argument("--max-pivots-per-trace", type=int, default=48)
    ap.add_argument("--compile-steps", type=int, default=3)
    ap.add_argument("--compile-lr", type=float, default=2e-4)
    ap.add_argument("--beta-kl", type=float, default=2.0)
    ap.add_argument("--max-kl-anchor", type=float, default=0.035)
    ap.add_argument("--svd-energy", type=float, default=0.98)
    ap.add_argument("--lm-head-chunk", type=int, default=128)
    ap.add_argument("--save-overlay", default=None, help="Optional dir to save compiled plastic overlay")
    ap.add_argument("--load-overlay", default=None, help="Optional dir to load pre-compiled plastic overlay")
    ap.add_argument(
        "--extra-harvest-n",
        type=int,
        default=0,
        help="Optional scale-up: harvest N extra disjoint authentic_math problems (skipping first 50 cached)",
    )
    ap.add_argument("--extra-harvest-max-new-tokens", type=int, default=1280)
    ap.add_argument("--baseline-math-l5", default=DEFAULT_CACHED_T3_BASELINES["math_l5"])
    ap.add_argument("--baseline-mmlu-pro-stem", default=DEFAULT_CACHED_T3_BASELINES["mmlu_pro_stem"])
    ap.add_argument("--resume", action="store_true", help="Resume suite eval from incremental .ckpt.jsonl files")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 0-GPU CPU verification mode (< 15s)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_abs = os.path.abspath(args.out)
    out_base = os.path.splitext(out_abs)[0]
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    suites = [s.strip() for s in str(args.suites).split(",") if s.strip()]
    if not suites:
        raise ValueError("No suites specified in --suites")

    baseline_map: dict[str, str] = {
        "math_l5": args.baseline_math_l5,
        "mmlu_pro_stem": args.baseline_mmlu_pro_stem,
    }

    # 1. Load model, sealed Lockbox V2 suites, and train cache
    by_suite = load_sealed_lockbox_v2(verify_seal=True)
    for s in suites:
        if s not in by_suite:
            raise ValueError(f"Unknown Lockbox V2 suite '{s}'. Available: {sorted(by_suite.keys())}")
    all_lockbox_math = list(by_suite["math_l5"]) + list(by_suite.get("aime_24_25", []))

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok, cache_payload = build_tiny_smoke_model_and_cache(seed=int(args.seed))
        n_test_eff = min(int(args.n_test), 2)
        max_new_eff = min(int(args.max_new_tokens), 10)
        spec_k_eff = min(int(args.spec_k), 4)
        max_compile_len = min(int(args.max_compile_len), 96)
        max_pivs_per_tr = min(int(args.max_pivots_per_trace), 16)
        compile_steps = min(int(args.compile_steps), 2)
        compile_lr = 5e-3
        max_kl_anchor = 0.25
        train_cache_src = "<synthetic_tiny_smoke>"
    else:
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
        model = wrap_with_pingpong_adapter(
            base_m,
            loop_adapter_dir=args.loop_adapter,
            num_passes=int(args.num_passes),
            loop_cd_omega=float(args.omega),
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        cache_payload = None
        if not args.load_overlay:
            if not os.path.exists(args.train_cache):
                raise FileNotFoundError(f"Train cache .pt not found: {args.train_cache}")
            cache_payload = torch.load(args.train_cache, map_location="cpu", weights_only=False)
        n_test_eff = int(args.n_test)
        max_new_eff = int(args.max_new_tokens)
        spec_k_eff = int(args.spec_k)
        max_compile_len = int(args.max_compile_len)
        max_pivs_per_tr = int(args.max_pivots_per_trace)
        compile_steps = int(args.compile_steps)
        compile_lr = float(args.compile_lr)
        max_kl_anchor = float(args.max_kl_anchor)
        train_cache_src = str(args.train_cache)

    suite_items: dict[str, list[dict[str, Any]]] = {
        s: list(by_suite[s])[: min(n_test_eff, len(by_suite[s]))] for s in suites
    }

    report: dict[str, Any] = {
        "experiment": "Track_I1_Recursive_Bootstrap_Verified_Compiled_T1_plus_CodaPPv1_T3",
        "tiny_smoke": bool(args.tiny_smoke),
        "base_model": "tiny_smoke_4L" if args.tiny_smoke else args.base_model,
        "loop_adapter": "tiny_smoke_pp" if args.tiny_smoke else args.loop_adapter,
        "train_cache": train_cache_src,
        "suites": suites,
        "n_test_per_suite": {s: len(its) for s, its in suite_items.items()},
        "max_new_tokens": max_new_eff,
        "num_passes": int(args.num_passes),
        "omega": float(args.omega),
        "rank": int(args.rank),
        "keep_bf16": bool(args.keep_bf16),
        "use_self_spec": bool(args.use_self_spec),
        "spec_k": spec_k_eff,
        "zero_leakage_audit": None,
        "trace_filter": None,
        "extra_harvest": None,
        "pivot_harvest": None,
        "compilation": None,
        "before_t3": {},
        "after_t3_bootstrapped": {},
        "comparisons": {},
    }

    def _flush() -> None:
        report["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        with open(out_abs, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    # 2. Step 1: Load or Compile Verified Pivots into LivingPlasticOverlay (BF16 or INT8)
    if args.load_overlay:
        print(f"\n=== [STEP 1: Loading Pre-Compiled LivingPlasticOverlay from {args.load_overlay}] ===", flush=True)
        overlay, comp_summary = load_saved_overlay(model, tok, args.load_overlay)
        report["compilation"] = comp_summary
        print(
            f"  [overlay LOADED] precision={comp_summary['precision']} | "
            f"size={comp_summary['size_mb']} MB | KL={comp_summary['kl_after']:.5f} | "
            f"delta_norm={comp_summary['delta_norm']}",
            flush=True,
        )
        _flush()
    else:
        assert cache_payload is not None
        leakage_audit = assert_zero_overlap(list(cache_payload.get("items") or []), all_lockbox_math)
        report["zero_leakage_audit"] = leakage_audit
        print(
            f"[audit] Zero-leakage PASSED: {leakage_audit['n_train']} train vs {leakage_audit['n_test_checked']} "
            f"Lockbox math items (exact=0, max_6gram_jaccard={leakage_audit['max_6gram_jaccard']})",
            flush=True,
        )

        print("\n=== [STEP 1: Compiling Verified T=3 Pivots into LivingPlasticOverlay] ===", flush=True)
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
        report["trace_filter"] = filter_stats

        # Optional scale-up mode: harvest extra disjoint authentic_math problems via fast T=1->T=3 self-spec
        if int(args.extra_harvest_n) > 0:
            extra_ckpt = out_base + "_extra_harvest.ckpt.jsonl"
            extra_traces, extra_stats = harvest_extra_disjoint_verified_traces(
                model,
                tok,
                list(cache_payload.get("items") or []),
                all_lockbox_math,
                extra_n=int(args.extra_harvest_n),
                max_new_tokens=int(args.extra_harvest_max_new_tokens),
                num_passes=int(args.num_passes),
                spec_k=spec_k_eff,
                omega=float(args.omega),
                use_cudagraph=bool(args.use_cudagraph),
                seed=int(args.seed),
                ckpt_jsonl=extra_ckpt,
            )
            verified_traces = list(verified_traces) + extra_traces
            report["extra_harvest"] = extra_stats
            print(
                f"  [extra-harvest DONE] +{extra_stats['n_extra_verified']}/{extra_stats['n_extra_attempted']} "
                f"verified traces -> total pool={len(verified_traces)} traces",
                flush=True,
            )
            _flush()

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
        report["pivot_harvest"] = pivot_stats
        _flush()

        overlay, comp_summary = compile_verified_plastic_overlay(
            model,
            tok,
            harvested_traces,
            tiny_smoke=bool(args.tiny_smoke),
            rank=int(args.rank),
            keep_bf16=bool(args.keep_bf16),
            layer_start=args.layer_start,
            layer_end=args.layer_end,
            max_compile_len=max_compile_len,
            max_pivots_per_trace=max_pivs_per_tr,
            steps=compile_steps,
            lr=compile_lr,
            beta_kl=float(args.beta_kl),
            max_kl_anchor=max_kl_anchor,
            svd_energy=float(args.svd_energy),
            save_overlay_dir=args.save_overlay,
        )
        print(
            f"  [compile DONE] precision={comp_summary['precision']} r={comp_summary['config']['rank']} | "
            f"compiled={comp_summary['total_pivots_compiled']} pivots across "
            f"{comp_summary['n_traces_accepted']}/{comp_summary['n_traces_attempted']} traces "
            f"(rollbacks={comp_summary['n_rollbacks']}) | KL: {comp_summary['kl_before']:.5f} -> "
            f"{comp_summary['kl_after']:.5f} (<= {max_kl_anchor}) | SVD rank={comp_summary['svd_rank_after']} | "
            f"size={comp_summary['size_mb']} MB | wall={comp_summary['wall_s']}s",
            flush=True,
        )
        report["compilation"] = comp_summary
        _flush()

    # 3. Step 2 & Step 3: Evaluate EACH suite (BEFORE baseline vs AFTER Bootstrapped Plastic + T=3)
    for s in suites:
        items_s = suite_items[s]
        print(f"\n=== [SUITE: {s} (n={len(items_s)} @ {max_new_eff}t, T={args.num_passes}, omega={args.omega})] ===", flush=True)

        # Load verified cached BEFORE T=3 baseline on full runs (or run fast plastic=False baseline in tiny-smoke)
        cached_path = baseline_map.get(s)
        if (not args.tiny_smoke) and cached_path and os.path.exists(cached_path):
            before_s = load_and_verify_cached_t3_baseline(
                cached_path,
                items_s,
                suite=s,
                max_new_tokens=max_new_eff,
            )
            print(
                f"  [BEFORE T=3 CACHED] {s}: {before_s['ok']}/{before_s['n']} ({before_s['acc'] * 100:.1f}%) | "
                f"avg_tok={before_s['avg_tokens']} | trunc={before_s['trunc_rate'] * 100:.1f}% | "
                f"exact_order={before_s['exact_prefix_order_match']} | path={cached_path}",
                flush=True,
            )
        else:
            overlay.set_active(False)
            before_ckpt = f"{out_base}_{s}_before_t3.ckpt.jsonl"
            before_s = evaluate_t3_suite(
                model,
                tok,
                s,
                items_s,
                max_new_tokens=max_new_eff,
                num_passes=int(args.num_passes),
                omega=float(args.omega),
                use_self_spec=bool(args.use_self_spec),
                spec_k=spec_k_eff,
                use_cudagraph=bool(args.use_cudagraph),
                label="T3-BASE",
                ckpt_jsonl=before_ckpt,
                resume=bool(args.resume),
            )
            print(
                f"  [BEFORE T=3 FRESH ] {s}: {before_s['ok']}/{before_s['n']} ({before_s['acc'] * 100:.1f}%) | "
                f"avg_tok={before_s['avg_tokens']} | {before_s['agg_tok_per_s']} tok/s",
                flush=True,
            )
        report["before_t3"][s] = before_s
        _flush()

        # Activate verified-compiled plastic weights + run T=3 PingPong ON TOP OF THEM!
        overlay.set_active(True)
        after_ckpt = f"{out_base}_{s}_after_t3_boot.ckpt.jsonl"
        after_s = evaluate_t3_suite(
            model,
            tok,
            s,
            items_s,
            max_new_tokens=max_new_eff,
            num_passes=int(args.num_passes),
            omega=float(args.omega),
            use_self_spec=bool(args.use_self_spec),
            spec_k=spec_k_eff,
            use_cudagraph=bool(args.use_cudagraph),
            label="T3-BOOT",
            ckpt_jsonl=after_ckpt,
            resume=bool(args.resume),
        )
        overlay.set_active(False)
        report["after_t3_bootstrapped"][s] = after_s

        cmp_s = summarize_suite_comparison(before_s, after_s)
        report["comparisons"][s] = cmp_s
        _flush()

        acc_tag = (
            f"micro_accept={after_s['micro_acceptance_rate'] * 100:.2f}%"
            if after_s.get("micro_acceptance_rate") is not None
            else "eager"
        )
        print(
            f"  [RESULT {s}] T=3: {before_s['ok']}/{before_s['n']} ({before_s['acc'] * 100:.1f}%) -> "
            f"{after_s['ok']}/{after_s['n']} ({after_s['acc'] * 100:.1f}%) | "
            f"delta={cmp_s['delta_pp']:+.2f} pp (+{cmp_s['wins']}/-{cmp_s['losses']}, "
            f"McNemar p={cmp_s['mcnemar_p']:.4f}) | trunc={before_s['trunc_rate'] * 100:.1f}%->"
            f"{after_s['trunc_rate'] * 100:.1f}% | avg_tok={before_s['avg_tokens']}->{after_s['avg_tokens']} | "
            f"{acc_tag} | {after_s['agg_tok_per_s']:.1f} tok/s",
            flush=True,
        )

    _detach_plastic_overlay(overlay)
    del overlay
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _flush()
    print(f"\n[Track I-1 DONE] Saved {out_abs} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
