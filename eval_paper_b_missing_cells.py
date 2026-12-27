"""Paper B Missing Table Cells Evaluator (`eval_paper_b_missing_cells.py`).

Fills the exact remaining `---` cells across Paper B (`paper_b/paper_b_learned_o1_kv.tex`)
using the exact same protocols, seeds, model loader (`load_fast_qwen35_marlin`), salience
checkpoint (`adapters/qwen35_learned_salience_only_2mb_a1d.pt`), and graders as the original
Paper B scripts, saving atomically after each completed part to
`results/intelligence/paper_b_missing_cells.json`:

  - **Part 1 — Paper B Table 7 (`Naive Rolling (Win1024)` on Sealed Lockbox V2 `MMLU-Pro STEM` `n=50` @ `4,096t`):**
      Matches `research_archive/scripts/eval_qwen35_4096_o1_intelligence_i11.py` +
      `research_archive/scripts/eval_qwen35_o1_window.py` (`generate_qwen35_o1_window`,
      `sink_tokens=prompt_len`, `window_tokens=1024`, `max_new_tokens=4096`, `prefill_chunk=512`,
      deterministic greedy `bs=1`, `disable_thinking=True`) and `eval_paper_b_controls_a1c.py`
      Control 2b selective continuation (`19` truncated items from `qwen35_pp_v2_lockbox_n50.json`
      combined with the `31` already-finished base items, graded via `grade_item_v2`).
      Loads the existing `Naive Rolling (Win1024)` `MATH-L5 (n=50)` result (`32/50 = 64.0%`,
      `57.44 MiB` KV) from `results/intelligence/qwen35_4096_o1_intelligence_i11.json` to report
      both `mmlu_pro_stem_correct/50` and combined `total_n100_correct/100`.

  - **Part 2 — Paper B Table 2 (`DeltaS (block=8, 2-pass)` on `RULER-style (n=6)` + `QA Time` on `64k QA (n=9)`):**
      Reuses `compute_deltas_block_scores` and `generate_deltas_o1` from
      `eval_paper_b_reviewer_controls_b2.py` (`block_size=8`, `gdn_layers=(2,6,10,14,18,22,26,30)`,
      `sink_tokens=64`, `window_tokens=512`, `m_sal=128`, `fold_trigger=128`, `prefill_chunk=512`)
      on:
        (a) Exact custom RULER-style `n=6` suite (`16k` & `32k` x `{multi_key_8uuid, multi_value_4,
            variable_tracking_4hop}`, `26` total items, `max_new_tokens=256`).
        (b) Exact `_make_a1c_real_qa_tasks(tok)` `16k–64k` Multi-Hop QA (`n=9`, `max_new_tokens=512`,
            graded via `_grade_qa_answer`), logging exact `qa_time_s` (total & mean per query, plus
            pass-1 prepass vs pass-2 generation breakdown) and verifying parity with the existing
            Table 2 `DeltaS (block=8, 2-pass)` `0/9` score in `qwen35_paper_b_reviewer_v2.json`.

  - **Part 3 — Paper B Table 8 (`Static Evicted 4k–32k NIAH (n=12)` for 3 missing arms):**
      Runs `_make_a1c_evicted_niah_probes(tok)` (`n=12`, `4k–32k` evicted single-needle NIAH)
      with frozen `adapters/qwen35_learned_salience_only_2mb_a1d.pt` on the 3 arms currently
      marked `---` in Table 8:
        (a) `token_nms_recency_priority` (`sink=64, window=512, m_sal=64, tau_cos=0.90`,
            using `run_overwrite_arm(..., arm="learned_salience_nms_recency_priority")` /
            `dedup_nms_topk_salience_recency` from `eval_qwen35_5x_overwrite_audit.py`)
        (b) `span64_no_overwrite_ablation` (`sink=64, window=512, m_sal=64, span_len=32,
            left_ctx=14, tau_span=0.88, age_decay=1.0, enable_key_overwrite=False`)
        (c) `span128_no_overwrite_ablation` (`sink=64, window=512, m_sal=128, span_len=32,
            left_ctx=14, tau_span=0.88, age_decay=1.0, enable_key_overwrite=False`)

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u \\
      eval_paper_b_missing_cells.py --parts 1,2,3 \\
      --out results/intelligence/paper_b_missing_cells.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any

import torch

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


# ---------------------------------------------------------------------------
# Exact Default Paths & Benchmark Protocol Constants (Tables 2, 7, 8 Parity)
# ---------------------------------------------------------------------------

DEFAULT_MODEL_DIR = "/home/rdcdt/models/Qwen3.5-4B"
DEFAULT_SALIENCE_CKPT = os.path.join(ROOT, "adapters", "qwen35_learned_salience_only_2mb_a1d.pt")
DEFAULT_OUT_JSON = os.path.join(ROOT, "results", "intelligence", "paper_b_missing_cells.json")
DEFAULT_LOCKBOX_JSONL = os.path.join(ROOT, "data", "lockbox_v2_77777.jsonl")
DEFAULT_LOCKBOX_MANIFEST = os.path.join(ROOT, "data", "lockbox_v2_77777_manifest.json")
DEFAULT_BASE_1536_JSON = os.path.join(ROOT, "results", "intelligence", "qwen35_pp_v2_lockbox_n50.json")
DEFAULT_I11_JSON = os.path.join(ROOT, "results", "intelligence", "qwen35_4096_o1_intelligence_i11.json")
DEFAULT_I12_JSON = os.path.join(ROOT, "results", "intelligence", "qwen35_deep_landing_i12.json")
DEFAULT_REVIEWER_V2_JSON = os.path.join(ROOT, "results", "intelligence", "qwen35_paper_b_reviewer_v2.json")

# Exact `_EVAL_FILLERS` from `research_archive/scripts/train_eval_kv_compressor_a1.py`
# (kept local so CPU unit tests never trigger Triton imports from `fast_qwen35_engine`).
EVAL_FILLERS: tuple[str, ...] = (
    "Distributed storage clusters replicate write-ahead logs across geographically separated availability zones to tolerate correlated rack power failures.",
    "Observational radio astronomy arrays combine interferometric baselines using atomic clock synchronization to resolve compact extragalactic sources.",
    "Geotechnical engineers assess slope stability by modeling pore-water pressure gradients, shear strength envelopes, and seismic acceleration profiles.",
    "Historical metallurgy studies examine slag composition and furnace airflow geometry to reconstruct ancient bronze and iron smelting workflows.",
)

# Part 1 — Paper B Table 7 exact protocol (`eval_qwen35_4096_o1_intelligence_i11.py` + `eval_paper_b_controls_a1c.py`)
TABLE7_CONFIG: dict[str, Any] = {
    "suite": "mmlu_pro_stem",
    "n_items": 50,
    "arm": "o1_sink_win1024",
    "sink_mode": "prompt_len",
    "window_tokens": 1024,
    "max_new_tokens": 4096,
    "prefill_chunk": 512,
    "disable_thinking": True,
    "batch_size": 1,
    "decoding": "deterministic_greedy",
}

# Part 2 — Paper B Table 2 exact protocol (`eval_paper_b_reviewer_controls_b2.py` Control B-2b + Stage 2b RULER)
TABLE2_DELTAS_CONFIG: dict[str, Any] = {
    "block_size": 8,
    "gdn_layers": (2, 6, 10, 14, 18, 22, 26, 30),
    "sink_tokens": 64,
    "window_tokens": 512,
    "m_sal": 128,
    "fold_trigger": 128,
    "prefill_chunk": 512,
    "ruler_lengths": (16384, 32768),
    "ruler_max_new_tokens": 256,
    "ruler_seed": 202612,
    "qa_lengths": (16384, 32768, 65536),
    "qa_max_new_tokens": 512,
}

# Part 3 — Paper B Table 8 exact 3 missing arms (`eval_qwen35_5x_overwrite_audit.py` + `eval_qwen35_5x_overwrite_span_fix.py`)
TABLE8_MISSING_ARMS: tuple[dict[str, Any], ...] = (
    {
        "name": "token_nms_recency_priority",
        "runner": "token_overwrite",
        "audit_arm": "learned_salience_nms_recency_priority",
        "sink": 64,
        "window": 512,
        "m_sal": 64,
        "fold_trigger": 128,
        "tau_cos": 0.90,
        "dedup_penalty": 50.0,
        "max_new_tokens": 24,
        "prefill_chunk": 512,
    },
    {
        "name": "span64_no_overwrite_ablation",
        "runner": "span_overwrite",
        "sink": 64,
        "window": 512,
        "m_sal": 64,
        "span_len": 32,
        "left_ctx": 14,
        "tau_span": 0.88,
        "top_key_tokens": 4,
        "age_decay": 1.0,
        "enable_key_overwrite": False,
        "fold_trigger": 128,
        "max_new_tokens": 24,
        "prefill_chunk": 512,
    },
    {
        "name": "span128_no_overwrite_ablation",
        "runner": "span_overwrite",
        "sink": 64,
        "window": 512,
        "m_sal": 128,
        "span_len": 32,
        "left_ctx": 14,
        "tau_span": 0.88,
        "top_key_tokens": 4,
        "age_decay": 1.0,
        "enable_key_overwrite": False,
        "fold_trigger": 128,
        "max_new_tokens": 24,
        "prefill_chunk": 512,
    },
)

RULER_KEY_NAMES: tuple[str, ...] = (
    "ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA", "ETA", "THETA"
)


# ---------------------------------------------------------------------------
# Pure Utility Helpers (Atomic JSON, Exact Two-Sided McNemar, CLI Parsing)
# ---------------------------------------------------------------------------

def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial McNemar p-value."""
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def save_merged_atomic(path: str, key: str, payload: Any) -> None:
    """Atomically merge `key -> payload` into JSON file at `path` via `tmp + fsync + os.replace`."""
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(abs_path):
        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                obj = loaded
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, abs_path)


def parse_parts_arg(parts_str: str) -> list[int]:
    """Parse and validate `--parts` (subset of `{1, 2, 3}`, preserving order, deduplicated)."""
    parts: list[int] = []
    for raw in str(parts_str).split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok not in ("1", "2", "3"):
            raise ValueError(f"Unsupported part {tok!r} in --parts={parts_str!r}. Allowed: 1, 2, 3.")
        val = int(tok)
        if val not in parts:
            parts.append(val)
    if not parts:
        raise ValueError("--parts must select at least one part from {1, 2, 3}.")
    return parts


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Fill the exact remaining `---` cells in Paper B Tables 7, 2, and 8 on Qwen3.5-4B "
            "using identical loaders, checkpoints, protocols, and graders."
        )
    )
    ap.add_argument("--parts", default="1,2,3", help="Comma-separated parts to execute: 1,2,3 (default: 1,2,3)")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON, help="Atomic output JSON path")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Local offline Qwen3.5-4B model directory")
    ap.add_argument("--ckpt", default=DEFAULT_SALIENCE_CKPT, help="2.02 MiB learned salience checkpoint path")
    ap.add_argument("--lockbox-jsonl", default=DEFAULT_LOCKBOX_JSONL, help="Sealed Lockbox V2 JSONL path")
    ap.add_argument("--lockbox-manifest", default=DEFAULT_LOCKBOX_MANIFEST, help="Sealed Lockbox V2 manifest path")
    ap.add_argument("--base-1536-json", default=DEFAULT_BASE_1536_JSON, help="Base 1,536t Lockbox V2 JSON")
    ap.add_argument("--i11-json", default=DEFAULT_I11_JSON, help="Track I-11 MATH-L5 Win1024 JSON")
    ap.add_argument("--i12-json", default=DEFAULT_I12_JSON, help="Track I-12 Full-KV MMLU-Pro JSON")
    ap.add_argument("--reviewer-v2-json", default=DEFAULT_REVIEWER_V2_JSON, help="Paper B Reviewer v2 JSON")
    return ap


# ---------------------------------------------------------------------------
# Part 1 Pure Helpers — Table 7 (`Naive Rolling (Win1024)` MMLU-Pro STEM n=50)
# ---------------------------------------------------------------------------

def load_part1_lockbox_context(
    *,
    lockbox_jsonl: str = DEFAULT_LOCKBOX_JSONL,
    lockbox_manifest: str = DEFAULT_LOCKBOX_MANIFEST,
    base_1536_json: str = DEFAULT_BASE_1536_JSON,
    i11_json: str = DEFAULT_I11_JSON,
    i12_json: str = DEFAULT_I12_JSON,
) -> dict[str, Any]:
    """Load Sealed Lockbox V2 `mmlu_pro_stem[:50]`, base 1,536t rows, and existing Table 7 references."""
    from eval_lockbox_v2 import load_sealed_lockbox_v2

    by_suite = load_sealed_lockbox_v2(
        jsonl_path=lockbox_jsonl,
        manifest_path=lockbox_manifest,
        verify_seal=True,
    )
    mmlu_items = list(by_suite["mmlu_pro_stem"][: TABLE7_CONFIG["n_items"]])
    if len(mmlu_items) != TABLE7_CONFIG["n_items"]:
        raise RuntimeError(f"Expected {TABLE7_CONFIG['n_items']} mmlu_pro_stem items, got {len(mmlu_items)}")

    with open(base_1536_json, "r", encoding="utf-8") as f:
        u1536_rows = json.load(f)["base_t1"]["mmlu_pro_stem"]["rows"]
    u1536_by_id = {str(r["id"]): r for r in u1536_rows}

    with open(i11_json, "r", encoding="utf-8") as f:
        i11_data = json.load(f)
    math_win1024 = i11_data["math_l5_n50_4096t"]["o1_sink_win1024"]
    math_full_kv = i11_data["math_l5_n50_4096t"]["full_kv_OL"]

    full_mmlu_by_id: dict[str, bool] = {}
    if os.path.exists(i12_json):
        with open(i12_json, "r", encoding="utf-8") as f:
            i12_data = json.load(f)
        landed = {str(r["id"]): r for r in i12_data["mmlu_pro_stem_n50"]["landed_4k_rows"]}
        for it in mmlu_items:
            iid = str(it["id"])
            full_mmlu_by_id[iid] = bool(landed[iid]["ok"] if iid in landed else u1536_by_id[iid]["ok"])

    trunc_items = [it for it in mmlu_items if bool(u1536_by_id[str(it["id"])]["trunc"])]
    fin_items = [it for it in mmlu_items if not bool(u1536_by_id[str(it["id"])]["trunc"])]
    fin_ok_base = sum(1 for it in fin_items if bool(u1536_by_id[str(it["id"])]["ok"]))

    return {
        "mmlu_items": mmlu_items,
        "u1536_by_id": u1536_by_id,
        "trunc_items": trunc_items,
        "fin_n_base": len(fin_items),
        "fin_ok_base": fin_ok_base,
        "base_1536_ok": sum(1 for it in mmlu_items if bool(u1536_by_id[str(it["id"])]["ok"])),
        "math_l5_win1024": {
            "correct": int(math_win1024["math_l5_n50_ok"]),
            "total": 50,
            "accuracy_pct": round(100.0 * int(math_win1024["math_l5_n50_ok"]) / 50.0, 2),
            "max_kv_mib": float(math_win1024["max_kv_mb"]),
            "rescued_of_21_trunc": str(math_win1024["rescued_of_21_trunc"]),
            "elapsed_min": float(math_win1024["elapsed_min"]),
            "per_id_50": dict(math_win1024["per_id_50"]),
            "source_json": os.path.relpath(i11_json, ROOT).replace("\\", "/"),
        },
        "full_kv_reference": {
            "math_l5_correct": int(math_full_kv["math_l5_n50_ok"]),
            "mmlu_pro_stem_correct": sum(1 for v in full_mmlu_by_id.values() if v),
            "mmlu_per_id_50": full_mmlu_by_id,
        },
    }


def summarize_part1_table7(
    ctx: dict[str, Any],
    rerun_rows: list[dict[str, Any]],
    *,
    elapsed_s: float,
) -> dict[str, Any]:
    """Combine base finished items + regenerated truncated items + existing MATH-L5 Win1024."""
    mmlu_items = ctx["mmlu_items"]
    u1536_by_id = ctx["u1536_by_id"]
    rerun_by_id = {str(r["id"]): r for r in rerun_rows}

    per_id_50: dict[str, bool] = {}
    all_toks_50: list[int] = []
    for it in mmlu_items:
        iid = str(it["id"])
        if iid in rerun_by_id:
            per_id_50[iid] = bool(rerun_by_id[iid]["ok"])
            all_toks_50.append(int(rerun_by_id[iid]["toks"]))
        else:
            per_id_50[iid] = bool(u1536_by_id[iid]["ok"])
            all_toks_50.append(int(u1536_by_id[iid]["toks"]))

    mmlu_ok = sum(1 for v in per_id_50.values() if v)
    mmlu_n = len(mmlu_items)
    mmlu_acc_pct = round(100.0 * mmlu_ok / max(1, mmlu_n), 2)
    rescued = sum(1 for r in rerun_rows if bool(r["ok"]))
    still_trunc = sum(1 for r in rerun_rows if bool(r["trunc"]))
    fin_n_total = int(ctx["fin_n_base"]) + (len(rerun_rows) - still_trunc)
    fin_ok_total = int(ctx["fin_ok_base"]) + sum(1 for r in rerun_rows if (not bool(r["trunc"])) and bool(r["ok"]))

    max_kv_mmlu = max((float(r["final_kv_mb"]) for r in rerun_rows), default=0.0)
    peak_kv_mmlu = max((float(r.get("peak_kv_mb", r["final_kv_mb"])) for r in rerun_rows), default=0.0)
    avg_toks_50 = round(sum(all_toks_50) / max(1, len(all_toks_50)), 2)
    avg_toks_rerun = round(sum(int(r["toks"]) for r in rerun_rows) / max(1, len(rerun_rows)), 2)

    # Paired McNemar vs 1,536t base and vs Full-KV 4k
    w_base = sum(1 for iid, ok in per_id_50.items() if ok and (not bool(u1536_by_id[iid]["ok"])))
    l_base = sum(1 for iid, ok in per_id_50.items() if (not ok) and bool(u1536_by_id[iid]["ok"]))

    full_mmlu = ctx["full_kv_reference"]["mmlu_per_id_50"]
    w_full = sum(1 for iid, ok in per_id_50.items() if ok and (not bool(full_mmlu.get(iid, False))))
    l_full = sum(1 for iid, ok in per_id_50.items() if (not ok) and bool(full_mmlu.get(iid, False)))

    math_ref = ctx["math_l5_win1024"]
    total_n100_ok = int(math_ref["correct"]) + int(mmlu_ok)
    total_n100_acc_pct = round(100.0 * total_n100_ok / 100.0, 2)
    max_kv_combined = round(max(float(math_ref["max_kv_mib"]), max_kv_mmlu), 2)

    return {
        "status": "complete",
        "table_ref": "Paper B Table 7 (tab:stem100) — Naive Rolling (Win1024)",
        "protocol": dict(TABLE7_CONFIG),
        "source_scripts": [
            "research_archive/scripts/eval_qwen35_4096_o1_intelligence_i11.py",
            "research_archive/scripts/eval_qwen35_o1_window.py",
            "research_archive/scripts/eval_paper_b_controls_a1c.py",
        ],
        "mmlu_pro_stem_correct": mmlu_ok,
        "mmlu_pro_stem_total": mmlu_n,
        "mmlu_pro_stem_pass1": round(mmlu_ok / max(1, mmlu_n), 4),
        "accuracy_pct": mmlu_acc_pct,
        "mmlu_pro_stem_accuracy_pct": mmlu_acc_pct,
        "base_1536_ok": int(ctx["base_1536_ok"]),
        "base_finished_n": int(ctx["fin_n_base"]),
        "base_finished_ok": int(ctx["fin_ok_base"]),
        "n_trunc_rerun": len(rerun_rows),
        "rescued_of_19_trunc": f"{rescued}/{len(rerun_rows)}",
        "still_truncated_of_50": still_trunc,
        "finished_n_of_50": fin_n_total,
        "finished_prec": round(fin_ok_total / max(1, fin_n_total), 4),
        "avg_tokens": avg_toks_50,
        "avg_tokens_rerun_19": avg_toks_rerun,
        "max_kv_mib": round(max_kv_mmlu, 2),
        "peak_kv_mib": round(peak_kv_mmlu, 2),
        "elapsed_s": round(float(elapsed_s), 2),
        "vs_base_1536": {
            "wins": w_base,
            "losses": l_base,
            "mcnemar_p": round(exact_mcnemar_p(w_base, l_base), 5),
        },
        "vs_full_kv_4k": {
            "full_kv_correct": int(ctx["full_kv_reference"]["mmlu_pro_stem_correct"]),
            "wins": w_full,
            "losses": l_full,
            "mcnemar_p": round(exact_mcnemar_p(w_full, l_full), 5),
        },
        "math_l5_existing_win1024": {
            "correct": math_ref["correct"],
            "total": math_ref["total"],
            "accuracy_pct": math_ref["accuracy_pct"],
            "max_kv_mib": math_ref["max_kv_mib"],
            "rescued_of_21_trunc": math_ref["rescued_of_21_trunc"],
            "source_json": math_ref["source_json"],
        },
        "total_n100_correct": total_n100_ok,
        "total_n100_total": 100,
        "total_n100_accuracy_pct": total_n100_acc_pct,
        "max_kv_mib_combined": max_kv_combined,
        "per_id_50": per_id_50,
        "truncated_rows": rerun_rows,
    }


# ---------------------------------------------------------------------------
# Part 2 Pure Helpers — Table 2 (`DeltaS (block=8, 2-pass)` RULER n=6 + QA n=9)
# ---------------------------------------------------------------------------

def build_ruler_style_n6_tasks(
    tok: Any,
    *,
    lengths: tuple[int, ...] = (16384, 32768),
    seed: int = 202612,
) -> list[dict[str, Any]]:
    """Build the exact custom RULER-style `n=6` diagnostic suite (`16k` & `32k` x 3 tasks = 26 items).

    Matches `results/intelligence/qwen35_paper_b_upgrades_a1d_stages234.json`
    (`stage2b_ruler_multifact_ppl.ruler_style_16k_32k_msal128`):
      1. `multi_key_8uuid` (`kind="all_substrings"`, `n_targets=8`): 8 named keys (`ALPHA..THETA`)
         mapped to unique 36-char hex UUIDs buried across strictly evicted depths (`8%..72%`).
      2. `multi_value_4` (`kind="all_substrings"`, `n_targets=4`): 4 distinct verification codes
         (`VX-####-L`) for account `ORION-47` buried across strictly evicted depths (`12%..68%`).
      3. `variable_tracking_4hop` (`kind="substring"`, `n_targets=1`): 4-hop chain
         `X0 -> X1 -> X2 -> X3 -> <4-digit int>` buried across strictly evicted depths (`12%..64%`).
    """
    from eval_lockbox_v2 import _format_chat

    rng = random.Random(int(seed))
    filler_toks = len(tok.encode(EVAL_FILLERS[0], add_special_tokens=False))
    hex_chars = "0123456789abcdef"
    tasks: list[dict[str, Any]] = []

    for li, L_t in enumerate(lengths):
        # 1. Multi-Key: 8 buried UUIDs for ALPHA..THETA (all strictly evicted!)
        n_s_mk = max(40, int((L_t - 450) / max(10, filler_toks)))
        uuids: list[str] = []
        pos_map_mk: dict[int, str] = {}
        mk_positions: list[int] = []
        for ki, k_name in enumerate(RULER_KEY_NAMES):
            uuid_s = "-".join(
                "".join(rng.choice(hex_chars) for _ in range(n_ch))
                for n_ch in (8, 4, 4, 4, 12)
            )
            uuids.append(uuid_s)
            p_idx = max(3, int((0.08 + 0.64 * (ki / 7.0)) * n_s_mk))
            while p_idx in pos_map_mk:
                p_idx += 1
            pos_map_mk[p_idx] = f"VAULT KEY {k_name}: The exact UUID for {k_name} is {uuid_s}."
            mk_positions.append(p_idx)
        sents_mk = [pos_map_mk.get(si, EVAL_FILLERS[(si + li) % len(EVAL_FILLERS)]) for si in range(n_s_mk)]
        pstr_mk = _format_chat(tok, [
            {"role": "system", "content": "Read the document carefully and output all 8 exact UUIDs for ALPHA, BETA, GAMMA, DELTA, EPSILON, ZETA, ETA, and THETA."},
            {"role": "user", "content": " ".join(sents_mk) + "\n\nList the exact UUID for each key: ALPHA, BETA, GAMMA, DELTA, EPSILON, ZETA, ETA, and THETA."},
        ], disable_thinking=True)
        ids_mk = torch.tensor([tok.encode(pstr_mk, add_special_tokens=False)], dtype=torch.long)
        tasks.append({
            "len": int(L_t),
            "actual_toks": int(ids_mk.shape[1]),
            "task": "multi_key_8uuid",
            "kind": "all_substrings",
            "targets": uuids,
            "n_targets": len(uuids),
            "needle_sent_indices": mk_positions,
            "n_sentences": n_s_mk,
            "input_ids": ids_mk,
        })

        # 2. Multi-Value: 4 verification values for account ORION-47 (all strictly evicted!)
        n_s_mv = max(40, int((L_t - 320) / max(10, filler_toks)))
        mv_vals: list[str] = []
        pos_map_mv: dict[int, str] = {}
        mv_positions: list[int] = []
        for vi, frac in enumerate((0.12, 0.30, 0.50, 0.68)):
            code = f"VX-{rng.randint(1000, 9999)}-{rng.choice(['A', 'B', 'C', 'D', 'E'])}"
            mv_vals.append(code)
            p_idx = max(3, int(frac * n_s_mv))
            while p_idx in pos_map_mv:
                p_idx += 1
            pos_map_mv[p_idx] = f"ACCOUNT RECORD: Verification value #{vi + 1} for account ORION-47 is {code}."
            mv_positions.append(p_idx)
        sents_mv = [pos_map_mv.get(si, EVAL_FILLERS[(si + li + 1) % len(EVAL_FILLERS)]) for si in range(n_s_mv)]
        pstr_mv = _format_chat(tok, [
            {"role": "system", "content": "Read the document carefully and list all 4 exact verification values recorded for account ORION-47, separated by spaces."},
            {"role": "user", "content": " ".join(sents_mv) + "\n\nList all 4 exact verification values recorded for account ORION-47."},
        ], disable_thinking=True)
        ids_mv = torch.tensor([tok.encode(pstr_mv, add_special_tokens=False)], dtype=torch.long)
        tasks.append({
            "len": int(L_t),
            "actual_toks": int(ids_mv.shape[1]),
            "task": "multi_value_4",
            "kind": "all_substrings",
            "targets": mv_vals,
            "n_targets": len(mv_vals),
            "needle_sent_indices": mv_positions,
            "n_sentences": n_s_mv,
            "input_ids": ids_mv,
        })

        # 3. Variable Tracking 4-Hop: X0 -> X1 -> X2 -> X3 -> value (all strictly evicted!)
        n_s_vt = max(40, int((L_t - 280) / max(10, filler_toks)))
        vt_val = str(rng.randint(1000, 9999))
        hops = (
            f"VARIABLE RECORD: X0 = {vt_val}.",
            "VARIABLE RECORD: X1 = X0.",
            "VARIABLE RECORD: X2 = X1.",
            "VARIABLE RECORD: X3 = X2.",
        )
        pos_map_vt: dict[int, str] = {}
        vt_positions: list[int] = []
        for stmt, frac in zip(hops, (0.12, 0.28, 0.46, 0.64)):
            p_idx = max(3, int(frac * n_s_vt))
            while p_idx in pos_map_vt:
                p_idx += 1
            pos_map_vt[p_idx] = stmt
            vt_positions.append(p_idx)
        sents_vt = [pos_map_vt.get(si, EVAL_FILLERS[(si + li + 2) % len(EVAL_FILLERS)]) for si in range(n_s_vt)]
        pstr_vt = _format_chat(tok, [
            {"role": "system", "content": "Read the document carefully, follow the variable assignments X0 -> X1 -> X2 -> X3, and reply with ONLY the exact integer value of X3."},
            {"role": "user", "content": " ".join(sents_vt) + "\n\nWhat is the exact integer value of X3? Reply with ONLY the integer."},
        ], disable_thinking=True)
        ids_vt = torch.tensor([tok.encode(pstr_vt, add_special_tokens=False)], dtype=torch.long)
        tasks.append({
            "len": int(L_t),
            "actual_toks": int(ids_vt.shape[1]),
            "task": "variable_tracking_4hop",
            "kind": "substring",
            "targets": [vt_val],
            "n_targets": 1,
            "needle_sent_indices": vt_positions,
            "n_sentences": n_s_vt,
            "input_ids": ids_vt,
        })

    return tasks


def grade_ruler_task(text: str, targets: list[str], kind: str) -> dict[str, Any]:
    """Grade one RULER-style task (`all_substrings` or `substring`)."""
    low = (text or "").lower()
    recalled = sum(1 for tgt in targets if str(tgt).lower() in low)
    n_t = len(targets)
    return {
        "recalled": int(recalled),
        "n_targets": int(n_t),
        "all_ok": bool(recalled == n_t and n_t > 0),
        "kind": str(kind),
    }


def load_existing_deltas_block8_qa_reference(
    reviewer_v2_json: str = DEFAULT_REVIEWER_V2_JSON,
) -> dict[str, Any]:
    """Load the existing Table 2 `DeltaS (block=8, 2-pass)` `64k QA (n=9)` reference from `qwen35_paper_b_reviewer_v2.json`."""
    if not os.path.exists(reviewer_v2_json):
        return {"available": False}
    with open(reviewer_v2_json, "r", encoding="utf-8") as f:
        d = json.load(f)
    qa = d.get("control_b2b_deltas_block8", {}).get("real_multihop_qa_16k_64k_n9_max512_msal128", {})
    rows = qa.get("rows", [])
    if not rows:
        return {"available": False}
    pre_s = sum(float(r.get("prepass_s", 0.0)) for r in rows)
    gen_s = sum(float(r.get("gen_s", 0.0)) for r in rows)
    tot_s = pre_s + gen_s
    return {
        "available": True,
        "source_json": os.path.relpath(reviewer_v2_json, ROOT).replace("\\", "/"),
        "hits": int(qa.get("hits", 0)),
        "n": int(qa.get("n", len(rows))),
        "max_kv_mib": float(qa.get("max_kv_mib", 0.0)),
        "prepass_time_s": round(pre_s, 2),
        "gen_time_s": round(gen_s, 2),
        "total_2pass_time_s": round(tot_s, 2),
        "mean_2pass_time_s": round(tot_s / max(1, len(rows)), 2),
    }


def summarize_part2_ruler(rows: list[dict[str, Any]], *, elapsed_s: float) -> dict[str, Any]:
    n_tasks = len(rows)
    correct = sum(1 for r in rows if bool(r["all_ok"]))
    items_rec = sum(int(r["recalled"]) for r in rows)
    items_tot = sum(int(r["n_targets"]) for r in rows)
    pre_s = sum(float(r["prepass_s"]) for r in rows)
    gen_s = sum(float(r["gen_s"]) for r in rows)
    tot_2pass_s = pre_s + gen_s
    max_kv = max((float(r["max_kv_mib"]) for r in rows), default=0.0)
    return {
        "correct": correct,
        "n_tasks": n_tasks,
        "accuracy_pct": round(100.0 * correct / max(1, n_tasks), 2),
        "items_recalled": items_rec,
        "items_total": items_tot,
        "item_recall_pct": round(100.0 * items_rec / max(1, items_tot), 2),
        "elapsed_s": round(float(elapsed_s), 2),
        "total_2pass_s": round(tot_2pass_s, 2),
        "prepass_time_s": round(pre_s, 2),
        "gen_time_s": round(gen_s, 2),
        "mean_query_time_s": round(tot_2pass_s / max(1, n_tasks), 2),
        "max_kv_mib": round(max_kv, 2),
        "rows": rows,
    }


def summarize_part2_qa(
    rows: list[dict[str, Any]],
    *,
    elapsed_s: float,
    existing_ref: dict[str, Any],
) -> dict[str, Any]:
    n_qa = len(rows)
    correct = sum(1 for r in rows if bool(r["ok"]))
    pre_s = sum(float(r["prepass_s"]) for r in rows)
    gen_s = sum(float(r["gen_s"]) for r in rows)
    qa_time_s = pre_s + gen_s
    max_kv = max((float(r["max_kv_mib"]) for r in rows), default=0.0)
    parity_ok = (
        bool(correct == int(existing_ref["hits"]))
        if existing_ref.get("available")
        else None
    )
    return {
        "correct": correct,
        "n": n_qa,
        "accuracy_pct": round(100.0 * correct / max(1, n_qa), 2),
        "qa_time_s": round(qa_time_s, 2),
        "qa_mean_time_s": round(qa_time_s / max(1, n_qa), 2),
        "qa_wall_s": round(float(elapsed_s), 2),
        "qa_prepass_time_s": round(pre_s, 2),
        "qa_gen_time_s": round(gen_s, 2),
        "qa_mean_gen_time_s": round(gen_s / max(1, n_qa), 2),
        "max_kv_mib": round(max_kv, 2),
        "parity_with_table2_existing_score": parity_ok,
        "existing_reference": existing_ref,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Part 3 Pure Helpers — Table 8 (Static Evicted 4k–32k NIAH n=12, 3 Arms)
# ---------------------------------------------------------------------------

def grade_static_niah(text: str, gold: str) -> bool:
    """Exact grader matching `eval_qwen35_5x_overwrite_span_fix.py` Part 2."""
    return str(gold).upper() in (text or "").upper()


def summarize_part3_arm(
    spec: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    elapsed_s: float,
) -> dict[str, Any]:
    hits = sum(1 for r in rows if bool(r["ok"]))
    total = len(rows)
    max_kv = max((float(r["max_kv_mib"]) for r in rows), default=0.0)
    return {
        "arm": str(spec["name"]),
        "config": dict(spec),
        "hits": hits,
        "total": total,
        "accuracy_pct": round(100.0 * hits / max(1, total), 2),
        "max_kv_mib": round(max_kv, 2),
        "elapsed_s": round(float(elapsed_s), 2),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# GPU Execution Parts (Lazy-Import GPU/Marlin/Triton Modules Only Here!)
# ---------------------------------------------------------------------------

def run_part1_table7_win1024_mmlu(
    model: Any,
    tok: Any,
    *,
    lockbox_jsonl: str,
    lockbox_manifest: str,
    base_1536_json: str,
    i11_json: str,
    i12_json: str,
    out_path: str,
) -> dict[str, Any]:
    """Part 1: Paper B Table 7 — `Naive Rolling (Win1024)` on Sealed Lockbox V2 `MMLU-Pro STEM` (n=50 @ 4,096t)."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2
    from eval_qwen35_o1_window import generate_qwen35_o1_window

    ctx = load_part1_lockbox_context(
        lockbox_jsonl=lockbox_jsonl,
        lockbox_manifest=lockbox_manifest,
        base_1536_json=base_1536_json,
        i11_json=i11_json,
        i12_json=i12_json,
    )
    trunc_items = ctx["trunc_items"]
    fin_ok_base = ctx["fin_ok_base"]
    max_new = int(TABLE7_CONFIG["max_new_tokens"])
    win_sz = int(TABLE7_CONFIG["window_tokens"])
    pre_chunk = int(TABLE7_CONFIG["prefill_chunk"])

    print(
        f"\n=== [Part 1 — Paper B Table 7: Naive Rolling (Win{win_sz}) on Sealed Lockbox V2 "
        f"MMLU-Pro STEM (n=50 @ {max_new}t, {len(trunc_items)} truncated items to regenerate)] ===",
        flush=True,
    )

    t0 = time.perf_counter()
    rerun_rows: list[dict[str, Any]] = []
    rescued = 0
    for idx_i, it in enumerate(trunc_items, start=1):
        _cleanup_cuda()
        pstr = _format_chat(tok, item_messages_v2(it, "mmlu_pro_stem"), disable_thinking=True)
        ids = torch.tensor([tok.encode(pstr, add_special_tokens=False)], dtype=torch.long)
        p_len = int(ids.shape[1])

        r = generate_qwen35_o1_window(
            model,
            tok,
            ids,
            max_new_tokens=max_new,
            sink_tokens=p_len,
            window_tokens=win_sz,
            prefill_chunk=pre_chunk,
        )
        ok, ans = grade_item_v2(it, "mmlu_pro_stem", r["text"])
        tr = int(r["n_tokens"]) >= max_new - 2
        rescued += int(ok)
        rerun_rows.append({
            "id": str(it["id"]),
            "ok": bool(ok),
            "ans": str(ans)[:36],
            "toks": int(r["n_tokens"]),
            "prompt_toks": p_len,
            "trunc": bool(tr),
            "evictions": int(r["evictions"]),
            "final_kv_mb": float(r["final_kv_mb"]),
            "peak_kv_mb": float(r["peak_kv_mb"]),
            "wall_s": float(r["wall_s"]),
            "text_tail": r["text"][-240:].replace("\n", " "),
        })
        if idx_i % 5 == 0 or idx_i == len(trunc_items):
            tot50 = fin_ok_base + rescued
            print(
                f"  [Part 1 Win{win_sz} MMLU {idx_i:2d}/{len(trunc_items)}] rescued={rescued}/{idx_i} -> "
                f"mmlu_n50={tot50}/50 ({2*tot50:.1f}%) | last={r['n_tokens']:4d}t kv={r['final_kv_mb']:.2f}MiB | "
                f"vram={_peak_vram_mb():.0f}MB",
                flush=True,
            )

    elapsed_s = time.perf_counter() - t0
    _cleanup_cuda()
    payload = summarize_part1_table7(ctx, rerun_rows, elapsed_s=elapsed_s)
    payload["peak_vram_mb"] = float(_peak_vram_mb())
    save_merged_atomic(out_path, "part1_table7_win1024_mmlu_pro_stem", payload)
    print(
        f"  ==> [Part 1 DONE] MMLU-Pro={payload['mmlu_pro_stem_correct']}/50 ({payload['accuracy_pct']:.1f}%) | "
        f"Total n=100={payload['total_n100_correct']}/100 ({payload['total_n100_accuracy_pct']:.1f}%) | "
        f"max_kv={payload['max_kv_mib']:.2f}MiB (comb {payload['max_kv_mib_combined']:.2f}MiB) | "
        f"elapsed={payload['elapsed_s']:.1f}s",
        flush=True,
    )
    return payload


def run_part2_table2_deltas_block8(
    model: Any,
    tok: Any,
    *,
    reviewer_v2_json: str,
    out_path: str,
) -> dict[str, Any]:
    """Part 2: Paper B Table 2 — `DeltaS (block=8, 2-pass)` on RULER-style (n=6) + 64k QA (n=9) QA Time."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_paper_b_reviewer_controls_b2 import (
        _grade_qa_answer,
        _make_a1c_real_qa_tasks,
        compute_deltas_block_scores,
        generate_deltas_o1,
    )

    blk = int(TABLE2_DELTAS_CONFIG["block_size"])
    gdn_layers = tuple(TABLE2_DELTAS_CONFIG["gdn_layers"])
    sink_t = int(TABLE2_DELTAS_CONFIG["sink_tokens"])
    win_t = int(TABLE2_DELTAS_CONFIG["window_tokens"])
    m_sal = int(TABLE2_DELTAS_CONFIG["m_sal"])
    trig = int(TABLE2_DELTAS_CONFIG["fold_trigger"])
    pre_chunk = int(TABLE2_DELTAS_CONFIG["prefill_chunk"])

    # --- 2a: Custom RULER-style (n=6, 16k & 32k, m_sal=128, max_new=256) ---
    print(
        f"\n=== [Part 2a — Paper B Table 2: DeltaS (block={blk}, 2-pass) on RULER-style (n=6, m_sal={m_sal})] ===",
        flush=True,
    )
    ruler_tasks = build_ruler_style_n6_tasks(
        tok,
        lengths=tuple(TABLE2_DELTAS_CONFIG["ruler_lengths"]),
        seed=int(TABLE2_DELTAS_CONFIG["ruler_seed"]),
    )
    t_r0 = time.perf_counter()
    ruler_rows: list[dict[str, Any]] = []
    for idx_r, task in enumerate(ruler_tasks, start=1):
        _cleanup_cuda()
        ids_r = task["input_ids"]
        sc_tok, pre_meta = compute_deltas_block_scores(
            model,
            ids_r,
            block_size=blk,
            gdn_layers=gdn_layers,
            sink_tokens=sink_t,
            window_tokens=win_t,
            fold_trigger=trig,
            prefill_chunk=pre_chunk,
        )
        r = generate_deltas_o1(
            model,
            tok,
            ids_r,
            sc_tok,
            m_sal=m_sal,
            block_size=blk,
            sink_tokens=sink_t,
            window_tokens=win_t,
            fold_trigger=trig,
            prefill_chunk=pre_chunk,
            max_new_tokens=int(TABLE2_DELTAS_CONFIG["ruler_max_new_tokens"]),
        )
        grade = grade_ruler_task(r["text"], task["targets"], task["kind"])
        total_q_s = round(float(pre_meta["prepass_s"]) + float(r["elapsed_s"]), 3)
        row = {
            "idx": idx_r - 1,
            "len": int(task["len"]),
            "actual_toks": int(task["actual_toks"]),
            "task": str(task["task"]),
            "kind": str(task["kind"]),
            "recalled": grade["recalled"],
            "n_targets": grade["n_targets"],
            "all_ok": grade["all_ok"],
            "n_tokens": int(r["n_tokens"]),
            "max_kv_mib": float(r["max_kv_mib"]),
            "n_blocks": int(pre_meta["n_blocks"]),
            "prepass_s": float(pre_meta["prepass_s"]),
            "gen_s": float(r["elapsed_s"]),
            "total_query_s": total_q_s,
            "retained_blocks_l15": int(r["retained_distinct_blocks_l15"]),
            "pred": r["text"][:260].replace("\n", " "),
        }
        ruler_rows.append(row)
        print(
            f"  [Part 2a DeltaS-b{blk} RULER {idx_r}/{len(ruler_tasks)} L={task['len']:5d} {task['task']:22s}] "
            f"rec={grade['recalled']}/{grade['n_targets']} all_ok={int(grade['all_ok'])} | "
            f"t={total_q_s:.1f}s (pre={pre_meta['prepass_s']:.1f}s gen={r['elapsed_s']:.1f}s) | "
            f"kv={r['max_kv_mib']:.2f}MiB",
            flush=True,
        )
    ruler_summary = summarize_part2_ruler(ruler_rows, elapsed_s=time.perf_counter() - t_r0)
    print(
        f"  ==> [Part 2a RULER DONE] {ruler_summary['correct']}/{ruler_summary['n_tasks']} "
        f"({ruler_summary['accuracy_pct']:.1f}%) | items={ruler_summary['items_recalled']}/{ruler_summary['items_total']} | "
        f"time={ruler_summary['total_2pass_s']:.1f}s | max_kv={ruler_summary['max_kv_mib']:.2f}MiB",
        flush=True,
    )

    # --- 2b: Exact 64k Multi-Hop QA (n=9, m_sal=128, max_new=512) + Exact QA Time ---
    print(
        f"\n=== [Part 2b — Paper B Table 2: DeltaS (block={blk}, 2-pass) on 64k QA (n=9, m_sal={m_sal}) + QA Time] ===",
        flush=True,
    )
    qa_tasks = _make_a1c_real_qa_tasks(tok)
    existing_ref = load_existing_deltas_block8_qa_reference(reviewer_v2_json)
    t_q0 = time.perf_counter()
    qa_rows: list[dict[str, Any]] = []
    for idx_q, (L_t, t_name, gold, ids_q) in enumerate(qa_tasks, start=1):
        _cleanup_cuda()
        sc_tok, pre_meta = compute_deltas_block_scores(
            model,
            ids_q,
            block_size=blk,
            gdn_layers=gdn_layers,
            sink_tokens=sink_t,
            window_tokens=win_t,
            fold_trigger=trig,
            prefill_chunk=pre_chunk,
        )
        r = generate_deltas_o1(
            model,
            tok,
            ids_q,
            sc_tok,
            m_sal=m_sal,
            block_size=blk,
            sink_tokens=sink_t,
            window_tokens=win_t,
            fold_trigger=trig,
            prefill_chunk=pre_chunk,
            max_new_tokens=int(TABLE2_DELTAS_CONFIG["qa_max_new_tokens"]),
        )
        ok = _grade_qa_answer(r["text"], gold)
        total_q_s = round(float(pre_meta["prepass_s"]) + float(r["elapsed_s"]), 3)
        qa_rows.append({
            "idx": idx_q - 1,
            "len": int(L_t),
            "actual_toks": int(ids_q.shape[1]),
            "task": str(t_name),
            "gold": str(gold),
            "ok": bool(ok),
            "n_tokens": int(r["n_tokens"]),
            "max_kv_mib": float(r["max_kv_mib"]),
            "n_blocks": int(pre_meta["n_blocks"]),
            "prepass_s": float(pre_meta["prepass_s"]),
            "prefill_s": float(r["prefill_s"]),
            "decode_s": float(r["decode_s"]),
            "gen_s": float(r["elapsed_s"]),
            "total_query_s": total_q_s,
            "retained_blocks_l15": int(r["retained_distinct_blocks_l15"]),
            "pred": r["text"][-220:].replace("\n", " "),
        })
        print(
            f"  [Part 2b DeltaS-b{blk} QA {idx_q}/{len(qa_tasks)} L={L_t:5d} {t_name:17s}] ok={int(ok)} | "
            f"t={total_q_s:.1f}s (pre={pre_meta['prepass_s']:.1f}s gen={r['elapsed_s']:.1f}s) | "
            f"{r['n_tokens']}t kv={r['max_kv_mib']:.2f}MiB",
            flush=True,
        )
    qa_summary = summarize_part2_qa(
        qa_rows,
        elapsed_s=time.perf_counter() - t_q0,
        existing_ref=existing_ref,
    )
    print(
        f"  ==> [Part 2b QA DONE] {qa_summary['correct']}/{qa_summary['n']} ({qa_summary['accuracy_pct']:.1f}%) | "
        f"qa_time_s={qa_summary['qa_time_s']:.2f}s (mean={qa_summary['qa_mean_time_s']:.2f}s/q; "
        f"pre={qa_summary['qa_prepass_time_s']:.1f}s + gen={qa_summary['qa_gen_time_s']:.1f}s) | "
        f"parity={qa_summary['parity_with_table2_existing_score']}",
        flush=True,
    )

    payload = {
        "status": "complete",
        "table_ref": "Paper B Table 2 (tab:competitors) — DeltaS (block=8, 2-pass)",
        "protocol": dict(TABLE2_DELTAS_CONFIG),
        "source_scripts": [
            "eval_paper_b_reviewer_controls_b2.py",
            "results/intelligence/qwen35_paper_b_upgrades_a1d_stages234.json",
            "results/intelligence/qwen35_paper_b_reviewer_v2.json",
        ],
        "ruler_style_n6": ruler_summary,
        "qa_64k_n9": qa_summary,
        "peak_vram_mb": float(_peak_vram_mb()),
    }
    save_merged_atomic(out_path, "part2_table2_deltas_block8", payload)
    return payload


def run_part3_table8_static_niah(
    model: Any,
    tok: Any,
    kv_bank: Any,
    *,
    ckpt_path: str,
    out_path: str,
) -> dict[str, Any]:
    """Part 3: Paper B Table 8 — Static Evicted 4k–32k NIAH (n=12) on the 3 missing arms."""
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_paper_b_reviewer_controls_b2 import _make_a1c_evicted_niah_probes
    from eval_qwen35_5x_overwrite_audit import run_overwrite_arm
    from eval_qwen35_5x_overwrite_span_fix import run_span_overwrite_arm

    print(
        "\n=== [Part 3 — Paper B Table 8: Static Evicted 4k–32k NIAH (n=12) on 3 Missing Arms] ===",
        flush=True,
    )
    niah_probes = _make_a1c_evicted_niah_probes(tok)
    t_all = time.perf_counter()
    arms_out: dict[str, Any] = {}

    for spec in TABLE8_MISSING_ARMS:
        aname = str(spec["name"])
        t_arm = time.perf_counter()
        rows: list[dict[str, Any]] = []
        for idx_p, (ctx_len, frac, gold, inp_ids) in enumerate(niah_probes):
            _cleanup_cuda()
            if spec["runner"] == "token_overwrite":
                run = run_overwrite_arm(
                    model,
                    tok,
                    inp_ids,
                    arm=str(spec["audit_arm"]),
                    kv_bank=kv_bank,
                    sink=int(spec["sink"]),
                    window=int(spec["window"]),
                    m_sal=int(spec["m_sal"]),
                    fold_trigger=int(spec["fold_trigger"]),
                    tau_cos=float(spec["tau_cos"]),
                    dedup_penalty=float(spec["dedup_penalty"]),
                    max_new_tokens=int(spec["max_new_tokens"]),
                    prefill_chunk=int(spec["prefill_chunk"]),
                )
            elif spec["runner"] == "span_overwrite":
                run = run_span_overwrite_arm(
                    model,
                    tok,
                    inp_ids,
                    kv_bank=kv_bank,
                    sink=int(spec["sink"]),
                    window=int(spec["window"]),
                    m_sal=int(spec["m_sal"]),
                    span_len=int(spec["span_len"]),
                    left_ctx=int(spec["left_ctx"]),
                    tau_span=float(spec["tau_span"]),
                    top_key_tokens=int(spec["top_key_tokens"]),
                    age_decay=float(spec["age_decay"]),
                    enable_key_overwrite=bool(spec["enable_key_overwrite"]),
                    fold_trigger=int(spec["fold_trigger"]),
                    max_new_tokens=int(spec["max_new_tokens"]),
                    prefill_chunk=int(spec["prefill_chunk"]),
                )
            else:
                raise ValueError(f"Unknown runner in TABLE8_MISSING_ARMS: {spec['runner']!r}")

            ok = grade_static_niah(run["text"], gold)
            rows.append({
                "idx": idx_p,
                "ctx_len": int(ctx_len),
                "actual_toks": int(inp_ids.shape[1]),
                "frac": float(frac),
                "gold": str(gold),
                "ok": bool(ok),
                "exact_case_ok": bool(gold in run["text"]),
                "response": str(run["text"]),
                "folds": int(run["folds"]),
                "max_kv_mib": float(run["max_kv_mib"]),
                "elapsed_s": float(run["elapsed_s"]),
            })

        arm_summary = summarize_part3_arm(spec, rows, elapsed_s=time.perf_counter() - t_arm)
        arms_out[aname] = arm_summary
        print(
            f"  [Part 3 NIAH 4k–32k | {aname:30s}] {arm_summary['hits']:2d}/{arm_summary['total']} "
            f"({arm_summary['accuracy_pct']:5.1f}%) | max_kv={arm_summary['max_kv_mib']:.2f}MiB | "
            f"elapsed={arm_summary['elapsed_s']:.1f}s",
            flush=True,
        )

    payload = {
        "status": "complete",
        "table_ref": "Paper B Table 8 (tab:overwrite) — Static Evicted 4k–32k NIAH (n=12)",
        "salience_ckpt": os.path.basename(ckpt_path),
        "source_scripts": [
            "eval_qwen35_5x_overwrite_span_fix.py",
            "eval_qwen35_5x_overwrite_audit.py",
            "eval_paper_b_reviewer_controls_b2.py",
        ],
        "n_probes": len(niah_probes),
        "arms": arms_out,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_mb": float(_peak_vram_mb()),
    }
    save_merged_atomic(out_path, "part3_table8_static_niah_3arms", payload)
    return payload


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    parts = parse_parts_arg(args.parts)

    # Lazy GPU / Marlin / Triton imports strictly inside main()!
    from eval_grow_before_loop import _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode="w8",
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _qwen35_device(model)

    save_merged_atomic(args.out, "run_config", {
        "benchmark": "Paper B Missing Table Cells (Tables 7, 2, 8)",
        "parts_requested": parts,
        "model_dir": args.model_dir,
        "salience_ckpt": os.path.basename(args.ckpt),
        "table7_config": TABLE7_CONFIG,
        "table2_deltas_config": TABLE2_DELTAS_CONFIG,
        "table8_missing_arms": [dict(s) for s in TABLE8_MISSING_ARMS],
    })

    if 1 in parts:
        run_part1_table7_win1024_mmlu(
            model,
            tok,
            lockbox_jsonl=args.lockbox_jsonl,
            lockbox_manifest=args.lockbox_manifest,
            base_1536_json=args.base_1536_json,
            i11_json=args.i11_json,
            i12_json=args.i12_json,
            out_path=args.out,
        )

    if 2 in parts:
        run_part2_table2_deltas_block8(
            model,
            tok,
            reviewer_v2_json=args.reviewer_v2_json,
            out_path=args.out,
        )

    if 3 in parts:
        kv_bank = Qwen35LearnedKVBank.load(args.ckpt, device=dev)
        run_part3_table8_static_niah(
            model,
            tok,
            kv_bank,
            ckpt_path=args.ckpt,
            out_path=args.out,
        )

    save_merged_atomic(args.out, "meta_summary", {
        "status": "complete",
        "parts_completed": parts,
        "peak_vram_mb": float(_peak_vram_mb()),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(
        f"\n[Paper B Missing Cells COMPLETE] parts={parts} | "
        f"Peak VRAM={_peak_vram_mb():.1f} MB | Elapsed={time.perf_counter() - t_all:.1f}s | "
        f"Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
