"""Track C-2b (Paper D Breakthrough): Neural Data Compression v2 Evaluation Suite
(`eval_track_c2b_compression_v2.py`).

Saves incrementally via atomic merged JSON to `results/intelligence/qwen35_track_c2b_compression_v2.json`
and supports `--only exp1,exp2,exp3,exp4` (default: all 4 experiments):

  - **Exp 1 — True Bit-Exact SHA-256 Round-Trip Proof of Compression v2 (`unseen_prose_3kb` & `python_code_3kb`):**
      Compares `gzip -9`, `bz2 -9`, `lzma -9` (+ optional `zstd -19`), Track C-2 v1 (`O(1) v2+Dedup`),
      Track C-2b v2 (`O(1) + CausalOnlineTemperature + CausalSuffixMatchMixer + CausalCacheBias`),
      and Track C-2b v2+TTT (`+ CausalPostNormTTT` on 256-token chunk boundaries) — verifying
      `SHA256_MATCH == True` and `< 0.5%` arithmetic coding overhead on every arm!

  - **Exp 2 — Step-by-Step Ablation & Large-Scale Streaming Lossless Benchmark (Exact 3 Domains from Track C-2):**
      `unseen_prose_4x8k`, `python_codebase_32k`, `long_range_redundancy_24k`:
        1. `v1_baseline` (`O(1) Salience v2 + Dedup m=128`)
        2. `plus_pure_prose_b1` (swapping in `adapters/qwen35_salience_pure_prose_zero_needle_b1.pt`)
        3. `plus_causal_temp` (`+ CausalOnlineTemperature`)
        4. `plus_suffix_mixer` (`+ CausalSuffixMatchMixer`)
        5. `plus_cache_bias` (`+ CausalCacheBias`)
        6. `plus_postnorm_ttt` (`+ CausalPostNormTTT`, `r=16`, `2` steps/chunk on detached `h_last`)
      Compares every arm against `gzip -9`, `bz2 -9`, `lzma -9`, optional `zstd -19`, AND Track C-2's
      `full_kv` reference (`14.49x` prose, `17.53x` long-range)!

  - **Exp 3 — Query-Ready Neural Archives v2 Ablation on Exact `16k–32k` QA (`n=6`) + `32k` NIAH (`n=3`):**
      Tests 3 Pareto profiles (`ultra_compact_192t_gint4_svd4_zeroconv` ~2.2 MB,
      `balanced_192t_gint4_svd8_int8conv` ~3.3 MB, `high_precision_256t_gint4_svd12_int8conv` ~4.3 MB),
      reports raw payload MB + `zlib`/`lzma` disk MB, `load_and_unpack_ms`, TTFT speedup vs BF16 prefill,
      `vs_full_kv_x`, `QA/6 + NIAH/3`, and diagnoses `table_2hop_math_32k` across SVD ranks `r=4/8/12`!

  - **Exp 4 — `64k` (65,536-token) Query-Ready Neural Archive Scaling Benchmark:**
      `code_trace_64k`, `table_2hop_math_64k`, `policy_2hop_synth_64k`, `niah_64k_d40` —
      measuring `~2.05 GB` `64k` Full-KV vs our `~2–3 MB` v2 archives (`~600–1,000x` smaller,
      `~60–100x` faster TTFT) and exact `64k` QA/NIAH fidelity!
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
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

from qwen35_o1_neural_compressor import (  # noqa: E402
    Qwen35O1ArithmeticCoder,
    StreamingKVConfig,
    benchmark_classical_compressors,
    query_from_archive,
)
from qwen35_o1_neural_compressor_v2 import (  # noqa: E402
    CompressionV2Config,
    QueryableNeuralArchiveV2,
    Qwen35O1ArithmeticCoderV2,
    final_fold_o1_cache,
    ingest_document_to_o1_cache_v2,
    load_archive_v2,
    measure_streaming_code_bits_v2,
    save_archive_v2,
)


# Track C-2 full_kv reference ratios (for direct side-by-side comparison in Exp 2)
_TRACK_C2_FULL_KV_REF: dict[str, dict[str, float]] = {
    "unseen_prose_4x8k": {"compression_ratio": 14.4945, "bits_per_byte": 0.5519, "bits_per_token": 1.5876, "fixed_kv_mb": 256.0},
    "long_range_redundancy_24k": {"compression_ratio": 17.5314, "bits_per_byte": 0.4563, "bits_per_token": 1.2444, "fixed_kv_mb": 768.0, "tail_bits_per_token": 0.488},
}


def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
    """Atomic read-merge-write JSON checkpoint (`tmp` + `os.replace`)."""
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(abs_p):
        try:
            with open(abs_p, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_p, abs_p)


def _load_c2_full_kv_ref() -> dict[str, dict[str, Any]]:
    ref = {k: dict(v) for k, v in _TRACK_C2_FULL_KV_REF.items()}
    c2_path = os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2_data_compression.json")
    if os.path.isfile(c2_path):
        try:
            with open(c2_path, "r", encoding="utf-8") as f:
                c2 = json.load(f)
            doms = c2.get("exp2_streaming_lossless_3domains", {}).get("domains", {})
            for dname, dobj in doms.items():
                fk = dobj.get("neural", {}).get("full_kv")
                if isinstance(fk, dict) and not fk.get("skipped"):
                    ref[dname] = {
                        "compression_ratio": fk.get("compression_ratio"),
                        "bits_per_byte": fk.get("bits_per_byte"),
                        "bits_per_token": fk.get("bits_per_token"),
                        "est_compressed_bytes": fk.get("est_compressed_bytes"),
                        "fixed_kv_mb": fk.get("fixed_kv_mb"),
                        **({"tail_bits_per_token": fk["tail_bits_per_token"]} if "tail_bits_per_token" in fk else {}),
                    }
        except Exception:
            pass
    return ref


def _make_64k_archive_tasks(tok: Any) -> list[dict[str, Any]]:
    """Build `64k` (`65,536`-token) separated `(doc_prefix, query_suffix, gold)` tasks for Exp 4:
    `code_trace_64k`, `table_2hop_math_64k`, `policy_2hop_synth_64k`, `niah_64k_d40`."""
    from train_eval_kv_compressor_a1 import _EVAL_FILLERS

    filler_toks = len(tok.encode(_EVAL_FILLERS[0], add_special_tokens=False))
    L_t = 65536
    qa_specs = [
        (
            "code_trace",
            "MODULE pricing_engine.py:\n```python\ndef compute_fee(units: int, tier: int) -> int:\n    base = units * 17 + tier * 29\n    if units > 10:\n        base -= 14\n    return base * 2 + 5\n```\n",
            "Using the `compute_fee` function defined in `pricing_engine.py` inside the document, compute the exact integer returned by `compute_fee(12, 3)`. Put your final integer in \\boxed{...}.",
            "559",
        ),
        (
            "table_2hop_math",
            (
                "QUARTERLY LEDGER NORTH: Division Borealis posted Q3 revenue of 4,820 thousand dollars and Q3 operating cost of 3,190 thousand dollars.",
                "QUARTERLY LEDGER SOUTH: Division Australis posted Q3 revenue of 5,410 thousand dollars and Q3 operating cost of 4,050 thousand dollars.",
            ),
            "From the quarterly ledgers in the document, compute the exact combined Q3 net profit (revenue minus operating cost) of Division Borealis PLUS Division Australis, in thousand dollars. Put your final integer in \\boxed{...}.",
            "2990",
        ),
        (
            "policy_2hop_synth",
            (
                "SAFETY DIRECTIVE 7A: When reactor coolant pressure exceeds 145 bar, set Valve V-4 to 35 percent open and engage Pump Alpha.",
                "AMENDMENT 7B: If coolant temperature simultaneously exceeds 310 C during Directive 7A, add 18 percent to the Valve V-4 opening specified in Directive 7A.",
            ),
            "A reactor sensor reports coolant pressure = 160 bar and coolant temperature = 325 C. According to Safety Directive 7A and Amendment 7B in the document, what exact percentage open should Valve V-4 be set to? Put your final integer in \\boxed{...}.",
            "53",
        ),
    ]

    tasks: list[dict[str, Any]] = []
    n_s = max(40, int((L_t - 320) / max(10, filler_toks)))
    for t_name, content, q_txt, gold in qa_specs:
        if isinstance(content, tuple):
            p1, p2 = int(0.18 * n_s), int(0.55 * n_s)
            sents = [
                content[0] if si == p1 else (content[1] if si == p2 else _EVAL_FILLERS[si % len(_EVAL_FILLERS)])
                for si in range(n_s)
            ]
        else:
            p1 = int(0.25 * n_s)
            sents = [content if si == p1 else _EVAL_FILLERS[si % len(_EVAL_FILLERS)] for si in range(n_s)]
        doc_body = " ".join(sents)
        sys_txt = "Read the technical dossier carefully, perform the exact calculation step by step concisely, and put your final integer answer in \\boxed{...}."
        doc_prefix = f"<|im_start|>system\n{sys_txt}<|im_end|>\n<|im_start|>user\n{doc_body}"
        query_suffix = f"\n\nQuestion: {q_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        tasks.append({
            "kind": "multihop_qa",
            "name": f"{t_name}_64k",
            "task_family": t_name,
            "target_len": L_t,
            "gold": gold,
            "max_new_tokens": 384,
            "raw_doc_text": doc_body,
            "doc_prefix_ids": tok.encode(doc_prefix, add_special_tokens=False),
            "query_suffix_ids": tok.encode(query_suffix, add_special_tokens=False),
        })

    # 64k NIAH @ depth 0.40
    rng = random.Random(20264)
    n_s_niah = max(40, int((L_t - 180) / max(10, filler_toks)))
    code = f"C2B-{8400 + rng.randint(10, 99)}-{rng.choice(['VK', 'MX', 'RZ', 'JQ'])}"
    needle = f"CRITICAL VAULT RECORD: The secret override passcode is {code}."
    n_p = max(2, int(0.40 * n_s_niah))
    sents = [needle if si == n_p else _EVAL_FILLERS[(si + 3) % len(_EVAL_FILLERS)] for si in range(n_s_niah)]
    doc_body = " ".join(sents)
    sys_txt = "Read the document and reply with ONLY the exact secret override passcode."
    doc_prefix = f"<|im_start|>system\n{sys_txt}<|im_end|>\n<|im_start|>user\n{doc_body}"
    query_suffix = "\n\nWhat is the exact secret override passcode?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    tasks.append({
        "kind": "niah_32k",  # exact substring check via _check_task_answer
        "name": "niah_64k_d40",
        "task_family": "niah",
        "target_len": L_t,
        "depth": 0.40,
        "gold": code,
        "max_new_tokens": 24,
        "raw_doc_text": doc_body,
        "doc_prefix_ids": tok.encode(doc_prefix, add_special_tokens=False),
        "query_suffix_ids": tok.encode(query_suffix, add_special_tokens=False),
    })
    return tasks


def _run_archive_suite(
    *,
    model: Any,
    tok: Any,
    bank_v2: Any,
    template_cache: Any,
    tasks: list[dict[str, Any]],
    profiles: list[dict[str, Any]],
    archive_dir: str,
    keep_archives: bool,
    suite_label: str,
    check_answer_fn: Any,
    cleanup_cuda_fn: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shared runner for Exp 3 (`16k-32k`) and Exp 4 (`64k`) Query-Ready Neural Archive v2 suites."""
    os.makedirs(archive_dir, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for task in tasks:
        tname = task["name"]
        raw_doc_bytes = task["raw_doc_text"].encode("utf-8")
        gz_blob = gzip.compress(raw_doc_bytes, compresslevel=9)

        t_gz0 = time.perf_counter()
        _ = gzip.decompress(gz_blob)
        gz_decomp_ms = (time.perf_counter() - t_gz0) * 1000.0

        pkv_live, ctrl_live, ingest_stats = ingest_document_to_o1_cache_v2(
            model,
            task["doc_prefix_ids"],
            kv_bank=bank_v2,
            m_sal=128,
            sink=64,
            window=512,
            fold_trigger=128,
            prefill_chunk=512,
            use_dedup_nms=True,
            tau_cos=0.88,
        )

        # Pre-compute unique final-fold sealed KV views without mutating pkv_live!
        sealed_views: dict[int | None, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        for prof in profiles:
            kw = prof["final_fold_keep_window"]
            if kw is not None and kw not in sealed_views:
                sealed_views[kw] = final_fold_o1_cache(
                    pkv_live, ctrl_live, final_fold_keep_window=int(kw), in_place=False
                )

        # Build & save all v2 archive profiles from pkv_live
        prof_results: dict[str, Any] = {}
        saved_paths: list[str] = []
        for prof in profiles:
            pname = prof["name"]
            kw = prof["final_fold_keep_window"]
            arch = QueryableNeuralArchiveV2.from_qwen35_cache(
                pkv_live,
                archive_id=f"{tname}_{pname}",
                doc_tokens=ingest_stats["doc_tokens"],
                raw_text_bytes=len(raw_doc_bytes),
                kv_quant=prof["kv_quant"],
                kv_group_size=int(prof.get("kv_group_size", 32)),
                gdn_rank=int(prof["gdn_rank"]),
                gdn_quant=str(prof.get("gdn_quant", "int8")),
                conv_mode=str(prof["conv_mode"]),
                kv_ctrl=ctrl_live,
                final_fold_keep_window=kw,
                sealed_kv_override=sealed_views.get(kw),
            )
            ap_path = os.path.join(archive_dir, f"{tname}_{pname}.q35a2")
            save_meta = save_archive_v2(
                arch,
                ap_path,
                disk_codec=str(prof.get("disk_codec", "zlib")),
                measure_all_codecs=True,
            )
            saved_paths.append(ap_path)
            prof_results[pname] = {
                "profile_cfg": prof,
                "archive_metrics": arch.metrics,
                "save_meta": save_meta,
            }

        # Live uncompressed BF16 baseline (no window stripping) for apples-to-apples TTFT & accuracy ref
        live_arch_bf16 = QueryableNeuralArchiveV2.from_qwen35_cache(
            pkv_live,
            archive_id=f"{tname}_bf16_live",
            doc_tokens=ingest_stats["doc_tokens"],
            raw_text_bytes=len(raw_doc_bytes),
            kv_quant="bf16",
            kv_group_size=32,
            gdn_rank=0,
            gdn_quant="fp32",
            conv_mode="bf16",
            kv_ctrl=None,
            final_fold_keep_window=None,
        )
        del pkv_live, ctrl_live, sealed_views
        cleanup_cuda_fn()

        base_q = query_from_archive(
            model,
            tok,
            live_arch_bf16,
            template_cache,
            task["query_suffix_ids"],
            max_new_tokens=int(task["max_new_tokens"]),
        )
        base_ok = check_answer_fn(task, base_q["text"])
        baseline_ttft_ms = gz_decomp_ms + ingest_stats["prefill_ms"] + base_q["query_prefill_ms"]
        baseline_total_ms = baseline_ttft_ms + base_q["decode_ms"]
        del live_arch_bf16
        cleanup_cuda_fn()

        # Reload & query EACH compressed v2 archive from disk with ZERO document text!
        for prof in profiles:
            pname = prof["name"]
            ap_path = os.path.join(archive_dir, f"{tname}_{pname}.q35a2")
            arch_loaded, load_meta = load_archive_v2(ap_path)
            q_res = query_from_archive(
                model,
                tok,
                arch_loaded,
                template_cache,
                task["query_suffix_ids"],
                max_new_tokens=int(task["max_new_tokens"]),
            )
            ok = check_answer_fn(task, q_res["text"])
            arch_ttft_ms = load_meta["load_and_unpack_ms"] + q_res["ttft_ms"]
            arch_total_ms = load_meta["load_and_unpack_ms"] + q_res["total_query_ms"]
            est_full_kv_mb = float(arch_loaded.metrics["est_full_kv_bf16_mb"])
            disk_mb = float(load_meta["disk_mb"])
            raw_payload_mb = float(arch_loaded.metrics["payload_mb"])

            prof_results[pname].update({
                "load_meta": load_meta,
                "ok": bool(ok),
                "pred_tail": q_res["text"][-140:],
                "n_tokens": q_res["n_tokens"],
                "dequant_ms": q_res["dequant_ms"],
                "query_prefill_ms": q_res["query_prefill_ms"],
                "decode_ms": q_res["decode_ms"],
                "archive_ttft_ms": round(arch_ttft_ms, 2),
                "archive_total_ms": round(arch_total_ms, 2),
                "ttft_speedup_x": round(baseline_ttft_ms / max(0.01, arch_ttft_ms), 2),
                "total_speedup_x": round(baseline_total_ms / max(0.01, arch_total_ms), 2),
                "vs_full_kv_bf16_compression_x": round(est_full_kv_mb / max(0.001, disk_mb), 2),
                "vs_full_kv_raw_payload_x": round(est_full_kv_mb / max(0.001, raw_payload_mb), 2),
            })
            del arch_loaded
            cleanup_cuda_fn()

        if not keep_archives:
            for sp in saved_paths:
                try:
                    os.remove(sp)
                except OSError:
                    pass

        row = {
            "name": tname,
            "kind": task["kind"],
            "task_family": task["task_family"],
            "doc_tokens": ingest_stats["doc_tokens"],
            "raw_text_mb": round(len(raw_doc_bytes) / (1024 ** 2), 4),
            "gzip_text_mb": round(len(gz_blob) / (1024 ** 2), 4),
            "est_full_kv_bf16_mb": round((ingest_stats["doc_tokens"] * 32768 + 49_500_000) / (1024 ** 2), 3),
            "baseline_gzip_plus_prefill": {
                "ok": bool(base_ok),
                "gzip_decomp_ms": round(gz_decomp_ms, 2),
                "doc_prefill_ms": ingest_stats["prefill_ms"],
                "query_prefill_ms": base_q["query_prefill_ms"],
                "decode_ms": base_q["decode_ms"],
                "ttft_ms": round(baseline_ttft_ms, 2),
                "total_ms": round(baseline_total_ms, 2),
                "n_tokens": base_q["n_tokens"],
            },
            "profiles": prof_results,
        }
        rows.append(row)

        parts = [f"  [{suite_label}:{tname:22s} ({ingest_stats['doc_tokens']:5,}t)] Base={base_ok} ({baseline_ttft_ms:6.0f}ms)"]
        for prof in profiles:
            pname = prof["name"]
            pr = prof_results[pname]
            sm = pr["save_meta"]
            parts.append(
                f"{pname[:14]}={pr['ok']} ({sm['disk_mb']:.2f}MB[zlib]/raw={pr['archive_metrics']['payload_mb']:.2f}MB, "
                f"{pr['vs_full_kv_bf16_compression_x']:.0f}x<FullKV, {pr['archive_ttft_ms']:.0f}ms->{pr['ttft_speedup_x']:.1f}x)"
            )
        print(" | ".join(parts), flush=True)

    def _agg(prof_key: str) -> dict[str, Any]:
        qa_rows = [r for r in rows if r["kind"] == "multihop_qa"]
        ni_rows = [r for r in rows if r["kind"] != "multihop_qa"]
        all_p = [r["profiles"][prof_key] for r in rows]
        n = max(1, len(all_p))
        return {
            "qa_hits": sum(int(r["profiles"][prof_key]["ok"]) for r in qa_rows),
            "qa_total": len(qa_rows),
            "niah_hits": sum(int(r["profiles"][prof_key]["ok"]) for r in ni_rows),
            "niah_total": len(ni_rows),
            "total_hits": sum(int(p["ok"]) for p in all_p),
            "total_tasks": len(all_p),
            "mean_raw_payload_mb": round(sum(p["archive_metrics"]["payload_mb"] for p in all_p) / n, 3),
            "mean_disk_mb": round(sum(p["load_meta"]["disk_mb"] for p in all_p) / n, 3),
            "mean_lzma_disk_mb": round(sum(p["save_meta"].get("lzma_disk_mb", p["load_meta"]["disk_mb"]) for p in all_p) / n, 3),
            "mean_load_unpack_ms": round(sum(p["load_meta"]["load_and_unpack_ms"] for p in all_p) / n, 2),
            "mean_dequant_ms": round(sum(p["dequant_ms"] for p in all_p) / n, 2),
            "mean_ttft_ms": round(sum(p["archive_ttft_ms"] for p in all_p) / n, 2),
            "mean_ttft_speedup_x": round(sum(p["ttft_speedup_x"] for p in all_p) / n, 2),
            "mean_vs_full_kv_x": round(sum(p["vs_full_kv_bf16_compression_x"] for p in all_p) / n, 2),
            "mean_gdn_rel_frob_err": round(sum(p["archive_metrics"]["gdn_rel_frob_err"] for p in all_p) / n, 5),
            "mean_kv_k_snr_db": round(sum(p["archive_metrics"]["kv_k_snr_db"] for p in all_p) / n, 2),
            "mean_kv_v_snr_db": round(sum(p["archive_metrics"]["kv_v_snr_db"] for p in all_p) / n, 2),
        }

    summary: dict[str, Any] = {
        "baseline_qa_hits": sum(int(r["baseline_gzip_plus_prefill"]["ok"]) for r in rows if r["kind"] == "multihop_qa"),
        "baseline_niah_hits": sum(int(r["baseline_gzip_plus_prefill"]["ok"]) for r in rows if r["kind"] != "multihop_qa"),
    }
    for prof in profiles:
        summary[prof["name"]] = _agg(prof["name"])

    # Dedicated diagnosis of table_2hop_math_32k if present
    for r in rows:
        if r["name"] == "table_2hop_math_32k":
            diag: dict[str, Any] = {"baseline_ok": r["baseline_gzip_plus_prefill"]["ok"], "baseline_tokens": r["baseline_gzip_plus_prefill"]["n_tokens"]}
            for prof in profiles:
                pname = prof["name"]
                pr = r["profiles"][pname]
                diag[pname] = {
                    "ok": pr["ok"],
                    "gdn_rank": prof["gdn_rank"],
                    "gdn_rel_frob_err": pr["archive_metrics"]["gdn_rel_frob_err"],
                    "kv_k_snr_db": pr["archive_metrics"]["kv_k_snr_db"],
                    "kv_v_snr_db": pr["archive_metrics"]["kv_v_snr_db"],
                    "n_tokens": pr["n_tokens"],
                    "pred_tail": pr["pred_tail"],
                }
            summary["table_2hop_math_32k_diagnosis"] = diag

    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Track C-2b: Neural Data Compression v2 Breakthrough Benchmark")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-v2", default="adapters/qwen35_salience_v2_prose_2mb_b1.pt")
    ap.add_argument("--ckpt-pure-prose", default="adapters/qwen35_salience_pure_prose_zero_needle_b1.pt")
    ap.add_argument("--out", default="results/intelligence/qwen35_track_c2b_compression_v2.json")
    ap.add_argument("--archive-dir", default="results/intelligence/track_c2b_archives")
    ap.add_argument("--lm-head-mode", default="bf16", choices=("bf16", "w8"), help="'bf16' enables CausalPostNormTTT exact analytical gradient")
    ap.add_argument("--only", default="exp1,exp2,exp3,exp4", help="Comma-separated subset of exp1,exp2,exp3,exp4")
    ap.add_argument("--exp1-bytes", type=int, default=3200)
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()

    selected = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    valid = {"exp1", "exp2", "exp3", "exp4"}
    unknown = selected - valid
    if unknown:
        raise ValueError(f"Unknown --only targets: {sorted(unknown)}; expected subset of {sorted(valid)}")

    # Lazy-import GPU/Triton runtime modules AFTER argparse so `--help` works on CPU-only hosts
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from eval_track_b1_frontier45 import _load_real_prose_docs
    from eval_track_c2_data_compression import (
        _build_long_range_redundancy_corpus,
        _build_python_codebase_corpus,
        _canonical_tokenizable_text,
        _check_task_answer,
        _make_split_archive_tasks,
        _make_template_cache,
    )
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model, tok = load_fast_qwen35_marlin(
        args.model_dir,
        lm_head_mode=args.lm_head_mode,
        cpu_embed_tokens=True,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model.eval()
    dev = _qwen35_device(model)
    bank_v2 = Qwen35LearnedKVBank.load(args.ckpt_v2, device=dev)
    bank_pure_prose = (
        Qwen35LearnedKVBank.load(args.ckpt_pure_prose, device=dev)
        if os.path.isfile(args.ckpt_pure_prose)
        else bank_v2
    )
    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )
    can_ttt = hasattr(model, "lm_head") and isinstance(getattr(model.lm_head, "weight", None), torch.Tensor)
    c2_full_kv_ref = _load_c2_full_kv_ref()

    # =========================================================================
    # EXPERIMENT 1: TRUE BIT-EXACT SHA-256 ROUND-TRIP PROOF OF COMPRESSION v2
    # =========================================================================
    if "exp1" in selected:
        print("\n=== [Exp 1: True Bit-Exact SHA-256 Round-Trip Proof of Compression v2 (Prose + Python)] ===", flush=True)
        unseen_docs_small = _load_real_prose_docs(tok, n_docs=1, target_toks=2048, skip_first=0)
        prose_raw = tok.decode(unseen_docs_small[0][0].tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        with open(os.path.join(ROOT, "qwen35_kv_v2_dedup_pyramid.py"), "r", encoding="utf-8") as f:
            py_raw = f.read()

        exp1_samples = [
            ("unseen_prose_3kb", prose_raw),
            ("python_code_3kb", py_raw),
        ]
        kv_cfg_rt = StreamingKVConfig(
            mode="o1_salience_v2_dedup",
            sink=64,
            window=256,
            m_sal=64,
            fold_trigger=64,
            use_dedup_nms=True,
            tau_cos=0.88,
        )
        coder_v1 = Qwen35O1ArithmeticCoder(model, tok, kv_bank=bank_v2, kv_cfg=kv_cfg_rt)
        coder_v2_nottt = Qwen35O1ArithmeticCoderV2(
            model,
            tok,
            kv_bank=bank_pure_prose,
            kv_cfg=kv_cfg_rt,
            v2_cfg=CompressionV2Config(
                use_causal_temp=True,
                use_suffix_mixer=True,
                use_cache_bias=True,
                use_postnorm_ttt=False,
            ),
        )
        coder_v2_ttt = Qwen35O1ArithmeticCoderV2(
            model,
            tok,
            kv_bank=bank_pure_prose,
            kv_cfg=kv_cfg_rt,
            v2_cfg=CompressionV2Config(
                use_causal_temp=True,
                use_suffix_mixer=True,
                use_cache_bias=True,
                use_postnorm_ttt=bool(can_ttt),
                ttt_rank=16,
                ttt_update_every=256,
                ttt_steps=2,
            ),
        )

        exp1_rows = []
        for s_name, s_raw in exp1_samples:
            canon_txt, canon_ids = _canonical_tokenizable_text(tok, s_raw, max_bytes=int(args.exp1_bytes))
            raw_b = canon_txt.encode("utf-8")
            orig_sha = hashlib.sha256(raw_b).hexdigest()
            classical = benchmark_classical_compressors(raw_b)

            arm_results: dict[str, Any] = {}
            arms = [
                ("v1_o1_salience_v2_dedup", coder_v1),
                ("v2_o1_temp_suffix_cache", coder_v2_nottt),
            ]
            if can_ttt:
                arms.append(("v2_o1_full_with_ttt", coder_v2_ttt))

            for arm_name, coder_obj in arms:
                bs, enc_s = coder_obj.compress_text(canon_txt)
                dec_txt, dec_s = coder_obj.decompress_text(bs)
                dec_sha = hashlib.sha256(dec_txt.encode("utf-8")).hexdigest()
                bit_exact = (dec_txt == canon_txt) and (dec_sha == orig_sha)
                assert bit_exact, f"Bit-exact round-trip FAILED on {s_name} / {arm_name}!"
                assert enc_s["coding_overhead_pct"] < 0.5, (
                    f"Overhead {enc_s['coding_overhead_pct']}% >= 0.5% on {s_name} / {arm_name}!"
                )
                gz_b = classical["gzip_9"]["compressed_bytes"]
                lz_b = classical["lzma_9"]["compressed_bytes"]
                arm_results[arm_name] = {
                    **enc_s,
                    **dec_s,
                    "bit_exact_roundtrip": bit_exact,
                    "vs_gzip9_size_ratio": round(gz_b / max(1, len(bs)), 3),
                    "vs_lzma9_size_ratio": round(lz_b / max(1, len(bs)), 3),
                }
                _cleanup_cuda()

            v1_b = arm_results["v1_o1_salience_v2_dedup"]["total_compressed_bytes"]
            v2_b = arm_results["v2_o1_temp_suffix_cache"]["total_compressed_bytes"]
            v2_gain_pct = round(100.0 * (v1_b - v2_b) / max(1, v1_b), 2)

            row = {
                "sample": s_name,
                "raw_bytes": len(raw_b),
                "n_tokens": len(canon_ids),
                "sha256": orig_sha,
                "classical": classical,
                "arms": arm_results,
                "v2_vs_v1_byte_reduction_pct": v2_gain_pct,
                "all_arms_sha256_exact": all(v["bit_exact_roundtrip"] for v in arm_results.values()),
            }
            exp1_rows.append(row)
            ttt_str = ""
            if "v2_o1_full_with_ttt" in arm_results:
                tb = arm_results["v2_o1_full_with_ttt"]["total_compressed_bytes"]
                ttt_str = f" | v2+TTT={tb:,}B ({len(raw_b)/max(1,tb):.2f}x, EXACT)"
            print(
                f"  [{s_name}] raw={len(raw_b):,}B | gzip={classical['gzip_9']['compressed_bytes']:,}B | "
                f"v1={v1_b:,}B ({len(raw_b)/max(1,v1_b):.2f}x) -> v2={v2_b:,}B ({len(raw_b)/max(1,v2_b):.2f}x, "
                f"{v2_gain_pct:+.2f}% bytes, oh={arm_results['v2_o1_temp_suffix_cache']['coding_overhead_pct']:+.3f}%){ttt_str} | "
                f"ALL_SHA256_EXACT={row['all_arms_sha256_exact']}",
                flush=True,
            )

        _save_merged_atomic(args.out, "exp1_bit_exact_roundtrip_v2", {
            "samples": exp1_rows,
            "all_sha256_exact": all(r["all_arms_sha256_exact"] for r in exp1_rows),
            "peak_vram_mb": _peak_vram_mb(),
        })

    # =========================================================================
    # EXPERIMENT 2: STEP-BY-STEP ABLATION & 3-DOMAIN STREAMING LOSSLESS BENCHMARK
    # =========================================================================
    if "exp2" in selected:
        print("\n=== [Exp 2: Step-by-Step Ablation & Large-Scale Streaming Lossless Benchmark (3 Domains)] ===", flush=True)
        prose_docs = _load_real_prose_docs(tok, n_docs=4, target_toks=8192, skip_first=0)
        prose_ids = [tid for d in prose_docs for tid in d[0].tolist()]
        prose_text = tok.decode(prose_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        py_text, py_ids = _build_python_codebase_corpus(tok, target_tokens=32768)
        lr_text, lr_ids, lr_meta = _build_long_range_redundancy_corpus(
            tok, head_tokens=4096, mid_tokens=16384, tail_tokens=4096
        )

        domains = [
            {
                "name": "unseen_prose_4x8k",
                "raw_bytes": prose_text.encode("utf-8"),
                "segments": [d[0].tolist() for d in prose_docs],
                "tail_window_tokens": 0,
            },
            {
                "name": "python_codebase_32k",
                "raw_bytes": py_text.encode("utf-8"),
                "segments": [py_ids],
                "tail_window_tokens": 0,
            },
            {
                "name": "long_range_redundancy_24k",
                "raw_bytes": lr_text.encode("utf-8"),
                "segments": [lr_ids],
                "tail_window_tokens": 4096,
                "meta": lr_meta,
            },
        ]

        base_kv_cfg = StreamingKVConfig(
            mode="o1_salience_v2_dedup",
            sink=64,
            window=512,
            m_sal=128,
            fold_trigger=128,
            use_dedup_nms=True,
            tau_cos=0.88,
        )

        ablation_arms: list[tuple[str, Any, CompressionV2Config]] = [
            (
                "1_v1_baseline",
                bank_v2,
                CompressionV2Config(use_causal_temp=False, use_suffix_mixer=False, use_cache_bias=False, use_postnorm_ttt=False),
            ),
            (
                "2_plus_pure_prose_b1",
                bank_pure_prose,
                CompressionV2Config(use_causal_temp=False, use_suffix_mixer=False, use_cache_bias=False, use_postnorm_ttt=False),
            ),
            (
                "3_plus_causal_temp",
                bank_pure_prose,
                CompressionV2Config(use_causal_temp=True, use_suffix_mixer=False, use_cache_bias=False, use_postnorm_ttt=False),
            ),
            (
                "4_plus_suffix_mixer",
                bank_pure_prose,
                CompressionV2Config(use_causal_temp=True, use_suffix_mixer=True, use_cache_bias=False, use_postnorm_ttt=False),
            ),
            (
                "5_plus_cache_bias",
                bank_pure_prose,
                CompressionV2Config(use_causal_temp=True, use_suffix_mixer=True, use_cache_bias=True, use_postnorm_ttt=False),
            ),
            (
                "6_plus_postnorm_ttt",
                bank_pure_prose,
                CompressionV2Config(
                    use_causal_temp=True,
                    use_suffix_mixer=True,
                    use_cache_bias=True,
                    use_postnorm_ttt=bool(can_ttt),
                    ttt_rank=16,
                    ttt_update_every=256,
                    ttt_steps=2,
                ),
            ),
        ]

        exp2_results: dict[str, Any] = {}
        for dom in domains:
            dname = dom["name"]
            raw_b = dom["raw_bytes"]
            classical = benchmark_classical_compressors(raw_b)
            fk_ref = c2_full_kv_ref.get(dname)
            fk_str = f" | TrackC2_FullKV={fk_ref['compression_ratio']:.2f}x" if fk_ref else ""
            print(
                f"\n  --- Domain [{dname}] raw={len(raw_b):,}B | "
                f"gzip={classical['gzip_9']['compression_ratio']:.2f}x | "
                f"bz2={classical['bz2_9']['compression_ratio']:.2f}x | "
                f"lzma={classical['lzma_9']['compression_ratio']:.2f}x{fk_str} ---",
                flush=True,
            )

            arm_res: dict[str, Any] = {}
            for arm_name, bank_use, v2_cfg in ablation_arms:
                if arm_name == "6_plus_postnorm_ttt" and not can_ttt:
                    arm_res[arm_name] = {"skipped": True, "reason": "lm_head_mode='w8' has no dense weight for PostNormTTT"}
                    continue

                tot_shannon_bits = 0.0
                tot_q_bits = 0.0
                tot_est_bytes = 0
                tot_toks = 0
                tot_folds = 0
                max_kv_mb = 0.0
                tot_s = 0.0
                tail_info: dict[str, Any] = {}
                last_diag: dict[str, Any] = {}

                for seg_ids in dom["segments"]:
                    r = measure_streaming_code_bits_v2(
                        model,
                        seg_ids,
                        raw_bytes_len=None,
                        kv_cfg=base_kv_cfg,
                        kv_bank=bank_use,
                        v2_cfg=v2_cfg,
                        bos_token_id=bos_id,
                        prefill_chunk=256,
                        is_hybrid_qwen35=True,
                        tail_window_tokens=int(dom["tail_window_tokens"]),
                    )
                    tot_shannon_bits += float(r["shannon_bits"])
                    tot_q_bits += float(r["quant_cdf_bits"])
                    tot_est_bytes += int(r["est_compressed_bytes"])
                    tot_toks += int(r["n_tokens"])
                    tot_folds += int(r["folds"])
                    max_kv_mb = max(max_kv_mb, float(r["fixed_kv_mb"]))
                    tot_s += float(r["elapsed_s"])
                    last_diag = {
                        "final_temperature": r["final_temperature"],
                        "suffix_mixer_stats": r["suffix_mixer_stats"],
                        "cache_bias_stats": r["cache_bias_stats"],
                        "ttt_stats": r["ttt_stats"],
                    }
                    if "tail_window_tokens" in r:
                        tail_info = {
                            "tail_window_tokens": r["tail_window_tokens"],
                            "tail_shannon_bytes": r["tail_shannon_bytes"],
                            "tail_bits_per_token": r["tail_bits_per_token"],
                            "tail_ppl": r["tail_ppl"],
                            "tail_est_bytes": r["tail_est_bytes"],
                        }
                    _cleanup_cuda()

                comp_ratio = round(len(raw_b) / max(1, tot_est_bytes), 4)
                rec = {
                    "n_tokens": tot_toks,
                    "raw_bytes": len(raw_b),
                    "shannon_bits": round(tot_shannon_bits, 2),
                    "shannon_bytes": round(tot_shannon_bits / 8.0, 2),
                    "est_compressed_bytes": tot_est_bytes,
                    "compression_ratio": comp_ratio,
                    "bits_per_byte": round(8.0 * tot_est_bytes / max(1, len(raw_b)), 4),
                    "bits_per_token": round(tot_shannon_bits / max(1, tot_toks), 4),
                    "fixed_kv_mb": round(max_kv_mb, 2),
                    "folds": tot_folds,
                    "elapsed_s": round(tot_s, 2),
                    "tok_per_s": round(tot_toks / max(1e-6, tot_s), 1),
                    "vs_gzip9_ratio": round(classical["gzip_9"]["compressed_bytes"] / max(1, tot_est_bytes), 3),
                    "vs_lzma9_ratio": round(classical["lzma_9"]["compressed_bytes"] / max(1, tot_est_bytes), 3),
                    "vs_full_kv_ratio": round(comp_ratio / float(fk_ref["compression_ratio"]), 4) if fk_ref else None,
                    **tail_info,
                    "diagnostics": last_diag,
                }
                arm_res[arm_name] = rec
                tail_str = f" | tail4k={tail_info['tail_bits_per_token']:.3f} bpt" if tail_info else ""
                fk_tag = f" | {rec['vs_full_kv_ratio']*100:.1f}% FullKV" if rec["vs_full_kv_ratio"] is not None else ""
                print(
                    f"    [{arm_name:24s}] {tot_est_bytes:7,}B ({comp_ratio:5.2f}x, {rec['bits_per_byte']:.3f} bpb) | "
                    f"vs_gzip={rec['vs_gzip9_ratio']:.2f}x vs_lzma={rec['vs_lzma9_ratio']:.2f}x{fk_tag} | "
                    f"KV={max_kv_mb:4.1f}MB | {rec['tok_per_s']:.0f} tok/s{tail_str}",
                    flush=True,
                )

            exp2_results[dname] = {
                "raw_bytes": len(raw_b),
                "meta": dom.get("meta", {}),
                "classical": classical,
                "track_c2_full_kv_ref": fk_ref,
                "arms": arm_res,
            }
            _save_merged_atomic(args.out, "exp2_streaming_lossless_ablation_v2", {
                "domains": exp2_results,
                "peak_vram_mb": _peak_vram_mb(),
            })

    # =========================================================================
    # EXPERIMENT 3: QUERY-READY NEURAL ARCHIVES v2 ABLATION (16k–32k QA + 32k NIAH)
    # =========================================================================
    template_cache = _make_template_cache(model, dev) if ("exp3" in selected or "exp4" in selected) else None

    exp3_profiles = [
        {
            "name": "ultra_compact_192t_gint4_svd4_zeroconv",
            "final_fold_keep_window": 0,
            "kv_quant": "gint4",
            "kv_group_size": 32,
            "gdn_rank": 4,
            "gdn_quant": "int8",
            "conv_mode": "zero",
            "disk_codec": "zlib",
        },
        {
            "name": "balanced_192t_gint4_svd8_int8conv",
            "final_fold_keep_window": 0,
            "kv_quant": "gint4",
            "kv_group_size": 32,
            "gdn_rank": 8,
            "gdn_quant": "int8",
            "conv_mode": "int8",
            "disk_codec": "zlib",
        },
        {
            "name": "high_precision_256t_gint4_svd12_int8conv",
            "final_fold_keep_window": 64,
            "kv_quant": "gint4",
            "kv_group_size": 32,
            "gdn_rank": 12,
            "gdn_quant": "int8",
            "conv_mode": "int8",
            "disk_codec": "zlib",
        },
    ]

    if "exp3" in selected:
        print("\n=== [Exp 3: Query-Ready Neural Archives v2 Ablation (16k–32k QA n=6 + 32k NIAH n=3)] ===", flush=True)
        tasks_16_32k = _make_split_archive_tasks(tok)
        exp3_rows, exp3_summary = _run_archive_suite(
            model=model,
            tok=tok,
            bank_v2=bank_v2,
            template_cache=template_cache,
            tasks=tasks_16_32k,
            profiles=exp3_profiles,
            archive_dir=args.archive_dir,
            keep_archives=bool(args.keep_archives),
            suite_label="Exp3",
            check_answer_fn=_check_task_answer,
            cleanup_cuda_fn=_cleanup_cuda,
        )
        _save_merged_atomic(args.out, "exp3_queryable_archives_v2_16k_32k", {
            "summary": exp3_summary,
            "tasks": exp3_rows,
            "peak_vram_mb": _peak_vram_mb(),
        })
        for prof in exp3_profiles:
            s = exp3_summary[prof["name"]]
            print(
                f"  [Exp 3 Summary | {prof['name']}] QA={s['qa_hits']}/{s['qa_total']} NIAH={s['niah_hits']}/{s['niah_total']} "
                f"| raw={s['mean_raw_payload_mb']:.2f}MB zlib={s['mean_disk_mb']:.2f}MB lzma={s['mean_lzma_disk_mb']:.2f}MB "
                f"| {s['mean_vs_full_kv_x']:.1f}x<FullKV | TTFT={s['mean_ttft_ms']:.1f}ms ({s['mean_ttft_speedup_x']:.1f}x speedup) "
                f"| K/V SNR={s['mean_kv_k_snr_db']:.1f}/{s['mean_kv_v_snr_db']:.1f}dB | GDN_err={s['mean_gdn_rel_frob_err']:.4f}",
                flush=True,
            )

    # =========================================================================
    # EXPERIMENT 4: 64k (65,536-TOKEN) QUERY-READY NEURAL ARCHIVE SCALING
    # =========================================================================
    if "exp4" in selected:
        print("\n=== [Exp 4: 64k (65,536-Token) Query-Ready Neural Archive Scaling Benchmark] ===", flush=True)
        tasks_64k = _make_64k_archive_tasks(tok)
        exp4_profiles = exp3_profiles[:2]  # ultra_compact (~2.2 MB) & balanced (~3.3 MB)
        exp4_rows, exp4_summary = _run_archive_suite(
            model=model,
            tok=tok,
            bank_v2=bank_v2,
            template_cache=template_cache,
            tasks=tasks_64k,
            profiles=exp4_profiles,
            archive_dir=args.archive_dir,
            keep_archives=bool(args.keep_archives),
            suite_label="Exp4-64k",
            check_answer_fn=_check_task_answer,
            cleanup_cuda_fn=_cleanup_cuda,
        )
        _save_merged_atomic(args.out, "exp4_queryable_archives_v2_64k_scaling", {
            "summary": exp4_summary,
            "tasks": exp4_rows,
            "peak_vram_mb": _peak_vram_mb(),
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        })
        for prof in exp4_profiles:
            s = exp4_summary[prof["name"]]
            print(
                f"  [Exp 4 64k Summary | {prof['name']}] QA={s['qa_hits']}/{s['qa_total']} NIAH={s['niah_hits']}/{s['niah_total']} "
                f"| zlib={s['mean_disk_mb']:.2f}MB (raw={s['mean_raw_payload_mb']:.2f}MB) | {s['mean_vs_full_kv_x']:.0f}x<FullKV(~2.05GB) "
                f"| TTFT={s['mean_ttft_ms']:.1f}ms ({s['mean_ttft_speedup_x']:.1f}x speedup!)",
                flush=True,
            )

    print(f"\n[TRACK C-2b COMPLETE] Elapsed={time.perf_counter()-t_all:.1f}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
