"""Stage D-7 (Track C-2h): Better Lossless Compression via `Neural-PPM + LZ77 Exact Run-Pointer +
Online Sparse Logit-Bias SGD + Sliding-2k+Salience` (`eval_track_c2h_better_compression.py`).

Saves incrementally via atomic merged JSON (`tmp` + `os.replace`) to
`results/intelligence/qwen35_track_c2h_neural_ppm.json` (`--only exp1,exp2,exp3`, default all):

  - **Exp 1 — True Bit-Exact `SHA-256 == EXACT` Round-Trip Proof:**
      `enwik8_4kb` (`4,096 B` raw Wikipedia XML), `structured_json_3kb`, and `python_code_3kb` with the
      FULL `Neural-PPM + LZ77 + SparseLogitBias + CausalTemp` stack active across live `O(1)` KV folds!

  - **Exp 2 — Official Hutter Prize `enwik8` `1 MB` Wikipedia (`1,000,000 B`, `269,845` tokens, `data/enwik8_1mb.bin`):**
      Head-to-head beating Stage D-6's `0.663 bpb (12.06x)` & `0.736 bpb (10.88x)`:
        1. `o1_m128_win512_neural_ppm` (`22.7 MB` fixed KV + full Neural-PPM + LZ77 + SparseBias + Temp)
        2. `sliding_2k_sal256_neural_ppm` (`~74 MB` fixed KV, ZERO hard resets + full stack!)
        3. `chunk_reset_4k_neural_ppm` (`128 MB` KV + full stack — targeting `< 0.58 bpb`!)

  - **Exp 3 — 4-Domain Compression Record Push (`22.0 MB` Fixed `O(1)` KV + Full Stack, apples-to-apples with Stage D-1/D-2):**
        1. `structured_json_logs_24k` (prev record `21.70x` -> target `25-35x+`!)
        2. `python_codebase_32k` (prev record `17.34x` -> target `19-24x+`!)
        3. `long_range_crossref_24k` (prev record `16.81x`, Frozen `768 MB` Full-KV = `17.53x` -> target BEATING `768 MB` Full-KV at `22 MB` KV!)
        4. `unseen_prose_4x8k` (prev record `14.17x`, Frozen `256 MB` Full-KV = `14.49x` -> target matching/beating Full-KV!)

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_c2h_better_compression.py \\
      --only exp1,exp2,exp3 --out results/intelligence/qwen35_track_c2h_neural_ppm.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

from qwen35_neural_ppm_compressor import (  # noqa: E402
    NeuralPPMConfig,
    Qwen35NeuralPPMCodec,
    make_kv_config,
    measure_streaming_neural_ppm_bits,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    StreamingKVConfig,
    benchmark_classical_compressors,
)


# Reference numbers from prior stages for clean inline delta reporting
_STAGE_D6_ENWIK8_REF: dict[str, dict[str, float]] = {
    "chunk_reset_4k_raw": {"bits_per_byte": 0.663, "compression_ratio": 12.06, "fixed_kv_mb": 128.0},
    "o1_m128_win512_temp_suffix": {"bits_per_byte": 0.736, "compression_ratio": 10.88, "fixed_kv_mb": 22.7},
}

_PRIOR_4DOMAIN_REF: dict[str, dict[str, float]] = {
    "structured_json_logs_24k": {"prev_o1_record_x": 21.70},
    "python_codebase_32k": {"prev_o1_record_x": 17.34},
    "long_range_crossref_24k": {"prev_o1_record_x": 16.81, "frozen_full_kv_x": 17.53, "frozen_full_kv_mb": 768.0},
    "unseen_prose_4x8k": {"prev_o1_record_x": 14.17, "frozen_full_kv_x": 14.49, "frozen_full_kv_mb": 256.0},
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


def _canonicalize_utf8_bpe(tok: Any, raw_bytes: bytes) -> tuple[str, bytes, list[int], bool]:
    """Decode UTF-8 (trimming trailing incomplete codepoint) and verify exact BPE bijection."""
    rb = raw_bytes
    while rb:
        try:
            text = rb.decode("utf-8")
            break
        except UnicodeDecodeError:
            rb = rb[:-1]
    ids = tok.encode(text, add_special_tokens=False)
    decoded = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    bpe_exact = decoded.encode("utf-8") == rb
    if not bpe_exact:
        text = decoded
        rb = text.encode("utf-8")
        ids = tok.encode(text, add_special_tokens=False)
        decoded2 = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert decoded2 == text, "BPE canonicalization did not stabilize!"
    return text, rb, ids, bpe_exact


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage D-7 (Track C-2h): Better Lossless Compression via Neural-PPM + LZ77 + SparseBias + Sliding-2k+Salience"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-v2", default=os.path.join(ROOT, "adapters", "qwen35_salience_v2_prose_2mb_b1.pt"))
    ap.add_argument("--enwik-path", default=os.path.join(ROOT, "data", "enwik8_1mb.bin"))
    ap.add_argument("--max-enwik-bytes", type=int, default=1_000_000)
    ap.add_argument("--exp1-enwik-bytes", type=int, default=4096)
    ap.add_argument("--exp1-other-bytes", type=int, default=3072)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--only", default="exp1,exp2,exp3", help="Comma-separated subset of exp1,exp2,exp3")
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2h_neural_ppm.json"),
    )
    args = ap.parse_args()

    selected = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    valid = {"exp1", "exp2", "exp3"}
    unknown = selected - valid
    if unknown:
        raise ValueError(f"Unknown --only targets: {sorted(unknown)}; expected subset of {sorted(valid)}")

    # Lazy-import GPU/Triton runtime & corpus helpers AFTER argparse so `--help` works on CPU-only hosts!
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from eval_track_b1_frontier45 import _load_real_prose_docs
    from eval_track_c2_data_compression import (
        _build_long_range_redundancy_corpus,
        _build_python_codebase_corpus,
        _canonical_tokenizable_text,
    )
    from eval_track_c2c_compression_optimal_6domains import build_eval_structured_json_logs
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    # 100% compatible with w8 Marlin lm_head (zero backprop!)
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
    bank_v2 = Qwen35LearnedKVBank.load(args.ckpt_v2, device=dev)
    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )

    full_nppm_cfg = NeuralPPMConfig(
        use_causal_temp=True,
        use_neural_ppm=True,
        use_lz77_pointer=True,
        use_sparse_logit_bias=True,
    )

    # =========================================================================
    # EXP 1: TRUE BIT-EXACT SHA-256 ROUND-TRIP PROOF (`enwik8_4kb`, JSON, Python)
    # =========================================================================
    if "exp1" in selected:
        print(
            "\n=== [Exp 1: True Bit-Exact SHA-256 Round-Trip Proof (Neural-PPM + LZ77 + SparseBias + CausalTemp)] ===",
            flush=True,
        )
        with open(args.enwik_path, "rb") as f:
            enwik_4k_raw = f.read(int(args.exp1_enwik_bytes))
        enwik_4k_txt, enwik_4k_bytes, enwik_4k_ids, _ = _canonicalize_utf8_bpe(tok, enwik_4k_raw)

        json_small_txt, _, _ = build_eval_structured_json_logs(tok, target_tokens=2048, seed=202609)
        json_3k_txt, json_3k_ids = _canonical_tokenizable_text(tok, json_small_txt, max_bytes=int(args.exp1_other_bytes))

        with open(os.path.join(ROOT, "qwen35_kv_v2_dedup_pyramid.py"), "r", encoding="utf-8") as f:
            py_src = f.read()
        py_3k_txt, py_3k_ids = _canonical_tokenizable_text(tok, py_src, max_bytes=int(args.exp1_other_bytes))

        exp1_samples = [
            ("enwik8_4kb", enwik_4k_txt, enwik_4k_ids),
            ("structured_json_3kb", json_3k_txt, json_3k_ids),
            ("python_code_3kb", py_3k_txt, py_3k_ids),
        ]

        # Compact O(1) KV config so multiple real KV folds fire during 3-4 KB round-trip!
        kv_cfg_rt = StreamingKVConfig(
            mode="o1_salience_v2_dedup",
            sink=64,
            window=256,
            m_sal=64,
            fold_trigger=64,
            use_dedup_nms=True,
            tau_cos=0.88,
        )
        codec_rt = Qwen35NeuralPPMCodec(
            model,
            tok,
            kv_bank=bank_v2,
            kv_cfg=kv_cfg_rt,
            nppm_cfg=full_nppm_cfg,
            is_hybrid_qwen35=True,
        )

        exp1_rows: list[dict[str, Any]] = []
        for s_name, s_txt, s_ids in exp1_samples:
            raw_b = s_txt.encode("utf-8")
            orig_sha = hashlib.sha256(raw_b).hexdigest()
            classical = benchmark_classical_compressors(raw_b)

            bitstream, enc_s = codec_rt.compress_text(s_txt)
            dec_txt, dec_s = codec_rt.decompress_text(bitstream)
            dec_sha = hashlib.sha256(dec_txt.encode("utf-8")).hexdigest()
            exact = (dec_txt == s_txt) and (dec_sha == orig_sha)
            assert exact, f"Bit-exact SHA-256 round-trip FAILED on {s_name}!"

            gz_b = classical["gzip_9"]["compressed_bytes"]
            lz_b = classical["lzma_9"]["compressed_bytes"]
            row = {
                "sample": s_name,
                "raw_bytes": len(raw_b),
                "n_tokens": len(s_ids),
                "sha256": orig_sha,
                "sha256_exact": exact,
                "compressed_bytes": len(bitstream),
                "compression_ratio": round(len(raw_b) / max(1, len(bitstream)), 4),
                "bits_per_byte": round(8.0 * len(bitstream) / max(1, len(raw_b)), 4),
                "coding_overhead_pct": enc_s["coding_overhead_pct"],
                "folds": enc_s["folds"],
                "vs_gzip9_ratio": round(gz_b / max(1, len(bitstream)), 3),
                "vs_lzma9_ratio": round(lz_b / max(1, len(bitstream)), 3),
                "classical": classical,
                "enc_stats": enc_s,
                "dec_stats": dec_s,
            }
            exp1_rows.append(row)
            print(
                f"  [{s_name:20s}] raw={len(raw_b):,}B -> NeuralPPM={len(bitstream):,}B "
                f"({row['compression_ratio']:.2f}x, {row['bits_per_byte']:.3f} bpb, oh={row['coding_overhead_pct']:+.3f}%, "
                f"folds={row['folds']}, {row['vs_gzip9_ratio']:.2f}x<gzip, {row['vs_lzma9_ratio']:.2f}x<lzma) | "
                f"SHA256_EXACT={exact}",
                flush=True,
            )
            _cleanup_cuda()

        _save_merged_atomic(args.out, "exp1_bit_exact_roundtrip", {
            "samples": exp1_rows,
            "all_sha256_exact": all(r["sha256_exact"] for r in exp1_rows),
            "peak_vram_mb": _peak_vram_mb(),
        })

    # =========================================================================
    # EXP 2: OFFICIAL HUTTER PRIZE enwik8 1 MB WIKIPEDIA BENCHMARK
    # =========================================================================
    if "exp2" in selected:
        print(
            "\n=== [Exp 2: Official Hutter Prize enwik8 1 MB Wikipedia (Neural-PPM + LZ77 + SparseBias + Sliding-2k)] ===",
            flush=True,
        )
        with open(args.enwik_path, "rb") as f:
            raw_enwik = f.read(int(args.max_enwik_bytes))
        enwik_txt, enwik_bytes, enwik_ids, enwik_bpe_exact = _canonicalize_utf8_bpe(tok, raw_enwik)
        enwik_sha = hashlib.sha256(enwik_bytes).hexdigest()
        enwik_cls = benchmark_classical_compressors(enwik_bytes)
        gz_b = enwik_cls["gzip_9"]["compressed_bytes"]
        bz_b = enwik_cls["bz2_9"]["compressed_bytes"]
        lz_b = enwik_cls["lzma_9"]["compressed_bytes"]
        best_cls_b = min(gz_b, bz_b, lz_b)

        print(
            f"  enwik8_1mb: {len(enwik_bytes):,}B | {len(enwik_ids):,} tokens | bpe_exact={enwik_bpe_exact} | "
            f"gzip-9={8*gz_b/len(enwik_bytes):.3f} bpb | bz2-9={8*bz_b/len(enwik_bytes):.3f} bpb | "
            f"lzma-9={8*lz_b/len(enwik_bytes):.3f} bpb\n"
            f"  Stage D-6 Ref: o1_temp_suffix=0.736 bpb (10.88x, 22.7MB KV) | chunk_reset_4k=0.663 bpb (12.06x, 128MB KV)",
            flush=True,
        )

        enwik_arms = [
            (
                "o1_m128_win512_neural_ppm",
                bank_v2,
                make_kv_config("o1_salience_v2_dedup", sink=64, window=512, m_sal=128, fold_trigger=128),
            ),
            (
                "sliding_2k_sal256_neural_ppm",
                bank_v2,
                make_kv_config("sliding_2k_salience_256", sink=64, window=2048, m_sal=256, fold_trigger=256),
            ),
            (
                "chunk_reset_4k_neural_ppm",
                None,
                make_kv_config("chunk_reset_4k", chunk_reset_len=4096),
            ),
        ]

        exp2_arms: dict[str, Any] = {}
        for arm_name, bank_use, kv_cfg in enwik_arms:
            t0 = time.perf_counter()
            r = measure_streaming_neural_ppm_bits(
                model,
                enwik_ids,
                raw_bytes_len=len(enwik_bytes),
                kv_cfg=kv_cfg,
                kv_bank=bank_use,
                nppm_cfg=full_nppm_cfg,
                bos_token_id=bos_id,
                prefill_chunk=int(args.prefill_chunk),
                is_hybrid_qwen35=True,
            )
            est_b = int(r["est_compressed_bytes"])
            bpb = 8.0 * est_b / max(1, len(enwik_bytes))
            ratio = len(enwik_bytes) / max(1, est_b)
            wall_s = time.perf_counter() - t0
            kv_mb = float(r.get("fixed_kv_mb", 0.0))
            tok_s = float(r.get("tok_per_s", len(enwik_ids) / max(1e-6, wall_s)))

            entry = {
                **r,
                "est_compressed_bytes": est_b,
                "compression_ratio": round(ratio, 4),
                "bits_per_byte": round(bpb, 4),
                "vs_gzip9_ratio": round(gz_b / max(1, est_b), 3),
                "vs_bz2_9_ratio": round(bz_b / max(1, est_b), 3),
                "vs_lzma9_ratio": round(lz_b / max(1, est_b), 3),
                "vs_best_classical_ratio": round(best_cls_b / max(1, est_b), 3),
                "delta_bpb_vs_d6_o1": round(bpb - _STAGE_D6_ENWIK8_REF["o1_m128_win512_temp_suffix"]["bits_per_byte"], 4),
                "delta_bpb_vs_d6_4k": round(bpb - _STAGE_D6_ENWIK8_REF["chunk_reset_4k_raw"]["bits_per_byte"], 4),
                "fixed_kv_mb": round(kv_mb, 2),
                "tok_s": round(tok_s, 1),
                "wall_s": round(wall_s, 2),
            }
            exp2_arms[arm_name] = entry
            print(
                f"  [{arm_name:30s}] {est_b:7,d}B ({ratio:5.2f}x, {bpb:.3f} bpb) | "
                f"d_vs_D6_o1={entry['delta_bpb_vs_d6_o1']:+.3f} d_vs_D6_4k={entry['delta_bpb_vs_d6_4k']:+.3f} | "
                f"vs_lzma={entry['vs_lzma9_ratio']:.2f}x | KV={kv_mb:.1f}MB | "
                f"{tok_s:.0f} tok/s (cpu_mix={r['cpu_mixer_bias_s']:.1f}s, wall={wall_s:.1f}s)",
                flush=True,
            )
            _save_merged_atomic(args.out, "exp2_enwik8_1mb_wikipedia", {
                "corpus_meta": {
                    "source": "Official Hutter Prize enwik8 1 MB Wikipedia XML",
                    "path": args.enwik_path,
                    "raw_bytes": len(enwik_bytes),
                    "n_tokens": len(enwik_ids),
                    "bpe_bit_exact": enwik_bpe_exact,
                    "sha256": enwik_sha,
                    "classical": enwik_cls,
                },
                "stage_d6_reference": _STAGE_D6_ENWIK8_REF,
                "arms": exp2_arms,
            })
            _cleanup_cuda()

    # =========================================================================
    # EXP 3: 4-DOMAIN COMPRESSION RECORD PUSH (22.0 MB Fixed O(1) KV + Full Stack)
    # =========================================================================
    if "exp3" in selected:
        print(
            "\n=== [Exp 3: 4-Domain Compression Record Push (22.0 MB Fixed O(1) KV + Full Neural-PPM Stack)] ===",
            flush=True,
        )
        json_txt, json_ids, json_prov = build_eval_structured_json_logs(tok, target_tokens=24576, seed=202609)
        py_txt, py_ids = _build_python_codebase_corpus(tok, target_tokens=32768)
        lr_txt, lr_ids, lr_meta = _build_long_range_redundancy_corpus(
            tok, head_tokens=4096, mid_tokens=16384, tail_tokens=4096
        )
        prose_docs = _load_real_prose_docs(tok, n_docs=4, target_toks=8192, skip_first=0)
        prose_ids = [tid for d in prose_docs for tid in d[0].tolist()]
        prose_txt = tok.decode(prose_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        domains = [
            {
                "name": "structured_json_logs_24k",
                "raw_bytes": json_txt.encode("utf-8"),
                "segments": [json_ids],
                "tail_window_tokens": 0,
                "meta": json_prov,
            },
            {
                "name": "python_codebase_32k",
                "raw_bytes": py_txt.encode("utf-8"),
                "segments": [py_ids],
                "tail_window_tokens": 0,
            },
            {
                "name": "long_range_crossref_24k",
                "raw_bytes": lr_txt.encode("utf-8"),
                "segments": [lr_ids],
                "tail_window_tokens": 4096,
                "meta": lr_meta,
            },
            {
                "name": "unseen_prose_4x8k",
                "raw_bytes": prose_txt.encode("utf-8"),
                "segments": [d[0].tolist() for d in prose_docs],
                "tail_window_tokens": 0,
            },
        ]

        kv_cfg_o1 = make_kv_config("o1_salience_v2_dedup", sink=64, window=512, m_sal=128, fold_trigger=128)
        exp3_results: dict[str, Any] = {}

        for dom in domains:
            dname = dom["name"]
            raw_b = dom["raw_bytes"]
            classical = benchmark_classical_compressors(raw_b)
            ref = _PRIOR_4DOMAIN_REF[dname]

            tot_shannon_bits = 0.0
            tot_q_bits = 0.0
            tot_est_bytes = 0
            tot_toks = 0
            tot_folds = 0
            max_kv_mb = 0.0
            tot_s = 0.0
            tot_cpu_s = 0.0
            tail_info: dict[str, Any] = {}
            last_diag: dict[str, Any] = {}

            for seg_ids in dom["segments"]:
                r = measure_streaming_neural_ppm_bits(
                    model,
                    seg_ids,
                    raw_bytes_len=None,
                    kv_cfg=kv_cfg_o1,
                    kv_bank=bank_v2,
                    nppm_cfg=full_nppm_cfg,
                    bos_token_id=bos_id,
                    prefill_chunk=int(args.prefill_chunk),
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
                tot_cpu_s += float(r["cpu_mixer_bias_s"])
                last_diag = {
                    "final_temperature": r["final_temperature"],
                    "sparse_bias_stats": r["sparse_bias_stats"],
                    "neural_ppm_stats": r["neural_ppm_stats"],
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

            ratio = len(raw_b) / max(1, tot_est_bytes)
            bpb = 8.0 * tot_est_bytes / max(1, len(raw_b))
            gz_b = classical["gzip_9"]["compressed_bytes"]
            lz_b = classical["lzma_9"]["compressed_bytes"]
            prev_rec = float(ref["prev_o1_record_x"])
            fk_x = ref.get("frozen_full_kv_x")

            dom_entry = {
                "raw_bytes": len(raw_b),
                "n_tokens": tot_toks,
                "sha256": hashlib.sha256(raw_b).hexdigest(),
                "classical": classical,
                "reference": ref,
                "o1_neural_ppm": {
                    "est_compressed_bytes": tot_est_bytes,
                    "shannon_bits": round(tot_shannon_bits, 3),
                    "shannon_bytes": round(tot_shannon_bits / 8.0, 2),
                    "quant_cdf_bits": round(tot_q_bits, 3),
                    "compression_ratio": round(ratio, 4),
                    "bits_per_byte": round(bpb, 4),
                    "bits_per_token": round(tot_shannon_bits / max(1, tot_toks), 4),
                    "vs_gzip9_ratio": round(gz_b / max(1, tot_est_bytes), 3),
                    "vs_lzma9_ratio": round(lz_b / max(1, tot_est_bytes), 3),
                    "gain_vs_prev_o1_record_x": round(ratio - prev_rec, 4),
                    "beats_prev_o1_record": ratio > prev_rec,
                    **({"beats_frozen_full_kv": ratio > float(fk_x), "delta_vs_full_kv_x": round(ratio - float(fk_x), 4)} if fk_x is not None else {}),
                    "folds": tot_folds,
                    "fixed_kv_mb": round(max_kv_mb, 2),
                    "elapsed_s": round(tot_s, 2),
                    "cpu_mixer_bias_s": round(tot_cpu_s, 2),
                    "tok_per_s": round(tot_toks / max(1e-6, tot_s), 1),
                    **tail_info,
                    "diagnostics": last_diag,
                },
            }
            exp3_results[dname] = dom_entry
            fk_msg = f" | FullKV={fk_x:.2f}x (beats={ratio > fk_x})" if fk_x is not None else ""
            print(
                f"  [{dname:24s}] {tot_est_bytes:6,d}B ({ratio:5.2f}x, {bpb:.3f} bpb) | "
                f"prev_O1={prev_rec:.2f}x ({ratio - prev_rec:+.2f}x){fk_msg} | "
                f"vs_lzma={gz_b/max(1,tot_est_bytes):.2f}x(gz)/{lz_b/max(1,tot_est_bytes):.2f}x(lz) | "
                f"KV={max_kv_mb:.1f}MB | {tot_toks/max(1e-6,tot_s):.0f} tok/s",
                flush=True,
            )
            _save_merged_atomic(args.out, "exp3_4domain_record_push", exp3_results)

    _save_merged_atomic(args.out, "summary", {
        "status": "complete",
        "selected": sorted(selected),
        "peak_vram_mb": _peak_vram_mb(),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(
        f"\n[Stage D-7 Track C-2h COMPLETE] Peak VRAM={_peak_vram_mb():.1f}MB | "
        f"Elapsed={time.perf_counter() - t_all:.1f}s -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
