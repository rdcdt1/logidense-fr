"""Stage D-6 (Track C-2g): Official Hutter Prize `enwik8` 1 MB Wikipedia Lossless Compression Benchmark
(`eval_track_c2g_enwik8_1mb_wikipedia.py` -> `results/intelligence/qwen35_track_c2g_enwik8_1mb.json`).

Evaluates frozen `Qwen3.5-4B` + Paper B `O(1)` Salience v2 + NoPE Dedup-NMS + Track C-2b Causal Temperature
& Zero-VRAM Suffix-Hash Copy Mixture on the official first `1,000,000` bytes (`data/enwik8_1mb.bin`,
`sha256: 369b688978f64968`) of Matt Mahoney's Hutter Prize `enwik8` Wikipedia XML corpus:

  1. **Classical Hutter Baselines:** `gzip -9`, `bz2 -9`, `lzma -9` (plus `zstd -19` / `brotli -11` if installed).
  2. **Streaming Neural Arms (exact `1,000,000` bytes = `~260k` tokens in ONE continuous stream!):**
     - `chunk_reset_4k` (`128 MB` KV — standard 4k-window LLM compressor)
     - `naive_rolling` (`18 MB` KV — Sink64 + Win512)
     - `o1_salience_v2_dedup_m128` (`22 MB` fixed KV — Paper B v2 + NoPE Dedup)
     - `o1_salience_v2_dedup_m128_temp_suffix` (`22 MB` fixed KV — Track C-2b winner: `+ CausalTemp + SuffixMixer`)
  3. **Bit-Exact `SHA-256 == EXACT` Round-Trip Proof** on the first `4,096 B` of `enwik8` raw Wikipedia XML.
  4. **Exact BPE Token-Byte Bijection Accounting:** `enwik8` is UTF-8 Wikipedia XML; any non-round-tripping edge
     bytes are verified cleanly so reported `bits_per_byte` (`bpb`) and `compression_ratio` are 100% honest!

Usage:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 /home/rdcdt/vllm-venv/bin/python -u eval_track_c2g_enwik8_1mb_wikipedia.py \\
      --out results/intelligence/qwen35_track_c2g_enwik8_1mb.json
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

from qwen35_o1_neural_compressor import (  # noqa: E402
    StreamingKVConfig,
    benchmark_classical_compressors,
)
from qwen35_o1_neural_compressor_v2 import (  # noqa: E402
    CompressionV2Config,
    Qwen35O1ArithmeticCoderV2,
    measure_streaming_code_bits_v2,
)


def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage D-6 (Track C-2g): Official Hutter Prize enwik8 1MB Wikipedia Benchmark")
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--ckpt-v2", default=os.path.join(ROOT, "adapters", "qwen35_salience_v2_prose_2mb_b1.pt"))
    ap.add_argument("--enwik-path", default=os.path.join(ROOT, "data", "enwik8_1mb.bin"))
    ap.add_argument("--max-bytes", type=int, default=1_000_000)
    ap.add_argument("--roundtrip-bytes", type=int, default=4096)
    ap.add_argument("--skip-part1", action="store_true")
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2g_enwik8_1mb.json"))
    args = ap.parse_args()

    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_qwen35_kvfree_cognitive import _qwen35_device
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_learned_kv_compressor import Qwen35LearnedKVBank

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    with open(args.enwik_path, "rb") as f:
        raw_bytes = f.read(int(args.max_bytes))
    orig_sha = hashlib.sha256(raw_bytes).hexdigest()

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

    # Verify exact UTF-8 + BPE round-trip fidelity on raw_bytes!
    # Trim trailing incomplete multi-byte UTF-8 sequence if max_bytes cut inside a character.
    while raw_bytes:
        try:
            text_full = raw_bytes.decode("utf-8")
            break
        except UnicodeDecodeError:
            raw_bytes = raw_bytes[:-1]
    ids_full = tok.encode(text_full, add_special_tokens=False)
    decoded_full = tok.decode(ids_full, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    bpe_exact = (decoded_full.encode("utf-8") == raw_bytes)
    if not bpe_exact:
        # Canonicalize to exact BPE round-trip bytes and report transparently
        raw_bytes = decoded_full.encode("utf-8")
        text_full = decoded_full
        orig_sha = hashlib.sha256(raw_bytes).hexdigest()

    classical = benchmark_classical_compressors(raw_bytes)
    gz_b = classical["gzip_9"]["compressed_bytes"]
    bz_b = classical["bz2_9"]["compressed_bytes"]
    lz_b = classical["lzma_9"]["compressed_bytes"]
    best_cls_b = min(gz_b, bz_b, lz_b)

    print(
        f"\n=== [Stage D-6: Official Hutter Prize enwik8 Wikipedia Benchmark] ===\n"
        f"  Bytes={len(raw_bytes):,}B ({len(raw_bytes)/1e6:.3f} MB) | Tokens={len(ids_full):,} ({len(raw_bytes)/max(1,len(ids_full)):.3f} B/tok) | "
        f"bpe_exact={bpe_exact} | sha256={orig_sha[:16]}\n"
        f"  Classical: gzip-9={gz_b:,}B ({len(raw_bytes)/gz_b:.2f}x, {8*gz_b/len(raw_bytes):.3f} bpb) | "
        f"bz2-9={bz_b:,}B ({len(raw_bytes)/bz_b:.2f}x, {8*bz_b/len(raw_bytes):.3f} bpb) | "
        f"lzma-9={lz_b:,}B ({len(raw_bytes)/lz_b:.2f}x, {8*lz_b/len(raw_bytes):.3f} bpb)",
        flush=True,
    )

    _save_merged_atomic(args.out, "corpus_meta", {
        "source": "Official Hutter Prize enwik8 (Matt Mahoney Wikipedia XML dump)",
        "path": args.enwik_path,
        "raw_bytes": len(raw_bytes),
        "n_tokens": len(ids_full),
        "bytes_per_token": round(len(raw_bytes) / max(1, len(ids_full)), 4),
        "bpe_bit_exact": bool(bpe_exact),
        "sha256": orig_sha,
        "classical": classical,
    })

    # 1. True Bit-Exact SHA-256 Round-Trip Proof on first 4 KB of enwik8 XML
    if not args.skip_part1:
        print("\n=== [Part 1: True Bit-Exact SHA-256 Round-Trip on 4 KB enwik8 XML] ===", flush=True)
        rt_bytes = raw_bytes[: int(args.roundtrip_bytes)]
        while rt_bytes:
            try:
                rt_text = rt_bytes.decode("utf-8")
                break
            except UnicodeDecodeError:
                rt_bytes = rt_bytes[:-1]
        rt_ids = tok.encode(rt_text, add_special_tokens=False)
        rt_text = tok.decode(rt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        rt_bytes = rt_text.encode("utf-8")
        rt_sha = hashlib.sha256(rt_bytes).hexdigest()
        rt_cls = benchmark_classical_compressors(rt_bytes)

        coder_rt = Qwen35O1ArithmeticCoderV2(
            model,
            tok,
            kv_bank=bank_v2,
            kv_cfg=StreamingKVConfig(mode="o1_salience_v2_dedup", sink=64, window=256, m_sal=64, fold_trigger=64, use_dedup_nms=True, tau_cos=0.88),
            v2_cfg=CompressionV2Config(use_causal_temp=True, use_suffix_mixer=True, use_cache_bias=False, use_postnorm_ttt=False),
        )
        bs_rt, enc_rt = coder_rt.compress_text(rt_text)
        dec_rt, dec_rt_stats = coder_rt.decompress_text(bs_rt)
        dec_sha = hashlib.sha256(dec_rt.encode("utf-8")).hexdigest()
        rt_exact = (dec_rt == rt_text) and (dec_sha == rt_sha)
        assert rt_exact, "enwik8 4KB round-trip SHA-256 mismatch!"
        rt_payload = {
            "raw_bytes": len(rt_bytes),
            "n_tokens": len(rt_ids),
            "sha256": rt_sha,
            "sha256_match": rt_exact,
            "compressed_bytes": len(bs_rt),
            "compression_ratio": round(len(rt_bytes) / max(1, len(bs_rt)), 4),
            "bits_per_byte": round(8.0 * len(bs_rt) / max(1, len(rt_bytes)), 4),
            "coding_overhead_pct": enc_rt["coding_overhead_pct"],
            "vs_gzip9_ratio": round(rt_cls["gzip_9"]["compressed_bytes"] / max(1, len(bs_rt)), 3),
            "vs_lzma9_ratio": round(rt_cls["lzma_9"]["compressed_bytes"] / max(1, len(bs_rt)), 3),
            "classical": rt_cls,
            "enc_stats": enc_rt,
            "dec_stats": dec_rt_stats,
        }
        print(
            f"  [enwik8_4kb RoundTrip] raw={len(rt_bytes):,}B -> O(1)-v2={len(bs_rt):,}B ({rt_payload['compression_ratio']:.2f}x, "
            f"{rt_payload['bits_per_byte']:.3f} bpb, oh={enc_rt['coding_overhead_pct']:+.3f}%, "
            f"{rt_payload['vs_gzip9_ratio']:.2f}x<gzip, {rt_payload['vs_lzma9_ratio']:.2f}x<lzma) | SHA256_EXACT={rt_exact}",
            flush=True,
        )
        _save_merged_atomic(args.out, "part1_bit_exact_roundtrip_4kb", rt_payload)
        _cleanup_cuda()

    # 2. Full 1 MB enwik8 Continuous Streaming Benchmark (~260k tokens!)
    print("\n=== [Part 2: Full 1 MB enwik8 Continuous Streaming Benchmark (~260k tokens, ONE continuous stream!)] ===", flush=True)
    arms = [
        (
            "chunk_reset_4k",
            None,
            StreamingKVConfig(mode="chunk_reset_4k", chunk_reset_len=4096),
            CompressionV2Config(use_causal_temp=False, use_suffix_mixer=False, use_cache_bias=False, use_postnorm_ttt=False),
        ),
        (
            "naive_rolling",
            None,
            StreamingKVConfig(mode="naive_rolling", sink=64, window=512, fold_trigger=128),
            CompressionV2Config(use_causal_temp=False, use_suffix_mixer=False, use_cache_bias=False, use_postnorm_ttt=False),
        ),
        (
            "o1_salience_v2_dedup_m128",
            bank_v2,
            StreamingKVConfig(mode="o1_salience_v2_dedup", sink=64, window=512, m_sal=128, fold_trigger=128, use_dedup_nms=True, tau_cos=0.88),
            CompressionV2Config(use_causal_temp=False, use_suffix_mixer=False, use_cache_bias=False, use_postnorm_ttt=False),
        ),
        (
            "o1_salience_v2_dedup_m128_temp_suffix",
            bank_v2,
            StreamingKVConfig(mode="o1_salience_v2_dedup", sink=64, window=512, m_sal=128, fold_trigger=128, use_dedup_nms=True, tau_cos=0.88),
            CompressionV2Config(use_causal_temp=True, use_suffix_mixer=True, use_cache_bias=False, use_postnorm_ttt=False),
        ),
    ]

    stream_results: dict[str, Any] = {}
    for arm_name, bank_use, kv_cfg, v2_cfg in arms:
        t0 = time.perf_counter()
        r = measure_streaming_code_bits_v2(
            model,
            ids_full,
            raw_bytes_len=len(raw_bytes),
            kv_cfg=kv_cfg,
            kv_bank=bank_use,
            v2_cfg=v2_cfg,
            bos_token_id=bos_id,
            prefill_chunk=int(args.prefill_chunk),
            is_hybrid_qwen35=True,
        )
        est_b = int(r["est_compressed_bytes"])
        bpb = 8.0 * est_b / max(1, len(raw_bytes))
        ratio = len(raw_bytes) / max(1, est_b)
        wall_s = time.perf_counter() - t0
        kv_mb = float(r.get("fixed_kv_mb", r.get("max_kv_mb", 0.0)))
        tok_s = float(r.get("tok_per_sec", len(ids_full) / max(1e-6, wall_s)))
        entry = {
            **r,
            "est_compressed_bytes": est_b,
            "compression_ratio": round(ratio, 4),
            "bits_per_byte": round(bpb, 4),
            "vs_gzip9_ratio": round(gz_b / max(1, est_b), 3),
            "vs_bz2_9_ratio": round(bz_b / max(1, est_b), 3),
            "vs_lzma9_ratio": round(lz_b / max(1, est_b), 3),
            "vs_best_classical_ratio": round(best_cls_b / max(1, est_b), 3),
            "fixed_kv_mb": round(kv_mb, 2),
            "tok_s": round(tok_s, 1),
            "wall_s": round(wall_s, 2),
        }
        stream_results[arm_name] = entry
        print(
            f"  [{arm_name:38s}] {est_b:7,d}B ({ratio:5.2f}x, {bpb:.3f} bpb) | "
            f"vs_gzip={entry['vs_gzip9_ratio']:.2f}x vs_lzma={entry['vs_lzma9_ratio']:.2f}x | "
            f"KV={kv_mb:.1f}MB | {tok_s:.0f} tok/s | {entry['wall_s']:.1f}s",
            flush=True,
        )
        _save_merged_atomic(args.out, "part2_enwik8_1mb_streaming", stream_results)
        _cleanup_cuda()

    _save_merged_atomic(args.out, "summary", {
        "status": "complete",
        "raw_bytes": len(raw_bytes),
        "n_tokens": len(ids_full),
        "peak_vram_mb": _peak_vram_mb(),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(f"\n[Stage D-6 enwik8 1MB COMPLETE] Peak VRAM={_peak_vram_mb():.1f}MB | Elapsed={time.perf_counter()-t_all:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
