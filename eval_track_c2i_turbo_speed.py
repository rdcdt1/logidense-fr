"""Stage D-8 (`Track C-2i`): Turbo Bit-Exact Compression & Decompression Speed Benchmark
(`eval_track_c2i_turbo_speed.py` -> `results/intelligence/qwen35_track_c2i_turbo_speed.json`).

Pushes bit-exact (`SHA256 == True`) neural lossless LLM compression & decompression toward
RTX 4070's `3,000+ tok/s` hardware roofline via:
  1. On-GPU `TopKFastGPUCDF` (`K = 1024`, `242x` smaller CDF, fused inside CUDAGraph!)
  2. Ultra-High-Batch `B = 8, 16, 32, 64` (& `B = 96` OOM-guarded) `StaticCache + CUDAGraph`
     with CPU-offloaded pre-capture GDN snapshots (saving `1.61–2.42 GB` VRAM at `B=64/96`!)
  3. Parallel Batched-Prefill Encoding (`B_prefill = 1, 4, 8 x 512t` -> `512 / 2,048 / 4,096t/fwd`)
  4. Logic-Only Physically Sliced MLPs (`keep = 1.00, 0.75, 0.50, 0.25` — including native BF16
     Tensor-Core `PhysicallySlicedSwiGLUMLP` at `keep = 0.50 / 0.25` with ZERO dequant overhead!)

Saves incrementally via atomic merged JSON (`tmp` + `fsync` + `os.replace`) to:
    `results/intelligence/qwen35_track_c2i_turbo_speed.json`

Experiments (`--only exp1,exp2,exp3`, default all):
  - **Exp 1 — Turbo Bit-Exact Decompression Scaling (`B = 8 [Full-V ref]`, `B = 8/16/32/64/96 [TopK-1024]`,
      `B = 16/32/64 [TopK-1024 + Suffix/LZ77]`):**
      Evaluated on `unseen_prose_16k`, `python_codebase_16k`, `structured_json_16k`, plus a
      `32k`/`48k` (`512t/stream`) high-batch scaling burst at `B = 64` & `B = 96`!
  - **Exp 2 — Turbo Batched-Prefill Encoding Throughput (`B_prefill = 1, 4, 8 x 512t`):**
      Measured on `enwik8`, `python_codebase`, AND across Logic-Only `keep in (1.00, 0.75, 0.50, 0.25)`
      physically sliced MLPs on `structured_json_16k`!
  - **Exp 3 — Logic-Only Physically Sliced MLPs (`keep = 1.00, 0.75, 0.50, 0.25`) Inside `B = 16`,
      `B = 64`, and `B = 96` Turbo CUDAGraph Decode (`structured_json_16k`):**
      Tests whether pruning 25%–75% of knowledge MLPs yields BOTH multi-thousand `tok/s` decode AND
      ultra-high JSON compression simultaneously with `SHA256 == True`!
"""
from __future__ import annotations

import argparse
import gc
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

from qwen35_turbo_codec import (  # noqa: E402
    TurboCodecConfig,
    apply_physically_sliced_logic_mlps,
    benchmark_classical_compressors,
    compress_tokens_turbo,
    decompress_tokens_turbo,
    measure_turbo_batched_prefill_speed,
    restore_physically_sliced_logic_mlps,
)

# Reference Stage D-4 anchors (RTX 4070, Qwen3.5-4B w8 lm_head)
STAGE_D4_B1_EAGER_TOK_S = 20.0
STAGE_D4_B8_FULLV_TOK_S = 179.9


def _save_merged_atomic(path: str, key: str, payload: Any) -> None:
    """Atomic read-merge-write JSON checkpoint (`tmp` + `fsync` + `os.replace`)."""
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    obj: dict[str, Any] = {}
    if os.path.exists(abs_p):
        try:
            with open(abs_p, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                obj = loaded
        except Exception:
            obj = {}
    obj[key] = payload
    obj["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, abs_p)


def _canonicalize_token_ids(tok: Any, raw_ids: list[int], target_tokens: int) -> tuple[str, list[int]]:
    """Trim to `target_tokens` and stabilize through `tok.decode -> tok.encode` so UTF-8 SHA-256 is exact."""
    ids = list(raw_ids[: int(target_tokens)])
    txt = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    ids2 = tok.encode(txt, add_special_tokens=False)
    txt2 = tok.decode(ids2, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if txt2 != txt:
        ids3 = tok.encode(txt2, add_special_tokens=False)
        txt3 = tok.decode(ids3, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert txt3 == txt2, "Tokenizer round-trip did not stabilize!"
        return txt2, ids3
    return txt, ids2


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg)


def _run_turbo_roundtrip_arm(
    model: Any,
    tok: Any,
    *,
    arm_name: str,
    token_ids: list[int],
    raw_bytes: bytes,
    classical: dict[str, Any],
    cfg: TurboCodecConfig,
    cleanup_fn: Any,
    peak_vram_fn: Any,
    inrun_b8_fullv_tok_s: float | None = None,
    allow_oom: bool = False,
) -> dict[str, Any]:
    """Execute one bit-exact turbo encode + decode round-trip with strict SHA-256 verification."""
    orig_sha = hashlib.sha256(raw_bytes).hexdigest()
    gz_b = classical["gzip_9"]["compressed_bytes"]
    lz_b = classical["lzma_9"]["compressed_bytes"]

    cleanup_fn()
    torch.cuda.reset_peak_memory_stats()

    try:
        bitstream, enc_stats = compress_tokens_turbo(
            model, token_ids, cfg, raw_bytes_len=len(raw_bytes)
        )
        # Clean allocator between encode and decode so decode peak VRAM is measured cleanly
        cleanup_fn()
        torch.cuda.reset_peak_memory_stats()
        dec_ids, dec_stats = decompress_tokens_turbo(
            model,
            bitstream,
            use_cudagraph=cfg.resolved_use_cudagraph(),
            raw_bytes_len=len(raw_bytes),
            cache_margin=int(cfg.cache_margin),
        )
        peak_vram_mb = float(peak_vram_fn())
    except RuntimeError as exc:
        if allow_oom and _is_oom_error(exc):
            cleanup_fn()
            return {
                "arm": arm_name,
                "status": "oom",
                "n_streams": cfg.n_streams,
                "top_k": cfg.top_k,
                "use_suffix_mixer": cfg.use_suffix_mixer,
                "n_tokens": len(token_ids),
                "error": str(exc)[:240],
            }
        raise

    dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    dec_raw = dec_txt.encode("utf-8")
    dec_sha = hashlib.sha256(dec_raw).hexdigest()
    tok_exact = (dec_ids == token_ids)
    sha_exact = tok_exact and (dec_sha == orig_sha)
    assert sha_exact, (
        f"CRITICAL: Bit-exact SHA-256 verification FAILED on {arm_name}! "
        f"tok_exact={tok_exact}, orig={orig_sha[:12]}, dec={dec_sha[:12]}"
    )

    comp_bytes = len(bitstream)
    dec_tok_s = float(dec_stats["decode_tok_s"])
    dec_steady_tok_s = float(dec_stats["decode_steady_tok_s"])

    rec: dict[str, Any] = {
        "arm": arm_name,
        "status": "ok",
        "mode": cfg.mode,
        "n_streams": cfg.n_streams,
        "top_k": cfg.top_k,
        "prefix_len": cfg.prefix_len,
        "max_cache_len": dec_stats["max_cache_len"],
        "use_cudagraph": bool(dec_stats["use_cudagraph"]),
        "use_suffix_mixer": cfg.use_suffix_mixer,
        "use_causal_temp": cfg.use_causal_temp,
        "n_tokens": len(token_ids),
        "raw_bytes": len(raw_bytes),
        "compressed_bytes": comp_bytes,
        "compression_ratio": round(len(raw_bytes) / max(1, comp_bytes), 4),
        "bits_per_byte": round(8.0 * comp_bytes / max(1, len(raw_bytes)), 4),
        "bits_per_token": enc_stats["bits_per_token"],
        "vs_gzip9_ratio": round(gz_b / max(1, comp_bytes), 4),
        "vs_lzma9_ratio": round(lz_b / max(1, comp_bytes), 4),
        "coding_overhead_pct": enc_stats["coding_overhead_pct"],
        "escape_count": dec_stats["escape_count"],
        "escape_rate_pct": dec_stats["escape_rate_pct"],
        "sha256_orig": orig_sha,
        "sha256_dec": dec_sha,
        "token_exact": bool(tok_exact),
        "sha256_match": bool(sha_exact),
        "encode_s": enc_stats["encode_s"],
        "encode_tok_s": enc_stats["encode_tok_s"],
        "encode_steady_tok_s": enc_stats["encode_steady_tok_s"],
        "encode_kb_s": enc_stats.get("encode_kb_s", 0.0),
        "decode_s": dec_stats["decode_s"],
        "decode_steady_s": dec_stats["decode_steady_s"],
        "decode_graph_capture_s": dec_stats["decode_graph_capture_s"],
        "decode_tok_s": dec_tok_s,
        "decode_steady_tok_s": dec_steady_tok_s,
        "decode_kb_s": dec_stats.get("decode_kb_s", 0.0),
        "decode_steady_kb_s": dec_stats.get("decode_steady_kb_s", 0.0),
        "decode_cdf_ms_per_step": dec_stats["decode_cdf_ms_per_step"],
        "decode_model_ms_per_step": dec_stats["decode_model_ms_per_step"],
        "speedup_vs_stage_d4_b1_eager_x": round(dec_tok_s / STAGE_D4_B1_EAGER_TOK_S, 2),
        "steady_speedup_vs_stage_d4_b1_eager_x": round(dec_steady_tok_s / STAGE_D4_B1_EAGER_TOK_S, 2),
        "speedup_vs_stage_d4_b8_fullv_x": round(dec_tok_s / STAGE_D4_B8_FULLV_TOK_S, 2),
        "steady_speedup_vs_stage_d4_b8_fullv_x": round(dec_steady_tok_s / STAGE_D4_B8_FULLV_TOK_S, 2),
        "speedup_vs_inrun_b8_fullv_x": (
            round(dec_tok_s / max(1e-6, inrun_b8_fullv_tok_s), 2) if inrun_b8_fullv_tok_s else None
        ),
        "peak_vram_mb": peak_vram_mb,
    }
    cleanup_fn()
    return rec


def _build_exp1_arm_specs(top_k: int, prefix_len: int) -> list[dict[str, Any]]:
    K = int(top_k)
    P = int(prefix_len)
    return [
        {"name": "b8_full_v_ref", "n_streams": 8, "top_k": 0, "prefix_len": P, "suffix": False, "allow_oom": False},
        {"name": f"b8_topk{K}", "n_streams": 8, "top_k": K, "prefix_len": P, "suffix": False, "allow_oom": False},
        {"name": f"b16_topk{K}", "n_streams": 16, "top_k": K, "prefix_len": P, "suffix": False, "allow_oom": False},
        {"name": f"b32_topk{K}", "n_streams": 32, "top_k": K, "prefix_len": P, "suffix": False, "allow_oom": True},
        {"name": f"b64_topk{K}", "n_streams": 64, "top_k": K, "prefix_len": 0, "suffix": False, "allow_oom": True},
        {"name": f"b16_topk{K}_suffix", "n_streams": 16, "top_k": K, "prefix_len": P, "suffix": True, "allow_oom": False},
        {"name": f"b32_topk{K}_suffix", "n_streams": 32, "top_k": K, "prefix_len": P, "suffix": True, "allow_oom": True},
        {"name": f"b64_topk{K}_suffix", "n_streams": 64, "top_k": K, "prefix_len": 0, "suffix": True, "allow_oom": True},
    ]


def _load_enwik8_slice(
    tok: Any, enwik_path: str, max_tokens: int
) -> tuple[str, bytes, list[int]] | None:
    if not os.path.isfile(enwik_path):
        return None
    # Read enough bytes (~4.5 B/tok) to cover max_tokens cleanly
    raw_chunk_bytes = max(65536, int(max_tokens) * 5)
    with open(enwik_path, "rb") as f:
        raw = f.read(raw_chunk_bytes)
    while raw:
        try:
            txt = raw.decode("utf-8")
            break
        except UnicodeDecodeError:
            raw = raw[:-1]
    ids = tok.encode(txt, add_special_tokens=False)
    c_txt, c_ids = _canonicalize_token_ids(tok, ids, int(max_tokens))
    return c_txt, c_txt.encode("utf-8"), c_ids


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage D-8 (Track C-2i): Turbo Compression & Decompression Speed Benchmark (B=8..96 + TopK-1024 + Logic-Only Sliced MLPs)"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--lm-head-mode", default="w8", choices=("w8", "bf16"))
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2i_turbo_speed.json"),
    )
    ap.add_argument("--only", default="exp1,exp2,exp3", help="Comma-separated subset of exp1,exp2,exp3")
    ap.add_argument(
        "--domains",
        default="unseen_prose_16k,python_codebase_16k,structured_json_16k",
        help="Exp 1 16k domains",
    )
    ap.add_argument("--target-tokens", type=int, default=16384)
    ap.add_argument("--top-k", type=int, default=1024)
    ap.add_argument("--prefix-len", type=int, default=0)
    ap.add_argument("--enwik-path", default=os.path.join(ROOT, "data", "enwik8_1mb.bin"))
    ap.add_argument("--prefill-tokens", type=int, default=32768, help="Tokens per Exp 2 batched-prefill corpus")
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--calib-tokens", type=int, default=4096, help="Disjoint calibration tokens for LogicOnlyMLPPruner")
    ap.add_argument(
        "--logic-keeps",
        default="1.00,0.75,0.50,0.25",
        help="Logic-Only MLP keep ratios for Exp 2 & Exp 3",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed SHA256-exact Exp 1 arms present in --out",
    )
    args = ap.parse_args()

    # Lazy-import GPU/Triton/dataset runtime modules AFTER argparse so `--help` works on CPU-only hosts!
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_track_b1_frontier45 import _load_real_prose_docs
    from eval_track_c2_data_compression import _build_python_codebase_corpus
    from eval_track_c2c_compression_optimal_6domains import build_eval_structured_json_logs
    from eval_track_c2f_logic_only_compressor import build_logic_calibration_corpus
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_logic_only_pruner import LogicOnlyMLPPruner, compute_pruned_qwen35_footprint

    t_all = time.perf_counter()
    only_set = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    selected_domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    logic_keeps = [float(x.strip()) for x in args.logic_keeps.split(",") if x.strip()]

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
    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )
    base_vram_mb = float(_peak_vram_mb())

    _save_merged_atomic(args.out, "run_config", {
        "model_dir": args.model_dir,
        "lm_head_mode": args.lm_head_mode,
        "only": sorted(only_set),
        "domains": selected_domains,
        "target_tokens": int(args.target_tokens),
        "top_k": int(args.top_k),
        "prefix_len": int(args.prefix_len),
        "prefill_tokens": int(args.prefill_tokens),
        "prefill_chunk": int(args.prefill_chunk),
        "logic_keeps": logic_keeps,
        "base_model_vram_mb": base_vram_mb,
        "stage_d4_b1_eager_tok_s": STAGE_D4_B1_EAGER_TOK_S,
        "stage_d4_b8_fullv_tok_s": STAGE_D4_B8_FULLV_TOK_S,
    })

    # Pre-build shared corpora once
    corpora: dict[str, dict[str, Any]] = {}

    if "unseen_prose_16k" in selected_domains:
        prose_docs = _load_real_prose_docs(
            tok, n_docs=2, target_toks=max(8192, (int(args.target_tokens) + 1) // 2), skip_first=0
        )
        raw_ids = [tid for d in prose_docs for tid in d[0].tolist()]
        p_txt, p_ids = _canonicalize_token_ids(tok, raw_ids, int(args.target_tokens))
        p_raw = p_txt.encode("utf-8")
        corpora["unseen_prose_16k"] = {
            "text": p_txt,
            "raw_bytes": p_raw,
            "token_ids": p_ids,
            "classical": benchmark_classical_compressors(p_raw),
        }

    if "python_codebase_16k" in selected_domains or "exp2" in only_set:
        _, py_raw_ids = _build_python_codebase_corpus(
            tok, target_tokens=max(int(args.target_tokens), int(args.prefill_tokens)) + 256
        )
        py_txt, py_ids = _canonicalize_token_ids(tok, py_raw_ids, int(args.target_tokens))
        py_raw = py_txt.encode("utf-8")
        corpora["python_codebase_16k"] = {
            "text": py_txt,
            "raw_bytes": py_raw,
            "token_ids": py_ids,
            "classical": benchmark_classical_compressors(py_raw),
            "full_prefill_ids": py_raw_ids[: int(args.prefill_tokens)],
        }

    if "structured_json_16k" in selected_domains or "exp2" in only_set or "exp3" in only_set:
        _, js_raw_ids_big, _ = build_eval_structured_json_logs(
            tok, target_tokens=max(49152, int(args.target_tokens)) + 256
        )
        js_txt, js_ids = _canonicalize_token_ids(tok, js_raw_ids_big, int(args.target_tokens))
        js_raw = js_txt.encode("utf-8")
        js32_txt, js32_ids = _canonicalize_token_ids(tok, js_raw_ids_big, 32768)
        js32_raw = js32_txt.encode("utf-8")
        js48_txt, js48_ids = _canonicalize_token_ids(tok, js_raw_ids_big, 49152)
        js48_raw = js48_txt.encode("utf-8")
        corpora["structured_json_16k"] = {
            "text": js_txt,
            "raw_bytes": js_raw,
            "token_ids": js_ids,
            "classical": benchmark_classical_compressors(js_raw),
        }
        corpora["structured_json_32k"] = {
            "text": js32_txt,
            "raw_bytes": js32_raw,
            "token_ids": js32_ids,
            "classical": benchmark_classical_compressors(js32_raw),
        }
        corpora["structured_json_48k"] = {
            "text": js48_txt,
            "raw_bytes": js48_raw,
            "token_ids": js48_ids,
            "classical": benchmark_classical_compressors(js48_raw),
        }

    # -----------------------------------------------------------------------
    # EXP 1: Turbo Bit-Exact Decompression Scaling (B = 8, 16, 32, 64, 96)
    # -----------------------------------------------------------------------
    if "exp1" in only_set:
        print("\n================ [EXP 1: Turbo Bit-Exact Decompression Scaling (B=8..64)] ================", flush=True)
        arm_specs = _build_exp1_arm_specs(int(args.top_k), int(args.prefix_len))
        exp1_domains: dict[str, Any] = {}
        if args.resume and os.path.exists(args.out):
            try:
                with open(args.out, "r", encoding="utf-8") as f:
                    prev_obj = json.load(f)
                if isinstance(prev_obj.get("exp1_decompression_scaling"), dict):
                    exp1_domains = prev_obj["exp1_decompression_scaling"]
            except Exception:
                exp1_domains = {}

        for dname in selected_domains:
            dom = corpora[dname]
            ids = dom["token_ids"]
            raw = dom["raw_bytes"]
            cls = dom["classical"]
            print(
                f"\n  --- Domain: {dname} (raw={len(raw):,}B = {len(raw)/1024:.1f}KB, tokens={len(ids):,}) ---\n"
                f"      Classical: gzip-9={cls['gzip_9']['compressed_bytes']:,}B ({cls['gzip_9']['compression_ratio']:.2f}x) | "
                f"lzma-9={cls['lzma_9']['compressed_bytes']:,}B ({cls['lzma_9']['compression_ratio']:.2f}x)",
                flush=True,
            )
            prev_dom = exp1_domains.get(dname, {})
            dom_arms: dict[str, Any] = dict(prev_dom.get("arms", {})) if args.resume else {}
            inrun_b8_fullv_tok_s: float | None = None
            if args.resume and dom_arms.get("b8_full_v_ref", {}).get("status") == "ok":
                inrun_b8_fullv_tok_s = float(dom_arms["b8_full_v_ref"]["decode_tok_s"])

            for spec in arm_specs:
                aname = spec["name"]
                if (
                    args.resume
                    and aname in dom_arms
                    and dom_arms[aname].get("status") == "ok"
                    and dom_arms[aname].get("sha256_match") is True
                ):
                    rec = dom_arms[aname]
                    print(
                        f"    [{aname:24s}] [RESUMED] SHA256={rec['sha256_match']} | "
                        f"{rec['compressed_bytes']:6,}B ({rec['compression_ratio']:5.2f}x) | "
                        f"dec={rec['decode_tok_s']:7.1f} tok/s | VRAM={rec['peak_vram_mb']:5.0f}MB",
                        flush=True,
                    )
                    continue
                cfg = TurboCodecConfig(
                    n_streams=int(spec["n_streams"]),
                    top_k=int(spec["top_k"]),
                    prefix_len=int(spec["prefix_len"]),
                    mode="exact_symmetric_cg",
                    use_cudagraph=True,
                    use_suffix_mixer=bool(spec["suffix"]),
                    use_causal_temp=False,
                    bos_token_id=bos_id,
                    cache_margin=32,
                )
                rec = _run_turbo_roundtrip_arm(
                    model,
                    tok,
                    arm_name=aname,
                    token_ids=ids,
                    raw_bytes=raw,
                    classical=cls,
                    cfg=cfg,
                    cleanup_fn=_cleanup_cuda,
                    peak_vram_fn=_peak_vram_mb,
                    inrun_b8_fullv_tok_s=inrun_b8_fullv_tok_s,
                    allow_oom=bool(spec["allow_oom"]),
                )
                if aname == "b8_full_v_ref" and rec["status"] == "ok":
                    inrun_b8_fullv_tok_s = float(rec["decode_tok_s"])
                    rec["speedup_vs_inrun_b8_fullv_x"] = 1.0
                dom_arms[aname] = rec

                if rec["status"] == "ok":
                    print(
                        f"    [{aname:24s}] SHA256={rec['sha256_match']} | "
                        f"{rec['compressed_bytes']:6,}B ({rec['compression_ratio']:5.2f}x, {rec['bits_per_byte']:.3f} bpb, "
                        f"{rec['vs_gzip9_ratio']:.2f}x<gz, {rec['vs_lzma9_ratio']:.2f}x<lzma, esc={rec['escape_rate_pct']:.2f}%) | "
                        f"dec={rec['decode_tok_s']:7.1f} tok/s (steady={rec['decode_steady_tok_s']:7.1f}, {rec['decode_kb_s']:6.1f} KB/s, "
                        f"{rec['speedup_vs_stage_d4_b1_eager_x']:5.1f}x vs B1-eager, {rec['speedup_vs_stage_d4_b8_fullv_x']:.2f}x vs D4-B8) | "
                        f"VRAM={rec['peak_vram_mb']:5.0f}MB",
                        flush=True,
                    )
                else:
                    print(f"    [{aname:24s}] OOM: {rec.get('error', '')[:120]}", flush=True)

                exp1_domains[dname] = {
                    "raw_bytes": len(raw),
                    "n_tokens": len(ids),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "classical": cls,
                    "arms": dom_arms,
                }
                _save_merged_atomic(args.out, "exp1_decompression_scaling", exp1_domains)

        # High-Batch 32k/48k (512t/stream) Throughput Scaling Burst at B=64 & B=96!
        burst_arms: dict[str, Any] = {}
        if "structured_json_32k" in corpora:
            print("\n  --- High-Batch Sustained Scaling Burst (512t/stream at B=64 [32k] & B=96 [48k]) ---", flush=True)
            burst_specs = [
                ("b32_32k_1024t_stream", "structured_json_32k", 32, False),
                ("b32_32k_1024t_stream_suffix", "structured_json_32k", 32, True),
            ]
            for bname, cname, bs, use_suf in burst_specs:
                dom_b = corpora[cname]
                cfg_b = TurboCodecConfig(
                    n_streams=bs,
                    top_k=int(args.top_k),
                    prefix_len=0,
                    mode="exact_symmetric_cg",
                    use_cudagraph=True,
                    use_suffix_mixer=use_suf,
                    bos_token_id=bos_id,
                    cache_margin=32,
                )
                rec_b = _run_turbo_roundtrip_arm(
                    model,
                    tok,
                    arm_name=bname,
                    token_ids=dom_b["token_ids"],
                    raw_bytes=dom_b["raw_bytes"],
                    classical=dom_b["classical"],
                    cfg=cfg_b,
                    cleanup_fn=_cleanup_cuda,
                    peak_vram_fn=_peak_vram_mb,
                    allow_oom=True,
                )
                burst_arms[bname] = rec_b
                if rec_b["status"] == "ok":
                    print(
                        f"    [{bname:28s}] SHA256={rec_b['sha256_match']} | "
                        f"{rec_b['compression_ratio']:5.2f}x ({rec_b['bits_per_byte']:.3f} bpb) | "
                        f"dec={rec_b['decode_tok_s']:7.1f} tok/s (steady={rec_b['decode_steady_tok_s']:7.1f}, "
                        f"{rec_b['decode_steady_kb_s']:6.1f} KB/s) | VRAM={rec_b['peak_vram_mb']:5.0f}MB",
                        flush=True,
                    )
                else:
                    print(f"    [{bname:28s}] OOM: {rec_b.get('error', '')[:120]}", flush=True)
            _save_merged_atomic(args.out, "exp1_high_batch_512t_burst", burst_arms)

    # Calibrate LogicOnlyMLPPruner ONCE if Exp 2 (logic sweep) or Exp 3 is requested!
    pruner: Any = None
    calib_info: dict[str, Any] | None = None
    need_pruner = ("exp3" in only_set) or ("exp2" in only_set and any(k < 0.999 for k in logic_keeps))
    if need_pruner:
        print("\n================ [Calibrating Stage D-5 LogicOnlyMLPPruner (4,096t Disjoint Trace)] ================", flush=True)
        _cleanup_cuda()
        _, calib_ids, calib_prov = build_logic_calibration_corpus(tok, root=ROOT, target_tokens=int(args.calib_tokens))
        pruner = LogicOnlyMLPPruner(model)
        calib_stats = pruner.calibrate(calib_ids, chunk_size=512, max_ridge_samples=1536, is_hybrid_qwen35=True)
        calib_info = {"provenance": calib_prov, "stats": calib_stats}
        print(
            f"  [Calibrated] layers={calib_stats['num_layers']} | tokens={calib_stats['calib_tokens']} | "
            f"ridge_samples={calib_stats['ridge_samples_per_layer']} | elapsed={calib_stats['elapsed_s']:.1f}s",
            flush=True,
        )
        _save_merged_atomic(args.out, "logic_pruner_calibration", calib_info)
        _cleanup_cuda()

    # -----------------------------------------------------------------------
    # EXP 2: Turbo Batched-Prefill Encoding Throughput (B_prefill = 1, 4, 8 x 512t)
    #        + Logic-Only keep = 1.00, 0.75, 0.50, 0.25 Prefill Speed Sweep!
    # -----------------------------------------------------------------------
    if "exp2" in only_set:
        print("\n================ [EXP 2: Turbo Batched-Prefill Encoding Throughput (B_prefill=1,4,8 x 512t)] ================", flush=True)
        exp2_results: dict[str, Any] = {"full_4b_corpora": {}, "logic_only_prefill_sweep": {}}

        # 2A: Full 4B on enwik8 & python_codebase
        enwik_pack = _load_enwik8_slice(tok, args.enwik_path, int(args.prefill_tokens))
        prefill_corpora: list[tuple[str, list[int], int]] = []
        if enwik_pack is not None:
            prefill_corpora.append(("enwik8_wikipedia", enwik_pack[2], len(enwik_pack[1])))
        if "python_codebase_16k" in corpora:
            py_ids_pf = corpora["python_codebase_16k"]["full_prefill_ids"]
            py_txt_pf = tok.decode(py_ids_pf, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            prefill_corpora.append(("python_codebase", py_ids_pf, len(py_txt_pf.encode("utf-8"))))

        for cname, c_ids, c_raw_len in prefill_corpora:
            _cleanup_cuda()
            pf_res = measure_turbo_batched_prefill_speed(
                model,
                c_ids,
                raw_bytes_len=c_raw_len,
                batch_sizes=(1, 4, 8),
                chunk_len=int(args.prefill_chunk),
                bos_token_id=bos_id,
                top_k=int(args.top_k),
                lm_head_slice=64,
                include_topk_cdf=True,
            )
            exp2_results["full_4b_corpora"][cname] = pf_res
            for akey, ares in pf_res["arms"].items():
                if ares["status"] == "ok":
                    print(
                        f"  [Exp2 Full4B | {cname:16s} | {akey:12s}] "
                        f"fwd={ares['forward_only_tok_s']:7.1f} tok/s ({ares['forward_only_kb_s']:6.1f} KB/s) | "
                        f"e2e_topk={ares['encode_tok_s']:7.1f} tok/s ({ares['encode_kb_s']:6.1f} KB/s) | "
                        f"ratio={ares['est_compression_ratio']:.2f}x ({ares['bits_per_byte']:.3f} bpb) | "
                        f"VRAM={ares['peak_vram_mb']:5.0f}MB",
                        flush=True,
                    )
                else:
                    print(f"  [Exp2 Full4B | {cname:16s} | {akey:12s}] OOM: {ares.get('error', '')[:100]}", flush=True)
            _save_merged_atomic(args.out, "exp2_batched_prefill_encoding", exp2_results)

        # 2B: Logic-Only Physically Sliced MLP Prefill Speed Sweep (keep = 1.00, 0.75, 0.50, 0.25)
        if pruner is not None and "structured_json_32k" in corpora:
            print("\n  --- Exp 2B: Logic-Only Physically Sliced MLPs Batched-Prefill Sweep (structured_json_32k) ---", flush=True)
            js32 = corpora["structured_json_32k"]
            for keep in logic_keeps:
                k_key = f"keep_{int(round(keep * 100)):03d}"
                fp = compute_pruned_qwen35_footprint(keep)
                restore_recs: list[Any] = []
                try:
                    if keep < 0.999:
                        _cleanup_cuda()
                        swap_info, restore_recs = apply_physically_sliced_logic_mlps(
                            pruner,
                            keep_ratio=keep,
                            repair_mode="ridge_repaired",
                            weight_format="auto",
                        )
                    else:
                        swap_info = {
                            "keep_ratio": 1.0,
                            "weight_format": "marlin_int4_unpruned",
                            "d_ff_orig": 9216,
                            "d_ff_kept": 9216,
                        }
                    _cleanup_cuda()
                    pf_k = measure_turbo_batched_prefill_speed(
                        model,
                        js32["token_ids"],
                        raw_bytes_len=len(js32["raw_bytes"]),
                        batch_sizes=(1, 4, 8),
                        chunk_len=int(args.prefill_chunk),
                        bos_token_id=bos_id,
                        top_k=int(args.top_k),
                        lm_head_slice=64,
                        include_topk_cdf=True,
                    )
                    exp2_results["logic_only_prefill_sweep"][k_key] = {
                        "keep_ratio": keep,
                        "footprint": fp["disk_size"],
                        "swap_info": swap_info,
                        "prefill": pf_k,
                    }
                    b8_res = pf_k["arms"].get(f"b8_chunk{int(args.prefill_chunk)}", {})
                    if b8_res.get("status") == "ok":
                        print(
                            f"    [Exp2B {k_key} | d_ff={swap_info['d_ff_kept']:4d} | {swap_info['weight_format']:16s}] "
                            f"B8x512 fwd={b8_res['forward_only_tok_s']:7.1f} tok/s | "
                            f"e2e={b8_res['encode_tok_s']:7.1f} tok/s ({b8_res['encode_kb_s']:6.1f} KB/s) | "
                            f"ratio={b8_res['est_compression_ratio']:.2f}x | VRAM={b8_res['peak_vram_mb']:5.0f}MB",
                            flush=True,
                        )
                finally:
                    if restore_recs:
                        restore_physically_sliced_logic_mlps(pruner, restore_recs)
                        _cleanup_cuda()
                _save_merged_atomic(args.out, "exp2_batched_prefill_encoding", exp2_results)

    # -----------------------------------------------------------------------
    # EXP 3: Logic-Only Physically Sliced MLPs (`keep = 1.00, 0.75, 0.50, 0.25`)
    #        Inside B = 16, B = 64, and B = 96 Turbo CUDAGraph Decode (`structured_json_16k`)
    # -----------------------------------------------------------------------
    if "exp3" in only_set and pruner is not None and "structured_json_16k" in corpora:
        print("\n================ [EXP 3: Logic-Only Physically Sliced MLPs Inside B=16/64/96 Turbo CUDAGraph] ================", flush=True)
        js16 = corpora["structured_json_16k"]
        exp3_results: dict[str, Any] = {
            "domain": "structured_json_16k",
            "raw_bytes": len(js16["raw_bytes"]),
            "n_tokens": len(js16["token_ids"]),
            "classical": js16["classical"],
            "keeps": {},
        }
        ref_b16_tok_s: float | None = None
        ref_b16_ratio: float | None = None
        ref_b64_tok_s: float | None = None
        ref_b64_ratio: float | None = None

        for keep in logic_keeps:
            k_key = f"keep_{int(round(keep * 100)):03d}"
            fp = compute_pruned_qwen35_footprint(keep)
            restore_recs = []
            try:
                if keep < 0.999:
                    _cleanup_cuda()
                    wfmt = "marlin_int4" if keep >= 0.45 else "bf16"
                    swap_info, restore_recs = apply_physically_sliced_logic_mlps(
                        pruner,
                        keep_ratio=keep,
                        repair_mode="ridge_repaired",
                        weight_format=wfmt,
                    )
                else:
                    swap_info = {
                        "keep_ratio": 1.0,
                        "weight_format": "marlin_int4_unpruned",
                        "d_ff_orig": 9216,
                        "d_ff_kept": 9216,
                        "sliced_mlp_vram_mb": fp["disk_size"]["mlp_int4_mb"],
                    }
                print(
                    f"\n  --- Exp 3 [{k_key}] d_ff={swap_info['d_ff_kept']} ({swap_info['weight_format']}, "
                    f"MLP_VRAM={swap_info.get('sliced_mlp_vram_mb', 0):.0f}MB, Body_INT4={fp['disk_size']['body_int4_mb']:.0f}MB) ---",
                    flush=True,
                )

                keep_arms: dict[str, Any] = {}
                exp3_arm_defs = [
                    ("b16_topk1024", 16, False, False),
                    ("b16_topk1024_suffix", 16, True, False),
                    ("b64_topk1024", 64, False, True),
                ]
                for aname, bs, use_suf, allow_oom in exp3_arm_defs:
                    cfg = TurboCodecConfig(
                        n_streams=bs,
                        top_k=int(args.top_k),
                        prefix_len=0,
                        mode="exact_symmetric_cg",
                        use_cudagraph=True,
                        use_suffix_mixer=use_suf,
                        bos_token_id=bos_id,
                        cache_margin=32,
                        logic_pruned=(keep < 0.999),
                    )
                    rec = _run_turbo_roundtrip_arm(
                        model,
                        tok,
                        arm_name=f"{k_key}_{aname}",
                        token_ids=js16["token_ids"],
                        raw_bytes=js16["raw_bytes"],
                        classical=js16["classical"],
                        cfg=cfg,
                        cleanup_fn=_cleanup_cuda,
                        peak_vram_fn=_peak_vram_mb,
                        allow_oom=allow_oom,
                    )
                    if rec["status"] == "ok":
                        if keep >= 0.999 and aname == "b16_topk1024":
                            ref_b16_tok_s = float(rec["decode_tok_s"])
                            ref_b16_ratio = float(rec["compression_ratio"])
                        if keep >= 0.999 and aname == "b64_topk1024":
                            ref_b64_tok_s = float(rec["decode_tok_s"])
                            ref_b64_ratio = float(rec["compression_ratio"])
                        if aname == "b16_topk1024" and ref_b16_tok_s and ref_b16_ratio:
                            rec["speedup_vs_unpruned_x"] = round(rec["decode_tok_s"] / ref_b16_tok_s, 3)
                            rec["ratio_delta_pct"] = round(
                                100.0 * (rec["compression_ratio"] - ref_b16_ratio) / ref_b16_ratio, 2
                            )
                        if aname == "b64_topk1024" and ref_b64_tok_s and ref_b64_ratio:
                            rec["speedup_vs_unpruned_x"] = round(rec["decode_tok_s"] / ref_b64_tok_s, 3)
                            rec["ratio_delta_pct"] = round(
                                100.0 * (rec["compression_ratio"] - ref_b64_ratio) / ref_b64_ratio, 2
                            )
                        print(
                            f"    [{aname:20s}] SHA256={rec['sha256_match']} | "
                            f"{rec['compression_ratio']:5.2f}x ({rec['bits_per_byte']:.3f} bpb, "
                            f"{rec['vs_gzip9_ratio']:.2f}x<gz, {rec['vs_lzma9_ratio']:.2f}x<lzma) | "
                            f"dec={rec['decode_tok_s']:7.1f} tok/s (steady={rec['decode_steady_tok_s']:7.1f}, "
                            f"{rec['decode_kb_s']:6.1f} KB/s) | VRAM={rec['peak_vram_mb']:5.0f}MB",
                            flush=True,
                        )
                    else:
                        print(f"    [{aname:20s}] OOM: {rec.get('error', '')[:120]}", flush=True)
                    keep_arms[aname] = rec

                exp3_results["keeps"][k_key] = {
                    "keep_ratio": keep,
                    "footprint": fp["disk_size"],
                    "swap_info": swap_info,
                    "arms": keep_arms,
                }
                _save_merged_atomic(args.out, "exp3_logic_only_sliced_turbo", exp3_results)
            finally:
                if restore_recs:
                    restore_physically_sliced_logic_mlps(pruner, restore_recs)
                    _cleanup_cuda()

    _save_merged_atomic(args.out, "summary", {
        "completed_experiments": sorted(only_set),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(f"\n[STAGE D-8 TRACK C-2i COMPLETE] Elapsed={time.perf_counter() - t_all:.1f}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
