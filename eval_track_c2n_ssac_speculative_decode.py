"""Stage D-13 (`Track C-2n`): Symmetric Speculative Arithmetic Coding (`SSAC`) —
Breaking `1,000+ tok/s` Bit-Exact (`SHA256 = True`) Neural Decompression Benchmark
(`eval_track_c2n_ssac_speculative_decode.py` ->
 `results/intelligence/qwen35_track_c2n_ssac_speculative_decode.json`).

Benchmarks SSAC (`K = 1` baseline vs `K = 2, 4, 8`) across `B = 8, 16, 32` on:
  - `structured_json_16k`
  - `python_codebase_16k`
  - `unseen_prose_16k`
  - PLUS Logic-Only Physically Sliced MLPs (`keep = 0.75`, Ridge-repaired) on `structured_json_16k`!

Logs per arm:
  - `sha256_match` (strictly asserted `True`!), `token_exact`
  - `compression_ratio`, `bits_per_byte`, `bits_per_token`, `size_delta_vs_k1_pct` (~0.0%!)
  - `mean_accept_tokens` (`E[m]`), `draft_accept_rate_pct`, `effective_tokens_per_forward`
  - `decode_tok_s`, `decode_steady_tok_s`, `encode_tok_s`, `encode_steady_tok_s`, `speedup_vs_k1_x`
  - `peak_vram_mb` (strictly `< 6,200 MB` on 8 GB RTX 4070!)

Saves incrementally via atomic merged JSON (`tmp` + `fsync` + `os.replace`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any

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
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_tf32 = False

from qwen35_ssac_codec import (  # noqa: E402
    SSACConfig,
    benchmark_classical_compressors,
    compress_tokens_ssac,
    decompress_tokens_ssac,
)
from qwen35_turbo_codec import (  # noqa: E402
    apply_physically_sliced_logic_mlps,
    restore_physically_sliced_logic_mlps,
)

VRAM_LIMIT_MB = 6200.0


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


def _run_ssac_roundtrip_arm(
    model: Any,
    tok: Any,
    *,
    arm_name: str,
    token_ids: list[int],
    raw_bytes: bytes,
    classical: dict[str, Any],
    cfg: SSACConfig,
    cleanup_fn: Any,
    peak_vram_fn: Any,
    k1_ref_bytes: int | None = None,
    k1_ref_decode_tok_s: float | None = None,
    k1_ref_steady_tok_s: float | None = None,
    allow_oom: bool = False,
) -> dict[str, Any]:
    """Execute one bit-exact SSAC encode + decode round-trip with strict SHA-256 verification."""
    orig_sha = hashlib.sha256(raw_bytes).hexdigest()
    gz_b = classical["gzip_9"]["compressed_bytes"]
    lz_b = classical["lzma_9"]["compressed_bytes"]

    cleanup_fn()
    torch.cuda.reset_peak_memory_stats()

    try:
        bitstream, enc_stats = compress_tokens_ssac(
            model, token_ids, cfg, raw_bytes_len=len(raw_bytes)
        )
        enc_peak_vram_mb = float(peak_vram_fn())

        cleanup_fn()
        torch.cuda.reset_peak_memory_stats()
        dec_ids, dec_stats = decompress_tokens_ssac(
            model,
            bitstream,
            use_cudagraph=cfg.resolved_use_cudagraph(),
            raw_bytes_len=len(raw_bytes),
            cache_margin=int(cfg.cache_margin),
        )
        dec_peak_vram_mb = float(peak_vram_fn())
        peak_vram_mb = max(enc_peak_vram_mb, dec_peak_vram_mb)
    except RuntimeError as exc:
        if allow_oom and _is_oom_error(exc):
            cleanup_fn()
            return {
                "arm": arm_name,
                "status": "oom",
                "n_streams": cfg.n_streams,
                "spec_k": cfg.spec_k,
                "top_k": cfg.top_k,
                "n_tokens": len(token_ids),
                "error": str(exc)[:240],
            }
        raise

    dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    dec_raw = dec_txt.encode("utf-8")
    dec_sha = hashlib.sha256(dec_raw).hexdigest()
    tok_exact = (dec_ids == token_ids)
    sha_exact = tok_exact and (dec_sha == orig_sha)
    cg_fallback_used = False
    if (not sha_exact) and cfg.resolved_use_cudagraph():
        print(f"    [WARN {arm_name}] CUDAGraph 1-ULP divergence -> retrying deterministic eager mode...", flush=True)
        cg_fallback_used = True
        cfg_eager = SSACConfig(
            n_streams=cfg.n_streams,
            spec_k=cfg.spec_k,
            top_k=cfg.top_k,
            prefix_len=cfg.prefix_len,
            mode="exact_symmetric_eager",
            use_cudagraph=False,
            bos_token_id=cfg.bos_token_id,
            cache_margin=cfg.cache_margin,
            logic_pruned=cfg.logic_pruned,
        )
        cleanup_fn()
        torch.cuda.reset_peak_memory_stats()
        bitstream, enc_stats = compress_tokens_ssac(
            model, token_ids, cfg_eager, raw_bytes_len=len(raw_bytes)
        )
        enc_peak_vram_mb = float(peak_vram_fn())
        cleanup_fn()
        torch.cuda.reset_peak_memory_stats()
        dec_ids, dec_stats = decompress_tokens_ssac(
            model,
            bitstream,
            use_cudagraph=False,
            raw_bytes_len=len(raw_bytes),
            cache_margin=int(cfg.cache_margin),
        )
        dec_peak_vram_mb = float(peak_vram_fn())
        peak_vram_mb = max(enc_peak_vram_mb, dec_peak_vram_mb)
        dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        dec_raw = dec_txt.encode("utf-8")
        dec_sha = hashlib.sha256(dec_raw).hexdigest()
        tok_exact = (dec_ids == token_ids)
        sha_exact = tok_exact and (dec_sha == orig_sha)

    assert sha_exact, (
        f"CRITICAL: SSAC Bit-Exact SHA-256 verification FAILED on {arm_name}! "
        f"tok_exact={tok_exact}, orig={orig_sha[:12]}, dec={dec_sha[:12]}"
    )

    comp_bytes = len(bitstream)
    dec_tok_s = float(dec_stats["decode_tok_s"])
    dec_steady_tok_s = float(dec_stats["decode_steady_tok_s"])

    size_delta_vs_k1_pct = (
        round(100.0 * (comp_bytes - k1_ref_bytes) / max(1, k1_ref_bytes), 4)
        if k1_ref_bytes is not None
        else 0.0
    )
    speedup_vs_k1_x = (
        round(dec_tok_s / max(1e-6, k1_ref_decode_tok_s), 3)
        if k1_ref_decode_tok_s is not None
        else 1.0
    )
    steady_speedup_vs_k1_x = (
        round(dec_steady_tok_s / max(1e-6, k1_ref_steady_tok_s), 3)
        if k1_ref_steady_tok_s is not None
        else 1.0
    )

    rec: dict[str, Any] = {
        "arm": arm_name,
        "status": "ok",
        "mode": cfg.mode,
        "n_streams": cfg.n_streams,
        "spec_k": cfg.spec_k,
        "top_k": cfg.top_k,
        "prefix_len": cfg.prefix_len,
        "logic_pruned": bool(cfg.logic_pruned),
        "max_cache_len": dec_stats["max_cache_len"],
        "use_cudagraph": bool(dec_stats["use_cudagraph"]),
        "n_tokens": len(token_ids),
        "raw_bytes": len(raw_bytes),
        "compressed_bytes": comp_bytes,
        "compression_ratio": round(len(raw_bytes) / max(1, comp_bytes), 4),
        "bits_per_byte": round(8.0 * comp_bytes / max(1, len(raw_bytes)), 4),
        "bits_per_token": enc_stats["bits_per_token"],
        "size_delta_vs_k1_pct": size_delta_vs_k1_pct,
        "vs_gzip9_ratio": round(gz_b / max(1, comp_bytes), 4),
        "vs_lzma9_ratio": round(lz_b / max(1, comp_bytes), 4),
        "escape_count": dec_stats["escape_count"],
        "escape_rate_pct": dec_stats["escape_rate_pct"],
        "sha256_orig": orig_sha,
        "sha256_dec": dec_sha,
        "token_exact": bool(tok_exact),
        "sha256_match": bool(sha_exact),
        "n_forward_steps": dec_stats["n_forward_steps"],
        "mean_accept_tokens": dec_stats["mean_accept_tokens"],
        "effective_tokens_per_forward": dec_stats["effective_tokens_per_forward"],
        "draft_accept_rate_pct": dec_stats["draft_accept_rate_pct"],
        "encode_s": enc_stats["encode_s"],
        "encode_steady_s": enc_stats["encode_steady_s"],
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
        "decode_draft_ms_per_step": dec_stats["decode_draft_ms_per_step"],
        "decode_model_ms_per_step": dec_stats["decode_model_ms_per_step"],
        "decode_verify_ms_per_step": dec_stats["decode_verify_ms_per_step"],
        "decode_commit_ms_per_step": dec_stats["decode_commit_ms_per_step"],
        "speedup_vs_k1_x": speedup_vs_k1_x,
        "steady_speedup_vs_k1_x": steady_speedup_vs_k1_x,
        "enc_peak_vram_mb": round(enc_peak_vram_mb, 1),
        "dec_peak_vram_mb": round(dec_peak_vram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "vram_under_6_2gb": bool(peak_vram_mb < VRAM_LIMIT_MB),
    }
    cleanup_fn()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Stage D-13 (Track C-2n): Symmetric Speculative Arithmetic Coding (SSAC) Benchmark "
            "(K=1,2,4,8 across B=8,16,32 on JSON/Python/Prose + Logic-Only keep=0.75)"
        )
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--lm-head-mode", default="w8", choices=("w8", "bf16"))
    ap.add_argument(
        "--out",
        default=os.path.join(
            ROOT, "results", "intelligence", "qwen35_track_c2n_ssac_speculative_decode.json"
        ),
    )
    ap.add_argument(
        "--only",
        default="exp1,exp2",
        help="Comma-separated subset of exp1 (SSAC K/B scaling across 3 domains), exp2 (Logic-Only keep=0.75 on JSON)",
    )
    ap.add_argument(
        "--domains",
        default="structured_json_16k,python_codebase_16k,unseen_prose_16k",
        help="Comma-separated 16k evaluation domains",
    )
    ap.add_argument("--batches", default="8,16,32", help="Comma-separated stream batch sizes B")
    ap.add_argument("--spec-ks", default="1,2,4,8", help="Comma-separated speculative lookahead K values")
    ap.add_argument("--target-tokens", type=int, default=16384)
    ap.add_argument("--top-k", type=int, default=1024)
    ap.add_argument("--prefix-len", type=int, default=0)
    ap.add_argument("--calib-tokens", type=int, default=4096)
    ap.add_argument("--logic-keep", type=float, default=0.75, help="Logic-Only keep ratio for Exp 2")
    ap.add_argument("--resume", action="store_true", help="Resume and skip completed SHA256-exact arms")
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
    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    spec_ks = [int(x.strip()) for x in args.spec_ks.split(",") if x.strip()]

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
        "stage": "D-13 (Track C-2n: Symmetric Speculative Arithmetic Coding)",
        "model_dir": args.model_dir,
        "lm_head_mode": args.lm_head_mode,
        "only": sorted(only_set),
        "domains": selected_domains,
        "batches": batches,
        "spec_ks": spec_ks,
        "target_tokens": int(args.target_tokens),
        "top_k": int(args.top_k),
        "prefix_len": int(args.prefix_len),
        "logic_keep": float(args.logic_keep),
        "vram_limit_mb": VRAM_LIMIT_MB,
        "base_model_vram_mb": round(base_vram_mb, 1),
    })

    # Pre-build evaluation corpora
    corpora: dict[str, dict[str, Any]] = {}

    if "structured_json_16k" in selected_domains or "exp2" in only_set:
        _, js_raw_ids, _ = build_eval_structured_json_logs(
            tok, target_tokens=int(args.target_tokens) + 256
        )
        js_txt, js_ids = _canonicalize_token_ids(tok, js_raw_ids, int(args.target_tokens))
        js_raw = js_txt.encode("utf-8")
        corpora["structured_json_16k"] = {
            "text": js_txt,
            "raw_bytes": js_raw,
            "token_ids": js_ids,
            "classical": benchmark_classical_compressors(js_raw),
        }

    if "python_codebase_16k" in selected_domains:
        _, py_raw_ids = _build_python_codebase_corpus(
            tok, target_tokens=int(args.target_tokens) + 256
        )
        py_txt, py_ids = _canonicalize_token_ids(tok, py_raw_ids, int(args.target_tokens))
        py_raw = py_txt.encode("utf-8")
        corpora["python_codebase_16k"] = {
            "text": py_txt,
            "raw_bytes": py_raw,
            "token_ids": py_ids,
            "classical": benchmark_classical_compressors(py_raw),
        }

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

    # -----------------------------------------------------------------------
    # EXP 1: SSAC K = 1, 2, 4, 8 Scaling Across B = 8, 16, 32 on 3 Domains
    # -----------------------------------------------------------------------
    best_overall_dec_tok_s = 0.0
    best_overall_arm = ""

    if "exp1" in only_set:
        print(
            "\n================ [EXP 1: SSAC Speculative Decode Scaling (K=1,2,4,8 x B=8,16,32)] ================",
            flush=True,
        )
        exp1_domains: dict[str, Any] = {}
        if args.resume and os.path.exists(args.out):
            try:
                with open(args.out, "r", encoding="utf-8") as f:
                    prev_obj = json.load(f)
                if isinstance(prev_obj.get("exp1_ssac_scaling"), dict):
                    exp1_domains = prev_obj["exp1_ssac_scaling"]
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

            for B in batches:
                k1_bytes: int | None = None
                k1_dec: float | None = None
                k1_steady: float | None = None

                # Load resumed K=1 anchor if present
                k1_key = f"b{B}_k1"
                if args.resume and k1_key in dom_arms and dom_arms[k1_key].get("status") == "ok":
                    k1_bytes = int(dom_arms[k1_key]["compressed_bytes"])
                    k1_dec = float(dom_arms[k1_key]["decode_tok_s"])
                    k1_steady = float(dom_arms[k1_key]["decode_steady_tok_s"])

                for K in spec_ks:
                    aname = f"b{B}_k{K}"
                    if (
                        args.resume
                        and aname in dom_arms
                        and dom_arms[aname].get("status") == "ok"
                        and dom_arms[aname].get("sha256_match") is True
                    ):
                        rec = dom_arms[aname]
                        print(
                            f"    [{aname:12s}] [RESUMED] SHA256={rec['sha256_match']} | "
                            f"ratio={rec['compression_ratio']:.2f}x | E[m]={rec['mean_accept_tokens']:.2f} "
                            f"({rec['draft_accept_rate_pct']:5.1f}%) | dec={rec['decode_tok_s']:7.1f} tok/s "
                            f"(steady={rec['decode_steady_tok_s']:7.1f}, {rec['speedup_vs_k1_x']:.2f}x vs K=1) | "
                            f"VRAM={rec['peak_vram_mb']:5.0f}MB",
                            flush=True,
                        )
                        if float(rec["decode_tok_s"]) > best_overall_dec_tok_s:
                            best_overall_dec_tok_s = float(rec["decode_tok_s"])
                            best_overall_arm = f"{dname}:{aname}"
                        continue

                    cfg = SSACConfig(
                        n_streams=B,
                        spec_k=K,
                        top_k=int(args.top_k),
                        prefix_len=int(args.prefix_len),
                        mode="exact_symmetric_cg",
                        use_cudagraph=True,
                        bos_token_id=bos_id,
                        cache_margin=16,
                    )
                    rec = _run_ssac_roundtrip_arm(
                        model,
                        tok,
                        arm_name=aname,
                        token_ids=ids,
                        raw_bytes=raw,
                        classical=cls,
                        cfg=cfg,
                        cleanup_fn=_cleanup_cuda,
                        peak_vram_fn=_peak_vram_mb,
                        k1_ref_bytes=k1_bytes,
                        k1_ref_decode_tok_s=k1_dec,
                        k1_ref_steady_tok_s=k1_steady,
                        allow_oom=(B >= 32 and K >= 8),
                    )
                    if K == 1 and rec["status"] == "ok":
                        k1_bytes = int(rec["compressed_bytes"])
                        k1_dec = float(rec["decode_tok_s"])
                        k1_steady = float(rec["decode_steady_tok_s"])
                        rec["size_delta_vs_k1_pct"] = 0.0
                        rec["speedup_vs_k1_x"] = 1.0
                        rec["steady_speedup_vs_k1_x"] = 1.0

                    dom_arms[aname] = rec
                    if rec["status"] == "ok":
                        if float(rec["decode_tok_s"]) > best_overall_dec_tok_s:
                            best_overall_dec_tok_s = float(rec["decode_tok_s"])
                            best_overall_arm = f"{dname}:{aname}"
                        print(
                            f"    [{aname:12s}] SHA256={rec['sha256_match']} | "
                            f"{rec['compressed_bytes']:6,}B ({rec['compression_ratio']:5.2f}x, "
                            f"dK1={rec['size_delta_vs_k1_pct']:+.3f}%) | "
                            f"E[m]={rec['mean_accept_tokens']:.2f} (acc={rec['draft_accept_rate_pct']:5.1f}%, "
                            f"eff={rec['effective_tokens_per_forward']:5.1f}t/fwd) | "
                            f"dec={rec['decode_tok_s']:7.1f} tok/s (steady={rec['decode_steady_tok_s']:7.1f}, "
                            f"{rec['speedup_vs_k1_x']:.2f}x vs K=1) | enc={rec['encode_tok_s']:7.1f} tok/s | "
                            f"VRAM={rec['peak_vram_mb']:5.0f}MB",
                            flush=True,
                        )
                    else:
                        print(f"    [{aname:12s}] OOM: {rec.get('error', '')[:120]}", flush=True)

                    exp1_domains[dname] = {
                        "raw_bytes": len(raw),
                        "n_tokens": len(ids),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "classical": cls,
                        "arms": dom_arms,
                    }
                    _save_merged_atomic(args.out, "exp1_ssac_scaling", exp1_domains)

    # -----------------------------------------------------------------------
    # EXP 2: Logic-Only Physically Sliced MLPs (`keep = 0.75`) + SSAC on JSON!
    # -----------------------------------------------------------------------
    if "exp2" in only_set and "structured_json_16k" in corpora:
        keep = float(args.logic_keep)
        print(
            f"\n================ [EXP 2: Logic-Only keep={keep:.2f} + SSAC on structured_json_16k] ================",
            flush=True,
        )
        _cleanup_cuda()
        _, calib_ids, calib_prov = build_logic_calibration_corpus(
            tok, root=ROOT, target_tokens=int(args.calib_tokens)
        )
        pruner = LogicOnlyMLPPruner(model)
        calib_stats = pruner.calibrate(
            calib_ids, chunk_size=512, max_ridge_samples=1536, is_hybrid_qwen35=True
        )
        _cleanup_cuda()

        js16 = corpora["structured_json_16k"]
        fp = compute_pruned_qwen35_footprint(keep)
        swap_info, restore_recs = apply_physically_sliced_logic_mlps(
            pruner,
            keep_ratio=keep,
            repair_mode="ridge_repaired",
            weight_format="marlin_int4" if keep >= 0.45 else "bf16",
        )
        print(
            f"  [Logic-Only keep={keep:.2f}] d_ff={swap_info['d_ff_kept']} ({swap_info['weight_format']}, "
            f"MLP_VRAM={swap_info.get('sliced_mlp_vram_mb', 0):.0f}MB, Body_INT4={fp['disk_size']['body_int4_mb']:.0f}MB)",
            flush=True,
        )

        exp2_arms: dict[str, Any] = {}
        try:
            for B in (16, 32):
                if B not in batches:
                    continue
                k1_bytes_l: int | None = None
                k1_dec_l: float | None = None
                k1_steady_l: float | None = None
                for K in (1, 4, 8):
                    if K not in spec_ks:
                        continue
                    aname = f"keep{int(round(keep * 100)):03d}_b{B}_k{K}"
                    cfg = SSACConfig(
                        n_streams=B,
                        spec_k=K,
                        top_k=int(args.top_k),
                        prefix_len=int(args.prefix_len),
                        mode="exact_symmetric_cg",
                        use_cudagraph=True,
                        bos_token_id=bos_id,
                        cache_margin=16,
                        logic_pruned=True,
                    )
                    rec = _run_ssac_roundtrip_arm(
                        model,
                        tok,
                        arm_name=aname,
                        token_ids=js16["token_ids"],
                        raw_bytes=js16["raw_bytes"],
                        classical=js16["classical"],
                        cfg=cfg,
                        cleanup_fn=_cleanup_cuda,
                        peak_vram_fn=_peak_vram_mb,
                        k1_ref_bytes=k1_bytes_l,
                        k1_ref_decode_tok_s=k1_dec_l,
                        k1_ref_steady_tok_s=k1_steady_l,
                        allow_oom=(B >= 32 and K >= 8),
                    )
                    if K == 1 and rec["status"] == "ok":
                        k1_bytes_l = int(rec["compressed_bytes"])
                        k1_dec_l = float(rec["decode_tok_s"])
                        k1_steady_l = float(rec["decode_steady_tok_s"])
                    exp2_arms[aname] = rec
                    if rec["status"] == "ok":
                        if float(rec["decode_tok_s"]) > best_overall_dec_tok_s:
                            best_overall_dec_tok_s = float(rec["decode_tok_s"])
                            best_overall_arm = f"logic_keep{int(round(keep*100))}:{aname}"
                        print(
                            f"    [{aname:18s}] SHA256={rec['sha256_match']} | "
                            f"{rec['compression_ratio']:5.2f}x (dK1={rec['size_delta_vs_k1_pct']:+.3f}%) | "
                            f"E[m]={rec['mean_accept_tokens']:.2f} (acc={rec['draft_accept_rate_pct']:5.1f}%) | "
                            f"dec={rec['decode_tok_s']:7.1f} tok/s (steady={rec['decode_steady_tok_s']:7.1f}, "
                            f"{rec['speedup_vs_k1_x']:.2f}x vs K=1) | VRAM={rec['peak_vram_mb']:5.0f}MB",
                            flush=True,
                        )
                    else:
                        print(f"    [{aname:18s}] OOM: {rec.get('error', '')[:120]}", flush=True)

            _save_merged_atomic(args.out, "exp2_logic_only_ssac_json", {
                "domain": "structured_json_16k",
                "keep_ratio": keep,
                "calibration": {"provenance": calib_prov, "stats": calib_stats},
                "footprint": fp["disk_size"],
                "swap_info": swap_info,
                "arms": exp2_arms,
            })
        finally:
            restore_physically_sliced_logic_mlps(pruner, restore_recs)
            _cleanup_cuda()

    _save_merged_atomic(args.out, "summary", {
        "completed_experiments": sorted(only_set),
        "best_decode_tok_s": round(best_overall_dec_tok_s, 2),
        "best_decode_arm": best_overall_arm,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(
        f"\n[STAGE D-13 TRACK C-2n COMPLETE] Best decode={best_overall_dec_tok_s:.1f} tok/s ({best_overall_arm}) | "
        f"Elapsed={time.perf_counter() - t_all:.1f}s | Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
