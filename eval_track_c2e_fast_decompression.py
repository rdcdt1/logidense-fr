"""Track C-2e (Paper D Stage D-4): Practical `6–8x` Faster Bit-Exact Lossless LLM Decompression
via Interleaved Parallel-Stream Batched CUDAGraph Decoding (`eval_track_c2e_fast_decompression.py`).

Saves incrementally via atomic merged JSON to:
    `results/intelligence/qwen35_track_c2e_fast_decompression.json`

Benchmarks the exact **Speed-vs-Ratio Pareto Frontier** on 2 real `16k`-token domains:
  1. `unseen_prose_16k` (`~45–65 KB`, `~16,384` tokens, strictly unseen prose)
  2. `python_codebase_16k` (`~55–65 KB`, `~16,384` tokens, real repo Python code)

Arms evaluated on EVERY domain:
  1. `b1_eager_baseline`        : `B=1` eager (no CUDAGraph) reference round-trip (`--eager-tokens`,
                                  default `2048` or full `16k` if `0`) + exact `16k`-context eager tail probe
  2. `b1_cg_base`               : `B=1` `exact_symmetric_cg` (`StaticCache + CUDAGraph`), `P=0`
  3. `b4_cg_base`               : `B=4` `exact_symmetric_cg`, `P=0`
  4. `b8_cg_base`               : `B=8` `exact_symmetric_cg`, `P=0`
  5. `b8_cg_prefix128`          : `B=8` `exact_symmetric_cg` + `P=128` Shared-Prefix Warm-Start
  6. `b4_cg_prefix128_v2mix`    : `B=4` `exact_symmetric_cg` + `P=128` + `CausalSuffixMatchMixer` + `CausalOnlineTemperature`
  7. `b8_cg_prefix128_v2mix`    : `B=8` `exact_symmetric_cg` + `P=128` + `CausalSuffixMatchMixer` + `CausalOnlineTemperature`
  8. `b8_fast_prefill_enc_cg_dec`: `B=8` `fast_prefill_encode_cg_decode` (`P=128`) + exact BF16
                                  prefill-vs-CUDAGraph divergence diagnostics!

Reports for EVERY arm:
  - Exact `SHA256_MATCH` (`True` / `False`)
  - Compressed bytes & Compression Ratio (`x` vs raw, `x` vs `gzip -9`, `x` vs `lzma -9`)
  - Exact Compression speed (`tok/s` & `KB/s`)
  - Exact Decompression speed (`tok/s` & `KB/s`) & Decompression Speedup (`x` vs `B=1` eager!)
  - Peak VRAM (`MB`) verifying every `B in {1, 4, 8}` stays safely `< 5,500 MB` on 8 GB RTX 4070!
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

from qwen35_fast_batched_decompressor import (  # noqa: E402
    FastBatchedCodecConfig,
    FastVectorizedCDF,
    benchmark_classical_compressors,
    compress_tokens_batched,
    decompress_tokens_batched,
    diagnose_prefill_vs_cg_divergence,
)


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


def _canonicalize_token_ids(tok: Any, raw_ids: list[int], target_tokens: int) -> tuple[str, list[int]]:
    """Trim to `target_tokens` and stabilize once through `tok.decode -> tok.encode` so UTF-8 SHA-256 is exact."""
    ids = list(raw_ids[: int(target_tokens)])
    txt = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    ids2 = tok.encode(txt, add_special_tokens=False)
    txt2 = tok.decode(ids2, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if txt2 != txt:
        # One more stabilization pass if boundary BPE merge occurred
        ids3 = tok.encode(txt2, add_special_tokens=False)
        txt3 = tok.decode(ids3, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert txt3 == txt2, "Tokenizer round-trip did not stabilize!"
        return txt2, ids3
    return txt, ids2


@torch.no_grad()
def _probe_b1_eager_16k_tail_tok_s(
    model: Any,
    token_ids: list[int],
    *,
    bos_id: int,
    tail_steps: int = 128,
    prefill_chunk: int = 512,
) -> dict[str, Any]:
    """Measure exact `B=1` eager decode throughput (`tok/s`) at full `16k`-token KV depth
    (prefills `token_ids[:-tail_steps]` in chunks, then runs `tail_steps` eager decode + CDF steps)."""
    dev = next(model.lm_head.buffers()).device if len(list(model.lm_head.buffers())) > 0 else next(model.lm_head.parameters()).device
    L = len(token_ids)
    n_tail = min(max(16, int(tail_steps)), max(1, L - 1))
    pref_seq = [int(bos_id)] + token_ids[: L - n_tail]
    tail_seq = token_ids[L - n_tail :]

    pkv: Any = None
    pos = 0
    for s0 in range(0, len(pref_seq), int(prefill_chunk)):
        sub = pref_seq[s0 : s0 + int(prefill_chunk)]
        inp = torch.tensor([sub], dtype=torch.long, device=dev)
        p_ids = torch.arange(pos, pos + len(sub), dtype=torch.long, device=dev).unsqueeze(0)
        out = model.model(input_ids=inp, position_ids=p_ids, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        pos += len(sub)

    cdf_builder = FastVectorizedCDF()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for tok_id in tail_seq:
        inp = torch.tensor([[int(tok_id)]], dtype=torch.long, device=dev)
        p_ids = torch.tensor([[pos]], dtype=torch.long, device=dev)
        out = model(input_ids=inp, position_ids=p_ids, past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv = out.past_key_values
        _ = cdf_builder.build_cdf(out.logits[:, -1, :], is_logits=True)
        pos += 1
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    del pkv
    return {
        "context_depth": L - n_tail,
        "tail_steps": n_tail,
        "elapsed_s": round(dt, 4),
        "decode_tok_s": round(n_tail / max(1e-6, dt), 2),
    }


def _build_arm_specs(prefix_len: int) -> list[dict[str, Any]]:
    P = int(prefix_len)
    return [
        {
            "name": "b1_eager_baseline",
            "n_streams": 1,
            "prefix_len": 0,
            "mode": "eager",
            "use_cudagraph": False,
            "use_causal_temp": False,
            "use_suffix_mixer": False,
            "is_eager_ref": True,
        },
        {
            "name": "b1_cg_base",
            "n_streams": 1,
            "prefix_len": 0,
            "mode": "exact_symmetric_cg",
            "use_cudagraph": True,
            "use_causal_temp": False,
            "use_suffix_mixer": False,
        },
        {
            "name": "b4_cg_base",
            "n_streams": 4,
            "prefix_len": 0,
            "mode": "exact_symmetric_cg",
            "use_cudagraph": True,
            "use_causal_temp": False,
            "use_suffix_mixer": False,
        },
        {
            "name": "b8_cg_base",
            "n_streams": 8,
            "prefix_len": 0,
            "mode": "exact_symmetric_cg",
            "use_cudagraph": True,
            "use_causal_temp": False,
            "use_suffix_mixer": False,
        },
        {
            "name": f"b8_cg_prefix{P}",
            "n_streams": 8,
            "prefix_len": P,
            "mode": "exact_symmetric_cg",
            "use_cudagraph": True,
            "use_causal_temp": False,
            "use_suffix_mixer": False,
        },
        {
            "name": f"b4_cg_prefix{P}_v2mix",
            "n_streams": 4,
            "prefix_len": P,
            "mode": "exact_symmetric_cg",
            "use_cudagraph": True,
            "use_causal_temp": True,
            "use_suffix_mixer": True,
        },
        {
            "name": f"b8_cg_prefix{P}_v2mix",
            "n_streams": 8,
            "prefix_len": P,
            "mode": "exact_symmetric_cg",
            "use_cudagraph": True,
            "use_causal_temp": True,
            "use_suffix_mixer": True,
        },
        {
            "name": "b8_fast_prefill_enc_cg_dec",
            "n_streams": 8,
            "prefix_len": P,
            "mode": "fast_prefill_encode_cg_decode",
            "use_cudagraph": True,
            "use_causal_temp": False,
            "use_suffix_mixer": False,
            "run_divergence_diag": True,
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track C-2e: Practical 6-8x Faster Bit-Exact Lossless LLM Decompression via Batched CUDAGraph"
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--lm-head-mode", default="w8", choices=("w8", "bf16"))
    ap.add_argument("--out", default="results/intelligence/qwen35_track_c2e_fast_decompression.json")
    ap.add_argument("--domains", default="unseen_prose_16k,python_codebase_16k")
    ap.add_argument("--arms", default="all", help="'all' or comma-separated subset of arm names")
    ap.add_argument("--target-tokens", type=int, default=16384)
    ap.add_argument(
        "--eager-tokens",
        type=int,
        default=2048,
        help="Tokens for full B=1 eager encode+decode round-trip (0 = full --target-tokens)",
    )
    ap.add_argument("--prefix-len", type=int, default=128)
    ap.add_argument("--diag-tokens", type=int, default=2048, help="Tokens for BF16 prefill-vs-CG divergence probe")
    args = ap.parse_args()

    # Lazy-import GPU/Triton runtime modules AFTER argparse so `--help` works on CPU-only hosts!
    from eval_grow_before_loop import _cleanup_cuda, _peak_vram_mb
    from eval_track_b1_frontier45 import _load_real_prose_docs
    from eval_track_c2_data_compression import _build_python_codebase_corpus
    from fast_qwen35_engine import load_fast_qwen35_marlin

    t_all = time.perf_counter()
    selected_domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    arm_specs = _build_arm_specs(int(args.prefix_len))
    if args.arms.strip().lower() != "all":
        want = {a.strip() for a in args.arms.split(",") if a.strip()}
        arm_specs = [a for a in arm_specs if a["name"] in want]
        if not arm_specs:
            raise ValueError(f"No matching arms for --arms={args.arms!r}")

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
    base_vram_mb = _peak_vram_mb()

    _save_merged_atomic(args.out, "run_config", {
        "model_dir": args.model_dir,
        "lm_head_mode": args.lm_head_mode,
        "target_tokens": int(args.target_tokens),
        "eager_tokens": int(args.eager_tokens),
        "prefix_len": int(args.prefix_len),
        "domains": selected_domains,
        "arms": [a["name"] for a in arm_specs],
        "base_model_vram_mb": base_vram_mb,
    })

    # Build requested 16k domains
    domain_data: list[dict[str, Any]] = []
    if "unseen_prose_16k" in selected_domains:
        prose_docs = _load_real_prose_docs(tok, n_docs=2, target_toks=max(8192, (int(args.target_tokens) + 1) // 2), skip_first=0)
        raw_ids = [tid for d in prose_docs for tid in d[0].tolist()]
        prose_txt, prose_ids = _canonicalize_token_ids(tok, raw_ids, int(args.target_tokens))
        domain_data.append({
            "name": "unseen_prose_16k",
            "text": prose_txt,
            "raw_bytes": prose_txt.encode("utf-8"),
            "token_ids": prose_ids,
        })

    if "python_codebase_16k" in selected_domains:
        _, py_raw_ids = _build_python_codebase_corpus(tok, target_tokens=int(args.target_tokens) + 128)
        py_txt, py_ids = _canonicalize_token_ids(tok, py_raw_ids, int(args.target_tokens))
        domain_data.append({
            "name": "python_codebase_16k",
            "text": py_txt,
            "raw_bytes": py_txt.encode("utf-8"),
            "token_ids": py_ids,
        })

    all_domain_results: dict[str, Any] = {}

    for dom in domain_data:
        dname = dom["name"]
        full_ids: list[int] = dom["token_ids"]
        full_raw: bytes = dom["raw_bytes"]
        full_sha = hashlib.sha256(full_raw).hexdigest()
        classical = benchmark_classical_compressors(full_raw)
        gz_bytes = classical["gzip_9"]["compressed_bytes"]
        lz_bytes = classical["lzma_9"]["compressed_bytes"]

        print(
            f"\n==================== DOMAIN: {dname} "
            f"(raw={len(full_raw):,}B = {len(full_raw)/1024:.1f}KB, tokens={len(full_ids):,}) ====================\n"
            f"  Classical: gzip-9={gz_bytes:,}B ({classical['gzip_9']['compression_ratio']:.2f}x) | "
            f"bz2-9={classical['bz2_9']['compressed_bytes']:,}B ({classical['bz2_9']['compression_ratio']:.2f}x) | "
            f"lzma-9={lz_bytes:,}B ({classical['lzma_9']['compression_ratio']:.2f}x)",
            flush=True,
        )

        dom_arms: dict[str, Any] = {}
        eager_ref_tok_s: float | None = None
        eager_16k_tail_tok_s: float | None = None
        b1_cg_tok_s: float | None = None

        for spec in arm_specs:
            aname = spec["name"]
            is_eager_ref = bool(spec.get("is_eager_ref", False))
            if is_eager_ref and int(args.eager_tokens) > 0 and int(args.eager_tokens) < len(full_ids):
                arm_txt, arm_ids = _canonicalize_token_ids(tok, full_ids, int(args.eager_tokens))
                arm_raw = arm_txt.encode("utf-8")
                arm_classical = benchmark_classical_compressors(arm_raw)
            else:
                arm_txt = dom["text"]
                arm_ids = full_ids
                arm_raw = full_raw
                arm_classical = classical

            arm_sha_orig = hashlib.sha256(arm_raw).hexdigest()
            cfg = FastBatchedCodecConfig(
                n_streams=int(spec["n_streams"]),
                prefix_len=int(spec["prefix_len"]),
                mode=str(spec["mode"]),
                use_cudagraph=bool(spec["use_cudagraph"]),
                use_causal_temp=bool(spec["use_causal_temp"]),
                temp_update_every=64,
                use_suffix_mixer=bool(spec["use_suffix_mixer"]),
                bos_token_id=bos_id,
            )

            _cleanup_cuda()
            torch.cuda.reset_peak_memory_stats()

            bitstream, enc_stats = compress_tokens_batched(
                model, arm_ids, cfg, raw_bytes_len=len(arm_raw)
            )
            dec_ids, dec_stats = decompress_tokens_batched(
                model,
                bitstream,
                use_cudagraph=cfg.resolved_use_cudagraph(),
                raw_bytes_len=len(arm_raw),
            )
            arm_peak_vram_mb = _peak_vram_mb()

            dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            dec_raw = dec_txt.encode("utf-8")
            arm_sha_dec = hashlib.sha256(dec_raw).hexdigest()
            tok_exact = (dec_ids == arm_ids)
            sha_exact = (arm_sha_dec == arm_sha_orig) and tok_exact

            # Strict assertion on all exact_symmetric_cg & eager arms!
            if cfg.mode in ("exact_symmetric_cg", "eager"):
                assert sha_exact, (
                    f"CRITICAL: Bit-exact SHA-256 verification FAILED on {dname}/{aname}! "
                    f"tok_exact={tok_exact}, orig={arm_sha_orig[:12]}, dec={arm_sha_dec[:12]}"
                )

            extra_diag: dict[str, Any] = {}
            if is_eager_ref:
                eager_ref_tok_s = float(dec_stats["decode_tok_s"])
                if len(arm_ids) < len(full_ids):
                    _cleanup_cuda()
                    tail_probe = _probe_b1_eager_16k_tail_tok_s(
                        model, full_ids, bos_id=bos_id, tail_steps=128
                    )
                    eager_16k_tail_tok_s = float(tail_probe["decode_tok_s"])
                    extra_diag["eager_16k_tail_probe"] = tail_probe
                else:
                    eager_16k_tail_tok_s = eager_ref_tok_s

            if aname == "b1_cg_base":
                b1_cg_tok_s = float(dec_stats["decode_tok_s"])

            if spec.get("run_divergence_diag"):
                _cleanup_cuda()
                diag_n = min(len(full_ids), int(args.diag_tokens))
                extra_diag["prefill_vs_cg_divergence"] = diagnose_prefill_vs_cg_divergence(
                    model, full_ids[:diag_n], cfg
                )

            arm_gz_b = arm_classical["gzip_9"]["compressed_bytes"]
            arm_lz_b = arm_classical["lzma_9"]["compressed_bytes"]
            comp_bytes = len(bitstream)
            dec_tok_s = float(dec_stats["decode_tok_s"])

            rec: dict[str, Any] = {
                "arm": aname,
                "mode": cfg.mode,
                "n_streams": cfg.n_streams,
                "prefix_len": cfg.prefix_len,
                "use_cudagraph": bool(dec_stats["use_cudagraph"]),
                "use_causal_temp": cfg.use_causal_temp,
                "use_suffix_mixer": cfg.use_suffix_mixer,
                "n_tokens": len(arm_ids),
                "raw_bytes": len(arm_raw),
                "compressed_bytes": comp_bytes,
                "compression_ratio": round(len(arm_raw) / max(1, comp_bytes), 4),
                "vs_gzip9_ratio": round(arm_gz_b / max(1, comp_bytes), 4),
                "vs_lzma9_ratio": round(arm_lz_b / max(1, comp_bytes), 4),
                "bits_per_byte": round(8.0 * comp_bytes / max(1, len(arm_raw)), 4),
                "bits_per_token": enc_stats["bits_per_token"],
                "coding_overhead_pct": enc_stats["coding_overhead_pct"],
                "sha256_orig": arm_sha_orig,
                "sha256_dec": arm_sha_dec,
                "token_exact": bool(tok_exact),
                "sha256_match": bool(sha_exact),
                "encode_s": enc_stats["encode_s"],
                "encode_tok_s": enc_stats["encode_tok_s"],
                "encode_kb_s": enc_stats.get("encode_kb_s", 0.0),
                "decode_s": dec_stats["decode_s"],
                "decode_steady_s": dec_stats["decode_steady_s"],
                "decode_tok_s": dec_tok_s,
                "decode_steady_tok_s": dec_stats["decode_steady_tok_s"],
                "decode_kb_s": dec_stats.get("decode_kb_s", 0.0),
                "decode_steady_kb_s": dec_stats.get("decode_steady_kb_s", 0.0),
                "decode_graph_capture_s": dec_stats["decode_graph_capture_s"],
                "decode_speedup_vs_b1_eager_x": (
                    round(dec_tok_s / max(1e-6, eager_ref_tok_s), 2) if eager_ref_tok_s else None
                ),
                "decode_speedup_vs_b1_eager_16k_x": (
                    round(dec_tok_s / max(1e-6, eager_16k_tail_tok_s), 2) if eager_16k_tail_tok_s else None
                ),
                "decode_speedup_vs_b1_cg_x": (
                    round(dec_tok_s / max(1e-6, b1_cg_tok_s), 2) if b1_cg_tok_s else None
                ),
                "peak_vram_mb": arm_peak_vram_mb,
                **extra_diag,
            }
            dom_arms[aname] = rec

            spd_str = (
                f"{rec['decode_speedup_vs_b1_eager_x']:.2f}x vs B1-eager"
                if rec["decode_speedup_vs_b1_eager_x"] is not None
                else "ref"
            )
            print(
                f"  [{aname:26s}] SHA256={str(sha_exact):5s} | "
                f"{comp_bytes:6,}B ({rec['compression_ratio']:5.2f}x, {rec['vs_gzip9_ratio']:.2f}x<gz, {rec['vs_lzma9_ratio']:.2f}x<lzma) | "
                f"enc={rec['encode_tok_s']:6.1f} tok/s ({rec['encode_kb_s']:5.1f} KB/s) | "
                f"dec={dec_tok_s:6.1f} tok/s ({rec['decode_kb_s']:5.1f} KB/s, {spd_str}) | "
                f"VRAM={arm_peak_vram_mb:6.0f}MB",
                flush=True,
            )

            _cleanup_cuda()
            all_domain_results[dname] = {
                "raw_bytes": len(full_raw),
                "n_tokens": len(full_ids),
                "sha256": full_sha,
                "classical": classical,
                "arms": dom_arms,
            }
            _save_merged_atomic(args.out, "domains", all_domain_results)

    # Final Pareto summary across all completed domains
    summary: dict[str, Any] = {}
    for dname, dobj in all_domain_results.items():
        arms = dobj["arms"]
        exact_arms = {k: v for k, v in arms.items() if v.get("sha256_match")}
        fastest_exact = max(exact_arms.values(), key=lambda r: r["decode_tok_s"]) if exact_arms else None
        best_ratio_exact = max(exact_arms.values(), key=lambda r: r["compression_ratio"]) if exact_arms else None
        summary[dname] = {
            "all_symmetric_arms_sha256_exact": all(
                v["sha256_match"] for v in arms.values() if v["mode"] in ("exact_symmetric_cg", "eager")
            ),
            "max_peak_vram_mb": max((v["peak_vram_mb"] for v in arms.values()), default=0.0),
            "fastest_bit_exact_arm": {
                "arm": fastest_exact["arm"],
                "decode_tok_s": fastest_exact["decode_tok_s"],
                "decode_kb_s": fastest_exact["decode_kb_s"],
                "decode_speedup_vs_b1_eager_x": fastest_exact["decode_speedup_vs_b1_eager_x"],
                "decode_speedup_vs_b1_eager_16k_x": fastest_exact["decode_speedup_vs_b1_eager_16k_x"],
                "compression_ratio": fastest_exact["compression_ratio"],
                "peak_vram_mb": fastest_exact["peak_vram_mb"],
            }
            if fastest_exact
            else None,
            "highest_ratio_bit_exact_arm": {
                "arm": best_ratio_exact["arm"],
                "compression_ratio": best_ratio_exact["compression_ratio"],
                "decode_tok_s": best_ratio_exact["decode_tok_s"],
                "decode_speedup_vs_b1_eager_x": best_ratio_exact["decode_speedup_vs_b1_eager_x"],
            }
            if best_ratio_exact
            else None,
        }

    _save_merged_atomic(args.out, "summary", {
        "per_domain": summary,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(f"\n[TRACK C-2e COMPLETE] Elapsed={time.perf_counter()-t_all:.1f}s | Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
