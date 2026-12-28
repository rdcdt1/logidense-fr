"""Mutable Champion Codec (`compression_lab/candidate_codec.py`) for the Compression Optimization Arena.

THIS IS THE SINGLE PRIMARY FILE DEEPSEEK EDITS IN THE AUTONOMOUS OPTIMIZATION LOOP.

Starter Configuration (Iter 0 Baseline):
  - Backbone Variant : `self_healed_keep050` (`adapters/qwen35_self_healed_logic_keep050.pt`,
    128-aligned Marlin INT4 `d_ff = 4608`, instant `< 5s` mount via
    `apply_healed_logic_mlp_checkpoint`; falls back cleanly to `full_4b` if absent or on mock models).
    Switch `CODEC_VARIANT` to `"self_healed_keep035"` or `"full_4b"` to explore other operating points.
  - Streaming Scorer : Batched tiled-prefill (`score_tokens_batched_tiled_prefill`,
    `B = 8, chunk = 2048, tile = 512, lm_head_max_rows = 128`, `~2,850-3,000 tok/s`).
  - Bit-Exact Codec  : Verified Symmetric Speculative Arithmetic Coding (`SSAC`,
    `B = 64, K = 1, top_k = 1024`, `qwen35_ssac_codec.py`, `~900-1,012 tok/s`, `SHA256 = True`).
  - Determinism      : `allow_bf16_reduced_precision_reduction = False`, `allow_tf32 = False`,
    `torch.use_deterministic_algorithms(True, warn_only=True)`, deterministic cuDNN.

Required Gatekeeper Contract (DO NOT BREAK SIGNATURES):
  - `prepare_codec_state(model, tok) -> dict`
  - `score_domain_tokens(model, tok, token_ids, raw_bytes, domain_name, state) -> dict`
  - `encode_and_decode_bitexact(model, tok, raw_bytes, domain_name, state) -> dict`
  - `decode_bitexact(model, tok, bitstream, domain_name, state) -> dict` (independent decode verifier)
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from typing import Any, Sequence

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from eval_track_c2p_100mb_1gb_scaling import (  # noqa: E402
    score_tokens_batched_tiled_prefill,
)
from eval_track_c2q_self_healed_logic_compressor import (  # noqa: E402
    apply_healed_logic_mlp_checkpoint,
)
from qwen35_logic_only_pruner import _get_decoder_layers  # noqa: E402
from qwen35_o1_neural_compressor import (  # noqa: E402
    DEFAULT_FREQ_BITS,
    _infer_model_device,
)
from qwen35_ssac_codec import (  # noqa: E402
    SSACConfig,
    compress_tokens_ssac,
    decompress_tokens_ssac,
    unpack_q35s_container,
)


# ---------------------------------------------------------------------------
# Tunable Hyperparameters & Operating Point (Iter 0 Champion Stack)
# ---------------------------------------------------------------------------

CODEC_NAME: str = "qwen35_self_healed_ssac_baseline"
CODEC_VERSION: str = "iter0_starter"

# Operating point: "self_healed_keep050" | "self_healed_keep035" | "full_4b"
CODEC_VARIANT: str = "self_healed_keep050"

ADAPTER_CHECKPOINTS: dict[str, str] = {
    "self_healed_keep050": os.path.join(ROOT, "adapters", "qwen35_self_healed_logic_keep050.pt"),
    "self_healed_keep035": os.path.join(ROOT, "adapters", "qwen35_self_healed_logic_keep035.pt"),
}

# Batched tiled-prefill streaming scorer knobs (1.00 MiB 4-domain suite)
SCORE_BATCH_SIZE: int = 8
SCORE_CHUNK_TOKENS: int = 2048
SCORE_TILE_TOKENS: int = 512
SCORE_LM_HEAD_MAX_ROWS: int = 128

# Live bit-exact SSAC encode + decode knobs (3 x 16 KB SHA-256 gate)
SSAC_N_STREAMS: int = 64
SSAC_SPEC_K: int = 1
SSAC_TOP_K: int = 1024
SSAC_PREFIX_LEN: int = 0
SSAC_USE_CUDAGRAPH: bool = True
SSAC_CACHE_MARGIN: int = 16
SSAC_OOM_FALLBACK_STREAMS: int = 32
SSAC_FREQ_BITS: int = DEFAULT_FREQ_BITS

# Optional strictly-causal post-logit online mixer hook (disabled in Iter 0 baseline)
USE_CAUSAL_MIXER: bool = False


# ---------------------------------------------------------------------------
# Internal Helpers (Strictly Zero CUDA Calls on CPU!)
# ---------------------------------------------------------------------------


def _cleanup_device(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg)


def _resolve_bos_token_id(tok: Any) -> int:
    bos = getattr(tok, "bos_token_id", None)
    if isinstance(bos, int) and bos >= 0:
        return bos
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int) and eos >= 0:
        return eos
    return 0


def _configure_determinism() -> dict[str, Any]:
    """Enforce sacred CUDA determinism flags without touching GPU devices on CPU-only runs."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    cudnn_det = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        cudnn_det = True
    bf16_red = None
    tf32 = None
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
        bf16_red = False
        tf32 = False
    return {
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": cudnn_det,
        "allow_bf16_reduced_precision_reduction": bf16_red,
        "allow_tf32": tf32,
    }


def _model_num_layers(model: Any) -> int:
    try:
        return len(_get_decoder_layers(model))
    except Exception:
        cfg = getattr(model, "config", None)
        return int(getattr(cfg, "num_hidden_layers", 0) or 0)


def _encode_bytes_exact_tokens(tok: Any, raw_bytes: bytes) -> list[int]:
    """Encode UTF-8 `raw_bytes` into token IDs and assert exact BPE round-trip."""
    text = raw_bytes.decode("utf-8")
    token_ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
    rt = tok.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if rt.encode("utf-8") != raw_bytes:
        raise ValueError(
            f"Tokenizer round-trip mismatch on payload ({len(raw_bytes)} B -> {len(rt.encode('utf-8'))} B)"
        )
    return token_ids


def _resolve_ssac_streams(n_tokens: int, dev: torch.device, requested_streams: int) -> int:
    """Resolve safe SSAC stream count B respecting payload length and CPU/GPU runtime."""
    max_feasible = max(1, int(n_tokens) // 16)
    if dev.type != "cuda":
        return max(1, min(8, int(requested_streams), max_feasible))
    return max(1, min(int(requested_streams), max_feasible))


def _init_causal_mixer_state() -> dict[str, Any]:
    """Initialize optional strictly-causal online residual mixer configuration."""
    return {
        "enabled": bool(USE_CAUSAL_MIXER),
        "kind": "none" if not USE_CAUSAL_MIXER else "custom_causal_mixer",
    }


def _apply_causal_mixer_hook(
    base_result: dict[str, Any],
    *,
    domain_name: str,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Strictly causal post-scoring hook for future online mixer experiments (Iter 0: identity)."""
    if not state.get("mixer", {}).get("enabled", False):
        return base_result
    return base_result


# ---------------------------------------------------------------------------
# Public Gatekeeper Contract API
# ---------------------------------------------------------------------------


@torch.no_grad()
def prepare_codec_state(model: Any, tok: Any) -> dict[str, Any]:
    """Prepare `model` and return mutable codec `state` once before arena evaluation.

    - Sets deterministic CUDA matmul flags (`allow_bf16_reduced_precision_reduction=False`,
      `allow_tf32=False`).
    - Mounts the configured self-healed Marlin INT4 MLP checkpoint (`< 5s`) when available and
      compatible with `model`'s architecture; falls back cleanly to `full_4b` otherwise.
    - Initializes the causal online mixer state.
    """
    det_flags = _configure_determinism()
    dev = _infer_model_device(model)
    model.eval()
    bos_id = _resolve_bos_token_id(tok)

    requested_variant = str(CODEC_VARIANT).strip().lower()
    active_variant = requested_variant
    logic_pruned = False
    checkpoint_info: dict[str, Any] | None = None
    restore_records: list[Any] = []
    fallback_reason: str | None = None

    if requested_variant in ADAPTER_CHECKPOINTS:
        ckpt_path = ADAPTER_CHECKPOINTS[requested_variant]
        if not os.path.isfile(ckpt_path):
            active_variant = "full_4b"
            fallback_reason = f"checkpoint_not_found:{ckpt_path}"
        elif _model_num_layers(model) < 8:
            # Skip mounting 32-layer Qwen3.5-4B checkpoint onto tiny CPU mock models
            active_variant = "full_4b_mock"
            fallback_reason = f"mock_model_layers({_model_num_layers(model)})"
        else:
            checkpoint_info, restore_records = apply_healed_logic_mlp_checkpoint(
                model, ckpt_path, device=dev
            )
            logic_pruned = True
    elif requested_variant == "full_4b":
        active_variant = "full_4b"
    else:
        raise ValueError(
            f"Unsupported CODEC_VARIANT={requested_variant!r}; expected one of "
            f"{sorted(list(ADAPTER_CHECKPOINTS.keys()) + ['full_4b'])}"
        )

    _cleanup_device(dev)

    return {
        "codec_name": CODEC_NAME,
        "codec_version": CODEC_VERSION,
        "requested_variant": requested_variant,
        "active_variant": active_variant,
        "logic_pruned": bool(logic_pruned),
        "fallback_reason": fallback_reason,
        "checkpoint_info": checkpoint_info,
        "restore_records": restore_records,
        "bos_token_id": int(bos_id),
        "device": str(dev),
        "determinism": det_flags,
        "mixer": _init_causal_mixer_state(),
        "scorer_config": {
            "batch_size": int(SCORE_BATCH_SIZE),
            "chunk_tokens": int(SCORE_CHUNK_TOKENS),
            "tile_tokens": int(SCORE_TILE_TOKENS),
            "lm_head_max_rows": int(SCORE_LM_HEAD_MAX_ROWS),
        },
        "ssac_config": {
            "n_streams": int(SSAC_N_STREAMS),
            "spec_k": int(SSAC_SPEC_K),
            "top_k": int(SSAC_TOP_K),
            "prefix_len": int(SSAC_PREFIX_LEN),
            "use_cudagraph": bool(SSAC_USE_CUDAGRAPH),
            "cache_margin": int(SSAC_CACHE_MARGIN),
            "freq_bits": int(SSAC_FREQ_BITS),
        },
    }


@torch.no_grad()
def score_domain_tokens(
    model: Any,
    tok: Any,
    token_ids: Sequence[int],
    raw_bytes: bytes,
    domain_name: str,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Strictly causal batched tiled-prefill scoring on a locked domain (`B=8, chunk=2048, tile=512`)."""
    del tok  # token_ids are pre-tokenized by the gatekeeper for apples-to-apples evaluation
    dev = _infer_model_device(model)
    n_raw = max(1, len(raw_bytes))
    n_tok = len(token_ids)
    bos_id = int(state.get("bos_token_id", 0))

    # Scale chunk/tile cleanly for small smoke tests while keeping exact B=8, C=2048, T=512 on full runs
    if dev.type != "cuda" and n_tok <= 4096:
        batch_size = min(int(SCORE_BATCH_SIZE), 4)
        chunk_tokens = min(int(SCORE_CHUNK_TOKENS), 256)
        tile_tokens = min(int(SCORE_TILE_TOKENS), 128)
        lm_head_max_rows = min(int(SCORE_LM_HEAD_MAX_ROWS), 64)
    else:
        batch_size = int(SCORE_BATCH_SIZE)
        chunk_tokens = int(SCORE_CHUNK_TOKENS)
        tile_tokens = int(SCORE_TILE_TOKENS)
        lm_head_max_rows = int(SCORE_LM_HEAD_MAX_ROWS)

    sc = score_tokens_batched_tiled_prefill(
        model,
        token_ids,
        batch_size=batch_size,
        chunk_tokens=chunk_tokens,
        tile_tokens=tile_tokens,
        bos_token_id=bos_id,
        lm_head_max_rows=lm_head_max_rows,
        freq_bits=int(SSAC_FREQ_BITS),
    )

    shannon_bits = float(sc["shannon_bits"])
    quant_cdf_bits = float(sc["quant_cdf_bits"])
    num_chunks = int(sc["num_chunks"])
    est_bytes = int(math.ceil(quant_cdf_bits / 8.0)) + num_chunks * 8

    result: dict[str, Any] = {
        "domain_name": str(domain_name),
        "n_tokens": int(sc["n_tokens"]),
        "raw_bytes": len(raw_bytes),
        "num_chunks": num_chunks,
        "shannon_bits": round(shannon_bits, 4),
        "quant_cdf_bits": round(quant_cdf_bits, 4),
        "est_compressed_bytes": est_bytes,
        "shannon_bpb": shannon_bits / float(n_raw),
        "effective_bpb": 8.0 * float(est_bytes) / float(n_raw),
        "enc_tok_s": float(sc["forward_tok_per_s"]),
        "forward_s": float(sc["forward_s"]),
        "all_finite": bool(sc["all_finite"]),
    }
    return _apply_causal_mixer_hook(result, domain_name=domain_name, state=state)


@torch.no_grad()
def decode_bitexact(
    model: Any,
    tok: Any,
    bitstream: bytes,
    domain_name: str,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Standalone bit-exact `.q35s` decoder (receives ONLY `bitstream`, never the original payload)."""
    del domain_name
    dev = _infer_model_device(model)
    c = unpack_q35s_container(bitstream)
    use_cg = bool(SSAC_USE_CUDAGRAPH) and (dev.type == "cuda") and bool(c.flags & 1)

    _cleanup_device(dev)
    _sync_device(dev)
    t0 = time.perf_counter()
    dec_ids, dec_stats = decompress_tokens_ssac(
        model,
        bitstream,
        use_cudagraph=use_cg,
        cache_margin=int(SSAC_CACHE_MARGIN),
    )
    _sync_device(dev)
    wall_s = time.perf_counter() - t0

    dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    recovered_bytes = dec_txt.encode("utf-8")
    _cleanup_device(dev)
    return {
        "recovered_bytes": recovered_bytes,
        "n_tokens": len(dec_ids),
        "dec_tok_s": float(dec_stats["decode_tok_s"]),
        "dec_steady_tok_s": float(dec_stats["decode_steady_tok_s"]),
        "decode_s": round(wall_s, 4),
        "use_cudagraph": bool(dec_stats["use_cudagraph"]),
    }


@torch.no_grad()
def encode_and_decode_bitexact(
    model: Any,
    tok: Any,
    raw_bytes: bytes,
    domain_name: str,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Run verified bit-exact `SSAC B=64, K=1` encode + decode (`SHA256 = True`)."""
    del domain_name
    dev = _infer_model_device(model)
    n_raw = max(1, len(raw_bytes))
    bos_id = int(state.get("bos_token_id", 0))
    logic_pruned = bool(state.get("logic_pruned", False))
    token_ids = _encode_bytes_exact_tokens(tok, raw_bytes)

    actual_streams = _resolve_ssac_streams(len(token_ids), dev, int(SSAC_N_STREAMS))
    actual_cg = bool(SSAC_USE_CUDAGRAPH) and (dev.type == "cuda")
    fallback_streams_on_oom = max(1, min(int(SSAC_OOM_FALLBACK_STREAMS), actual_streams))

    def _attempt(bs: int, use_cg: bool) -> tuple[bytes, dict[str, Any], list[int], dict[str, Any], SSACConfig]:
        _cleanup_device(dev)
        cfg = SSACConfig(
            n_streams=int(bs),
            spec_k=int(SSAC_SPEC_K),
            top_k=int(SSAC_TOP_K),
            prefix_len=int(SSAC_PREFIX_LEN),
            mode="exact_symmetric_cg" if use_cg else "eager",
            use_cudagraph=bool(use_cg),
            freq_bits=int(SSAC_FREQ_BITS),
            bos_token_id=bos_id,
            cache_margin=int(SSAC_CACHE_MARGIN),
            logic_pruned=logic_pruned,
        )
        _sync_device(dev)
        bitstream_i, enc_stats_i = compress_tokens_ssac(
            model, token_ids, cfg, raw_bytes_len=len(raw_bytes)
        )
        _sync_device(dev)
        _cleanup_device(dev)

        _sync_device(dev)
        dec_ids_i, dec_stats_i = decompress_tokens_ssac(
            model,
            bitstream_i,
            use_cudagraph=cfg.resolved_use_cudagraph(),
            raw_bytes_len=len(raw_bytes),
            cache_margin=int(cfg.cache_margin),
        )
        _sync_device(dev)
        return bitstream_i, enc_stats_i, dec_ids_i, dec_stats_i, cfg

    fallback_from_b64 = False
    cg_fallback_used = False

    try:
        bitstream, enc_stats, dec_ids, dec_stats, cfg_used = _attempt(actual_streams, actual_cg)
    except RuntimeError as exc:
        if _is_oom_error(exc) and actual_streams > fallback_streams_on_oom:
            fallback_from_b64 = True
            actual_streams = fallback_streams_on_oom
            bitstream, enc_stats, dec_ids, dec_stats, cfg_used = _attempt(actual_streams, actual_cg)
        else:
            raise

    dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    recovered_bytes = dec_txt.encode("utf-8")

    # Deterministic eager retry if CUDAGraph ever exhibits a 1-ULP divergence
    if (dec_ids != token_ids or recovered_bytes != raw_bytes) and actual_cg:
        cg_fallback_used = True
        actual_cg = False
        bitstream, enc_stats, dec_ids, dec_stats, cfg_used = _attempt(actual_streams, False)
        dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        recovered_bytes = dec_txt.encode("utf-8")

    _cleanup_device(dev)

    quant_cdf_bits = float(enc_stats["quant_cdf_bits"])
    payload_bytes = int(enc_stats["payload_bytes"])
    shannon_bpb = quant_cdf_bits / float(n_raw)
    ac_bpb = 8.0 * float(len(bitstream)) / float(n_raw)
    ac_payload_bpb = 8.0 * float(payload_bytes) / float(n_raw)

    return {
        "bitstream": bitstream,
        "recovered_bytes": recovered_bytes,
        "n_tokens": len(token_ids),
        "enc_tok_s": float(enc_stats["encode_tok_s"]),
        "enc_steady_tok_s": float(enc_stats["encode_steady_tok_s"]),
        "dec_tok_s": float(dec_stats["decode_tok_s"]),
        "dec_steady_tok_s": float(dec_stats["decode_steady_tok_s"]),
        "shannon_bpb": shannon_bpb,
        "ac_bpb": ac_bpb,
        "ac_payload_bpb": ac_payload_bpb,
        "header_bytes": int(enc_stats["header_bytes"]),
        "payload_bytes": payload_bytes,
        "n_streams": int(cfg_used.n_streams),
        "spec_k": int(cfg_used.spec_k),
        "top_k": int(cfg_used.top_k),
        "use_cudagraph": bool(dec_stats["use_cudagraph"]),
        "fallback_from_b64": bool(fallback_from_b64),
        "cg_fallback_used": bool(cg_fallback_used),
        "escape_rate_pct": float(dec_stats["escape_rate_pct"]),
    }


__all__ = [
    "ADAPTER_CHECKPOINTS",
    "CODEC_NAME",
    "CODEC_VARIANT",
    "CODEC_VERSION",
    "decode_bitexact",
    "encode_and_decode_bitexact",
    "prepare_codec_state",
    "score_domain_tokens",
]
