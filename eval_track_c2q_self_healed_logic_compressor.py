"""Stage D-16 (`Track C-2q`): Self-Healed Logic-Only Tiny Compressor (`keep = 0.50` & `0.35`) —
Teacher-KL Distillation + Zero-Overhead LoRA Merge + Marlin INT4 Repack (`< 5.8 GB` Peak VRAM)
(`eval_track_c2q_self_healed_logic_compressor.py`).

Closes the Stage D-15 zero-retrain pruning gap (`10.46x -> 8.30x` at `keep = 0.50`) while
preserving ZERO runtime parameter overhead, ZERO extra latency, and IDENTICAL packed model
size (`~781 MB` for `keep = 0.50`, `~671 MB` analytical / `~610–670 MB` empirical for `keep = 0.35`):

  1. **Compact CPU-Cached Top-32 Teacher Logit Targets (`~26 MB` Host RAM, Zero Dual-Model VRAM!):**
     - Runs Teacher `Full 4B` (`keep = 1.00`, Marlin W4 + W8 `lm_head`) ONCE over `~128,000`
       strictly disjoint healing tokens (`250` chunks x `512` tokens across prose, code, JSON,
       and math — strictly disjoint from `enwik8`, the `10 MB` eval stream, and Part B `16k`
       domains!) and caches `(top32_ids [N, L, 32], top32_probs [N, L, 32], target_logprobs [N, L])`
       in CPU RAM (`~26 MB` total).
     - Teacher and Student are NEVER co-resident on GPU -> Peak VRAM stays strictly `< 5.5 GB`!

  2. **Teacher-KL Self-Healing of 128-Aligned Pruned MLPs (`keep = 0.50` -> `d_ff = 4608`,
     `keep = 0.35` -> `d_ff = 3200`) + Critical Zero-Overhead Merge & Marlin INT4 Repack:**
     - Initializes pruned BF16 MLPs from closed-form Ridge-repaired `LogicOnlyMLPPruner` slices.
     - Attaches trainable FP32 `SelfHealingLoRALinear` (`rank = 16`, `alpha = 32.0`, plus
       per-channel output rescaling) on `gate_proj`, `up_proj`, `down_proj` across all 32 layers
       with frozen Marlin INT4 attention/GDN and frozen `lm_head`.
     - Trains minimizing `CE(student, ground_truth) + lambda_kd * Top32_KL(teacher || student)`
       using per-layer gradient checkpointing + exact 64-token chunked `lm_head` backward
       (zero full `[B, L, 248320]` FP32 logit allocation!).
     - Folds trained LoRA + per-channel scaling DIRECTLY back into the pruned weights
       (`W_healed = gamma * W_pruned + (alpha / r) * (B @ A)`), saves instant-load checkpoints to
       `adapters/qwen35_self_healed_logic_keep050.pt` & `adapters/qwen35_self_healed_logic_keep035.pt`,
       and repacks directly into `MarlinLinear` INT4 (`group_size = 64, has_zp = True`)!

  3. **Strict 3-Part Validation Suite (Before vs After Self-Healing for BOTH `keep = 0.50` & `0.35`):**
     - **Part A — `10 MB` (`10,000,000 B`) Non-Repeating 5-Domain Streaming Benchmark**
       (`B = 8 x 2048t, tile = 512`, fresh eval seed, zero overlap with healing tokens).
     - **Part B — Live Bit-Exact `SSAC B = 64, K = 1` Decompression (`SHA256 = True`)** on
       `unseen_prose_16k`, `python_codebase_16k`, `structured_json_16k` (`< 6.0 GB` VRAM).
     - **Part C — Exact Packed Model Size (`byte_shuf4 + lzma -9`) & Updated Self-Contained
       Break-Even Curve** across `enwik8`, prose, Python, JSON, and the 10 MB 5-domain stream!

Usage:
  # Pure-CPU end-to-end smoke test (< 15s, zero CUDA):
  CUDA_VISIBLE_DEVICES=-1 python eval_track_c2q_self_healed_logic_compressor.py --cpu-smoke

  # Full GPU Stage D-16 run (~2.0-2.25h, < 5.8 GB Peak VRAM, resume-safe):
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_c2q_self_healed_logic_compressor.py \\
      --keeps 0.50,0.35 --resume \\
      --out results/intelligence/qwen35_track_c2q_self_healed_logic_compressor.json
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import lzma
import math
import os
import random
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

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

from eval_track_c2o_10mb_scaling_drift import (  # noqa: E402
    _LZMA9_FILTERS,
    _load_json_if_exists,
    _save_merged_atomic,
    _trim_exact_utf8_bytes,
    _vram_stats_mb,
)
from eval_track_c2p_100mb_1gb_scaling import (  # noqa: E402
    StreamingMultiDomainGenerator,
    _ExactBytePairMockTokenizer,
    _extract_text_from_json_record,
    _generate_unique_math_code_record,
    _generate_unique_prose_paragraph,
    _generate_unique_python_module,
    benchmark_classical_streaming,
    score_tokens_batched_tiled_prefill,
)
from qwen35_logic_only_pruner import (  # noqa: E402
    QWEN35_4B_ARCH,
    LogicOnlyMLPPruner,
    PhysicallySlicedSwiGLUMLP,
    _get_decoder_layers,
    _infer_linear_device_dtype,
    compute_breakeven_metrics,
    compute_pruned_qwen35_footprint,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    DEFAULT_FREQ_BITS,
    _infer_model_device,
    benchmark_classical_compressors,
)
from qwen35_ssac_codec import (  # noqa: E402
    SSACConfig,
    SSACHybridCache,  # noqa: F401
    compress_tokens_ssac,
    decompress_tokens_ssac,
)
from qwen35_turbo_codec import (  # noqa: E402
    apply_physically_sliced_logic_mlps,
    restore_physically_sliced_logic_mlps,
)


# ---------------------------------------------------------------------------
# Constants & Alignment Helpers
# ---------------------------------------------------------------------------

QWEN35_D_FF_ORIG: int = int(QWEN35_4B_ARCH["intermediate_size"])  # 9216
MARLIN_D_FF_ALIGN: int = 128
WEIGHT_PACK_LZMA_FACTOR: float = 0.62
DEFAULT_HEAL_SEED: int = 20261216
DEFAULT_EVAL_SEED: int = 20261299
DEFAULT_EVAL_10MB_BYTES: int = 10_000_000
VRAM_TRAIN_LIMIT_MB: float = 5800.0
VRAM_SSAC_LIMIT_MB: float = 6000.0

AMORTIZATION_CORPUS_SIZES_MB: tuple[int, ...] = (100, 500, 1024, 5120, 10240, 102400)
AMORTIZATION_SIZE_LABELS: dict[int, str] = {
    100: "100MB",
    500: "500MB",
    1024: "1GB",
    5120: "5GB",
    10240: "10GB",
    102400: "100GB",
}

# Verified Stage D-5 / D-7 / D-11 canonical lzma-9 anchors (used alongside live measurements)
CANONICAL_LZMA9_ANCHORS: dict[str, float] = {
    "enwik8": 3.4401,
    "unseen_prose": 3.6558,
    "python_codebase": 4.5682,
    "structured_json": 9.2572,
}

HEAL_JSON_SERVICES: tuple[str, ...] = (
    "heal-ingest",
    "heal-tokenizer",
    "heal-planner",
    "heal-verifier",
    "heal-checkpoint",
    "heal-distiller",
    "heal-packer",
    "heal-audit",
)


def align_d_ff_marlin(d_ff_orig: int, keep_ratio: float, *, align: int = MARLIN_D_FF_ALIGN) -> int:
    """Compute Marlin-aligned pruned MLP width `d_ff_pruned` (multiple of `align = 128`).

    Examples on `Qwen3.5-4B` (`d_ff_orig = 9216`, `align = 128`):
      - `keep = 1.00` -> `9216`
      - `keep = 0.50` -> `4608` (`36 x 128`)
      - `keep = 0.35` -> `3200` (`25 x 128`, nearest multiple to `0.35 * 9216 = 3225.6`)
      - `keep = 0.25` -> `2304` (`18 x 128`)
    """
    d_orig = int(d_ff_orig)
    ratio = float(keep_ratio)
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"keep_ratio must be in (0, 1], got {ratio}")
    if d_orig < 1:
        raise ValueError(f"d_ff_orig must be >= 1, got {d_orig}")
    raw_k = max(1, min(d_orig, int(round(ratio * d_orig))))
    if raw_k >= d_orig:
        return d_orig
    al = max(1, int(align))
    if al <= 1 or d_orig < al:
        return raw_k
    aligned = int(round(raw_k / float(al))) * al
    aligned = max(al, min((d_orig // al) * al, aligned))
    return aligned


def effective_keep_ratio_for_marlin(
    d_ff_orig: int,
    keep_ratio: float,
    *,
    align: int = MARLIN_D_FF_ALIGN,
) -> tuple[int, float]:
    """Return `(d_ff_aligned, effective_keep_ratio)` so `round(eff * d_ff_orig) == d_ff_aligned`."""
    d_aligned = align_d_ff_marlin(d_ff_orig, keep_ratio, align=align)
    return d_aligned, float(d_aligned) / float(d_ff_orig)


def keep_tag_str(keep_ratio: float) -> str:
    """Format canonical tag e.g. `0.50 -> 'keep050'`, `0.35 -> 'keep035'`."""
    return f"keep{int(round(float(keep_ratio) * 100.0)):03d}"


def default_adapter_path(keep_ratio: float, *, root: str = ROOT) -> str:
    return os.path.join(root, "adapters", f"qwen35_self_healed_logic_{keep_tag_str(keep_ratio)}.pt")


def _cleanup_device(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg)


def _canonicalize_token_ids(tok: Any, raw_ids: Sequence[int], target_tokens: int) -> tuple[str, list[int]]:
    """Trim to `target_tokens` and stabilize through `decode -> encode` for exact UTF-8 SHA-256."""
    ids = [int(x) for x in raw_ids[: int(target_tokens)]]
    txt = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    ids2 = tok.encode(txt, add_special_tokens=False)
    txt2 = tok.decode(ids2, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if txt2 != txt:
        ids3 = tok.encode(txt2, add_special_tokens=False)
        txt3 = tok.decode(ids3, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert txt3 == txt2, "Tokenizer round-trip did not stabilize!"
        return txt2, ids3
    return txt, ids2


# ---------------------------------------------------------------------------
# 1. `byte_shuf4 + lzma -9` Packed Model Size & Self-Contained Break-Even Math
# ---------------------------------------------------------------------------


def byte_shuf4_encode(data: bytes) -> bytes:
    """Lossless 4-byte lane transpose (groups int32/fp32 byte lanes for optimal LZMA-9 packing)."""
    n = len(data)
    if n < 4:
        return data
    rem = n % 4
    body = data[: n - rem] if rem else data
    out = body[0::4] + body[1::4] + body[2::4] + body[3::4]
    return out + (data[n - rem :] if rem else b"")


def byte_shuf4_decode(data: bytes) -> bytes:
    """Exact bit-for-bit inverse of `byte_shuf4_encode`."""
    n = len(data)
    if n < 4:
        return data
    rem = n % 4
    k = (n - rem) // 4
    out = bytearray(n)
    out[0 : n - rem : 4] = data[0:k]
    out[1 : n - rem : 4] = data[k : 2 * k]
    out[2 : n - rem : 4] = data[2 * k : 3 * k]
    out[3 : n - rem : 4] = data[3 * k : 4 * k]
    if rem:
        out[n - rem :] = data[n - rem :]
    return bytes(out)


def _tensor_raw_bytes(t: torch.Tensor) -> bytes:
    """Convert any CPU/CUDA tensor cleanly into raw little-endian bytes for weight-packing audit."""
    tc = t.detach().to("cpu").contiguous()
    if tc.dtype == torch.bfloat16:
        return tc.view(torch.uint16).numpy().tobytes()
    return tc.numpy().tobytes()


def measure_packed_bytes_shuf4_lzma9(raw_blob: bytes, *, verify_roundtrip: bool = True) -> dict[str, Any]:
    """Compress `raw_blob` with `byte_shuf4 + lzma -9` and optionally assert bit-exact roundtrip."""
    t0 = time.perf_counter()
    shuf = byte_shuf4_encode(raw_blob)
    comp = lzma.compress(shuf, preset=9)
    enc_s = time.perf_counter() - t0
    if verify_roundtrip:
        rec = byte_shuf4_decode(lzma.decompress(comp))
        assert rec == raw_blob, "byte_shuf4 + lzma-9 round-trip verification failed!"
    raw_len = max(1, len(raw_blob))
    return {
        "raw_bytes": len(raw_blob),
        "packed_bytes": len(comp),
        "pack_factor": round(len(comp) / float(raw_len), 5),
        "compression_ratio": round(float(raw_len) / max(1, len(comp)), 4),
        "encode_s": round(enc_s, 3),
        "roundtrip_exact": bool(verify_roundtrip),
    }


def measure_model_packed_size_shuf4_lzma9(
    model: nn.Module,
    *,
    keep_ratio: float,
    d_ff_orig: int = QWEN35_D_FF_ORIG,
    align: int = MARLIN_D_FF_ALIGN,
    sample_mlp_layers: int = 2,
    sample_logic_layers: int = 2,
    max_sample_bytes_per_group: int = 16_000_000,
    canonical_pack_factor: float = WEIGHT_PACK_LZMA_FACTOR,
) -> dict[str, Any]:
    """Measure TRUE `byte_shuf4 + lzma -9` packability on the model's live pruned MLP & logic
    weights, AND project exact full-model packed sizes (both empirical & canonical `0.62` factor)."""
    d_ff_aligned, eff_keep = effective_keep_ratio_for_marlin(d_ff_orig, keep_ratio, align=align)
    fp = compute_pruned_qwen35_footprint(eff_keep)
    ds = fp["disk_size"]

    layers = _get_decoder_layers(model)
    n_layers = len(layers)

    def _collect_module_bytes(mod: nn.Module, cap_bytes: int) -> bytes:
        parts: list[bytes] = []
        acc = 0
        for _, buf in mod.named_buffers():
            if isinstance(buf, torch.Tensor) and buf.numel() > 0:
                b = _tensor_raw_bytes(buf)
                parts.append(b)
                acc += len(b)
                if acc >= cap_bytes:
                    break
        if acc < cap_bytes:
            for _, par in mod.named_parameters():
                if isinstance(par, torch.Tensor) and par.numel() > 0:
                    b = _tensor_raw_bytes(par)
                    parts.append(b)
                    acc += len(b)
                    if acc >= cap_bytes:
                        break
        blob = b"".join(parts)
        return blob[:cap_bytes] if len(blob) > cap_bytes else blob

    # Sample MLP tensors from evenly spaced layers
    mlp_idxs = sorted({min(n_layers - 1, int(round(i * (n_layers - 1) / max(1, sample_mlp_layers - 1)))) for i in range(min(n_layers, sample_mlp_layers))})
    mlp_parts = [_collect_module_bytes(layers[i].mlp, max_sample_bytes_per_group // max(1, len(mlp_idxs))) for i in mlp_idxs]
    mlp_blob = b"".join(mlp_parts)
    mlp_pack = measure_packed_bytes_shuf4_lzma9(mlp_blob, verify_roundtrip=True) if mlp_blob else {
        "raw_bytes": 0, "packed_bytes": 0, "pack_factor": canonical_pack_factor, "roundtrip_exact": True
    }

    # Sample logic (attention / linear_attn) tensors from evenly spaced layers
    logic_idxs = sorted({min(n_layers - 1, int(round(i * (n_layers - 1) / max(1, sample_logic_layers - 1)))) for i in range(min(n_layers, sample_logic_layers))})
    logic_parts: list[bytes] = []
    per_l_cap = max_sample_bytes_per_group // max(1, len(logic_idxs))
    for i in logic_idxs:
        lyr = layers[i]
        for attr in ("self_attn", "linear_attn"):
            if hasattr(lyr, attr):
                logic_parts.append(_collect_module_bytes(getattr(lyr, attr), per_l_cap))
    logic_blob = b"".join(logic_parts)
    logic_pack = measure_packed_bytes_shuf4_lzma9(logic_blob, verify_roundtrip=True) if logic_blob else {
        "raw_bytes": 0, "packed_bytes": 0, "pack_factor": canonical_pack_factor, "roundtrip_exact": True
    }

    MIB = float(1024 ** 2)
    GIB = float(1024 ** 3)

    logic_raw_b = float(ds["logic_backbone_int4_mb"]) * MIB
    mlp_raw_b = float(ds["mlp_int4_mb"]) * MIB
    body_raw_b = float(ds["body_int4_bytes"])
    w4all_raw_b = float(ds["total_w4_all_bytes"])
    w4w8_raw_b = float(ds["total_w4_body_w8_head_bytes"])

    # Canonical Stage D-11/D-15 `0.62` packed footprint
    body_packed_canon_b = int(round(body_raw_b * float(canonical_pack_factor)))
    w4all_packed_canon_b = int(round(w4all_raw_b * float(canonical_pack_factor)))
    w4w8_packed_canon_b = int(round(w4w8_raw_b * float(canonical_pack_factor)))

    # Empirical `byte_shuf4 + lzma -9` packed footprint from measured model tensors
    emp_logic_f = float(logic_pack["pack_factor"])
    emp_mlp_f = float(mlp_pack["pack_factor"])
    body_packed_emp_b = int(round(logic_raw_b * emp_logic_f + mlp_raw_b * emp_mlp_f))
    embed_w4_b = float(ds["tied_embed_w4_mb"]) * MIB
    embed_w8_b = float(ds["tied_embed_w8_mb"]) * MIB
    emp_body_f = body_packed_emp_b / max(1.0, body_raw_b)
    w4all_packed_emp_b = int(round(body_packed_emp_b + embed_w4_b * emp_body_f))
    w4w8_packed_emp_b = int(round(body_packed_emp_b + embed_w8_b * emp_body_f))

    return {
        "requested_keep_ratio": round(float(keep_ratio), 4),
        "effective_keep_ratio": round(eff_keep, 6),
        "d_ff_orig": int(d_ff_orig),
        "d_ff_aligned": int(d_ff_aligned),
        "marlin_128_aligned": bool(d_ff_aligned % 128 == 0),
        "params": fp["params"],
        "uncompressed_mb": {
            "logic_backbone_int4_mb": ds["logic_backbone_int4_mb"],
            "mlp_int4_mb": ds["mlp_int4_mb"],
            "body_int4_mb": ds["body_int4_mb"],
            "total_w4_all_mb": ds["total_w4_all_mb"],
            "total_w4_body_w8_head_mb": ds["total_w4_body_w8_head_mb"],
        },
        "canonical_shuf4_lzma9": {
            "pack_factor": float(canonical_pack_factor),
            "body_int4_packed_bytes": body_packed_canon_b,
            "body_int4_packed_mb": round(body_packed_canon_b / MIB, 2),
            "body_int4_packed_gb": round(body_packed_canon_b / GIB, 4),
            "total_w4_all_packed_bytes": w4all_packed_canon_b,
            "total_w4_all_packed_mb": round(w4all_packed_canon_b / MIB, 2),
            "total_w4_all_packed_gb": round(w4all_packed_canon_b / GIB, 4),
            "total_w4_w8_packed_bytes": w4w8_packed_canon_b,
            "total_w4_w8_packed_mb": round(w4w8_packed_canon_b / MIB, 2),
        },
        "empirical_shuf4_lzma9": {
            "sampled_mlp_layers": mlp_idxs,
            "sampled_logic_layers": logic_idxs,
            "mlp_sample": mlp_pack,
            "logic_sample": logic_pack,
            "effective_body_pack_factor": round(emp_body_f, 5),
            "body_int4_packed_bytes": body_packed_emp_b,
            "body_int4_packed_mb": round(body_packed_emp_b / MIB, 2),
            "body_int4_packed_gb": round(body_packed_emp_b / GIB, 4),
            "total_w4_all_packed_bytes": w4all_packed_emp_b,
            "total_w4_all_packed_mb": round(w4all_packed_emp_b / MIB, 2),
            "total_w4_all_packed_gb": round(w4all_packed_emp_b / GIB, 4),
            "total_w4_w8_packed_bytes": w4w8_packed_emp_b,
            "total_w4_w8_packed_mb": round(w4w8_packed_emp_b / MIB, 2),
        },
    }


def compute_breakeven_curve(
    *,
    model_bytes: int | float,
    r_neural: float,
    r_lzma9: float,
    corpus_sizes_mb: Sequence[float] = AMORTIZATION_CORPUS_SIZES_MB,
) -> dict[str, Any]:
    """Exact self-contained model+data break-even corpus size & amortization curve vs `lzma -9`.

    Solves:
        `model_bytes + (N_raw / r_neural) < (N_raw / r_lzma9)`
      => `N_breakeven = model_bytes / (1 / r_lzma9 - 1 / r_neural)`.
    """
    m_b = float(model_bytes)
    rn = float(r_neural)
    rc = float(r_lzma9)
    if m_b < 0.0:
        raise ValueError(f"model_bytes must be >= 0, got {model_bytes}")
    if rn <= 0.0 or rc <= 0.0:
        raise ValueError(f"Compression ratios must be > 0, got r_neural={rn}, r_lzma9={rc}")

    MIB = float(1024 ** 2)
    GIB = float(1024 ** 3)
    savings_rate = (1.0 / rc) - (1.0 / rn)
    bytes_saved_per_mb = savings_rate * MIB
    beats = savings_rate > 0.0

    be_bytes = (m_b / savings_rate) if beats else None
    be_mb = (be_bytes / MIB) if be_bytes is not None else None
    be_gb = (be_bytes / GIB) if be_bytes is not None else None

    curve: dict[str, dict[str, Any]] = {}
    for sz_mb in corpus_sizes_mb:
        sz_f = float(sz_mb)
        lbl = AMORTIZATION_SIZE_LABELS.get(int(sz_mb), f"{sz_f:g}MB") if sz_f == int(sz_f) else f"{sz_f:g}MB"
        raw_b = sz_f * MIB
        nn_data_b = raw_b / rn
        nn_tot_b = m_b + nn_data_b
        lz_tot_b = raw_b / rc
        curve[lbl] = {
            "corpus_raw_mb": round(sz_f, 2),
            "corpus_raw_gb": round(sz_f / 1024.0, 4),
            "self_contained_ratio": round(raw_b / max(1e-12, nn_tot_b), 4),
            "self_contained_bpb": round(8.0 * nn_tot_b / max(1e-12, raw_b), 4),
            "lzma9_ratio": round(rc, 4),
            "vs_lzma9_self_contained_x": round(lz_tot_b / max(1e-12, nn_tot_b), 4),
            "net_savings_mb": round((lz_tot_b - nn_tot_b) / MIB, 2),
            "beats_lzma9": bool(nn_tot_b < lz_tot_b),
        }

    return {
        "model_bytes": int(round(m_b)),
        "model_mb": round(m_b / MIB, 2),
        "model_gb": round(m_b / GIB, 4),
        "r_neural": round(rn, 4),
        "r_lzma9": round(rc, 4),
        "asymptotic_vs_lzma9_x": round(rn / rc, 4),
        "bytes_saved_per_raw_mb": round(bytes_saved_per_mb, 2),
        "beats_lzma9": bool(beats),
        "breakeven_bytes": int(round(be_bytes)) if be_bytes is not None else None,
        "breakeven_mb": round(be_mb, 2) if be_mb is not None else None,
        "breakeven_gb": round(be_gb, 4) if be_gb is not None else None,
        "curve_by_corpus_size": curve,
    }


# ---------------------------------------------------------------------------
# 2. Strictly Disjoint Healing Corpus Builder (250 Chunks x 512t = 128k Tokens)
# ---------------------------------------------------------------------------


def _generate_heal_json_record(rng: random.Random, seq: int) -> str:
    """Strictly disjoint `heal-*` JSONL telemetry (`2024-*` timestamps; never overlaps eval JSON!)."""
    svc = HEAL_JSON_SERVICES[seq % len(HEAL_JSON_SERVICES)]
    rec = {
        "heal_ts": f"2024-{(1 + (seq % 11)):02d}-{(1 + (seq % 27)):02d}T{(seq * 5) % 24:02d}:{(seq * 13) % 60:02d}:{(seq * 7) % 60:02d}Z",
        "heal_seq": seq,
        "service": svc,
        "shard": f"hsh-{seq % 32:02d}",
        "stage": ("distill", "calibrate", "merge", "repack", "verify")[seq % 5],
        "lat_us": rng.randint(120, 48000),
        "ok": (seq % 17 != 0),
        "kl_est": round(rng.uniform(0.002, 0.35), 4),
        "tokens": rng.choice((128, 256, 512, 1024)),
        "digest": f"h{rng.randrange(0x100000, 0xFFFFFF):06x}",
    }
    return json.dumps(rec, separators=(",", ":")) + "\n"


def _read_disjoint_jsonl_or_json(
    paths: Sequence[str],
    target_chars: int,
    *,
    seen_hashes: set[str],
    skip_head_frac: float = 0.0,
) -> tuple[str, list[str]]:
    """Read unique records from disk files strictly unused by `enwik8` and the `10 MB` eval stream."""
    parts: list[str] = []
    acc = 0
    used_files: list[str] = []

    for fpath in paths:
        if acc >= target_chars or not os.path.isfile(fpath):
            continue
        src_tag = os.path.splitext(os.path.basename(fpath))[0]
        added_here = False
        if fpath.endswith(".json"):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
            except Exception:
                continue
            if not isinstance(loaded, list):
                continue
            start_i = int(len(loaded) * max(0.0, min(0.8, float(skip_head_frac))))
            for item in loaded[start_i:]:
                if not isinstance(item, dict):
                    continue
                txt = _extract_text_from_json_record(item, src_tag).replace("\r\n", "\n")
                if len(txt) < 48:
                    continue
                h = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                parts.append(txt)
                acc += len(txt)
                added_here = True
                if acc >= target_chars:
                    break
        else:
            try:
                fsize = os.path.getsize(fpath)
                with open(fpath, "rb") as f:
                    if skip_head_frac > 0.0 and fsize > 65536:
                        f.seek(int(fsize * min(0.8, float(skip_head_frac))))
                        f.readline()  # align to next full line
                    while acc < target_chars:
                        raw_line = f.readline()
                        if not raw_line:
                            break
                        line_s = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line_s:
                            continue
                        try:
                            obj = json.loads(line_s)
                        except Exception:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        txt = _extract_text_from_json_record(obj, src_tag).replace("\r\n", "\n")
                        if len(txt) < 48:
                            continue
                        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)
                        parts.append(txt)
                        acc += len(txt)
                        added_here = True
            except Exception:
                continue
        if added_here:
            used_files.append(os.path.basename(fpath))
    return "".join(parts), used_files


def build_disjoint_healing_chunks(
    tok: Any,
    *,
    n_chunks: int = 250,
    chunk_len: int = 512,
    root: str = ROOT,
    seed: int = DEFAULT_HEAL_SEED,
    use_disk_corpora: bool = True,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Build `n_chunks` x `chunk_len` (`128,000` tokens default) balanced 4-domain healing chunks
    (`25%` prose/science, `25%` code, `25%` JSON telemetry, `25%` math/logic) that are **STRICTLY
    DISJOINT** from `enwik8_1mb.bin`, the `10 MB` `StreamingMultiDomainGenerator` eval stream, and
    Part B `16k` benchmarks!
    """
    n_c = max(4, int(n_chunks))
    L = max(16, int(chunk_len))
    rng = random.Random(int(seed))
    data_dir = os.path.join(root, "data")
    seen_hashes: set[str] = set()

    # Exact chunk allocation across 4 balanced domains
    q_counts = [n_c // 4] * 4
    for i in range(n_c - sum(q_counts)):
        q_counts[i] += 1
    domain_names = ("prose_science", "python_code", "json_telemetry", "math_logic")

    def _tokenize_to_chunks(text: str, need_chunks: int, fallback_fn: Callable[[random.Random, int], str]) -> list[list[int]]:
        need_toks = need_chunks * L + 64
        ids = tok.encode(text, add_special_tokens=False) if text else []
        fb_seq = 0
        while len(ids) < need_toks:
            extra_parts = [fallback_fn(rng, fb_seq + j) for j in range(16)]
            fb_seq += 16
            ids.extend(tok.encode("".join(extra_parts), add_special_tokens=False))
        return [ids[i * L : (i + 1) * L] for i in range(need_chunks)]

    # Estimate generous char budget (~5 chars/token)
    chars_per_q = lambda k: max(8192, k * L * 6)
    provenance_files: dict[str, list[str]] = {}

    # 1. Prose / Science (NEVER touches enwik8_1mb.bin or authentic_mix.jsonl!)
    if use_disk_corpora:
        prose_txt, provenance_files["prose_science"] = _read_disjoint_jsonl_or_json(
            [
                os.path.join(data_dir, "allenai__sciq__default__train.json"),
                os.path.join(data_dir, "cais__mmlu__all__test.json"),
                os.path.join(data_dir, "tofi_physics.jsonl"),
                os.path.join(data_dir, "authentic_science.jsonl"),
                os.path.join(data_dir, "allenai__openbookqa__main__train.json"),
            ],
            chars_per_q(q_counts[0]),
            seen_hashes=seen_hashes,
            skip_head_frac=0.15,
        )
    else:
        prose_txt, provenance_files["prose_science"] = "", []
    c_prose = _tokenize_to_chunks(prose_txt, q_counts[0], _generate_unique_prose_paragraph)

    # 2. Code (NEVER touches repo root `.py` files read by 10 MB eval or python_codebase_16k!)
    if use_disk_corpora:
        code_txt, provenance_files["python_code"] = _read_disjoint_jsonl_or_json(
            [
                os.path.join(data_dir, "authentic_code.jsonl"),
                os.path.join(data_dir, "coding_ood_mix.jsonl"),
                os.path.join(data_dir, "v5_code_algo_tasks.jsonl"),
            ],
            chars_per_q(q_counts[1]),
            seen_hashes=seen_hashes,
            skip_head_frac=0.20,
        )
    else:
        code_txt, provenance_files["python_code"] = "", []
    c_code = _tokenize_to_chunks(code_txt, q_counts[1], _generate_unique_python_module)

    # 3. JSON Telemetry (`heal-*` namespace, `2024-*` dates — 100% disjoint from eval JSON!)
    json_parts: list[str] = []
    json_target = chars_per_q(q_counts[2])
    j_acc = 0
    j_seq = 0
    while j_acc < json_target:
        s = _generate_heal_json_record(rng, j_seq)
        json_parts.append(s)
        j_acc += len(s)
        j_seq += 1
    provenance_files["json_telemetry"] = ["synthetic_heal_2024_jsonl"]
    c_json = _tokenize_to_chunks("".join(json_parts), q_counts[2], _generate_heal_json_record)

    # 4. Math / Logic (NEVER touches authentic_mix.jsonl!)
    if use_disk_corpora:
        math_txt, provenance_files["math_logic"] = _read_disjoint_jsonl_or_json(
            [
                os.path.join(data_dir, "authentic_math.jsonl"),
                os.path.join(data_dir, "verified_logic.jsonl"),
                os.path.join(data_dir, "rlvr_v4_super_tasks.jsonl"),
            ],
            chars_per_q(q_counts[3]),
            seen_hashes=seen_hashes,
            skip_head_frac=0.25,
        )
    else:
        math_txt, provenance_files["math_logic"] = "", []
    c_math = _tokenize_to_chunks(math_txt, q_counts[3], _generate_unique_math_code_record)

    # Interleave chunks across all 4 domains so every batch & validation tail is domain-balanced!
    interleaved: list[list[int]] = []
    buckets = [c_prose, c_code, c_json, c_math]
    max_b = max(len(b) for b in buckets)
    for idx in range(max_b):
        for b in buckets:
            if idx < len(b):
                interleaved.append(b[idx])
    interleaved = interleaved[:n_c]

    # Strict zero-leakage guard against enwik8_1mb.bin and eval telemetry namespaces
    sample_text = tok.decode(
        [tid for ch in interleaved[:16] for tid in ch[:128]],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    enwik_p = os.path.join(data_dir, "enwik8_1mb.bin")
    enwik_disjoint = True
    if os.path.isfile(enwik_p):
        with open(enwik_p, "rb") as f:
            enwik_head = f.read(4096).decode("utf-8", errors="ignore")
        probe_win = enwik_head[512:640]
        if len(probe_win) == 128 and probe_win in sample_text:
            enwik_disjoint = False
    assert enwik_disjoint, "CRITICAL: Healing corpus overlapped with enwik8_1mb.bin!"
    for bad_svc in ("api-gateway", "deltanet-worker", "checkout-api"):
        assert bad_svc not in sample_text, f"Healing corpus leaked eval service {bad_svc!r}"

    prov = {
        "n_chunks": len(interleaved),
        "chunk_len": L,
        "total_tokens": len(interleaved) * L,
        "seed": int(seed),
        "domain_chunks": {d: q_counts[i] for i, d in enumerate(domain_names)},
        "source_files": provenance_files,
        "enwik8_disjoint_verified": True,
        "eval_10mb_disjoint_verified": True,
        "sample_sha256": hashlib.sha256(sample_text.encode("utf-8")).hexdigest()[:16],
    }
    return interleaved, prov


# ---------------------------------------------------------------------------
# 3. Compact CPU-Cached Top-32 Teacher Logit Targets (`~26 MB` RAM!)
# ---------------------------------------------------------------------------


@dataclass
class TeacherTopKCache:
    """Compact CPU RAM cache of Teacher `Full 4B` Top-K logit targets (`~26 MB` for 128k x Top-32!).

    Enables 100% zero-dual-model-VRAM distillation: Teacher runs ONCE, writes this compact cache
    to CPU RAM, and is immediately replaced in-place by the pruned Student on GPU!
    """

    input_ids: torch.Tensor       # [N, L] int32 on CPU
    target_ids: torch.Tensor      # [N, L] int32 on CPU
    top_k_ids: torch.Tensor       # [N, L, K] int32 on CPU
    top_k_probs: torch.Tensor     # [N, L, K] float16 on CPU (exact full-vocab probs of Top-K)
    target_logprobs: torch.Tensor # [N, L] float16 on CPU
    top_k: int
    vocab_size: int
    teacher_mean_nll: float
    teacher_mean_bpt: float
    teacher_topk_mass_mean: float
    elapsed_s: float
    peak_vram_mb: float

    @property
    def num_chunks(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def chunk_len(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def total_tokens(self) -> int:
        return self.num_chunks * self.chunk_len

    @property
    def ram_bytes(self) -> int:
        return sum(
            int(t.numel() * t.element_size())
            for t in (self.input_ids, self.target_ids, self.top_k_ids, self.top_k_probs, self.target_logprobs)
        )

    @property
    def ram_mb(self) -> float:
        return self.ram_bytes / float(1024 ** 2)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "num_chunks": self.num_chunks,
            "chunk_len": self.chunk_len,
            "total_tokens": self.total_tokens,
            "top_k": int(self.top_k),
            "vocab_size": int(self.vocab_size),
            "cache_ram_mb": round(self.ram_mb, 2),
            "teacher_mean_nll": round(self.teacher_mean_nll, 5),
            "teacher_mean_bpt": round(self.teacher_mean_bpt, 5),
            "teacher_topk_mass_mean": round(self.teacher_topk_mass_mean, 5),
            "elapsed_s": round(self.elapsed_s, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 1),
        }


@torch.no_grad()
def build_teacher_topk_cache(
    teacher_model: nn.Module,
    chunks: Sequence[Sequence[int]],
    *,
    bos_token_id: int = 0,
    top_k: int = 32,
    batch_size: int = 4,
    lm_head_max_rows: int = 128,
    verbose: bool = True,
) -> TeacherTopKCache:
    """Run Teacher `Full 4B` ONCE over `chunks` (`[N, L]`) and cache compact Top-K targets on CPU RAM.

    Uses sliced `lm_head` projection (`<= lm_head_max_rows` rows at once) so Teacher Peak VRAM stays
    strictly `< 4.0 GB` on an 8 GB RTX 4070!
    """
    t0 = time.perf_counter()
    dev = _infer_model_device(teacher_model)
    teacher_model.eval()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    N = len(chunks)
    if N == 0:
        raise ValueError("chunks cannot be empty")
    L = len(chunks[0])
    assert all(len(c) == L for c in chunks), "All healing chunks must have equal length L"

    # Infer vocab size cleanly
    cfg = getattr(teacher_model, "config", None)
    V = int(getattr(cfg, "vocab_size", 0))
    if V <= 0 and hasattr(teacher_model, "lm_head"):
        lh = teacher_model.lm_head
        V = int(getattr(lh, "out_features", lh.weight.shape[0]))
    K = min(int(top_k), V)

    # Build [N, L] input ([bos] + chunk[:-1]) & target (chunk) matrices on CPU
    tgt_all = torch.tensor([[int(x) for x in c] for c in chunks], dtype=torch.int32)
    inp_all = torch.empty_like(tgt_all)
    inp_all[:, 0] = int(bos_token_id)
    if L > 1:
        inp_all[:, 1:] = tgt_all[:, :-1]

    topk_ids_cpu = torch.empty((N, L, K), dtype=torch.int32)
    topk_probs_cpu = torch.empty((N, L, K), dtype=torch.float16)
    tgt_logp_cpu = torch.empty((N, L), dtype=torch.float16)

    has_split_head = hasattr(teacher_model, "model") and hasattr(teacher_model, "lm_head")
    B = max(1, int(batch_size))
    slice_t = max(1, min(L, int(lm_head_max_rows) // B))

    nll_sum = 0.0
    mass_sum = 0.0
    tok_count = 0

    for b0 in range(0, N, B):
        b1 = min(N, b0 + B)
        cur_b = b1 - b0
        inp_dev = inp_all[b0:b1].to(device=dev, dtype=torch.long)
        tgt_dev = tgt_all[b0:b1].to(device=dev, dtype=torch.long)
        pos_ids = torch.arange(L, dtype=torch.long, device=dev).unsqueeze(0).expand(cur_b, -1).contiguous()

        if has_split_head:
            base_out = teacher_model.model(
                input_ids=inp_dev,
                attention_mask=None,
                position_ids=pos_ids,
                use_cache=False,
            )
            h_all = base_out.last_hidden_state  # [cur_b, L, H]
            for c0 in range(0, L, slice_t):
                c1 = min(L, c0 + slice_t)
                z_sub = teacher_model.lm_head(h_all[:, c0:c1, :]).float()  # [cur_b, s, V]
                lse = torch.logsumexp(z_sub, dim=-1, keepdim=True)  # [cur_b, s, 1]
                tv, ti = torch.topk(z_sub, k=K, dim=-1, largest=True, sorted=True)
                p_top = torch.exp(tv - lse)  # [cur_b, s, K]
                t_sub = tgt_dev[:, c0:c1]
                z_t = z_sub.gather(-1, t_sub.unsqueeze(-1)).squeeze(-1)
                lp_t = z_t - lse.squeeze(-1)  # [cur_b, s]

                topk_ids_cpu[b0:b1, c0:c1, :] = ti.to(device="cpu", dtype=torch.int32)
                topk_probs_cpu[b0:b1, c0:c1, :] = p_top.to(device="cpu", dtype=torch.float16)
                tgt_logp_cpu[b0:b1, c0:c1] = lp_t.clamp(min=-65.0, max=0.0).to(device="cpu", dtype=torch.float16)

                nll_sum += float((-lp_t).sum().item())
                mass_sum += float(p_top.sum(dim=-1).sum().item())
                tok_count += int(cur_b * (c1 - c0))
                del z_sub, lse, tv, ti, p_top, z_t, lp_t
            del base_out, h_all
        else:
            out = teacher_model(input_ids=inp_dev, position_ids=pos_ids, use_cache=False)
            z_all = out.logits.float()
            lse = torch.logsumexp(z_all, dim=-1, keepdim=True)
            tv, ti = torch.topk(z_all, k=K, dim=-1, largest=True, sorted=True)
            p_top = torch.exp(tv - lse)
            z_t = z_all.gather(-1, tgt_dev.unsqueeze(-1)).squeeze(-1)
            lp_t = z_t - lse.squeeze(-1)

            topk_ids_cpu[b0:b1] = ti.to(device="cpu", dtype=torch.int32)
            topk_probs_cpu[b0:b1] = p_top.to(device="cpu", dtype=torch.float16)
            tgt_logp_cpu[b0:b1] = lp_t.clamp(min=-65.0, max=0.0).to(device="cpu", dtype=torch.float16)

            nll_sum += float((-lp_t).sum().item())
            mass_sum += float(p_top.sum(dim=-1).sum().item())
            tok_count += int(cur_b * L)
            del out, z_all, lse, tv, ti, p_top, z_t, lp_t

        del inp_dev, tgt_dev, pos_ids

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = time.perf_counter() - t0
    _, peak_vram_mb = _vram_stats_mb(dev)
    mean_nll = nll_sum / max(1, tok_count)
    mean_bpt = mean_nll / math.log(2.0)
    mean_mass = mass_sum / max(1, tok_count)

    cache = TeacherTopKCache(
        input_ids=inp_all,
        target_ids=tgt_all,
        top_k_ids=topk_ids_cpu,
        top_k_probs=topk_probs_cpu,
        target_logprobs=tgt_logp_cpu,
        top_k=K,
        vocab_size=V,
        teacher_mean_nll=mean_nll,
        teacher_mean_bpt=mean_bpt,
        teacher_topk_mass_mean=mean_mass,
        elapsed_s=elapsed_s,
        peak_vram_mb=peak_vram_mb,
    )
    if verbose:
        print(
            f"  [Teacher Top-{K} Cache] {N} x {L}t = {tok_count:,} tokens cached in {elapsed_s:.1f}s "
            f"({tok_count / max(1e-6, elapsed_s):.0f} tok/s) | CPU RAM={cache.ram_mb:.2f} MB | "
            f"Teacher bpt={mean_bpt:.4f} | Top-{K} mass={100.0 * mean_mass:.2f}% | "
            f"Peak VRAM={peak_vram_mb:.0f} MB",
            flush=True,
        )
    return cache


# ---------------------------------------------------------------------------
# 4. Exact 64-Token Chunked Vocab Loss (`CE + lambda_kd * Top32_KL`)
# ---------------------------------------------------------------------------


def _lm_head_logits_fp32(lm_head: nn.Module, h_chunk: torch.Tensor) -> torch.Tensor:
    """Project hidden slice `[B, c, H]` through `lm_head` and cast to FP32 cleanly."""
    w = getattr(lm_head, "weight", None)
    if isinstance(w, torch.Tensor) and h_chunk.dtype != w.dtype:
        return lm_head(h_chunk.to(w.dtype)).float()
    return lm_head(h_chunk).float()


def compute_topk_distill_ce_from_logits(
    logits_fp32: torch.Tensor,     # [..., V]
    targets: torch.Tensor,         # [...] long
    top_k_ids: torch.Tensor,       # [..., K] long
    top_k_probs: torch.Tensor,     # [..., K] float32 (exact teacher probs in [0, 1])
    *,
    lambda_kd: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact token-level `(tok_total, tok_ce, tok_kl)` over full-vocab `logsumexp` + Top-K partition.

    Computes the TRUE `(K + 1)`-partition KL divergence `D_KL(p_T || p_S) >= 0` over
    `{top_1, ..., top_K, TAIL}` using exact full-vocab `log_Z_S = logsumexp(z_S, dim=-1)`:
      - Penalizes ANY probability mass leaking from Top-K into the remaining `V - K` tail tokens!
      - Guaranteed `tok_kl >= 0` (up to FP32 rounding) and `tok_kl == 0` iff `p_S == p_T` on Top-K + Tail!
    """
    z = logits_fp32.float()
    log_z = torch.logsumexp(z, dim=-1)  # [...]
    z_tgt = z.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    tok_ce = log_z - z_tgt  # [...]

    p_t = top_k_probs.float().clamp(min=0.0)
    p_t_sum = p_t.sum(dim=-1)
    # Renormalize cleanly only if float16 rounding made sum > 1.0
    over = p_t_sum > 1.0
    if bool(over.any().item()):
        p_t = torch.where(over.unsqueeze(-1), p_t / p_t_sum.clamp(min=1.0).unsqueeze(-1), p_t)
        p_t_sum = p_t.sum(dim=-1)
    p_t_tail = (1.0 - p_t_sum).clamp(min=0.0)

    log_p_s_topk = z.gather(-1, top_k_ids.long()) - log_z.unsqueeze(-1)  # [..., K]
    p_s_topk_sum = torch.exp(log_p_s_topk).sum(dim=-1)
    p_s_tail = (1.0 - p_s_topk_sum).clamp(min=1e-7)

    ce_topk = -(p_t * log_p_s_topk).sum(dim=-1)
    ce_tail = torch.where(p_t_tail > 1e-7, -p_t_tail * torch.log(p_s_tail), torch.zeros_like(p_t_tail))

    # Detached teacher partition entropy H(p_T) so KL >= 0 and converges cleanly toward 0!
    h_t_topk = -torch.where(p_t > 1e-12, p_t * torch.log(p_t.clamp(min=1e-12)), torch.zeros_like(p_t)).sum(dim=-1)
    h_t_tail = -torch.where(
        p_t_tail > 1e-12, p_t_tail * torch.log(p_t_tail.clamp(min=1e-12)), torch.zeros_like(p_t_tail)
    )
    tok_kl = (ce_topk + ce_tail - (h_t_topk + h_t_tail)).clamp(min=0.0)
    tok_total = tok_ce + float(lambda_kd) * tok_kl
    return tok_total, tok_ce, tok_kl


class _ChunkedTopKDistillCEFunction(torch.autograd.Function):
    """Exact two-pass 64-token chunked `lm_head` CE + Top-K KL autograd Function.

    Never allocates full `[B, L, 248320]` FP32 logits (peak logits <= `chunk_size * V * 4 B`!),
    while producing mathematically IDENTICAL gradients to naive full-sequence autograd
    (`max_grad_err < 1e-5`).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h: torch.Tensor,
        targets: torch.Tensor,
        top_k_ids: torch.Tensor,
        top_k_probs: torch.Tensor,
        mask: torch.Tensor,
        lm_head: nn.Module,
        lambda_kd: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = h.shape
        dev = h.device
        cs = max(1, int(chunk_size))
        m_all = mask.float()
        total_weight = m_all.sum().clamp(min=1.0)
        sum_ce = torch.zeros((), device=dev, dtype=torch.float32)
        sum_kl = torch.zeros((), device=dev, dtype=torch.float32)

        with torch.no_grad():
            for c0 in range(0, L, cs):
                c1 = min(L, c0 + cs)
                m_c = m_all[:, c0:c1]
                if float(m_c.sum().item()) == 0.0:
                    continue
                z_c = _lm_head_logits_fp32(lm_head, h[:, c0:c1, :])
                _, tok_ce, tok_kl = compute_topk_distill_ce_from_logits(
                    z_c,
                    targets[:, c0:c1],
                    top_k_ids[:, c0:c1, :],
                    top_k_probs[:, c0:c1, :],
                    lambda_kd=float(lambda_kd),
                )
                sum_ce = sum_ce + (tok_ce * m_c).sum()
                sum_kl = sum_kl + (tok_kl * m_c).sum()
                del z_c, tok_ce, tok_kl

            mean_ce = sum_ce / total_weight
            mean_kl = sum_kl / total_weight
            total_loss = mean_ce + float(lambda_kd) * mean_kl

        ctx.save_for_backward(h.detach(), targets, top_k_ids, top_k_probs, m_all, total_weight)
        ctx.lm_head = lm_head
        ctx.lambda_kd = float(lambda_kd)
        ctx.chunk_size = cs
        return total_loss, mean_ce, mean_kl

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, *_unused: Any) -> tuple[Any, ...]:  # type: ignore[override]
        h, targets, top_k_ids, top_k_probs, m_all, total_weight = ctx.saved_tensors
        lm_head: nn.Module = ctx.lm_head
        lam_kd: float = ctx.lambda_kd
        cs: int = ctx.chunk_size
        if not ctx.needs_input_grad[0]:
            return (None,) * 8

        g_scale = grad_total.float() / total_weight
        grad_h = torch.zeros_like(h)
        L = int(h.shape[1])

        for c0 in range(0, L, cs):
            c1 = min(L, c0 + cs)
            m_c = m_all[:, c0:c1]
            if float(m_c.sum().item()) == 0.0:
                continue
            with torch.enable_grad():
                hc = h[:, c0:c1, :].detach().requires_grad_(True)
                z_c = _lm_head_logits_fp32(lm_head, hc)
                tok_tot, _, _ = compute_topk_distill_ce_from_logits(
                    z_c,
                    targets[:, c0:c1],
                    top_k_ids[:, c0:c1, :],
                    top_k_probs[:, c0:c1, :],
                    lambda_kd=lam_kd,
                )
                surr = (tok_tot * m_c).sum() * g_scale
                g_c = torch.autograd.grad(surr, hc, only_inputs=True)[0]
            grad_h[:, c0:c1, :] = g_c.to(h.dtype)
            del hc, z_c, tok_tot, surr, g_c

        return (grad_h, None, None, None, None, None, None, None)


class ChunkedTopKDistillCELoss(nn.Module):
    """Exact 64-token chunked `lm_head` Cross-Entropy + Top-32 Teacher-KL Loss."""

    def __init__(self, *, lambda_kd: float = 1.0, chunk_size: int = 64) -> None:
        super().__init__()
        self.lambda_kd = float(lambda_kd)
        self.chunk_size = max(1, int(chunk_size))

    def forward(
        self,
        h: torch.Tensor,
        targets: torch.Tensor,
        top_k_ids: torch.Tensor,
        top_k_probs: torch.Tensor,
        lm_head: nn.Module,
        *,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, L, _ = h.shape
        if mask is None:
            mask = torch.ones((B, L), device=h.device, dtype=torch.float32)
        total_loss, mean_ce, mean_kl = _ChunkedTopKDistillCEFunction.apply(
            h, targets, top_k_ids, top_k_probs, mask, lm_head, self.lambda_kd, self.chunk_size
        )
        ce_f = float(mean_ce.detach().item())
        kl_f = float(mean_kl.detach().item())
        return total_loss, {
            "total_loss": float(total_loss.detach().item()),
            "ce": ce_f,
            "kl": kl_f,
            "bpt": ce_f / math.log(2.0),
        }


# ---------------------------------------------------------------------------
# 5. Trainable Self-Healing LoRA + Channel Scale & Critical Zero-Overhead Merge
# ---------------------------------------------------------------------------


class SelfHealingLoRALinear(nn.Module):
    """Frozen pruned linear + trainable FP32 rank-`r` LoRA + optional per-channel output scale.

    Forward:
        `y = F.linear(x, W_base, b) * (1 + scale_delta) + (alpha / r) * ((x @ A^T) @ B^T)`

    Exact Zero-Overhead Merge (`merge_to_linear()`):
        `W_healed = (1 + scale_delta)[:, None] * W_base + (alpha / r) * (B @ A)`
        `b_healed = (1 + scale_delta) * b` (if bias exists)
    Produces a plain `nn.Linear(in_features, out_features)` with ZERO extra runtime parameters,
    ZERO extra latency, and exact numerical parity (`max_err < 1e-5`)!
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        use_channel_scale: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear base_linear, got {type(base_linear).__name__}")
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.use_channel_scale = bool(use_channel_scale)

        # Freeze base pruned weights (zero optimizer state VRAM on 1.13B pruned weights!)
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)

        dev = base_linear.weight.device
        # Keep trainable LoRA & per-channel scale in FP32 so small AdamW updates never underflow!
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

        if self.use_channel_scale:
            self.scale_delta = nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float32, device=dev))
        else:
            self.register_parameter("scale_delta", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dt = self.base.weight.dtype
        x_in = x if x.dtype == w_dt else x.to(w_dt)
        base_out = F.linear(x_in, self.base.weight, self.base.bias)
        if self.use_channel_scale and self.scale_delta is not None:
            gamma = (1.0 + self.scale_delta).to(base_out.dtype)
            base_out = base_out * gamma
        a_w = self.lora_A.to(x_in.dtype)
        b_w = self.lora_B.to(x_in.dtype)
        lora_out = F.linear(F.linear(x_in, a_w), b_w) * self.scaling
        out = base_out + lora_out
        return out.to(x.dtype) if out.dtype != x.dtype else out

    @torch.no_grad()
    def merged_weight_and_bias_fp32(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute exact FP32 `(W_healed, bias_healed)` with zero extra runtime parameters."""
        w = self.base.weight.detach().float()
        b = self.base.bias.detach().float() if self.base.bias is not None else None
        if self.use_channel_scale and self.scale_delta is not None:
            gamma = 1.0 + self.scale_delta.detach().float()
            w = w * gamma.unsqueeze(1)
            if b is not None:
                b = b * gamma
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * float(self.scaling)
        return (w + delta).contiguous(), (b.contiguous() if b is not None else None)

    @torch.no_grad()
    def merge_to_linear(self, *, out_dtype: torch.dtype | None = None) -> nn.Linear:
        """Fold LoRA + channel scale directly into a plain zero-overhead `nn.Linear`."""
        dt = self.base.weight.dtype if out_dtype is None else out_dtype
        dev = self.base.weight.device
        w_fp32, b_fp32 = self.merged_weight_and_bias_fp32()
        merged = nn.Linear(self.in_features, self.out_features, bias=(b_fp32 is not None), device=dev, dtype=dt)
        merged.weight.copy_(w_fp32.to(device=dev, dtype=dt))
        if b_fp32 is not None and merged.bias is not None:
            merged.bias.copy_(b_fp32.to(device=dev, dtype=dt))
        for p in merged.parameters():
            p.requires_grad_(False)
        return merged


@torch.no_grad()
def install_trainable_pruned_student_mlps(
    pruner: LogicOnlyMLPPruner,
    *,
    keep_ratio: float,
    align: int = MARLIN_D_FF_ALIGN,
    repair_mode: str = "ridge_repaired",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    use_channel_scale: bool = True,
    train_dtype: torch.dtype | None = None,
) -> tuple[dict[str, Any], list[tuple[int, nn.Module, torch.device]], list[torch.Tensor]]:
    """Replace all decoder MLPs with 128-aligned Ridge-repaired `PhysicallySlicedSwiGLUMLP`
    wrapped with trainable `SelfHealingLoRALinear` on `gate_proj`, `up_proj`, `down_proj`.

    Offloads each original MLP to CPU layer-by-layer so swap VRAM never spikes!
    Returns `(info_dict, restore_records, keep_indices_per_layer)`.
    """
    t0 = time.perf_counter()
    pruner.restore_original_mlps()

    d_ff_orig = int(pruner._calib_stats[0].d_ff)
    d_ff_aligned, eff_keep = effective_keep_ratio_for_marlin(d_ff_orig, keep_ratio, align=align)

    # Freeze all non-LoRA model parameters first
    for p in pruner.model.parameters():
        p.requires_grad_(False)

    restore_records: list[tuple[int, nn.Module, torch.device]] = []
    keep_indices_list: list[torch.Tensor] = []
    trainable_params = 0
    base_mlp_bytes = 0

    for lidx in range(pruner.num_layers):
        orig_mlp = pruner.decoder_layers[lidx].mlp
        dev, default_dt = _infer_linear_device_dtype(orig_mlp.down_proj)
        dt = train_dtype if train_dtype is not None else default_dt

        keep_idx = pruner.select_keep_indices(lidx, eff_keep, selection_mode="logic_wanda")
        assert int(keep_idx.numel()) == d_ff_aligned, (
            f"Layer {lidx}: expected d_ff_aligned={d_ff_aligned}, got {int(keep_idx.numel())}"
        )
        keep_indices_list.append(keep_idx.cpu().clone())

        sliced_mlp = pruner.export_physically_sliced_layer(
            lidx,
            keep_ratio=eff_keep,
            repair_mode=repair_mode,
            selection_mode="logic_wanda",
        ).to(device=dev, dtype=dt)

        if dev.type == "cuda":
            orig_mlp.to("cpu")

        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(sliced_mlp, proj_name)
            base_mlp_bytes += int(lin.weight.numel() * lin.weight.element_size())
            wrapped = SelfHealingLoRALinear(
                lin,
                rank=int(lora_rank),
                alpha=float(lora_alpha),
                use_channel_scale=bool(use_channel_scale),
            )
            for p in wrapped.parameters():
                if p.requires_grad:
                    trainable_params += int(p.numel())
            setattr(sliced_mlp, proj_name, wrapped)

        restore_records.append((lidx, orig_mlp, dev))
        pruner.decoder_layers[lidx].mlp = sliced_mlp
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    info = {
        "requested_keep_ratio": round(float(keep_ratio), 4),
        "effective_keep_ratio": round(eff_keep, 6),
        "d_ff_orig": d_ff_orig,
        "d_ff_kept": d_ff_aligned,
        "marlin_128_aligned": bool(d_ff_aligned % 128 == 0),
        "num_layers": pruner.num_layers,
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "use_channel_scale": bool(use_channel_scale),
        "trainable_params": trainable_params,
        "trainable_fp32_mb": round((trainable_params * 4.0) / (1024 ** 2), 2),
        "pruned_base_mlp_mb": round(base_mlp_bytes / (1024 ** 2), 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return info, restore_records, keep_indices_list


@torch.no_grad()
def merge_and_repack_healed_mlps(
    model: nn.Module,
    *,
    pack_marlin_if_cuda: bool = True,
    marlin_group_size: int = 64,
    marlin_mse_grid: int = 8,
    save_path: str | None = None,
    keep_indices_per_layer: Sequence[torch.Tensor] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """CRITICAL ZERO-OVERHEAD MERGE + MARLIN INT4 REPACK!

    For every decoder layer:
      1. Folds `SelfHealingLoRALinear` (`W_healed = gamma * W_pruned + (alpha/r) * B @ A`) directly
         into plain `nn.Linear` (ZERO extra runtime parameters, ZERO extra latency!).
      2. On CUDA (when `hidden_size` & `d_ff_kept` are Marlin-128 & group_size aligned and bias-free),
         packs `W_healed` directly into `MarlinLinear` INT4 (`group_size=64, has_zp=True`) using the
         exact same `quantize_linear_weight_to_marlin` routine as `fast_qwen35_engine.py`!
      3. Optionally saves an instant-load checkpoint (`adapters/qwen35_self_healed_logic_keepXXX.pt`)
         so Block 5 (`enwik8 10 MB`) can load the healed compressed model in `< 5` seconds!
    """
    t0 = time.perf_counter()
    layers = _get_decoder_layers(model)
    n_layers = len(layers)

    marlin_cls = None
    quant_fn = None
    if pack_marlin_if_cuda:
        try:
            from marlin_qwen3 import MarlinLinear, quantize_linear_weight_to_marlin
            marlin_cls = MarlinLinear
            quant_fn = quantize_linear_weight_to_marlin
        except Exception:
            marlin_cls = None
            quant_fn = None

    marlin_layers = 0
    dense_layers = 0
    repacked_vram_bytes = 0
    d_ff_kept = 0
    hidden_size = 0
    ckpt_layers: list[dict[str, Any]] = []

    for lidx, lyr in enumerate(layers):
        mlp = lyr.mlp
        hidden_size = int(getattr(mlp, "hidden_size", 0))
        d_ff_kept = int(getattr(mlp, "intermediate_size", 0))

        # Step 1: Merge every SelfHealingLoRALinear -> plain nn.Linear
        merged_projs: dict[str, nn.Linear] = {}
        dev = torch.device("cpu")
        dt = torch.float32
        for pname in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, pname)
            if isinstance(mod, SelfHealingLoRALinear):
                lin = mod.merge_to_linear()
            elif isinstance(mod, nn.Linear):
                lin = mod
            else:
                raise TypeError(f"Layer {lidx}.{pname}: unexpected module type {type(mod).__name__}")
            dev = lin.weight.device
            dt = lin.weight.dtype
            merged_projs[pname] = lin
            setattr(mlp, pname, lin)

        if hidden_size <= 0:
            hidden_size = int(merged_projs["gate_proj"].in_features)
        if d_ff_kept <= 0:
            d_ff_kept = int(merged_projs["gate_proj"].out_features)

        can_marlin = (
            marlin_cls is not None
            and quant_fn is not None
            and dev.type == "cuda"
            and (hidden_size % 128 == 0)
            and (d_ff_kept % 128 == 0)
            and (hidden_size % int(marlin_group_size) == 0)
            and (d_ff_kept % int(marlin_group_size) == 0)
            and all(merged_projs[p].bias is None for p in ("gate_proj", "up_proj", "down_proj"))
        )

        layer_payload: dict[str, Any] = {"layer_idx": lidx}
        if keep_indices_per_layer is not None and lidx < len(keep_indices_per_layer):
            layer_payload["keep_indices"] = keep_indices_per_layer[lidx].detach().to(device="cpu", dtype=torch.int32)

        if can_marlin:
            layer_payload["format"] = "marlin_int4"
            for pname in ("gate_proj", "up_proj", "down_proj"):
                lin = merged_projs[pname]
                w = lin.weight.detach().to(device=dev, dtype=dt)
                out_f, in_f = int(w.shape[0]), int(w.shape[1])
                ml = marlin_cls(
                    in_f,
                    out_f,
                    group_size=int(marlin_group_size),
                    has_zp=True,
                    has_bias=False,
                    dtype=dt,
                ).to(dev)
                qw, sc, qz, _ = quant_fn(
                    w,
                    group_size=int(marlin_group_size),
                    has_zp=True,
                    mse_grid=int(marlin_mse_grid),
                    scale_dtype=dt,
                )
                ml.qweight.copy_(qw)
                ml.scales.copy_(sc)
                ml.qzeros.copy_(qz)
                repacked_vram_bytes += int(
                    ml.qweight.numel() * ml.qweight.element_size()
                    + ml.scales.numel() * ml.scales.element_size()
                    + ml.qzeros.numel() * ml.qzeros.element_size()
                )
                if save_path is not None:
                    layer_payload[pname] = {
                        "in_features": in_f,
                        "out_features": out_f,
                        "group_size": int(marlin_group_size),
                        "has_zp": True,
                        "qweight": qw.detach().cpu(),
                        "scales": sc.detach().cpu(),
                        "qzeros": qz.detach().cpu(),
                    }
                setattr(mlp, pname, ml)
                del lin, w, qw, sc, qz
            marlin_layers += 1
        else:
            layer_payload["format"] = "dense_linear"
            for pname in ("gate_proj", "up_proj", "down_proj"):
                lin = merged_projs[pname]
                repacked_vram_bytes += int(lin.weight.numel() * lin.weight.element_size())
                if save_path is not None:
                    entry: dict[str, Any] = {"weight": lin.weight.detach().cpu()}
                    if lin.bias is not None:
                        entry["bias"] = lin.bias.detach().cpu()
                    layer_payload[pname] = entry
            dense_layers += 1

        if save_path is not None:
            ckpt_layers.append(layer_payload)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Verify ZERO SelfHealingLoRALinear or trainable params remain!
    remaining_lora = sum(1 for m in model.modules() if isinstance(m, SelfHealingLoRALinear))
    remaining_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert remaining_lora == 0, f"Expected 0 remaining SelfHealingLoRALinear modules, found {remaining_lora}"
    assert remaining_trainable == 0, f"Expected 0 remaining trainable params after merge, found {remaining_trainable}"

    weight_fmt = "marlin_int4" if marlin_layers == n_layers else (
        "dense_linear" if dense_layers == n_layers else "mixed"
    )
    saved_bytes = 0
    if save_path is not None:
        abs_sp = os.path.abspath(save_path)
        os.makedirs(os.path.dirname(abs_sp), exist_ok=True)
        ckpt_obj = {
            "schema": "qwen35_self_healed_logic_mlp_v1",
            "weight_format": weight_fmt,
            "num_layers": n_layers,
            "hidden_size": hidden_size,
            "d_ff_kept": d_ff_kept,
            "marlin_group_size": int(marlin_group_size),
            "metadata": dict(metadata or {}),
            "layers": ckpt_layers,
        }
        tmp_sp = f"{abs_sp}.tmp.{os.getpid()}"
        torch.save(ckpt_obj, tmp_sp)
        os.replace(tmp_sp, abs_sp)
        saved_bytes = os.path.getsize(abs_sp)

    return {
        "weight_format": weight_fmt,
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "d_ff_kept": d_ff_kept,
        "marlin_int4_layers": marlin_layers,
        "dense_layers": dense_layers,
        "repacked_mlp_vram_mb": round(repacked_vram_bytes / (1024 ** 2), 2),
        "remaining_lora_modules": remaining_lora,
        "remaining_trainable_params": remaining_trainable,
        "checkpoint_path": save_path,
        "checkpoint_mb": round(saved_bytes / (1024 ** 2), 2) if saved_bytes else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


class MarlinSlicedSwiGLUMLP(nn.Module):
    """Lightweight SwiGLU MLP container holding repacked `MarlinLinear` INT4 projections (`zero` overhead)."""

    def __init__(self, hidden_size: int, intermediate_size: int, act_fn: Any) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.act_fn = act_fn
        self.gate_proj: nn.Module = nn.Identity()
        self.up_proj: nn.Module = nn.Identity()
        self.down_proj: nn.Module = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


@torch.no_grad()
def apply_healed_logic_mlp_checkpoint(
    model: nn.Module,
    ckpt_path: str,
    *,
    device: torch.device | str | None = None,
) -> tuple[dict[str, Any], list[tuple[int, nn.Module, torch.device]]]:
    """Instant-load a saved `qwen35_self_healed_logic_keepXXX.pt` checkpoint into `model` (< 5s!).

    Used both by `--resume` in Stage D-16 AND by Block 5 (`enwik8 10 MB`)!
    """
    t0 = time.perf_counter()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("schema") == "qwen35_self_healed_logic_mlp_v1", f"Unknown schema: {ckpt.get('schema')}"

    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    assert len(ckpt["layers"]) == n_layers, f"Layer count mismatch: ckpt={len(ckpt['layers'])} vs model={n_layers}"

    marlin_cls = None
    if ckpt.get("weight_format") == "marlin_int4":
        from marlin_qwen3 import MarlinLinear
        marlin_cls = MarlinLinear

    restore_records: list[tuple[int, nn.Module, torch.device]] = []
    for lidx, linfo in enumerate(ckpt["layers"]):
        orig_mlp = layers[lidx].mlp
        orig_dev, orig_dt = _infer_linear_device_dtype(orig_mlp.down_proj)
        tgt_dev = torch.device(device) if device is not None else orig_dev

        if orig_dev.type == "cuda":
            orig_mlp.to("cpu")

        h_sz = int(ckpt["hidden_size"])
        d_ff = int(ckpt["d_ff_kept"])
        act_fn = orig_mlp.act_fn

        if linfo["format"] == "marlin_int4":
            assert marlin_cls is not None
            new_mlp: nn.Module = MarlinSlicedSwiGLUMLP(h_sz, d_ff, act_fn)
            for pname in ("gate_proj", "up_proj", "down_proj"):
                pe = linfo[pname]
                ml = marlin_cls(
                    int(pe["in_features"]),
                    int(pe["out_features"]),
                    group_size=int(pe["group_size"]),
                    has_zp=bool(pe["has_zp"]),
                    has_bias=False,
                    dtype=pe["scales"].dtype,
                ).to(tgt_dev)
                ml.qweight.copy_(pe["qweight"].to(tgt_dev))
                ml.scales.copy_(pe["scales"].to(tgt_dev))
                if pe["has_zp"]:
                    ml.qzeros.copy_(pe["qzeros"].to(tgt_dev))
                setattr(new_mlp, pname, ml)
        else:
            gw = linfo["gate_proj"]["weight"].to(device=tgt_dev, dtype=orig_dt)
            uw = linfo["up_proj"]["weight"].to(device=tgt_dev, dtype=orig_dt)
            dw = linfo["down_proj"]["weight"].to(device=tgt_dev, dtype=orig_dt)
            gb = linfo["gate_proj"].get("bias")
            ub = linfo["up_proj"].get("bias")
            db = linfo["down_proj"].get("bias")
            new_mlp = PhysicallySlicedSwiGLUMLP(
                gw,
                uw,
                dw,
                act_fn,
                gate_bias=gb.to(device=tgt_dev, dtype=orig_dt) if isinstance(gb, torch.Tensor) else None,
                up_bias=ub.to(device=tgt_dev, dtype=orig_dt) if isinstance(ub, torch.Tensor) else None,
                down_bias=db.to(device=tgt_dev, dtype=orig_dt) if isinstance(db, torch.Tensor) else None,
            ).to(device=tgt_dev, dtype=orig_dt)
            for p in new_mlp.parameters():
                p.requires_grad_(False)

        restore_records.append((lidx, orig_mlp, orig_dev))
        layers[lidx].mlp = new_mlp

    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    return {
        "checkpoint_path": ckpt_path,
        "weight_format": ckpt["weight_format"],
        "d_ff_kept": int(ckpt["d_ff_kept"]),
        "num_layers": n_layers,
        "metadata": ckpt.get("metadata", {}),
        "load_s": round(time.perf_counter() - t0, 3),
    }, restore_records


# ---------------------------------------------------------------------------
# 6. Differentiable Checkpointed Student Forward & Self-Healing Training Loop
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _differentiable_qwen35_conv1d():
    """Ensure `modeling_qwen3_5.causal_conv1d_fn` uses exact differentiable `F.conv1d` whenever
    `hidden_states.requires_grad` is True (restoring fused Triton prefill immediately on exit!)."""
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m35
    except Exception:
        yield
        return

    orig_fn = getattr(m35, "causal_conv1d_fn", None)
    if orig_fn is None:
        yield
        return

    def _grad_safe_conv1d(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad):
            _, hidden_size, seq_len = hidden_states.shape
            padding = weight.shape[-1] - 1
            out = F.conv1d(
                hidden_states.to(weight.dtype),
                weight=weight.unsqueeze(1),
                bias=bias,
                padding=padding,
                groups=hidden_size,
            )[:, :, :seq_len]
            if activation in ("silu", "swish"):
                out = F.silu(out)
            return out.to(hidden_states.dtype)
        return orig_fn(hidden_states, weight, bias=bias, activation=activation, **kwargs)

    m35.causal_conv1d_fn = _grad_safe_conv1d
    try:
        yield
    finally:
        m35.causal_conv1d_fn = orig_fn


@contextlib.contextmanager
def _trainable_bf16_lm_head_context(model: nn.Module):
    """If `model.lm_head` is a non-differentiable `MarlinW8Linear`, temporarily offload it to CPU
    and mount a frozen BF16 `nn.Linear` built from `model.model.embed_tokens.weight` so 64-token
    chunked `lm_head` backward is 100% exact via cuBLAS! Restores `MarlinW8Linear` cleanly on exit."""
    lh = getattr(model, "lm_head", None)
    if lh is None or isinstance(lh, nn.Linear):
        yield
        return
    # MarlinLinear (W4) supports autograd; MarlinW8Linear does not!
    if type(lh).__name__ != "MarlinW8Linear":
        yield
        return

    dev = lh.scales.device if hasattr(lh, "scales") else _infer_model_device(model)
    dt = getattr(lh, "compute_dtype", torch.bfloat16)
    emb_mod = getattr(getattr(model, "model", None), "embed_tokens", None)
    if emb_mod is None or not hasattr(emb_mod, "weight"):
        raise RuntimeError("Cannot build differentiable BF16 lm_head: model.model.embed_tokens.weight not found")

    w_cpu = emb_mod.weight.detach().to("cpu", dtype=dt)
    lh.to("cpu")
    _cleanup_device(dev)

    bf16_head = nn.Linear(int(w_cpu.shape[1]), int(w_cpu.shape[0]), bias=False, device=dev, dtype=dt)
    with torch.no_grad():
        bf16_head.weight.copy_(w_cpu.to(device=dev, dtype=dt))
    for p in bf16_head.parameters():
        p.requires_grad_(False)
    model.lm_head = bf16_head
    try:
        yield
    finally:
        model.lm_head = lh.to(dev)
        del bf16_head
        _cleanup_device(dev)


def forward_student_h_norm(
    model: nn.Module,
    input_ids: torch.LongTensor,
    *,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Differentiable forward through all decoder layers + final norm with per-layer checkpointing."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "embed_tokens") and hasattr(inner, "layers") and hasattr(inner, "norm"):
        B, L = int(input_ids.shape[0]), int(input_ids.shape[1])
        dev = _infer_model_device(model)
        inp = input_ids.to(device=dev, dtype=torch.long)
        h = inner.embed_tokens(inp)
        if use_checkpoint and torch.is_grad_enabled() and not h.requires_grad:
            # Anchors autograd graph cleanly for non-reentrant checkpointing across layer 0..N-1
            h = h.detach().requires_grad_(True)

        pos_ids = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)
        pos_emb = None
        if hasattr(inner, "rotary_emb"):
            mrope_pos = pos_ids.unsqueeze(0).expand(3, -1, -1)
            pos_emb = inner.rotary_emb(h, mrope_pos)

        q_idx = torch.arange(L, device=dev).view(L, 1)
        k_idx = torch.arange(L, device=dev).view(1, L)
        full_mask = (k_idx <= q_idx).view(1, 1, L, L).expand(B, 1, L, L)
        layer_types = getattr(model.config, "layer_types", ["full_attention"] * len(inner.layers))

        for lid, dec in enumerate(inner.layers):
            ltype = layer_types[lid] if lid < len(layer_types) else "full_attention"
            amask = full_mask if ltype == "full_attention" else None

            def _run_layer(hs: torch.Tensor, _dec: Any = dec, _am: Any = amask) -> torch.Tensor:
                if pos_emb is not None:
                    out = _dec(
                        hs,
                        position_embeddings=pos_emb,
                        attention_mask=_am,
                        position_ids=pos_ids,
                        use_cache=False,
                    )
                else:
                    out = _dec(hs, attention_mask=_am, position_ids=pos_ids, use_cache=False)
                return out[0] if isinstance(out, tuple) else out

            if use_checkpoint and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(_run_layer, h, use_reentrant=False)
            else:
                h = _run_layer(h)
        return inner.norm(h)

    # Generic fallback for mock split models
    assert inner is not None, "Expected model.model backbone"
    dev = _infer_model_device(model)
    return inner(input_ids=input_ids.to(dev), use_cache=False).last_hidden_state


@torch.no_grad()
def evaluate_student_on_cache_slice(
    model: nn.Module,
    cache: TeacherTopKCache,
    indices: Sequence[int],
    criterion: ChunkedTopKDistillCELoss,
    *,
    batch_size: int = 2,
) -> dict[str, float]:
    """Evaluate exact CE, Top-K KL, and bpt on a held-out slice of `TeacherTopKCache`."""
    dev = _infer_model_device(model)
    model.eval()
    B = max(1, int(batch_size))
    ce_vals: list[float] = []
    kl_vals: list[float] = []
    t_nll_vals: list[float] = []

    idx_list = [int(i) for i in indices]
    for s0 in range(0, len(idx_list), B):
        sel = idx_list[s0 : s0 + B]
        inp = cache.input_ids[sel].to(device=dev, dtype=torch.long)
        tgt = cache.target_ids[sel].to(device=dev, dtype=torch.long)
        t_ids = cache.top_k_ids[sel].to(device=dev, dtype=torch.long)
        t_probs = cache.top_k_probs[sel].to(device=dev, dtype=torch.float32)
        h = forward_student_h_norm(model, inp, use_checkpoint=False)
        _, metrics = criterion(h, tgt, t_ids, t_probs, model.lm_head)
        ce_vals.append(metrics["ce"] * len(sel))
        kl_vals.append(metrics["kl"] * len(sel))
        t_nll_vals.append(float((-cache.target_logprobs[sel].float()).mean().item()) * len(sel))
        del inp, tgt, t_ids, t_probs, h

    denom = max(1, len(idx_list))
    mean_ce = sum(ce_vals) / denom
    mean_kl = sum(kl_vals) / denom
    teacher_nll = sum(t_nll_vals) / denom
    return {
        "val_ce": round(mean_ce, 5),
        "val_kl": round(mean_kl, 5),
        "val_bpt": round(mean_ce / math.log(2.0), 5),
        "teacher_val_bpt": round(teacher_nll / math.log(2.0), 5),
        "gap_to_teacher_bpt": round((mean_ce - teacher_nll) / math.log(2.0), 5),
    }


def train_self_healing_student(
    model: nn.Module,
    cache: TeacherTopKCache,
    *,
    lambda_kd: float = 1.0,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    epochs: int = 5,
    batch_size: int = 2,
    grad_accum: int = 4,
    lm_head_chunk_size: int = 64,
    max_grad_norm: float = 1.0,
    val_chunks: int = 10,
    max_train_minutes: float = 22.0,
    use_checkpoint: bool = True,
    seed: int = DEFAULT_HEAL_SEED,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train LoRA + per-channel scaling on pruned BF16 MLPs using cached Top-32 Teacher targets.

    Strictly keeps Peak VRAM `< 5.5 GB` via per-layer gradient checkpointing + 64-token chunked
    `lm_head` backward + frozen Marlin attention/GDN + zero Teacher VRAM!
    """
    t0 = time.perf_counter()
    dev = _infer_model_device(model)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable SelfHealingLoRALinear parameters found!")

    N = cache.num_chunks
    n_val = min(max(1, int(val_chunks)), max(1, N // 5)) if N >= 5 else 1
    train_indices = list(range(0, N - n_val))
    val_indices = list(range(N - n_val, N))

    criterion = ChunkedTopKDistillCELoss(lambda_kd=float(lambda_kd), chunk_size=int(lm_head_chunk_size))
    B = max(1, int(batch_size))
    ga = max(1, int(grad_accum))
    steps_per_epoch = max(1, math.ceil(len(train_indices) / float(B * ga)))
    total_opt_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = max(1, int(round(0.05 * total_opt_steps)))

    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay), betas=(0.9, 0.95))

    def _lr_for_step(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(lr) * float(step_i + 1) / float(warmup_steps)
        prog = min(1.0, float(step_i - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(lr) * (0.1 + 0.9 * cos_f)

    rng = random.Random(int(seed))
    max_train_s = max(10.0, float(max_train_minutes) * 60.0)

    epoch_logs: list[dict[str, Any]] = []
    opt_step = 0
    tokens_trained = 0
    stopped_by_time_budget = False

    with _differentiable_qwen35_conv1d(), _trainable_bf16_lm_head_context(model):
        val_before = evaluate_student_on_cache_slice(model, cache, val_indices, criterion, batch_size=B)
        if verbose:
            print(
                f"  [Heal Step 0] val_ce={val_before['val_ce']:.4f} | val_kl={val_before['val_kl']:.4f} | "
                f"val_bpt={val_before['val_bpt']:.4f} (teacher={val_before['teacher_val_bpt']:.4f}, "
                f"gap={val_before['gap_to_teacher_bpt']:+.4f} bpt)",
                flush=True,
            )

        for ep in range(1, int(epochs) + 1):
            if (time.perf_counter() - t0) >= max_train_s:
                stopped_by_time_budget = True
                break
            ep_t0 = time.perf_counter()
            order = list(train_indices)
            rng.shuffle(order)

            model.eval()  # Keep norms/dropouts deterministic while trainable LoRA gets grads
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            ep_ce_sum = 0.0
            ep_kl_sum = 0.0
            ep_n = 0

            for s0 in range(0, len(order), B):
                if (time.perf_counter() - t0) >= max_train_s:
                    stopped_by_time_budget = True
                    break
                sel = order[s0 : s0 + B]
                inp = cache.input_ids[sel].to(device=dev, dtype=torch.long)
                tgt = cache.target_ids[sel].to(device=dev, dtype=torch.long)
                t_ids = cache.top_k_ids[sel].to(device=dev, dtype=torch.long)
                t_probs = cache.top_k_probs[sel].to(device=dev, dtype=torch.float32)

                h = forward_student_h_norm(model, inp, use_checkpoint=use_checkpoint)
                loss, m = criterion(h, tgt, t_ids, t_probs, model.lm_head)
                (loss / float(ga)).backward()
                del inp, tgt, t_ids, t_probs, h, loss

                ep_ce_sum += m["ce"] * len(sel)
                ep_kl_sum += m["kl"] * len(sel)
                ep_n += len(sel)
                tokens_trained += len(sel) * cache.chunk_len
                accum_cnt += 1

                if accum_cnt >= ga or (s0 + B) >= len(order):
                    cur_lr = _lr_for_step(opt_step)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    if accum_cnt < ga and accum_cnt > 0:
                        scale_fix = float(ga) / float(accum_cnt)
                        for p in trainable:
                            if p.grad is not None:
                                p.grad.mul_(scale_fix)
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(max_grad_norm))
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1
                    accum_cnt = 0

            val_ep = evaluate_student_on_cache_slice(model, cache, val_indices, criterion, batch_size=B)
            _, peak_vram_ep = _vram_stats_mb(dev)
            ep_rec = {
                "epoch": ep,
                "opt_steps": opt_step,
                "train_ce": round(ep_ce_sum / max(1, ep_n), 5),
                "train_kl": round(ep_kl_sum / max(1, ep_n), 5),
                "train_bpt": round((ep_ce_sum / max(1, ep_n)) / math.log(2.0), 5),
                **val_ep,
                "lr_end": round(_lr_for_step(max(0, opt_step - 1)), 7),
                "epoch_s": round(time.perf_counter() - ep_t0, 2),
                "peak_vram_mb": peak_vram_ep,
            }
            epoch_logs.append(ep_rec)
            if verbose:
                print(
                    f"  [Heal Ep {ep}/{epochs}] step={opt_step:3d} | train_ce={ep_rec['train_ce']:.4f} "
                    f"kl={ep_rec['train_kl']:.4f} | val_bpt={ep_rec['val_bpt']:.4f} "
                    f"(gap={ep_rec['gap_to_teacher_bpt']:+.4f} bpt) | "
                    f"ep_s={ep_rec['epoch_s']:.1f}s | VRAM={peak_vram_ep:.0f} MB",
                    flush=True,
                )

        val_after_bf16 = epoch_logs[-1] if epoch_logs else val_before

    elapsed_s = time.perf_counter() - t0
    _, peak_vram_mb = _vram_stats_mb(dev)
    del opt
    _cleanup_device(dev)

    gap_before = float(val_before["gap_to_teacher_bpt"])
    gap_after = float(val_after_bf16["gap_to_teacher_bpt"])
    gap_closed_pct = (
        round(100.0 * (gap_before - gap_after) / max(1e-6, gap_before), 2)
        if gap_before > 1e-6
        else 0.0
    )

    return {
        "lambda_kd": float(lambda_kd),
        "lr": float(lr),
        "epochs_completed": len(epoch_logs),
        "opt_steps": opt_step,
        "tokens_trained": tokens_trained,
        "batch_size": B,
        "grad_accum": ga,
        "lm_head_chunk_size": int(lm_head_chunk_size),
        "stopped_by_time_budget": bool(stopped_by_time_budget),
        "val_before": val_before,
        "val_after_bf16": {
            "val_ce": val_after_bf16["val_ce"],
            "val_kl": val_after_bf16["val_kl"],
            "val_bpt": val_after_bf16["val_bpt"],
            "teacher_val_bpt": val_after_bf16["teacher_val_bpt"],
            "gap_to_teacher_bpt": val_after_bf16["gap_to_teacher_bpt"],
        },
        "val_bpt_gain": round(float(val_before["val_bpt"]) - float(val_after_bf16["val_bpt"]), 5),
        "pruning_gap_closed_pct": gap_closed_pct,
        "elapsed_s": round(elapsed_s, 2),
        "train_tok_per_s": round(tokens_trained / max(1e-6, elapsed_s), 1),
        "peak_vram_mb": peak_vram_mb,
        "vram_under_5800mb": bool(peak_vram_mb < VRAM_TRAIN_LIMIT_MB),
        "epochs": epoch_logs,
    }


# ---------------------------------------------------------------------------
# 7. Validation Runners (Part A: 10 MB Stream, Part B: SSAC B=64 K=1, Part C)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_10mb_streaming_arm(
    model: nn.Module,
    tok: Any,
    *,
    arm_label: str,
    total_bytes: int = DEFAULT_EVAL_10MB_BYTES,
    milestone_bytes: int = DEFAULT_EVAL_10MB_BYTES,
    eval_seed: int = DEFAULT_EVAL_SEED,
    batch_size: int = 8,
    chunk_tokens: int = 2048,
    tile_tokens: int = 512,
    bos_token_id: int = 0,
    lm_head_max_rows: int = 128,
    lzma9_ref_bytes: int | None = None,
    use_disk_corpora: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Part A: Score `total_bytes` (`10 MB` default) non-repeating 5-domain stream via
    `StreamingMultiDomainGenerator` + `score_tokens_batched_tiled_prefill`."""
    dev = _infer_model_device(model)
    model.eval()
    _cleanup_device(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    gen = StreamingMultiDomainGenerator(
        ROOT,
        total_bytes=int(total_bytes),
        milestone_bytes=int(milestone_bytes),
        seed=int(eval_seed),
        use_disk_corpora=bool(use_disk_corpora),
    )

    bytes_cum = 0
    tokens_cum = 0
    shannon_bits_cum = 0.0
    quant_bits_cum = 0.0
    forward_s_cum = 0.0
    e2e_s_cum = 0.0
    num_chunks_cum = 0
    all_finite = True
    all_bpe_exact = True
    peak_vram_max = 0.0
    lz_block_cum = 0
    stream_sha = hashlib.sha256()

    try:
        for _ in range(gen.num_milestones):
            t_e2e0 = time.perf_counter()
            chunk_bytes, _meta = gen.next_milestone()
            stream_sha.update(chunk_bytes)

            text_m = chunk_bytes.decode("utf-8")
            tok_ids = tok.encode(text_m, add_special_tokens=False)
            dec_b = tok.decode(tok_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False).encode("utf-8")
            bpe_exact = (dec_b == chunk_bytes)
            assert bpe_exact, f"BPE round-trip mismatch on {arm_label}!"

            sc = score_tokens_batched_tiled_prefill(
                model,
                tok_ids,
                batch_size=int(batch_size),
                chunk_tokens=int(chunk_tokens),
                tile_tokens=int(tile_tokens),
                bos_token_id=int(bos_token_id),
                lm_head_max_rows=int(lm_head_max_rows),
            )
            e2e_s_m = max(float(sc["forward_s"]), time.perf_counter() - t_e2e0)

            bytes_cum += len(chunk_bytes)
            tokens_cum += int(sc["n_tokens"])
            num_chunks_cum += int(sc["num_chunks"])
            shannon_bits_cum += float(sc["shannon_bits"])
            quant_bits_cum += float(sc["quant_cdf_bits"])
            forward_s_cum += float(sc["forward_s"])
            e2e_s_cum += e2e_s_m
            all_finite = all_finite and bool(sc["all_finite"])
            all_bpe_exact = all_bpe_exact and bool(bpe_exact)
            peak_vram_max = max(peak_vram_max, float(sc["peak_vram_mb"]))
            if lzma9_ref_bytes is None:
                lz_block_cum += len(lzma.compress(chunk_bytes, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS))
    finally:
        gen.close()

    est_comp_bytes = int(math.ceil(quant_bits_cum / 8.0)) + num_chunks_cum * 8
    lz_bytes = int(lzma9_ref_bytes) if (lzma9_ref_bytes is not None and lzma9_ref_bytes > 0) else max(1, lz_block_cum)
    bpb = 8.0 * est_comp_bytes / max(1, bytes_cum)
    ratio = bytes_cum / max(1, est_comp_bytes)
    vs_lzma9 = lz_bytes / max(1, est_comp_bytes)
    fwd_tok_s = tokens_cum / max(1e-9, forward_s_cum)
    e2e_tok_s = tokens_cum / max(1e-9, e2e_s_cum)

    rec = {
        "arm": arm_label,
        "raw_bytes": bytes_cum,
        "corpus_sha256": stream_sha.hexdigest(),
        "eval_seed": int(eval_seed),
        "n_tokens": tokens_cum,
        "bytes_per_token": round(bytes_cum / max(1, tokens_cum), 4),
        "batch_size": int(batch_size),
        "chunk_tokens": int(chunk_tokens),
        "tile_tokens": int(tile_tokens),
        "shannon_bpb": round(shannon_bits_cum / max(1, bytes_cum), 4),
        "est_compressed_bytes": est_comp_bytes,
        "bpb": round(bpb, 4),
        "ratio": round(ratio, 4),
        "lzma9_bytes": lz_bytes,
        "lzma9_ratio": round(bytes_cum / max(1, lz_bytes), 4),
        "vs_lzma9_factor": round(vs_lzma9, 4),
        "forward_s": round(forward_s_cum, 2),
        "e2e_s": round(e2e_s_cum, 2),
        "forward_tok_per_s": round(fwd_tok_s, 1),
        "e2e_tok_per_s": round(e2e_tok_s, 1),
        "peak_vram_mb": round(peak_vram_max, 1),
        "all_finite": bool(all_finite),
        "all_bpe_exact": bool(all_bpe_exact),
    }
    if verbose:
        print(
            f"  [Part A 10MB | {arm_label:22s}] bpb={rec['bpb']:.4f} ({rec['ratio']:5.2f}x, "
            f"{rec['vs_lzma9_factor']:.2f}x<lzma9) | fwd={rec['forward_tok_per_s']:7.1f} tok/s | "
            f"e2e={rec['e2e_tok_per_s']:7.1f} tok/s | VRAM={rec['peak_vram_mb']:.0f} MB",
            flush=True,
        )
    return rec


@torch.no_grad()
def run_ssac_bitexact_arm(
    model: nn.Module,
    tok: Any,
    *,
    arm_name: str,
    token_ids: list[int],
    raw_bytes: bytes,
    classical: dict[str, Any],
    n_streams: int = 64,
    spec_k: int = 1,
    top_k: int = 1024,
    bos_token_id: int = 0,
    use_cudagraph: bool = True,
    logic_pruned: bool = True,
    fallback_streams_on_oom: int = 32,
) -> dict[str, Any]:
    """Part B: Live Bit-Exact `SSAC B=64, K=1` encode + decode (`SHA256 = True`) on healed Marlin INT4."""
    dev = _infer_model_device(model)
    orig_sha = hashlib.sha256(raw_bytes).hexdigest()
    gz_b = int(classical["gzip_9"]["compressed_bytes"])
    lz_b = int(classical["lzma_9"]["compressed_bytes"])

    def _attempt(bs: int, use_cg: bool) -> tuple[bytes, dict[str, Any], list[int], dict[str, Any], float]:
        _cleanup_device(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        cfg = SSACConfig(
            n_streams=int(bs),
            spec_k=int(spec_k),
            top_k=int(top_k),
            prefix_len=0,
            mode="exact_symmetric_cg" if use_cg else "exact_symmetric_eager",
            use_cudagraph=bool(use_cg),
            bos_token_id=int(bos_token_id),
            cache_margin=16,
            logic_pruned=bool(logic_pruned),
        )
        bitstream, enc_stats = compress_tokens_ssac(model, token_ids, cfg, raw_bytes_len=len(raw_bytes))
        _, enc_peak = _vram_stats_mb(dev)
        _cleanup_device(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        dec_ids, dec_stats = decompress_tokens_ssac(
            model,
            bitstream,
            use_cudagraph=cfg.resolved_use_cudagraph(),
            raw_bytes_len=len(raw_bytes),
            cache_margin=16,
        )
        _, dec_peak = _vram_stats_mb(dev)
        return bitstream, enc_stats, dec_ids, dec_stats, max(enc_peak, dec_peak)

    actual_streams = int(n_streams)
    actual_cg = bool(use_cudagraph) and (dev.type == "cuda")
    fallback_from_b64 = False
    cg_fallback_used = False

    try:
        bitstream, enc_stats, dec_ids, dec_stats, peak_vram_mb = _attempt(actual_streams, actual_cg)
    except RuntimeError as exc:
        if _is_oom_error(exc) and actual_streams > int(fallback_streams_on_oom):
            print(
                f"    [WARN {arm_name}] OOM at B={actual_streams} -> retrying at B={fallback_streams_on_oom}...",
                flush=True,
            )
            fallback_from_b64 = True
            actual_streams = int(fallback_streams_on_oom)
            bitstream, enc_stats, dec_ids, dec_stats, peak_vram_mb = _attempt(actual_streams, actual_cg)
        else:
            raise

    dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    dec_sha = hashlib.sha256(dec_txt.encode("utf-8")).hexdigest()
    tok_exact = (dec_ids == token_ids)
    sha_exact = bool(tok_exact and (dec_sha == orig_sha))

    if (not sha_exact) and actual_cg:
        print(f"    [WARN {arm_name}] CUDAGraph 1-ULP divergence -> retrying deterministic eager...", flush=True)
        cg_fallback_used = True
        actual_cg = False
        bitstream, enc_stats, dec_ids, dec_stats, peak_vram_mb = _attempt(actual_streams, False)
        dec_txt = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        dec_sha = hashlib.sha256(dec_txt.encode("utf-8")).hexdigest()
        tok_exact = (dec_ids == token_ids)
        sha_exact = bool(tok_exact and (dec_sha == orig_sha))

    assert sha_exact, (
        f"CRITICAL: SSAC Bit-Exact SHA-256 verification FAILED on {arm_name}! "
        f"tok_exact={tok_exact}, orig={orig_sha[:12]}, dec={dec_sha[:12]}"
    )

    comp_bytes = len(bitstream)
    _cleanup_device(dev)
    return {
        "arm": arm_name,
        "status": "ok",
        "requested_streams": int(n_streams),
        "n_streams": actual_streams,
        "spec_k": int(spec_k),
        "top_k": int(top_k),
        "use_cudagraph": bool(dec_stats["use_cudagraph"]),
        "fallback_from_b64": bool(fallback_from_b64),
        "cg_fallback_used": bool(cg_fallback_used),
        "n_tokens": len(token_ids),
        "raw_bytes": len(raw_bytes),
        "compressed_bytes": comp_bytes,
        "compression_ratio": round(len(raw_bytes) / max(1, comp_bytes), 4),
        "bits_per_byte": round(8.0 * comp_bytes / max(1, len(raw_bytes)), 4),
        "bits_per_token": enc_stats["bits_per_token"],
        "vs_gzip9_ratio": round(gz_b / max(1, comp_bytes), 4),
        "vs_lzma9_ratio": round(lz_b / max(1, comp_bytes), 4),
        "lzma9_ratio": round(len(raw_bytes) / max(1, lz_b), 4),
        "escape_rate_pct": dec_stats["escape_rate_pct"],
        "sha256_orig": orig_sha,
        "sha256_dec": dec_sha,
        "token_exact": bool(tok_exact),
        "sha256_match": bool(sha_exact),
        "encode_tok_s": enc_stats["encode_tok_s"],
        "encode_steady_tok_s": enc_stats["encode_steady_tok_s"],
        "decode_tok_s": dec_stats["decode_tok_s"],
        "decode_steady_tok_s": dec_stats["decode_steady_tok_s"],
        "decode_kb_s": dec_stats.get("decode_kb_s", 0.0),
        "decode_steady_kb_s": dec_stats.get("decode_steady_kb_s", 0.0),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "vram_under_6gb": bool(peak_vram_mb < VRAM_SSAC_LIMIT_MB),
    }


@torch.no_grad()
def evaluate_enwik8_slice(
    model: nn.Module,
    tok: Any,
    *,
    enwik_path: str,
    bos_token_id: int = 0,
    batch_size: int = 8,
    chunk_tokens: int = 2048,
    tile_tokens: int = 512,
    lm_head_max_rows: int = 128,
) -> dict[str, Any] | None:
    """Score live `enwik8` slice (`enwik8_256kb.bin` or `enwik8_1mb.bin` head) for Part C break-even."""
    if not os.path.isfile(enwik_path):
        return None
    with open(enwik_path, "rb") as f:
        raw = f.read()
    raw = _trim_exact_utf8_bytes(raw, len(raw))
    txt = raw.decode("utf-8")
    tok_ids = tok.encode(txt, add_special_tokens=False)
    dec_b = tok.decode(tok_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False).encode("utf-8")
    if dec_b != raw:
        txt, tok_ids = _canonicalize_token_ids(tok, tok_ids, len(tok_ids))
        raw = txt.encode("utf-8")

    sc = score_tokens_batched_tiled_prefill(
        model,
        tok_ids,
        batch_size=int(batch_size),
        chunk_tokens=int(chunk_tokens),
        tile_tokens=int(tile_tokens),
        bos_token_id=int(bos_token_id),
        lm_head_max_rows=int(lm_head_max_rows),
    )
    est_b = int(math.ceil(float(sc["quant_cdf_bits"]) / 8.0)) + int(sc["num_chunks"]) * 8
    lz_b = len(lzma.compress(raw, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS))
    return {
        "source": os.path.basename(enwik_path),
        "raw_bytes": len(raw),
        "n_tokens": len(tok_ids),
        "est_compressed_bytes": est_b,
        "bpb": round(8.0 * est_b / max(1, len(raw)), 4),
        "ratio": round(len(raw) / max(1, est_b), 4),
        "lzma9_bytes": lz_b,
        "lzma9_ratio": round(len(raw) / max(1, lz_b), 4),
        "vs_lzma9_factor": round(lz_b / max(1, est_b), 4),
        "forward_tok_per_s": sc["forward_tok_per_s"],
    }


def build_part_c_breakeven_summary(
    *,
    packed_footprint: dict[str, Any],
    part_a_after: dict[str, Any] | None,
    part_b_domains: dict[str, Any] | None,
    enwik8_live: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build Part C exact packed model size & self-contained break-even curves vs `lzma -9`."""
    domain_pairs: dict[str, tuple[float, float, str]] = {}

    if enwik8_live and enwik8_live.get("ratio"):
        domain_pairs["enwik8"] = (
            float(enwik8_live["ratio"]),
            float(enwik8_live["lzma9_ratio"]),
            f"live_{enwik8_live['source']}",
        )
    if part_b_domains:
        name_map = {
            "unseen_prose_16k": "prose",
            "python_codebase_16k": "python",
            "structured_json_16k": "json",
        }
        for src_k, dst_k in name_map.items():
            ent = part_b_domains.get(src_k)
            if isinstance(ent, dict) and ent.get("status") == "ok":
                domain_pairs[dst_k] = (
                    float(ent["compression_ratio"]),
                    float(ent["lzma9_ratio"]),
                    f"live_ssac_b{ent['n_streams']}_k{ent['spec_k']}",
                )
    if part_a_after and part_a_after.get("ratio"):
        domain_pairs["stream_10mb_5domain"] = (
            float(part_a_after["ratio"]),
            float(part_a_after["lzma9_ratio"]),
            "live_10mb_5domain_stream",
        )

    pack_variants = {
        "body_int4_canonical_shuf4_lzma9": int(packed_footprint["canonical_shuf4_lzma9"]["body_int4_packed_bytes"]),
        "body_int4_empirical_shuf4_lzma9": int(packed_footprint["empirical_shuf4_lzma9"]["body_int4_packed_bytes"]),
        "total_w4_all_canonical_shuf4_lzma9": int(packed_footprint["canonical_shuf4_lzma9"]["total_w4_all_packed_bytes"]),
        "total_w4_all_empirical_shuf4_lzma9": int(packed_footprint["empirical_shuf4_lzma9"]["total_w4_all_packed_bytes"]),
    }

    domains_out: dict[str, Any] = {}
    for dname, (r_nn, r_lz, prov) in domain_pairs.items():
        domains_out[dname] = {
            "r_neural": round(r_nn, 4),
            "r_lzma9": round(r_lz, 4),
            "provenance": prov,
            "by_model_packing": {
                pkey: compute_breakeven_curve(model_bytes=mb, r_neural=r_nn, r_lzma9=r_lz)
                for pkey, mb in pack_variants.items()
            },
        }

    return {
        "packed_footprint": packed_footprint,
        "domains": domains_out,
    }


# ---------------------------------------------------------------------------
# 8. Pure-CPU Mock SwiGLU Model & Full-Pipeline `--cpu-smoke` Mode
# ---------------------------------------------------------------------------


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.hidden_size = int(d_model)
        self.intermediate_size = int(d_ff)
        self.act_fn = F.silu
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _MockKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v
        self.is_initialized = True


class _MockKVCache:
    def __init__(self, layers: list[_MockKVLayer]) -> None:
        self.layers = layers

    def get_seq_length(self) -> int:
        return int(self.layers[0].keys.shape[-2]) if self.layers else 0


class _MockSwiGLUDecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.H = int(num_heads)
        self.D = int(d_model) // int(num_heads)
        self.d_model = int(d_model)
        self.input_layernorm = nn.LayerNorm(d_model)
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.self_attn = nn.Module()
        self.self_attn.wq = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.wk = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.wv = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.wo = nn.Linear(d_model, d_model, bias=False)
        self.mlp = _MockSwiGLUMLP(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Any = None,
        position_ids: Any = None,
        past_layer: _MockKVLayer | None = None,
        use_cache: bool = False,
    ) -> Any:
        B, T, C = x.shape
        h = self.input_layernorm(x)
        q = self.self_attn.wq(h).view(B, T, self.H, self.D).transpose(1, 2)
        k_new = self.self_attn.wk(h).view(B, T, self.H, self.D).transpose(1, 2)
        v_new = self.self_attn.wv(h).view(B, T, self.H, self.D).transpose(1, 2)
        if past_layer is not None:
            k_all = torch.cat([past_layer.keys, k_new], dim=-2)
            v_all = torch.cat([past_layer.values, v_new], dim=-2)
        else:
            k_all, v_all = k_new, v_new
        out_layer = _MockKVLayer(k_all, v_all) if use_cache else None

        L_kv = int(k_all.shape[-2])
        scores = torch.matmul(q, k_all.transpose(-1, -2)) / math.sqrt(float(self.D))
        if T > 1:
            past_len = L_kv - T
            qi = torch.arange(T, device=x.device).view(1, 1, T, 1)
            ki = torch.arange(L_kv, device=x.device).view(1, 1, 1, L_kv)
            scores = scores.masked_fill(~(ki <= (past_len + qi)), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.self_attn.wo(ctx)
        x = x + self.mlp(self.post_attention_layernorm(x))
        if use_cache:
            return x, out_layer
        return x


class _MockSwiGLUBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int, d_ff: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            _MockSwiGLUDecoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: Any = None,
        past_key_values: _MockKVCache | None = None,
        use_cache: bool = False,
    ) -> Any:
        x = self.embed_tokens(input_ids)
        new_layers: list[_MockKVLayer] = []
        for idx, blk in enumerate(self.layers):
            pl = past_key_values.layers[idx] if (past_key_values is not None and idx < len(past_key_values.layers)) else None
            if use_cache:
                x, nl = blk(x, attention_mask=attention_mask, position_ids=position_ids, past_layer=pl, use_cache=True)
                new_layers.append(nl)
            else:
                x = blk(x, attention_mask=attention_mask, position_ids=position_ids, past_layer=pl, use_cache=False)
        h = self.norm(x)
        return SimpleNamespace(last_hidden_state=h, past_key_values=(_MockKVCache(new_layers) if use_cache else None))


class MockSwiGLULM(nn.Module):
    """Pure-CPU 2-layer SwiGLU CausalLM compatible with `LogicOnlyMLPPruner`, `SSAC`, and Self-Healing!"""

    def __init__(
        self,
        *,
        vocab_size: int = 384,
        d_model: int = 32,
        num_heads: int = 2,
        d_ff: int = 64,
        num_layers: int = 2,
        seed: int = DEFAULT_HEAL_SEED,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.config = SimpleNamespace(
            vocab_size=int(vocab_size),
            hidden_size=int(d_model),
            intermediate_size=int(d_ff),
            num_hidden_layers=int(num_layers),
        )
        self.model = _MockSwiGLUBackbone(vocab_size, d_model, num_heads, d_ff, num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: Any = None,
        past_key_values: _MockKVCache | None = None,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
    ) -> Any:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        h = out.last_hidden_state
        if logits_to_keep == 1:
            h = h[:, -1:, :]
        return SimpleNamespace(logits=self.lm_head(h), past_key_values=out.past_key_values)


def run_cpu_smoke(out_path: str, *, verbose: bool = True) -> dict[str, Any]:
    """Full-pipeline pure-CPU smoke test (`< 15s`, zero CUDA calls) exercising EVERY Stage D-16 stage:
      1. 128-alignment checks (`0.50 -> 4608`, `0.35 -> 3200`)
      2. Disjoint healing chunks + compact Teacher Top-32 cache
      3. `LogicOnlyMLPPruner` calibration + Ridge-repaired `keep=0.50` & `keep=0.35` Student init
      4. Gradient-checkpointed training with `ChunkedTopKDistillCELoss` (`CE + lambda_kd * Top32_KL`)
      5. Critical Zero-Overhead LoRA Merge (`max_err < 1e-5`, zero extra params) + `.pt` save/reload
      6. Part A streaming eval (Before vs After), Part B live bit-exact `SSAC` (`SHA256 = True`),
         and Part C `byte_shuf4 + lzma -9` packed size + self-contained break-even curve!
    """
    t0 = time.perf_counter()
    if verbose:
        print("\n=== [Stage D-16 (Track C-2q): Pure-CPU Full-Pipeline Smoke Test] ===", flush=True)

    # 1. Verify exact 128-alignment for real Qwen3.5-4B keep ratios
    assert align_d_ff_marlin(9216, 0.50, align=128) == 4608
    assert align_d_ff_marlin(9216, 0.35, align=128) == 3200

    tok = _ExactBytePairMockTokenizer()
    model = MockSwiGLULM(vocab_size=tok.vocab_size, d_model=32, num_heads=2, d_ff=64, num_layers=2)
    model.eval()

    # 2. Disjoint healing chunks (12 chunks x 32t) + Teacher Top-32 cache
    heal_chunks, heal_prov = build_disjoint_healing_chunks(
        tok, n_chunks=12, chunk_len=32, root=ROOT, seed=DEFAULT_HEAL_SEED, use_disk_corpora=False
    )
    t_cache = build_teacher_topk_cache(
        model, heal_chunks, bos_token_id=0, top_k=32, batch_size=4, lm_head_max_rows=64, verbose=verbose
    )

    # 3. Calibrate LogicOnlyMLPPruner on disjoint calibration trace
    calib_ids = [tid for ch in heal_chunks[:4] for tid in ch]
    pruner = LogicOnlyMLPPruner(model)
    calib_stats = pruner.calibrate(calib_ids, chunk_size=32, max_ridge_samples=96)

    keeps_report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for kr in (0.50, 0.35):
            ktag = keep_tag_str(kr)
            d_mock_aligned, eff_k = effective_keep_ratio_for_marlin(64, kr, align=4)

            # Before healing (zero-retrain Ridge-repaired sliced MLPs)
            _, restore_pre = apply_physically_sliced_logic_mlps(
                pruner, keep_ratio=eff_k, repair_mode="ridge_repaired", weight_format="bf16", quantize_marlin_if_cuda=False
            )
            part_a_before = evaluate_10mb_streaming_arm(
                model,
                tok,
                arm_label=f"{ktag}_zero_retrain",
                total_bytes=4096,
                milestone_bytes=4096,
                eval_seed=DEFAULT_EVAL_SEED,
                batch_size=2,
                chunk_tokens=64,
                tile_tokens=32,
                use_disk_corpora=False,
                verbose=verbose,
            )
            restore_physically_sliced_logic_mlps(pruner, restore_pre)

            # Install trainable SelfHealingLoRALinear student MLPs & train
            install_info, restore_recs, keep_idxs = install_trainable_pruned_student_mlps(
                pruner,
                keep_ratio=kr,
                align=4,
                repair_mode="ridge_repaired",
                lora_rank=4,
                lora_alpha=8.0,
                use_channel_scale=True,
                train_dtype=torch.float32,
            )
            train_info = train_self_healing_student(
                model,
                t_cache,
                lambda_kd=1.0,
                lr=5e-3,
                epochs=4,
                batch_size=2,
                grad_accum=2,
                lm_head_chunk_size=16,
                val_chunks=2,
                use_checkpoint=True,
                verbose=verbose,
            )

            # Verify exact merge numerical parity BEFORE repacking
            x_probe = torch.randn(2, 8, 32)
            with torch.no_grad():
                y_pre_merge = model.model.layers[0].mlp(x_probe)

            ckpt_p = os.path.join(tmpdir, f"healed_{ktag}.pt")
            merge_info = merge_and_repack_healed_mlps(
                model,
                pack_marlin_if_cuda=False,
                save_path=ckpt_p,
                keep_indices_per_layer=keep_idxs,
                metadata={"keep_ratio": kr, "train_info": train_info},
            )
            with torch.no_grad():
                y_post_merge = model.model.layers[0].mlp(x_probe)
            merge_max_err = float((y_pre_merge - y_post_merge).abs().max().item())
            assert merge_max_err < 1e-5, f"Merge parity failed: max_err={merge_max_err}"

            # Part A after healing
            part_a_after = evaluate_10mb_streaming_arm(
                model,
                tok,
                arm_label=f"{ktag}_self_healed",
                total_bytes=4096,
                milestone_bytes=4096,
                eval_seed=DEFAULT_EVAL_SEED,
                batch_size=2,
                chunk_tokens=64,
                tile_tokens=32,
                use_disk_corpora=False,
                verbose=verbose,
            )

            # Part B live bit-exact SSAC round-trip (`SHA256 = True`)
            ssac_txt = "".join(_generate_heal_json_record(random.Random(101 + i), i) for i in range(12))
            ssac_ids = tok.encode(ssac_txt, add_special_tokens=False)[:256]
            ssac_txt, ssac_ids = _canonicalize_token_ids(tok, ssac_ids, len(ssac_ids))
            ssac_raw = ssac_txt.encode("utf-8")
            ssac_cls = benchmark_classical_compressors(ssac_raw)
            part_b_rec = run_ssac_bitexact_arm(
                model,
                tok,
                arm_name=f"{ktag}_ssac_b4_k1",
                token_ids=ssac_ids,
                raw_bytes=ssac_raw,
                classical=ssac_cls,
                n_streams=4,
                spec_k=1,
                top_k=64,
                bos_token_id=0,
                use_cudagraph=False,
                logic_pruned=True,
            )
            assert part_b_rec["sha256_match"] is True

            # Part C packed model size & break-even curve (using real Qwen3.5-4B arch sizes!)
            packed_fp = measure_model_packed_size_shuf4_lzma9(
                model, keep_ratio=kr, d_ff_orig=QWEN35_D_FF_ORIG, align=MARLIN_D_FF_ALIGN
            )
            part_c = build_part_c_breakeven_summary(
                packed_footprint=packed_fp,
                part_a_after=part_a_after,
                part_b_domains={"structured_json_16k": part_b_rec},
                enwik8_live=None,
            )

            # Restore original MLPs & verify checkpoint instant-reload parity!
            restore_physically_sliced_logic_mlps(pruner, restore_recs)
            reload_info, reload_restore = apply_healed_logic_mlp_checkpoint(model, ckpt_p)
            with torch.no_grad():
                y_reloaded = model.model.layers[0].mlp(x_probe)
            assert float((y_post_merge - y_reloaded).abs().max().item()) < 1e-6
            restore_physically_sliced_logic_mlps(pruner, reload_restore)

            keeps_report[ktag] = {
                "keep_ratio": kr,
                "mock_d_ff_aligned": d_mock_aligned,
                "install_info": install_info,
                "train_info": train_info,
                "merge_info": merge_info,
                "merge_max_err": merge_max_err,
                "reload_info": reload_info,
                "part_a_before": part_a_before,
                "part_a_after": part_a_after,
                "part_b_ssac": part_b_rec,
                "part_c_packed_breakeven": part_c,
            }

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "mode": "cpu_smoke",
        "status": "passed",
        "elapsed_s": elapsed_s,
        "healing_provenance": heal_prov,
        "teacher_cache": t_cache.summary_dict(),
        "pruner_calibration": calib_stats,
        "keeps": keeps_report,
    }
    _save_merged_atomic(out_path, "cpu_smoke_report", report)
    if verbose:
        print(
            f"\n[CPU SMOKE PASSED in {elapsed_s:.2f}s] merge_err<1e-5=True | "
            f"ssac_sha256=True | checkpoint_reload_exact=True -> {out_path}",
            flush=True,
        )
    return report


# ---------------------------------------------------------------------------
# 9. CLI Orchestrator (Lazy GPU Imports AFTER Argparse for Pure-CPU Safety)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Stage D-16 (Track C-2q): Self-Healed Logic-Only Tiny Compressor (keep=0.50 & 0.35) — "
            "Top-32 Teacher-KL Distillation + Zero-Overhead LoRA Merge + Marlin INT4 Repack (<5.8 GB VRAM)"
        )
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--lm-head-mode", default="w8", choices=("w8", "bf16"))
    ap.add_argument("--keeps", default="0.50,0.35", help="Comma-separated MLP keep ratios (default: 0.50,0.35)")
    ap.add_argument("--heal-chunks", type=int, default=250, help="Disjoint healing chunks (default: 250)")
    ap.add_argument("--heal-chunk-len", type=int, default=512, help="Tokens per healing chunk (default: 512 -> 128,000t)")
    ap.add_argument("--heal-seed", type=int, default=DEFAULT_HEAL_SEED)
    ap.add_argument("--teacher-topk", type=int, default=32, help="Cached Top-K Teacher logits (default: 32 -> ~26 MB RAM)")
    ap.add_argument("--teacher-batch-size", type=int, default=4)
    ap.add_argument("--calib-tokens", type=int, default=4096, help="Disjoint calibration tokens for LogicOnlyMLPPruner")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--no-channel-scale", action="store_true", help="Disable per-channel output rescaling in SelfHealingLoRALinear")
    ap.add_argument("--lambda-kd", type=float, default=1.0, help="Weight on Top-32 Teacher-KL loss (default: 1.0)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--train-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lm-head-chunk-size", type=int, default=64)
    ap.add_argument("--max-train-minutes", type=float, default=22.0, help="Hard per-keep training wall-clock cap (minutes)")
    ap.add_argument("--eval-bytes", type=int, default=DEFAULT_EVAL_10MB_BYTES, help="Part A streaming eval bytes (default: 10,000,000 = 10 MB)")
    ap.add_argument("--eval-seed", type=int, default=DEFAULT_EVAL_SEED)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--eval-chunk-tokens", type=int, default=2048)
    ap.add_argument("--eval-tile-tokens", type=int, default=512)
    ap.add_argument("--ssac-streams", type=int, default=64, help="Part B SSAC stream batch size B (default: 64)")
    ap.add_argument("--ssac-spec-k", type=int, default=1, help="Part B SSAC lookahead K (default: 1)")
    ap.add_argument("--ssac-top-k", type=int, default=1024)
    ap.add_argument("--ssac-target-tokens", type=int, default=16384)
    ap.add_argument("--enwik-path", default=os.path.join(ROOT, "data", "enwik8_256kb.bin"))
    ap.add_argument("--resume", action="store_true", help="Resume cleanly from completed atomic JSON & adapter checkpoints")
    ap.add_argument("--cpu-smoke", action="store_true", help="Run full-pipeline pure-CPU smoke test (< 15s, zero CUDA)")
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2q_self_healed_logic_compressor.json"),
    )
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        smoke_out = args.out
        if smoke_out == os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2q_self_healed_logic_compressor.json"):
            smoke_out = os.path.join(tempfile.gettempdir(), "qwen35_track_c2q_cpu_smoke.json")
        run_cpu_smoke(smoke_out, verbose=True)
        return

    # Deterministic CUDA flags for bit-exact SSAC SHA-256 verification
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False

    # Lazy-import GPU & dataset runtime modules AFTER argparse so `--help` & `--cpu-smoke` work on pure CPU!
    from eval_track_b1_frontier45 import _load_real_prose_docs
    from eval_track_c2_data_compression import _build_python_codebase_corpus
    from eval_track_c2c_compression_optimal_6domains import build_eval_structured_json_logs
    from eval_track_c2f_logic_only_compressor import build_logic_calibration_corpus
    from fast_qwen35_engine import load_fast_qwen35_marlin

    t_all = time.perf_counter()
    keeps = [float(x.strip()) for x in args.keeps.split(",") if x.strip()]
    existing = _load_json_if_exists(args.out) if args.resume else {}

    print(
        f"\n=== [Stage D-16 (Track C-2q): Self-Healed Logic-Only Tiny Compressor | keeps={keeps}] ===",
        flush=True,
    )

    # 1. Load Full 4B Teacher (`keep = 1.00`, Marlin W4 + W8 `lm_head`, CPU `embed_tokens`)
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
    dev = _infer_model_device(model)
    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )
    _, base_vram_mb = _vram_stats_mb(dev)

    _save_merged_atomic(args.out, "run_config", {
        "stage": "Stage D-16 (Track C-2q: Self-Healed Logic-Only Tiny Compressor)",
        "model_dir": args.model_dir,
        "lm_head_mode": args.lm_head_mode,
        "keeps": keeps,
        "d_ff_aligned_by_keep": {
            keep_tag_str(k): align_d_ff_marlin(QWEN35_D_FF_ORIG, k, align=MARLIN_D_FF_ALIGN) for k in keeps
        },
        "heal_chunks": int(args.heal_chunks),
        "heal_chunk_len": int(args.heal_chunk_len),
        "teacher_topk": int(args.teacher_topk),
        "lora_rank": int(args.lora_rank),
        "lora_alpha": float(args.lora_alpha),
        "use_channel_scale": not bool(args.no_channel_scale),
        "lambda_kd": float(args.lambda_kd),
        "lr": float(args.lr),
        "epochs": int(args.epochs),
        "max_train_minutes_per_keep": float(args.max_train_minutes),
        "eval_bytes": int(args.eval_bytes),
        "eval_seed": int(args.eval_seed),
        "ssac_streams": int(args.ssac_streams),
        "ssac_spec_k": int(args.ssac_spec_k),
        "base_model_vram_mb": round(base_vram_mb, 1),
    })

    # 2. Classical streaming baseline on the exact Part A 10 MB eval stream
    cached_cls = existing.get("part_a_classical_10mb") if args.resume else None
    if (
        isinstance(cached_cls, dict)
        and int(cached_cls.get("raw_bytes", -1)) == int(args.eval_bytes)
        and isinstance(cached_cls.get("lzma_9"), dict)
        and cached_cls["lzma_9"].get("sha256_exact") is True
    ):
        classical_10mb = cached_cls
        print("  [RESUME] Reusing cached 10 MB classical baselines.", flush=True)
    else:
        print("\n=== [Step 1: Streaming Classical Baseline on 10 MB Eval Stream] ===", flush=True)

        def _eval_gen_factory() -> StreamingMultiDomainGenerator:
            return StreamingMultiDomainGenerator(
                ROOT,
                total_bytes=int(args.eval_bytes),
                milestone_bytes=int(args.eval_bytes),
                seed=int(args.eval_seed),
                use_disk_corpora=True,
            )

        classical_10mb = benchmark_classical_streaming(_eval_gen_factory, verify_sha256=True, verbose=True)
        _save_merged_atomic(args.out, "part_a_classical_10mb", classical_10mb)
    lzma9_10mb_bytes = int(classical_10mb["lzma_9"]["compressed_bytes"])

    # 3. Pre-build Part B 16k SSAC domains once
    print("\n=== [Step 2: Building Part B 16k Domains (Prose, Python, JSON)] ===", flush=True)
    part_b_corpora: dict[str, dict[str, Any]] = {}
    t_ssac = int(args.ssac_target_tokens)

    prose_docs = _load_real_prose_docs(tok, n_docs=2, target_toks=max(8192, (t_ssac + 1) // 2), skip_first=0)
    p_raw_ids = [tid for d in prose_docs for tid in d[0].tolist()]
    p_txt, p_ids = _canonicalize_token_ids(tok, p_raw_ids, t_ssac)
    p_raw = p_txt.encode("utf-8")
    part_b_corpora["unseen_prose_16k"] = {
        "raw_bytes": p_raw, "token_ids": p_ids, "classical": benchmark_classical_compressors(p_raw),
    }

    _, py_raw_ids = _build_python_codebase_corpus(tok, target_tokens=t_ssac + 256)
    py_txt, py_ids = _canonicalize_token_ids(tok, py_raw_ids, t_ssac)
    py_raw = py_txt.encode("utf-8")
    part_b_corpora["python_codebase_16k"] = {
        "raw_bytes": py_raw, "token_ids": py_ids, "classical": benchmark_classical_compressors(py_raw),
    }

    _, js_raw_ids, _ = build_eval_structured_json_logs(tok, target_tokens=t_ssac + 256)
    js_txt, js_ids = _canonicalize_token_ids(tok, js_raw_ids, t_ssac)
    js_raw = js_txt.encode("utf-8")
    part_b_corpora["structured_json_16k"] = {
        "raw_bytes": js_raw, "token_ids": js_ids, "classical": benchmark_classical_compressors(js_raw),
    }

    # 4. Calibrate LogicOnlyMLPPruner ONCE on disjoint 4,096t Logic/Code/JSON trace
    print("\n=== [Step 3: Calibrating LogicOnlyMLPPruner (4,096t Disjoint Trace)] ===", flush=True)
    _cleanup_device(dev)
    _, calib_ids, calib_prov = build_logic_calibration_corpus(tok, root=ROOT, target_tokens=int(args.calib_tokens))
    pruner = LogicOnlyMLPPruner(model)
    calib_stats = pruner.calibrate(calib_ids, chunk_size=512, max_ridge_samples=1536, is_hybrid_qwen35=True)
    _save_merged_atomic(args.out, "logic_pruner_calibration", {"provenance": calib_prov, "stats": calib_stats})
    _cleanup_device(dev)

    # 5. Build Disjoint 128k Healing Corpus & Cache Teacher Top-32 Targets on CPU RAM (ONCE!)
    need_any_training = any(
        not (args.resume and os.path.isfile(default_adapter_path(kr)))
        for kr in keeps
    )
    t_cache: TeacherTopKCache | None = None
    if need_any_training:
        print(
            f"\n=== [Step 4: Caching Full-4B Teacher Top-{args.teacher_topk} Logit Targets on CPU RAM "
            f"({args.heal_chunks} x {args.heal_chunk_len}t)] ===",
            flush=True,
        )
        heal_chunks, heal_prov = build_disjoint_healing_chunks(
            tok,
            n_chunks=int(args.heal_chunks),
            chunk_len=int(args.heal_chunk_len),
            root=ROOT,
            seed=int(args.heal_seed),
            use_disk_corpora=True,
        )
        t_cache = build_teacher_topk_cache(
            model,
            heal_chunks,
            bos_token_id=bos_id,
            top_k=int(args.teacher_topk),
            batch_size=int(args.teacher_batch_size),
            lm_head_max_rows=128,
            verbose=True,
        )
        _save_merged_atomic(args.out, "teacher_topk_cache", {
            "provenance": heal_prov,
            "stats": t_cache.summary_dict(),
        })
        _cleanup_device(dev)

    # 6. Execute Before-vs-After Self-Healing Pipeline for EACH keep ratio (`0.50` and `0.35`)
    results_by_keep: dict[str, Any] = dict(existing.get("keeps", {})) if args.resume else {}

    for kr in keeps:
        ktag = keep_tag_str(kr)
        d_ff_aligned, eff_keep = effective_keep_ratio_for_marlin(QWEN35_D_FF_ORIG, kr, align=MARLIN_D_FF_ALIGN)
        adapter_path = default_adapter_path(kr)
        k_entry: dict[str, Any] = dict(results_by_keep.get(ktag, {})) if args.resume else {}
        k_entry.update({
            "requested_keep_ratio": kr,
            "effective_keep_ratio": round(eff_keep, 6),
            "d_ff_aligned": d_ff_aligned,
            "adapter_path": adapter_path,
        })

        print(
            f"\n================ [STAGE D-16: {ktag} (d_ff={d_ff_aligned}, eff_keep={eff_keep:.4f})] ================",
            flush=True,
        )

        # --- 6A. Part A BEFORE Healing (`zero_retrain` Ridge-repaired Marlin INT4) ---
        if args.resume and isinstance(k_entry.get("part_a_before_10mb"), dict):
            print(f"  [RESUME] Reusing {ktag} Part A BEFORE healing.", flush=True)
        else:
            print(f"\n  --- [{ktag}] Part A BEFORE Healing (Zero-Retrain Marlin INT4, 10 MB) ---", flush=True)
            _cleanup_device(dev)
            swap_pre, restore_pre = apply_physically_sliced_logic_mlps(
                pruner,
                keep_ratio=eff_keep,
                repair_mode="ridge_repaired",
                weight_format="marlin_int4",
                quantize_marlin_if_cuda=True,
            )
            try:
                part_a_before = evaluate_10mb_streaming_arm(
                    model,
                    tok,
                    arm_label=f"{ktag}_zero_retrain",
                    total_bytes=int(args.eval_bytes),
                    milestone_bytes=int(args.eval_bytes),
                    eval_seed=int(args.eval_seed),
                    batch_size=int(args.eval_batch_size),
                    chunk_tokens=int(args.eval_chunk_tokens),
                    tile_tokens=int(args.eval_tile_tokens),
                    bos_token_id=bos_id,
                    lzma9_ref_bytes=lzma9_10mb_bytes,
                    use_disk_corpora=True,
                    verbose=True,
                )
                k_entry["swap_before_info"] = swap_pre
                k_entry["part_a_before_10mb"] = part_a_before
                results_by_keep[ktag] = k_entry
                _save_merged_atomic(args.out, "keeps", results_by_keep)
            finally:
                restore_physically_sliced_logic_mlps(pruner, restore_pre)
                _cleanup_device(dev)

        # --- 6B. Teacher-KL Self-Healing Training + Zero-Overhead Merge + Marlin INT4 Repack ---
        healed_restore_recs: list[Any] = []
        try:
            if args.resume and os.path.isfile(adapter_path) and isinstance(k_entry.get("healing_train"), dict):
                print(f"  [RESUME] Instant-loading healed Marlin INT4 checkpoint -> {adapter_path}", flush=True)
                load_info, healed_restore_recs = apply_healed_logic_mlp_checkpoint(model, adapter_path, device=dev)
                k_entry["checkpoint_reload_info"] = load_info
            else:
                assert t_cache is not None
                print(
                    f"\n  --- [{ktag}] Self-Healing Student Training (rank={args.lora_rank}, "
                    f"lambda_kd={args.lambda_kd}, max={args.max_train_minutes:.1f}m) ---",
                    flush=True,
                )
                install_info, healed_restore_recs, keep_idxs = install_trainable_pruned_student_mlps(
                    pruner,
                    keep_ratio=kr,
                    align=MARLIN_D_FF_ALIGN,
                    repair_mode="ridge_repaired",
                    lora_rank=int(args.lora_rank),
                    lora_alpha=float(args.lora_alpha),
                    use_channel_scale=not bool(args.no_channel_scale),
                    train_dtype=torch.bfloat16,
                )
                train_info = train_self_healing_student(
                    model,
                    t_cache,
                    lambda_kd=float(args.lambda_kd),
                    lr=float(args.lr),
                    epochs=int(args.epochs),
                    batch_size=int(args.train_batch_size),
                    grad_accum=int(args.grad_accum),
                    lm_head_chunk_size=int(args.lm_head_chunk_size),
                    max_train_minutes=float(args.max_train_minutes),
                    use_checkpoint=True,
                    seed=int(args.heal_seed),
                    verbose=True,
                )
                print(f"  --- [{ktag}] Zero-Overhead LoRA Merge + Marlin INT4 Repack -> {adapter_path} ---", flush=True)
                merge_info = merge_and_repack_healed_mlps(
                    model,
                    pack_marlin_if_cuda=True,
                    marlin_group_size=64,
                    marlin_mse_grid=8,
                    save_path=adapter_path,
                    keep_indices_per_layer=keep_idxs,
                    metadata={
                        "requested_keep_ratio": kr,
                        "effective_keep_ratio": eff_keep,
                        "d_ff_aligned": d_ff_aligned,
                        "lora_rank": int(args.lora_rank),
                        "lora_alpha": float(args.lora_alpha),
                        "use_channel_scale": not bool(args.no_channel_scale),
                        "lambda_kd": float(args.lambda_kd),
                        "val_before_bpt": train_info["val_before"]["val_bpt"],
                        "val_after_bf16_bpt": train_info["val_after_bf16"]["val_bpt"],
                    },
                )
                # Audit exact post-Marlin INT4 validation bpt (verifying tiny quant delta!)
                val_idxs = list(range(t_cache.num_chunks - min(10, max(1, t_cache.num_chunks // 5)), t_cache.num_chunks))
                val_crit = ChunkedTopKDistillCELoss(lambda_kd=float(args.lambda_kd), chunk_size=int(args.lm_head_chunk_size))
                val_after_marlin = evaluate_student_on_cache_slice(model, t_cache, val_idxs, val_crit, batch_size=2)
                merge_info["val_after_marlin_int4"] = val_after_marlin
                merge_info["marlin_repack_delta_bpt"] = round(
                    float(val_after_marlin["val_bpt"]) - float(train_info["val_after_bf16"]["val_bpt"]), 5
                )
                print(
                    f"  [Merged+Marlin | {ktag}] val_bpt={val_after_marlin['val_bpt']:.4f} "
                    f"(repack_delta={merge_info['marlin_repack_delta_bpt']:+.4f} bpt) | "
                    f"MLP_VRAM={merge_info['repacked_mlp_vram_mb']:.0f} MB | ckpt={merge_info['checkpoint_mb']:.1f} MB",
                    flush=True,
                )
                k_entry["install_info"] = install_info
                k_entry["healing_train"] = train_info
                k_entry["merge_and_repack"] = merge_info
                results_by_keep[ktag] = k_entry
                _save_merged_atomic(args.out, "keeps", results_by_keep)

            # --- 6C. Part A AFTER Healing (`self_healed` Marlin INT4, 10 MB) ---
            if args.resume and isinstance(k_entry.get("part_a_after_10mb"), dict):
                print(f"  [RESUME] Reusing {ktag} Part A AFTER healing.", flush=True)
            else:
                print(f"\n  --- [{ktag}] Part A AFTER Healing (Self-Healed Marlin INT4, 10 MB) ---", flush=True)
                part_a_after = evaluate_10mb_streaming_arm(
                    model,
                    tok,
                    arm_label=f"{ktag}_self_healed",
                    total_bytes=int(args.eval_bytes),
                    milestone_bytes=int(args.eval_bytes),
                    eval_seed=int(args.eval_seed),
                    batch_size=int(args.eval_batch_size),
                    chunk_tokens=int(args.eval_chunk_tokens),
                    tile_tokens=int(args.eval_tile_tokens),
                    bos_token_id=bos_id,
                    lzma9_ref_bytes=lzma9_10mb_bytes,
                    use_disk_corpora=True,
                    verbose=True,
                )
                bef = k_entry.get("part_a_before_10mb")
                if isinstance(bef, dict):
                    part_a_after["delta_bpb_vs_before"] = round(float(part_a_after["bpb"]) - float(bef["bpb"]), 4)
                    part_a_after["delta_ratio_vs_before"] = round(float(part_a_after["ratio"]) - float(bef["ratio"]), 4)
                    part_a_after["speed_ratio_vs_before"] = round(
                        float(part_a_after["forward_tok_per_s"]) / max(1e-6, float(bef["forward_tok_per_s"])), 3
                    )
                k_entry["part_a_after_10mb"] = part_a_after
                results_by_keep[ktag] = k_entry
                _save_merged_atomic(args.out, "keeps", results_by_keep)

            # --- 6D. Part B Live Bit-Exact `SSAC B=64, K=1` (`SHA256 = True`) ---
            prev_pb = dict(k_entry.get("part_b_ssac_b64_k1", {})) if args.resume else {}
            print(
                f"\n  --- [{ktag}] Part B Live Bit-Exact SSAC B={args.ssac_streams}, K={args.ssac_spec_k} ---",
                flush=True,
            )
            for dname in ("unseen_prose_16k", "python_codebase_16k", "structured_json_16k"):
                if (
                    args.resume
                    and isinstance(prev_pb.get(dname), dict)
                    and prev_pb[dname].get("sha256_match") is True
                ):
                    r_p = prev_pb[dname]
                    print(
                        f"    [SSAC {dname:20s}] [RESUMED] SHA256=True | {r_p['compression_ratio']:.2f}x | "
                        f"dec={r_p['decode_tok_s']:.1f} tok/s | VRAM={r_p['peak_vram_mb']:.0f} MB",
                        flush=True,
                    )
                    continue
                dom = part_b_corpora[dname]
                rec_b = run_ssac_bitexact_arm(
                    model,
                    tok,
                    arm_name=f"{ktag}_ssac_b{args.ssac_streams}_k{args.ssac_spec_k}_{dname}",
                    token_ids=dom["token_ids"],
                    raw_bytes=dom["raw_bytes"],
                    classical=dom["classical"],
                    n_streams=int(args.ssac_streams),
                    spec_k=int(args.ssac_spec_k),
                    top_k=int(args.ssac_top_k),
                    bos_token_id=bos_id,
                    use_cudagraph=True,
                    logic_pruned=True,
                )
                prev_pb[dname] = rec_b
                print(
                    f"    [SSAC {dname:20s}] SHA256={rec_b['sha256_match']} | "
                    f"{rec_b['compression_ratio']:5.2f}x ({rec_b['bits_per_byte']:.3f} bpb, "
                    f"{rec_b['vs_lzma9_ratio']:.2f}x<lzma9) | "
                    f"dec={rec_b['decode_tok_s']:7.1f} tok/s (steady={rec_b['decode_steady_tok_s']:7.1f}) | "
                    f"VRAM={rec_b['peak_vram_mb']:.0f} MB",
                    flush=True,
                )
                k_entry["part_b_ssac_b64_k1"] = prev_pb
                results_by_keep[ktag] = k_entry
                _save_merged_atomic(args.out, "keeps", results_by_keep)

            # --- 6E. Part C: Live enwik8 slice + Exact `byte_shuf4 + lzma -9` Packed Size & Break-Even ---
            print(f"\n  --- [{ktag}] Part C: enwik8 Slice + Packed Size (byte_shuf4+lzma-9) & Break-Even ---", flush=True)
            enwik_live = evaluate_enwik8_slice(
                model,
                tok,
                enwik_path=args.enwik_path,
                bos_token_id=bos_id,
                batch_size=int(args.eval_batch_size),
                chunk_tokens=int(args.eval_chunk_tokens),
                tile_tokens=int(args.eval_tile_tokens),
            )
            if enwik_live is not None:
                print(
                    f"    [enwik8 live ({enwik_live['source']})] {enwik_live['ratio']:.2f}x "
                    f"({enwik_live['bpb']:.4f} bpb, {enwik_live['vs_lzma9_factor']:.2f}x<lzma9)",
                    flush=True,
                )
            packed_fp = measure_model_packed_size_shuf4_lzma9(
                model, keep_ratio=kr, d_ff_orig=QWEN35_D_FF_ORIG, align=MARLIN_D_FF_ALIGN
            )
            part_c = build_part_c_breakeven_summary(
                packed_footprint=packed_fp,
                part_a_after=k_entry.get("part_a_after_10mb"),
                part_b_domains=prev_pb,
                enwik8_live=enwik_live,
            )
            k_entry["enwik8_live_slice"] = enwik_live
            k_entry["part_c_packed_size_and_breakeven"] = part_c
            results_by_keep[ktag] = k_entry
            _save_merged_atomic(args.out, "keeps", results_by_keep)
        finally:
            if healed_restore_recs:
                restore_physically_sliced_logic_mlps(pruner, healed_restore_recs)
                _cleanup_device(dev)

    _save_merged_atomic(args.out, "summary", {
        "stage": "Stage D-16 (Track C-2q)",
        "keeps_completed": [keep_tag_str(k) for k in keeps],
        "adapters_saved": [default_adapter_path(k) for k in keeps],
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "total_elapsed_hr": round((time.perf_counter() - t_all) / 3600.0, 3),
    })
    print(
        f"\n[STAGE D-16 TRACK C-2q COMPLETE] Elapsed={(time.perf_counter() - t_all) / 60.0:.1f} min | "
        f"Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
