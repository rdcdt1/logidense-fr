"""Stage D-15 (`Track C-2p`): True `100 MB` (`100,000,000 B`, `~38M–40M` Tokens) & `1 GB`
Batched Streaming Compression Roofline, Zero-Drift Audit & Live Bit-Exact `SHA-256` Verification
(`eval_track_c2p_100mb_1gb_scaling.py`).

Measures true multi-hundred-megabyte (`100 MB` default; scales to `1 GB` via `--total-bytes
1000000000` with zero code change and strict `O(milestone_bytes)` host RAM!) batched neural
lossless compression on a single 8 GB RTX 4070 (`< 5.0 GB` peak VRAM, zero WDDM thrashing!):

  1. **Deterministic Non-Repeating 5-Domain Streaming Generator (`StreamingMultiDomainGenerator`):**
     Generates exact `total_bytes` (`100,000,000 B` default) in `milestone_bytes` (`10,000,000 B`)
     chunks with strict UTF-8 cleanliness on every boundary, balanced 5-domain composition in EVERY
     milestone (for apples-to-apples zero-drift auditing!), and ZERO verbatim repetition across
     `100 MB`–`1 GB`:
       - `10%` Wikipedia/Science/Encyclopedic Prose (`enwik8_1mb.bin` once + real physics/MMLU/SciQ +
         rich non-repeating technical prose continuation)
       - `50%` Real Unique Math/Code/Science Corpus (`authentic_mix.jsonl`, `codeforces_hard.jsonl`,
         `authentic_code.jsonl`, `authentic_math.jsonl`, `v6_stdin_algo_tasks.jsonl`,
         `teacher_mode1_v2_merged.jsonl`, `rlvr_v5_mega_tasks.jsonl` — `> 300 MB` real unique data!)
       - `15%` Unique Repository `.py`/`.md` + Algorithmic Code (`code_reveng_mod_tasks.jsonl`,
         `v5_code_algo_tasks.jsonl`, `coding_ood_mix.jsonl`)
       - `15%` Monotonic Multi-Service JSONL Distributed Telemetry Logs (unique `seq`/`trace`/`ts`)
       - `10%` Monotonic AR(1) Time-Series Observability CSV Metrics (24 nodes, non-repeating dates)

  2. **True Streaming Classical Baselines (`StreamingClassicalBenchmark`, `< 150 MB` RAM):**
     - Continuous 64 MiB-dict `lzma -9` (`lzma.LZMACompressor`) + streaming `LZMADecompressor`
       `SHA-256 == EXACT` verification + per-milestone marginal `lzma -9` anchors.
     - Continuous `gzip -9` (`zlib.compressobj(level=9, wbits=16+MAX_WBITS)`) + streaming
       `SHA-256 == EXACT` verification.
     - Optional continuous `zstd -19` when `zstandard` is installed (graceful fallback otherwise).

  3. **Batched Tiled-Prefill GPU Roofline (`full_4b` & `logic_050`, `< 5.0 GB` Peak VRAM):**
     - Analytical VRAM budget estimator (`estimate_vram_budget_mb`) + 30-second startup micro-sweep
       (`B=8×512`, `B=8×2048`, `B=4×4096`, OOM-guarded `B=8×4096`) verifying `< 5.0 GB` peak VRAM.
     - Processes `B = 8` concurrent `chunk_tokens = 2048` (or `4096`) streams stepped in
       `tile_tokens = 512` prefill tiles with row-capped sliced `lm_head` (`<= 122 MB` logits),
       measuring BOTH `forward_tok_per_s` (pure GPU batched prefill + exact FP32 log-softmax NLL)
       AND `e2e_tok_per_s` (generation + tokenization + BPE check + NLL + checkpointing).
     - Compares `full_4b` (Full `Qwen3.5-4B` W4/W8) and `logic_050` (Logic-Only `keep=0.50`
       Ridge-repaired physically sliced MLPs via `LogicOnlyMLPPruner`).

  4. **Live Bit-Exact `ArithmeticCodec` `SHA-256` Checkpoint Verification (`MB_1`, `MB_50`, `MB_100`):**
     - Runs true end-to-end encode + decode via `TurboBatchedQwen35Codec` (`compress_tokens_turbo` /
       `decompress_tokens_turbo`, `top_k=0` exact Full-V `2^28` Range Coding) on `4 KB` / `16 KB`
       payloads drawn from `MB_1`, `MB_50`, and `MB_100`, asserting cryptographic `SHA-256 == EXACT`
       AND `|ac_payload_bpb - shannon_bpb| < 0.005 bpb`!

  5. **Resume-Safe Atomic JSON Checkpointing Every `10 MB` + Exact `1 GB` & Break-Even Projection:**
     - Atomic `tmp` + `fsync` + `os.replace` checkpoint after every milestone (`MB_10 .. MB_100`),
       including compact generator cursor state so `--resume` is byte-for-byte identical.
     - Full `--cpu-smoke` mode exercising the entire pipeline on CPU in `< 15s` with zero CUDA calls.

Usage:
  # Pure-CPU end-to-end smoke test (< 15s, zero CUDA):
  CUDA_VISIBLE_DEVICES=-1 python eval_track_c2p_100mb_1gb_scaling.py --cpu-smoke

  # Full 100 MB GPU benchmark (both full_4b and logic_050, resume-safe):
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_c2p_100mb_1gb_scaling.py \\
      --total-bytes 100000000 --milestone-bytes 10000000 \\
      --arms full_4b,logic_050 --batch-size 8 --chunk-tokens 2048 --tile-tokens 512 \\
      --resume --out results/intelligence/qwen35_track_c2p_100mb_1gb_scaling.json

  # Scale cleanly to 1 GB with zero code change:
  HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python -u eval_track_c2p_100mb_1gb_scaling.py \\
      --total-bytes 1000000000 --milestone-bytes 10000000 --arms logic_050 --resume
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import lzma
import math
import os
import random
import statistics
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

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
    LZMA9_DICT_BYTES,
    _LZMA9_FILTERS,
    _load_json_if_exists,
    _ols_slope,
    _save_merged_atomic,
    _trim_exact_utf8_bytes,
    _vram_stats_mb,
)
from qwen35_logic_only_pruner import (  # noqa: E402
    QWEN35_4B_ARCH,
    compute_breakeven_metrics,
    compute_pruned_qwen35_footprint,
)
from qwen35_o1_neural_compressor import (  # noqa: E402
    DEFAULT_FREQ_BITS,
    DEFAULT_TOTAL_FREQ,
    _infer_model_device,
)
from qwen35_turbo_codec import (  # noqa: E402
    TurboCodecConfig,
    compress_tokens_turbo,
    decompress_tokens_turbo,
)

try:
    import zstandard as _zstd  # type: ignore
except Exception:
    _zstd = None


# ---------------------------------------------------------------------------
# Constants, Domain Shares & Arm Registry
# ---------------------------------------------------------------------------

DEFAULT_TOTAL_BYTES: int = 100_000_000
DEFAULT_MILESTONE_BYTES: int = 10_000_000
VRAM_SAFE_LIMIT_MB: float = 5000.0
VRAM_TARGET_MB: float = 4800.0

# Exact 5-domain composition shares replicated inside EVERY milestone (10+50+15+15+10 = 100%)
DOMAIN_SHARES: tuple[tuple[str, float], ...] = (
    ("prose_wiki_science", 0.10),
    ("math_code_science_corpus", 0.50),
    ("repo_and_algo_code", 0.15),
    ("multi_service_json_telemetry", 0.15),
    ("observability_csv_metrics", 0.10),
)

SUPPORTED_ARM_NAMES: tuple[str, ...] = (
    "full_4b",
    "full_4b_b8_chunk2k",
    "full_4b_b8_chunk4k",
    "full_4b_b4_chunk4k",
    "logic_050",
    "logic_050_b8_chunk2k",
    "logic_025",
    "logic_025_b8_chunk2k",
)


@dataclass(frozen=True)
class ArmSpec:
    name: str
    canonical_key: str
    keep_ratio: float
    batch_size: int
    chunk_tokens: int
    tile_tokens: int
    logic_weight_format: str = "auto"


def resolve_arm_spec(
    arm_name: str,
    *,
    default_batch_size: int = 8,
    default_chunk_tokens: int = 2048,
    default_tile_tokens: int = 512,
    logic_weight_format: str = "auto",
) -> ArmSpec:
    """Resolve CLI arm name (short or descriptive alias) to an `ArmSpec`."""
    key = arm_name.strip().lower()
    if key == "full_4b":
        return ArmSpec(
            name=f"full_4b_b{default_batch_size}_chunk{default_chunk_tokens}",
            canonical_key="full_4b",
            keep_ratio=1.0,
            batch_size=int(default_batch_size),
            chunk_tokens=int(default_chunk_tokens),
            tile_tokens=int(default_tile_tokens),
            logic_weight_format="marlin_int4",
        )
    if key == "full_4b_b8_chunk2k":
        return ArmSpec(
            name="full_4b_b8_chunk2k",
            canonical_key="full_4b_b8_chunk2k",
            keep_ratio=1.0,
            batch_size=8,
            chunk_tokens=2048,
            tile_tokens=int(default_tile_tokens),
            logic_weight_format="marlin_int4",
        )
    if key == "full_4b_b8_chunk4k":
        return ArmSpec(
            name="full_4b_b8_chunk4k",
            canonical_key="full_4b_b8_chunk4k",
            keep_ratio=1.0,
            batch_size=8,
            chunk_tokens=4096,
            tile_tokens=int(default_tile_tokens),
            logic_weight_format="marlin_int4",
        )
    if key == "full_4b_b4_chunk4k":
        return ArmSpec(
            name="full_4b_b4_chunk4k",
            canonical_key="full_4b_b4_chunk4k",
            keep_ratio=1.0,
            batch_size=4,
            chunk_tokens=4096,
            tile_tokens=int(default_tile_tokens),
            logic_weight_format="marlin_int4",
        )
    if key in ("logic_050", "logic_050_b8_chunk2k"):
        bs = 8 if key == "logic_050_b8_chunk2k" else int(default_batch_size)
        ct = 2048 if key == "logic_050_b8_chunk2k" else int(default_chunk_tokens)
        return ArmSpec(
            name=f"logic_050_b{bs}_chunk{ct}",
            canonical_key=key,
            keep_ratio=0.50,
            batch_size=bs,
            chunk_tokens=ct,
            tile_tokens=int(default_tile_tokens),
            logic_weight_format=logic_weight_format,
        )
    if key in ("logic_025", "logic_025_b8_chunk2k"):
        bs = 8 if key == "logic_025_b8_chunk2k" else int(default_batch_size)
        ct = 2048 if key == "logic_025_b8_chunk2k" else int(default_chunk_tokens)
        return ArmSpec(
            name=f"logic_025_b{bs}_chunk{ct}",
            canonical_key=key,
            keep_ratio=0.25,
            batch_size=bs,
            chunk_tokens=ct,
            tile_tokens=int(default_tile_tokens),
            logic_weight_format=logic_weight_format,
        )
    raise ValueError(f"Unsupported arm {arm_name!r}; expected subset of {list(SUPPORTED_ARM_NAMES)}")


def milestone_key_for(cumulative_bytes: int) -> str:
    """Format human-readable milestone key (`MB_10`, `MB_100`, `MB_1000`, or `KB_20` for small tests)."""
    cb = int(cumulative_bytes)
    if cb >= 1_000_000 and cb % 1_000_000 == 0:
        return f"MB_{cb // 1_000_000}"
    if cb >= 1_000 and cb % 1_000 == 0:
        return f"KB_{cb // 1_000}"
    return f"B_{cb}"


def _cleanup_device(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg)


# ---------------------------------------------------------------------------
# 1. Analytical Peak VRAM Budget Estimator (< 5.0 GB Guard on 8 GB RTX 4070)
# ---------------------------------------------------------------------------


def estimate_vram_budget_mb(
    *,
    batch_size: int = 8,
    chunk_tokens: int = 2048,
    tile_tokens: int = 512,
    keep_ratio: float = 1.0,
    mlp_weight_format: str = "auto",
    lm_head_mode: str = "w8",
    lm_head_max_rows: int = 128,
    gdn_state_fp32: bool = True,
    cuda_context_mb: float = 220.0,
    arch: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Analytically estimate peak GPU VRAM (MiB) for batched tiled prefill on `Qwen3.5-4B`.

    Accounts for:
      - Static weights (`logic_backbone_int4` + `mlp` [Marlin INT4 or BF16] + `lm_head` W8/BF16,
        with `cpu_embed_tokens=True` so embeddings consume 0 VRAM)
      - Full-Attention KV cache (`8` layers × `4` KV heads × `256` head_dim × `2` [K+V] × `2 B` BF16)
        when `chunk_tokens > tile_tokens` (`use_cache=True`), or `0` when single-tile (`use_cache=False`)
      - GDN recurrent + conv1d states across `24` linear-attention layers when `use_cache=True`
      - Row-capped sliced `lm_head` FP32 logits (`<= lm_head_max_rows × V × 4 B`)
      - Peak tile activations (`[B, tile_tokens, H]` + SwiGLU `[B, tile_tokens, d_ff_kept]`)
    """
    a = dict(QWEN35_4B_ARCH)
    if arch:
        a.update({k: int(v) for k, v in arch.items()})

    B = max(1, int(batch_size))
    C = max(1, int(chunk_tokens))
    T = max(1, min(C, int(tile_tokens)))
    use_cache = C > T
    MIB = float(1024 ** 2)

    fp = compute_pruned_qwen35_footprint(keep_ratio, arch=a)
    ds = fp["disk_size"]
    d_ff_kept = int(fp["d_ff_kept"])
    H = int(a["hidden_size"])
    V = int(a["vocab_size"])
    L = int(a["num_hidden_layers"])

    fmt = str(mlp_weight_format).strip().lower()
    if fmt == "auto":
        if keep_ratio >= 0.999:
            resolved_mlp_fmt = "marlin_int4"
        elif keep_ratio <= 0.50 + 1e-6:
            resolved_mlp_fmt = "bf16"
        else:
            resolved_mlp_fmt = "marlin_int4"
    else:
        resolved_mlp_fmt = fmt

    if resolved_mlp_fmt == "bf16":
        mlp_vram_bytes = float(L * 3 * H * d_ff_kept * 2)
    else:
        mlp_vram_bytes = float(ds["mlp_int4_mb"]) * MIB

    logic_backbone_bytes = float(ds["logic_backbone_int4_mb"]) * MIB
    if lm_head_mode == "w8":
        lm_head_bytes = float(ds["tied_embed_w8_mb"]) * MIB
    elif lm_head_mode == "w4":
        lm_head_bytes = float(ds["tied_embed_w4_mb"]) * MIB
    else:
        lm_head_bytes = float(ds["tied_embed_bf16_mb"]) * MIB

    weights_mb = (logic_backbone_bytes + mlp_vram_bytes + lm_head_bytes) / MIB

    # Full-attention KV cache: 8 layers * 2 (K+V) * B * 4 kv_heads * C * 256 * 2 B (BF16)
    if use_cache:
        kv_bytes = float(
            a["num_full_attn_layers"] * 2 * B * a["num_key_value_heads"] * C * a["head_dim"] * 2
        )
        # GDN recurrent state: 24 layers * B * 32 v_heads * 128 k_dim * 128 v_dim * (4 or 2 B)
        # + conv1d state: 24 layers * B * (2*16*128 + 32*128) * 4 * 2 B
        rec_elem_bytes = 4 if gdn_state_fp32 else 2
        gdn_rec_bytes = float(
            a["num_gdn_layers"]
            * B
            * a["linear_num_value_heads"]
            * a["linear_key_head_dim"]
            * a["linear_value_head_dim"]
            * rec_elem_bytes
        )
        conv_dim = (
            2 * a["linear_num_key_heads"] * a["linear_key_head_dim"]
            + a["linear_num_value_heads"] * a["linear_value_head_dim"]
        )
        gdn_conv_bytes = float(a["num_gdn_layers"] * B * conv_dim * a["linear_conv_kernel_dim"] * 2)
        gdn_bytes = gdn_rec_bytes + gdn_conv_bytes
    else:
        kv_bytes = 0.0
        gdn_bytes = 0.0

    kv_mb = kv_bytes / MIB
    gdn_mb = gdn_bytes / MIB

    # Row-capped lm_head logits slice
    lm_slice_tokens = max(1, min(T, int(lm_head_max_rows) // B))
    actual_rows = B * lm_slice_tokens
    # BF16 lm_head output (2B) + FP32 cast for exact logsumexp (4B)
    logits_mb = float(actual_rows * V * 6) / MIB

    # Backbone tile activations: hidden [B, T, H] + SwiGLU gate/up/act [B, T, d_ff_kept] * 3 in BF16
    act_bytes = float(B * T * (6 * H + 3 * d_ff_kept) * 2)
    activations_mb = act_bytes / MIB

    total_est_mb = weights_mb + kv_mb + gdn_mb + logits_mb + activations_mb + float(cuda_context_mb)

    return {
        "batch_size": B,
        "chunk_tokens": C,
        "tile_tokens": T,
        "tokens_per_forward": B * T,
        "use_cache": bool(use_cache),
        "keep_ratio": round(float(keep_ratio), 4),
        "d_ff_kept": d_ff_kept,
        "resolved_mlp_format": resolved_mlp_fmt,
        "lm_head_mode": lm_head_mode,
        "recommended_lm_head_slice": lm_slice_tokens,
        "lm_head_slice_rows": actual_rows,
        "weights_mb": round(weights_mb, 2),
        "kv_cache_mb": round(kv_mb, 2),
        "gdn_state_mb": round(gdn_mb, 2),
        "logits_slice_mb": round(logits_mb, 2),
        "activations_mb": round(activations_mb, 2),
        "cuda_context_mb": round(float(cuda_context_mb), 2),
        "estimated_peak_vram_mb": round(total_est_mb, 2),
        "estimated_peak_vram_gb": round(total_est_mb / 1024.0, 3),
        "fits_under_5gb": bool(total_est_mb < VRAM_SAFE_LIMIT_MB),
        "fits_under_4800mb": bool(total_est_mb < VRAM_TARGET_MB),
        "footprint_disk_size": ds,
    }


def choose_safe_logic_weight_format(
    *,
    requested_format: str,
    keep_ratio: float,
    batch_size: int,
    chunk_tokens: int,
    tile_tokens: int,
    lm_head_max_rows: int = 128,
) -> tuple[str, dict[str, Any]]:
    """Select `bf16` vs `marlin_int4` for Logic-Only MLPs while enforcing `< 4.85 GB` VRAM."""
    req = str(requested_format).strip().lower()
    if req in ("bf16", "marlin_int4"):
        est = estimate_vram_budget_mb(
            batch_size=batch_size,
            chunk_tokens=chunk_tokens,
            tile_tokens=tile_tokens,
            keep_ratio=keep_ratio,
            mlp_weight_format=req,
            lm_head_max_rows=lm_head_max_rows,
        )
        return req, est
    # Auto: prefer fast TensorCore BF16 if peak VRAM stays strictly < 4,850 MB, else Marlin INT4!
    est_bf16 = estimate_vram_budget_mb(
        batch_size=batch_size,
        chunk_tokens=chunk_tokens,
        tile_tokens=tile_tokens,
        keep_ratio=keep_ratio,
        mlp_weight_format="bf16",
        lm_head_max_rows=lm_head_max_rows,
    )
    if est_bf16["estimated_peak_vram_mb"] < 4850.0:
        return "bf16", est_bf16
    est_m4 = estimate_vram_budget_mb(
        batch_size=batch_size,
        chunk_tokens=chunk_tokens,
        tile_tokens=tile_tokens,
        keep_ratio=keep_ratio,
        mlp_weight_format="marlin_int4",
        lm_head_max_rows=lm_head_max_rows,
    )
    return "marlin_int4", est_m4


# ---------------------------------------------------------------------------
# 2. Deterministic Non-Repeating 5-Domain Streaming Generator (O(1) Host RAM)
# ---------------------------------------------------------------------------


def _extract_text_from_json_record(obj: dict[str, Any], source_tag: str) -> str:
    """Extract rich human-readable text from any repository JSONL/JSON benchmark record."""
    rec_id = str(obj.get("id", obj.get("question_id", "")))
    cat = str(obj.get("category", obj.get("family", obj.get("subfamily", source_tag))))

    # Format A: chat `messages` (authentic_mix, authentic_code, authentic_math, teacher_mode1_v2_merged)
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        chunks = [
            str(m.get("content", "")).strip()
            for m in msgs
            if isinstance(m, dict) and m.get("role") != "system" and str(m.get("content", "")).strip()
        ]
        if chunks:
            return f"### [{cat}:{rec_id}]\n" + "\n\n".join(chunks) + "\n\n"

    # Format B: Codeforces problem + editorial
    if "description" in obj:
        parts = [f"### [{cat}:{rec_id}] {obj.get('title', '')}".strip()]
        for fld in ("description", "input_format", "output_format", "note", "editorial"):
            val = str(obj.get(fld, "") or "").strip()
            if val:
                parts.append(val)
        if len(parts) > 1:
            return "\n\n".join(parts) + "\n\n"

    # Format C: prompt + gold_trace / gold (v5/v6 algo tasks, rlvr_v5, code_reveng)
    if "prompt" in obj:
        parts = [f"### [{cat}:{rec_id}]", str(obj.get("prompt", "")).strip()]
        for fld in ("gold_trace", "gold", "answer", "solution"):
            val = obj.get(fld)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
            elif isinstance(val, list) and val:
                parts.append("\n".join(str(x) for x in val[:8]))
        text = "\n\n".join(p for p in parts if p)
        if len(text) >= 64:
            return text + "\n\n"

    # Format D: question + options + solution/cot_content (olympiadbench, MMLU-Pro, SciQ, GSM8K)
    if "question" in obj:
        parts = [f"### [{cat}:{rec_id}]", str(obj.get("question", "")).strip()]
        opts = obj.get("options")
        if isinstance(opts, list) and opts:
            parts.append("Options: " + " | ".join(f"({i}) {o}" for i, o in enumerate(opts)))
        for fld in ("context", "support", "cot_content", "solution", "answer", "final_answer"):
            val = obj.get(fld)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
            elif isinstance(val, list) and val:
                parts.append(" ".join(str(x) for x in val[:4]))
        text = "\n\n".join(p for p in parts if p)
        if len(text) >= 48:
            return text + "\n\n"

    return ""


def _generate_unique_prose_paragraph(rng: random.Random, seq_idx: int) -> str:
    """Generate a high-entropy, non-repeating technical/scientific encyclopedia entry when disk prose ends."""
    fields = (
        "computational geophysics",
        "cryogenic interferometry",
        "non-equilibrium thermodynamics",
        "distributed consensus protocols",
        "marine paleoclimatology",
        "high-pressure silicate crystallography",
        "photonic lattice waveguides",
        "algorithmic information theory",
        "adaptive optics metrology",
        "hydrothermal vent biochemistry",
        "orbital debris dynamics",
        "electrochemical membrane catalysis",
        "stochastic control architecture",
        "superconducting resonator arrays",
        "stratospheric aerosol spectroscopy",
        "structural genomics assembly",
    )
    verbs = (
        "calibrated", "reconstructed", "partitioned", "stabilized", "attenuated",
        "deconvolved", "interpolated", "quantized", "corroborated", "synthesized",
        "parameterized", "benchmarked", "regularized", "extrapolated",
    )
    instruments = (
        "dual-comb spectrometer", "cryostat array", "benthic transponder", "interferometric baseline",
        "drift-compensated gyroscope", "collimated neutron beam", "phase-locked digitizer",
        "heterodyne receiver", "synchrotron undulator", "multispectral lidar",
        "differential magnetometer", "acoustic Doppler profiler",
    )
    locations = (
        "Atacama Ridge", "Svalbard Basin", "Kerguelen Plateau", "Hokkaido Trench",
        "Patagonian Shelf", "Canary Observatory", "Mendocino Fracture", "Baffin Strait",
        "Nankai Trough", "Reykjanes Ridge", "Tasman Corridor", "Bering Margin",
    )
    authors = (
        "Takahashi", "Lindholm", "Okafor", "Kowalski", "Benitez", "Alvarez", "Chatterjee",
        "Ndiaye", "Bergstrom", "Sorensen", "Marchetti", "Petrova", "Haddad", "Vandenberg",
        "Kuroda", "Mendoza", "Ramaswamy", "Novak", "Galloway", "Ferreira",
    )
    units = ("mK", "GHz", "MPa", "ns", "um", "kPa", "mrad", "dBm", "MeV", "cm^-1")

    fld = fields[rng.randrange(len(fields))]
    fld2 = fields[rng.randrange(len(fields))]
    v1 = verbs[rng.randrange(len(verbs))]
    v2 = verbs[rng.randrange(len(verbs))]
    inst = instruments[rng.randrange(len(instruments))]
    loc = locations[rng.randrange(len(locations))]
    au1 = authors[rng.randrange(len(authors))]
    au2 = authors[rng.randrange(len(authors))]
    yr = 1978 + ((seq_idx * 7 + rng.randrange(49)) % 49)
    val1 = round(rng.uniform(0.14, 987.6), 3)
    err1 = round(rng.uniform(0.002, 4.8), 4)
    val2 = round(rng.uniform(1.05, 64.9), 2)
    u1 = units[rng.randrange(len(units))]
    u2 = units[rng.randrange(len(units))]
    n_obs = rng.randint(140, 98500)
    corr = round(rng.uniform(-0.94, 0.992), 4)
    tag = hashlib.sha256(f"prose:{seq_idx}:{val1}:{n_obs}".encode("utf-8")).hexdigest()[:10]

    return (
        f"## Note {seq_idx:07d} [{tag}] — {fld.title()} at {loc} ({yr})\n"
        f"During campaign {au1}-{au2}-{yr % 100:02d}, researchers {v1} {n_obs:,} independent "
        f"recordings collected with a {inst} across the {loc} sector. "
        f"Baseline measurements averaged {val1} +/- {err1} {u1} while secondary cross-checks in "
        f"{fld2} yielded a drift envelope of {val2} {u2} (Pearson r={corr}, dof={rng.randint(12, 4096)}). "
        f"Subsequent archival passes {v2} residual phase jitter across {rng.randint(3, 32)} sub-bands, "
        f"confirming that boundary coupling remained bounded below {round(rng.uniform(1e-4, 0.45), 5)} "
        f"under seasonal thermal forcing (station_ref=ST-{rng.randint(1000, 9999)}-{tag[:4]}).\n\n"
    )


def _generate_unique_math_code_record(rng: random.Random, seq_idx: int) -> str:
    """High-entropy non-repeating algorithmic math/code problem fallback (only used if > 300 MB disk files exhausted)."""
    n_nodes = rng.randint(12, 4096)
    mod_p = rng.choice((998244353, 1000000007, 1000000009, 100003, 65521))
    k_val = rng.randint(2, 64)
    a_c = rng.randint(3, 97)
    b_c = rng.randint(11, 251)
    c_c = rng.randint(1, 31)
    tag = hashlib.sha256(f"mc:{seq_idx}:{n_nodes}:{a_c}:{b_c}".encode("utf-8")).hexdigest()[:10]
    fn_name = f"solve_recurrence_{seq_idx}_{tag[:4]}"
    return (
        f"### [algo_stream:{seq_idx:07d}:{tag}]\n"
        f"Problem: Given N={n_nodes}, K={k_val}, and linear recurrence "
        f"x[i] = ({a_c}*x[i-1] + {b_c}*i + {c_c}) mod {mod_p} with x[0]={rng.randint(1, 999)}, "
        f"compute the prefix checksum over stride {rng.randint(2, 19)} and verify monotonicity.\n\n"
        f"```python\n"
        f"def {fn_name}(n: int = {n_nodes}, mod: int = {mod_p}) -> int:\n"
        f"    x = {rng.randint(1, 999)}\n"
        f"    acc = 0\n"
        f"    for idx in range(1, n + 1):\n"
        f"        x = ({a_c} * x + {b_c} * idx + {c_c}) % mod\n"
        f"        if (idx % {k_val}) == {seq_idx % k_val}:\n"
        f"            acc = (acc ^ ((x * {rng.randint(3, 29)}) % mod)) & 0xFFFFFFFF\n"
        f"    return acc\n"
        f"```\n\n"
    )


def _generate_unique_python_module(rng: random.Random, seq_idx: int) -> str:
    """High-entropy non-repeating Python module fallback when repo + code JSONL files are exhausted."""
    tag = hashlib.sha256(f"pymod:{seq_idx}:{rng.random():.8f}".encode("utf-8")).hexdigest()[:8]
    cls_name = f"ShardController_{seq_idx}_{tag[:4]}"
    cap = rng.randint(64, 16384)
    thresh = round(rng.uniform(0.15, 0.95), 4)
    alpha = round(rng.uniform(0.01, 0.49), 4)
    return (
        f"# === MODULE: gen_pkg/shard_{seq_idx:06d}_{tag}.py ===\n"
        f"class {cls_name}:\n"
        f'    """Deterministic rolling buffer coordinator ({tag}, cap={cap})."""\n'
        f"    def __init__(self, limit: int = {cap}, decay: float = {alpha}) -> None:\n"
        f"        self.limit = int(limit)\n"
        f"        self.decay = float(decay)\n"
        f"        self.threshold = {thresh}\n"
        f"        self.buckets: dict[int, float] = {{}}\n\n"
        f"    def ingest_{tag[:4]}(self, key: int, weight: float) -> float:\n"
        f"        prev = self.buckets.get(key, 0.0)\n"
        f"        nxt = prev * (1.0 - self.decay) + weight * {round(rng.uniform(0.5, 2.5), 3)}\n"
        f"        self.buckets[key] = nxt\n"
        f"        if len(self.buckets) > self.limit:\n"
        f"            oldest = min(self.buckets, key=self.buckets.__getitem__)\n"
        f"            self.buckets.pop(oldest, None)\n"
        f"        return nxt if nxt >= self.threshold else 0.0\n\n"
    )


class _DiskCorpusStream:
    """Stateful, resumable, deduplicated byte-stream over ordered real disk files + synthetic fallback."""

    def __init__(
        self,
        *,
        domain_name: str,
        file_entries: Sequence[tuple[str, str]],
        fallback_fn: Callable[[random.Random, int], str],
        seed: int,
        shared_seen_hashes: set[str],
    ) -> None:
        self.domain_name = domain_name
        # Each entry: (kind, path), kind in {"raw_text_file", "jsonl", "json_list", "repo_file"}
        self.file_entries: list[tuple[str, str]] = [
            (k, p) for k, p in file_entries if os.path.isfile(p)
        ]
        self.fallback_fn = fallback_fn
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.seen_hashes = shared_seen_hashes

        # Exact resumable cursor state
        self.file_idx: int = 0
        self.file_byte_offset: int = 0
        self.json_list_idx: int = 0
        self.fallback_seq: int = 0
        self.leftover_bytes: bytes = b""
        self.real_bytes_emitted: int = 0
        self.fallback_bytes_emitted: int = 0
        self.records_emitted: int = 0

        # Cached open file handle / json list
        self._open_idx: int = -1
        self._fh: Any = None
        self._cached_json_list: list[Any] | None = None
        self._cached_json_idx: int = -1

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        self._open_idx = -1
        self._cached_json_list = None
        self._cached_json_idx = -1

    def export_state(self) -> dict[str, Any]:
        return {
            "file_idx": self.file_idx,
            "file_byte_offset": self.file_byte_offset,
            "json_list_idx": self.json_list_idx,
            "fallback_seq": self.fallback_seq,
            "leftover_hex": self.leftover_bytes.hex(),
            "real_bytes_emitted": self.real_bytes_emitted,
            "fallback_bytes_emitted": self.fallback_bytes_emitted,
            "records_emitted": self.records_emitted,
            "rng_state_json": json.dumps(self.rng.getstate()),
        }

    def import_state(self, st: dict[str, Any]) -> None:
        self.close()
        self.file_idx = int(st.get("file_idx", 0))
        self.file_byte_offset = int(st.get("file_byte_offset", 0))
        self.json_list_idx = int(st.get("json_list_idx", 0))
        self.fallback_seq = int(st.get("fallback_seq", 0))
        self.leftover_bytes = bytes.fromhex(str(st.get("leftover_hex", "")))
        self.real_bytes_emitted = int(st.get("real_bytes_emitted", 0))
        self.fallback_bytes_emitted = int(st.get("fallback_bytes_emitted", 0))
        self.records_emitted = int(st.get("records_emitted", 0))
        rng_raw = st.get("rng_state_json")
        if rng_raw:
            parsed = json.loads(rng_raw)
            self.rng.setstate((parsed[0], tuple(parsed[1]), parsed[2]))

    def _next_chunk_from_files(self, min_needed: int) -> bytes | None:
        while self.file_idx < len(self.file_entries):
            kind, fpath = self.file_entries[self.file_idx]
            if kind == "raw_text_file":
                if self._open_idx != self.file_idx or self._fh is None:
                    self.close()
                    self._fh = open(fpath, "rb")
                    self._fh.seek(self.file_byte_offset)
                    self._open_idx = self.file_idx
                read_sz = max(65536, min_needed + 4096)
                raw = self._fh.read(read_sz)
                if not raw:
                    self.close()
                    self.file_idx += 1
                    self.file_byte_offset = 0
                    continue
                # Back off partial trailing UTF-8 char cleanly
                cut = len(raw)
                while cut > 0 and cut > len(raw) - 4:
                    try:
                        raw[:cut].decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        cut -= 1
                if cut <= 0:
                    self.close()
                    self.file_idx += 1
                    self.file_byte_offset = 0
                    continue
                chunk = raw[:cut]
                self.file_byte_offset += cut
                self._fh.seek(self.file_byte_offset)
                self.real_bytes_emitted += len(chunk)
                self.records_emitted += 1
                return chunk

            if kind == "repo_file":
                self.close()
                self.file_idx += 1
                self.file_byte_offset = 0
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        txt = f.read().replace("\r\n", "\n").strip()
                except Exception:
                    continue
                if len(txt) < 128:
                    continue
                ch = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
                if ch in self.seen_hashes:
                    continue
                self.seen_hashes.add(ch)
                rel = os.path.relpath(fpath, ROOT).replace("\\", "/")
                block = f"# === FILE: {rel} ===\n{txt}\n\n".encode("utf-8")
                self.real_bytes_emitted += len(block)
                self.records_emitted += 1
                return block

            if kind == "json_list":
                if self._cached_json_idx != self.file_idx or self._cached_json_list is None:
                    self.close()
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            loaded = json.load(f)
                        self._cached_json_list = loaded if isinstance(loaded, list) else []
                    except Exception:
                        self._cached_json_list = []
                    self._cached_json_idx = self.file_idx
                out_parts: list[bytes] = []
                acc = 0
                src_tag = os.path.splitext(os.path.basename(fpath))[0]
                while self.json_list_idx < len(self._cached_json_list) and acc < min_needed + 4096:
                    item = self._cached_json_list[self.json_list_idx]
                    self.json_list_idx += 1
                    if not isinstance(item, dict):
                        continue
                    txt = _extract_text_from_json_record(item, src_tag)
                    if not txt:
                        continue
                    txt = txt.replace("\r\n", "\n")
                    ch = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
                    if ch in self.seen_hashes:
                        continue
                    self.seen_hashes.add(ch)
                    b = txt.encode("utf-8")
                    out_parts.append(b)
                    acc += len(b)
                    self.records_emitted += 1
                if out_parts:
                    res = b"".join(out_parts)
                    self.real_bytes_emitted += len(res)
                    return res
                self._cached_json_list = None
                self._cached_json_idx = -1
                self.file_idx += 1
                self.json_list_idx = 0
                continue

            if kind == "jsonl":
                if self._open_idx != self.file_idx or self._fh is None:
                    self.close()
                    self._fh = open(fpath, "rb")
                    self._fh.seek(self.file_byte_offset)
                    self._open_idx = self.file_idx
                out_parts = []
                acc = 0
                src_tag = os.path.splitext(os.path.basename(fpath))[0]
                while acc < min_needed + 4096:
                    raw_line = self._fh.readline()
                    if not raw_line:
                        break
                    self.file_byte_offset = self._fh.tell()
                    line_s = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line_s:
                        continue
                    try:
                        obj = json.loads(line_s)
                    except Exception:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    txt = _extract_text_from_json_record(obj, src_tag)
                    if not txt:
                        continue
                    txt = txt.replace("\r\n", "\n")
                    ch = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
                    if ch in self.seen_hashes:
                        continue
                    self.seen_hashes.add(ch)
                    b = txt.encode("utf-8")
                    out_parts.append(b)
                    acc += len(b)
                    self.records_emitted += 1
                if out_parts:
                    res = b"".join(out_parts)
                    self.real_bytes_emitted += len(res)
                    return res
                self.close()
                self.file_idx += 1
                self.file_byte_offset = 0
                continue

            self.file_idx += 1
        return None

    def read_exact_utf8(self, target_bytes: int) -> bytes:
        if target_bytes <= 0:
            return b""
        parts: list[bytes] = []
        acc = 0
        if self.leftover_bytes:
            parts.append(self.leftover_bytes)
            acc += len(self.leftover_bytes)
            self.leftover_bytes = b""

        while acc < target_bytes + 4:
            need = max(4096, (target_bytes + 4) - acc)
            disk_chunk = self._next_chunk_from_files(need)
            if disk_chunk is not None:
                parts.append(disk_chunk)
                acc += len(disk_chunk)
            else:
                fb_parts: list[bytes] = []
                fb_acc = 0
                while fb_acc < need:
                    txt = self.fallback_fn(self.rng, self.fallback_seq)
                    self.fallback_seq += 1
                    b = txt.encode("utf-8")
                    fb_parts.append(b)
                    fb_acc += len(b)
                    self.records_emitted += 1
                fb_blob = b"".join(fb_parts)
                self.fallback_bytes_emitted += len(fb_blob)
                parts.append(fb_blob)
                acc += len(fb_blob)

        buf = b"".join(parts)
        # Find clean UTF-8 cut <= target_bytes so leftover starts on a clean UTF-8 char!
        cut = target_bytes
        while cut > 0 and (buf[cut] & 0xC0) == 0x80:
            cut -= 1
        out_head = buf[:cut]
        self.leftover_bytes = buf[cut:]
        if len(out_head) < target_bytes:
            out_head = out_head + (b"\n" * (target_bytes - len(out_head)))
        assert len(out_head) == target_bytes
        out_head.decode("utf-8")
        return out_head


class _JsonTelemetryStream:
    """Stateful, resumable, strictly non-repeating multi-service JSONL telemetry generator."""

    _SERVICES = (
        "api-gateway", "auth-verifier", "kv-router", "deltanet-worker",
        "cache-compactor", "vector-index", "billing-ledger", "job-scheduler",
        "blob-store", "quota-enforcer", "alert-dispatcher", "telemetry-ingestor",
    )
    _ENDPOINTS = {
        "api-gateway": ("POST /v2/compress", "POST /v2/decompress", "GET /v2/archives/{id}", "POST /v2/query"),
        "auth-verifier": ("gRPC Auth.VerifyJWT", "gRPC Auth.CheckScope", "gRPC Auth.RefreshSession"),
        "kv-router": ("gRPC Router.AssignShard", "gRPC Router.PinSlot", "gRPC Router.RoutePrefill"),
        "deltanet-worker": ("RPC Worker.PrefillChunk", "RPC Worker.FoldSalience", "RPC Worker.DecodeStep"),
        "cache-compactor": ("RPC Compactor.DedupNMS", "RPC Compactor.QuantizeINT8", "RPC Compactor.Serialize"),
        "vector-index": ("gRPC Index.SearchTopK", "gRPC Index.UpsertChunk", "gRPC Index.CompactHNSW"),
        "billing-ledger": ("POST /ledger/debit", "POST /ledger/meter", "GET /ledger/balance"),
        "job-scheduler": ("RPC Sched.Enqueue", "RPC Sched.Heartbeat", "RPC Sched.Rebalance"),
        "blob-store": ("PUT /blobs/chunk", "GET /blobs/chunk", "HEAD /blobs/manifest"),
        "quota-enforcer": ("gRPC Quota.CheckBudget", "gRPC Quota.ConsumeTokens"),
        "alert-dispatcher": ("POST /alerts/evaluate", "POST /alerts/notify"),
        "telemetry-ingestor": ("POST /otel/spans", "POST /otel/metrics"),
    }
    _REGIONS = ("us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1")
    _ZONES = ("a", "b", "c")
    _STATUS_POOL = (200, 200, 200, 200, 200, 200, 200, 201, 204, 304, 400, 401, 404, 429, 500, 502, 503)
    _ERR_MSGS = {
        400: "invalid_chunk_alignment",
        401: "expired_bearer_token",
        404: "archive_slot_not_found",
        429: "tenant_token_bucket_exhausted",
        500: "internal_crc_check_retry",
        502: "upstream_worker_reset",
        503: "compaction_backpressure_active",
    }

    def __init__(self, *, seed: int = 2026122701) -> None:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.n_events: int = 0
        self.ts_us: int = 1798243200_000_000  # 2026-12-26T00:00:00Z
        self.trace_counter: int = 0x1A4F0000
        self.leftover: bytes = b""

    def export_state(self) -> dict[str, Any]:
        return {
            "n_events": self.n_events,
            "ts_us": self.ts_us,
            "trace_counter": self.trace_counter,
            "leftover_hex": self.leftover.hex(),
            "rng_state_json": json.dumps(self.rng.getstate()),
        }

    def import_state(self, st: dict[str, Any]) -> None:
        self.n_events = int(st.get("n_events", 0))
        self.ts_us = int(st.get("ts_us", 1798243200_000_000))
        self.trace_counter = int(st.get("trace_counter", 0x1A4F0000))
        self.leftover = bytes.fromhex(str(st.get("leftover_hex", "")))
        rng_raw = st.get("rng_state_json")
        if rng_raw:
            parsed = json.loads(rng_raw)
            self.rng.setstate((parsed[0], tuple(parsed[1]), parsed[2]))

    def read_exact_utf8(self, target_bytes: int) -> bytes:
        if target_bytes <= 0:
            return b""
        parts: list[bytes] = []
        acc = 0
        if self.leftover:
            parts.append(self.leftover)
            acc += len(self.leftover)
            self.leftover = b""

        rng = self.rng
        svcs = self._SERVICES
        eps = self._ENDPOINTS
        regs = self._REGIONS
        zones = self._ZONES
        st_pool = self._STATUS_POOL
        err_msgs = self._ERR_MSGS
        utc = datetime.timezone.utc

        while acc < target_bytes:
            self.ts_us += rng.randint(850, 24500)
            sec_whole, usec = divmod(self.ts_us, 1_000_000)
            dt = datetime.datetime.fromtimestamp(sec_whole, tz=utc)
            ts_str = f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}.{usec:06d}Z"

            svc = svcs[rng.randrange(len(svcs))]
            ep = eps[svc][rng.randrange(len(eps[svc]))]
            az = f"{regs[rng.randrange(len(regs))]}{zones[rng.randrange(len(zones))]}"
            pod = f"{svc}-{rng.randint(1, 32):02d}-{rng.randrange(0x1000, 0xFFFF):04x}"
            status = st_pool[rng.randrange(len(st_pool))]
            level = "ERROR" if status >= 500 else ("WARN" if status >= 400 else "INFO")

            self.trace_counter += rng.randint(1, 9)
            trace_id = f"{self.trace_counter:012x}{rng.randrange(0x1000, 0xFFFF):04x}"
            span_id = f"{rng.randrange(0x10000000, 0xFFFFFFFF):08x}"
            tenant_id = f"ten_{rng.randint(100, 9999)}"
            lat_ms = round(math.exp(rng.gauss(2.1, 0.72)) + (180.0 if status >= 500 else 0.0), 2)
            in_bytes = rng.randint(128, 65536)
            out_bytes = rng.randint(64, 16384)
            kv_mb = round(21.4 + rng.uniform(-0.8, 1.5), 2)
            hit_ratio = round(min(0.999, max(0.05, rng.gauss(0.84, 0.09))), 4)

            rec: dict[str, Any] = {
                "ts": ts_str,
                "seq": self.n_events,
                "lvl": level,
                "svc": svc,
                "ep": ep,
                "az": az,
                "pod": pod,
                "trace": trace_id,
                "span": span_id,
                "tenant": tenant_id,
                "status": status,
                "lat_ms": lat_ms,
                "rx_b": in_bytes,
                "tx_b": out_bytes,
                "kv_mb": kv_mb,
                "cache_hit": hit_ratio,
            }
            if status in err_msgs:
                rec["err"] = err_msgs[status]
                rec["retry"] = rng.randint(0, 3)

            line_b = (json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8")
            parts.append(line_b)
            acc += len(line_b)
            self.n_events += 1

        buf = b"".join(parts)
        out = buf[:target_bytes]
        self.leftover = buf[target_bytes:]
        return out


class _CsvObservabilityStream:
    """Stateful, resumable, strictly non-repeating AR(1) observability CSV metrics generator."""

    _HEADER = (
        "ts_iso,cluster,region,service,node_id,cpu_pct,mem_mb,vram_mb,qps,"
        "p50_ms,p95_ms,p99_ms,err_pct,kv_hit,net_rx_mbps,net_tx_mbps,q_depth\n"
    )
    _CLUSTERS = (
        ("prod-a", "us-east-1"),
        ("prod-b", "us-west-2"),
        ("prod-c", "eu-central-1"),
        ("edge-d", "ap-northeast-1"),
    )
    _SERVICES = ("deltanet-worker", "kv-router", "cache-compactor", "api-gateway", "vector-index", "blob-store")

    def __init__(self, *, seed: int = 2026122702) -> None:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.nodes = [
            (self._CLUSTERS[i % len(self._CLUSTERS)], self._SERVICES[i % len(self._SERVICES)], f"gpu-n{i:03d}")
            for i in range(24)
        ]
        self.state = [
            {
                "cpu": self.rng.uniform(22.0, 58.0),
                "mem": self.rng.uniform(14000.0, 28000.0),
                "vram": self.rng.uniform(3100.0, 3950.0),
                "qps": self.rng.uniform(45.0, 320.0),
                "p50": self.rng.uniform(4.0, 18.0),
                "hit": self.rng.uniform(0.76, 0.94),
            }
            for _ in self.nodes
        ]
        self.tick: int = 0
        self.n_rows: int = 0
        self.header_emitted: bool = False
        self.leftover: bytes = b""
        self.base_epoch: int = 1798243200

    def export_state(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "n_rows": self.n_rows,
            "header_emitted": self.header_emitted,
            "leftover_hex": self.leftover.hex(),
            "node_state": self.state,
            "rng_state_json": json.dumps(self.rng.getstate()),
        }

    def import_state(self, st: dict[str, Any]) -> None:
        self.tick = int(st.get("tick", 0))
        self.n_rows = int(st.get("n_rows", 0))
        self.header_emitted = bool(st.get("header_emitted", False))
        self.leftover = bytes.fromhex(str(st.get("leftover_hex", "")))
        if isinstance(st.get("node_state"), list) and len(st["node_state"]) == len(self.nodes):
            self.state = [dict(x) for x in st["node_state"]]
        rng_raw = st.get("rng_state_json")
        if rng_raw:
            parsed = json.loads(rng_raw)
            self.rng.setstate((parsed[0], tuple(parsed[1]), parsed[2]))

    def read_exact_utf8(self, target_bytes: int) -> bytes:
        if target_bytes <= 0:
            return b""
        parts: list[bytes] = []
        acc = 0
        if not self.header_emitted:
            hb = self._HEADER.encode("utf-8")
            parts.append(hb)
            acc += len(hb)
            self.header_emitted = True
        if self.leftover:
            parts.append(self.leftover)
            acc += len(self.leftover)
            self.leftover = b""

        rng = self.rng
        utc = datetime.timezone.utc

        while acc < target_bytes:
            t_sec = self.base_epoch + self.tick * 5
            dt = datetime.datetime.fromtimestamp(t_sec, tz=utc)
            ts_iso = f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}Z"
            day_sec = dt.hour * 3600 + dt.minute * 60 + dt.second
            diurnal = 1.0 + 0.28 * math.sin(2.0 * math.pi * (day_sec / 86400.0))

            for ni, ((cl, reg), svc, nid) in enumerate(self.nodes):
                st = self.state[ni]
                spike = 1.65 if rng.random() < 0.018 else 1.0
                st["cpu"] = min(99.5, max(4.0, 0.88 * st["cpu"] + 0.12 * (38.0 * diurnal * spike) + rng.gauss(0.0, 2.4)))
                st["mem"] = min(61440.0, max(4096.0, 0.95 * st["mem"] + 0.05 * 22000.0 + rng.gauss(0.0, 110.0)))
                st["vram"] = min(4380.0, max(2800.0, 0.94 * st["vram"] + 0.06 * 3480.0 + rng.gauss(0.0, 18.0)))
                st["qps"] = max(1.0, 0.85 * st["qps"] + 0.15 * (185.0 * diurnal * spike) + rng.gauss(0.0, 12.0))
                st["p50"] = max(0.8, 0.86 * st["p50"] + 0.14 * (9.5 * spike) + rng.gauss(0.0, 0.9))
                st["hit"] = min(0.998, max(0.30, 0.92 * st["hit"] + 0.08 * 0.86 + rng.gauss(0.0, 0.012)))

                p95 = st["p50"] * rng.uniform(1.8, 2.7)
                p99 = p95 * rng.uniform(1.3, 2.1)
                err_pct = max(0.0, (0.04 if spike == 1.0 else 1.85) + rng.gauss(0.0, 0.03))
                rx_mbps = max(0.2, st["qps"] * rng.uniform(0.35, 0.95))
                tx_mbps = max(0.1, rx_mbps * rng.uniform(0.18, 0.55))
                q_depth = max(0, int(round((st["qps"] / 45.0) * spike + rng.gauss(0.0, 1.5))))

                row = (
                    f"{ts_iso},{cl},{reg},{svc},{nid},"
                    f"{st['cpu']:.2f},{st['mem']:.1f},{st['vram']:.1f},{st['qps']:.1f},"
                    f"{st['p50']:.2f},{p95:.2f},{p99:.2f},{err_pct:.3f},{st['hit']:.4f},"
                    f"{rx_mbps:.2f},{tx_mbps:.2f},{q_depth}\n"
                ).encode("utf-8")
                parts.append(row)
                acc += len(row)
                self.n_rows += 1
            self.tick += 1

        buf = b"".join(parts)
        out = buf[:target_bytes]
        self.leftover = buf[target_bytes:]
        return out


def _discover_repo_source_files(root_dir: str) -> list[tuple[str, str]]:
    """Deterministically enumerate unique repo `.py` and `.md` files (excluding self `track_c2p`)."""
    scan_dirs: list[tuple[str, bool]] = [
        (root_dir, False),
        (os.path.join(root_dir, "docs"), True),
        (os.path.join(root_dir, "paper"), True),
        (os.path.join(root_dir, "paper_a"), True),
        (os.path.join(root_dir, "paper_b"), True),
        (os.path.join(root_dir, "paper_c"), True),
        (os.path.join(root_dir, "paper_d"), True),
        (os.path.join(root_dir, "scripts"), True),
        (os.path.join(root_dir, "tests"), False),
        (os.path.join(root_dir, "research_archive", "scripts"), True),
    ]
    seen_rel: set[str] = set()
    out: list[tuple[str, str]] = []
    for base_d, recurse in scan_dirs:
        if not os.path.isdir(base_d):
            continue
        if not recurse:
            for fn in sorted(os.listdir(base_d)):
                fp = os.path.join(base_d, fn)
                if not os.path.isfile(fp) or not (fn.endswith(".py") or fn.endswith(".md")):
                    continue
                if "track_c2p" in fn:
                    continue
                rel = os.path.relpath(fp, root_dir).replace("\\", "/")
                if rel not in seen_rel:
                    seen_rel.add(rel)
                    out.append(("repo_file", fp))
        else:
            for cur_root, dirnames, filenames in os.walk(base_d):
                dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__", ".pytest_cache"))
                for fn in sorted(filenames):
                    if not (fn.endswith(".py") or fn.endswith(".md")) or "track_c2p" in fn:
                        continue
                    fp = os.path.join(cur_root, fn)
                    rel = os.path.relpath(fp, root_dir).replace("\\", "/")
                    if rel not in seen_rel:
                        seen_rel.add(rel)
                        out.append(("repo_file", fp))
    return out


class StreamingMultiDomainGenerator:
    """True `O(milestone_bytes)` RAM deterministic, non-repeating 5-domain streaming generator.

    Scales effortlessly from `50 KB` unit tests to `100 MB` (`100,000,000 B`) and `1 GB`
    (`1,000,000,000 B`) with:
      - Exact UTF-8 validity on every milestone chunk
      - Balanced 5-domain mixture inside EVERY milestone (clean zero-drift auditing!)
      - Deduplicated real corpora (`> 300 MB` on disk) + rich non-repeating fallback generators
      - Compact JSON-serializable cursor state for exact `--resume` continuity!
    """

    def __init__(
        self,
        root_dir: str = ROOT,
        *,
        total_bytes: int = DEFAULT_TOTAL_BYTES,
        milestone_bytes: int = DEFAULT_MILESTONE_BYTES,
        seed: int = 20261227,
        use_disk_corpora: bool = True,
    ) -> None:
        self.root_dir = root_dir
        self.total_bytes = int(total_bytes)
        self.milestone_bytes = max(1, int(milestone_bytes))
        self.seed = int(seed)
        self.use_disk_corpora = bool(use_disk_corpora)
        if self.total_bytes <= 0:
            raise ValueError(f"total_bytes must be > 0, got {self.total_bytes}")

        self.num_milestones = (self.total_bytes + self.milestone_bytes - 1) // self.milestone_bytes
        self.milestones_generated: int = 0
        self.bytes_emitted: int = 0
        self._shared_seen_hashes: set[str] = set()

        data_dir = os.path.join(root_dir, "data")
        if self.use_disk_corpora:
            prose_files: list[tuple[str, str]] = [
                ("raw_text_file", os.path.join(data_dir, "enwik8_1mb.bin")),
                ("jsonl", os.path.join(data_dir, "external_virgin", "olympiadbench_physics_en_comp.jsonl")),
                ("json_list", os.path.join(data_dir, "TIGER-Lab__MMLU-Pro__default__test.json")),
                ("json_list", os.path.join(data_dir, "allenai__sciq__default__train.json")),
                ("json_list", os.path.join(data_dir, "cais__mmlu__all__test.json")),
                ("json_list", os.path.join(data_dir, "openai__gsm8k__main__test.json")),
                ("json_list", os.path.join(data_dir, "lucasmccabe__logiqa__default__train.json")),
                ("jsonl", os.path.join(data_dir, "tofi_physics.jsonl")),
                ("jsonl", os.path.join(data_dir, "authentic_science.jsonl")),
            ]
            math_code_files: list[tuple[str, str]] = [
                ("jsonl", os.path.join(data_dir, "authentic_mix.jsonl")),
                ("jsonl", os.path.join(data_dir, "codeforces_hard.jsonl")),
                ("jsonl", os.path.join(data_dir, "authentic_code.jsonl")),
                ("jsonl", os.path.join(data_dir, "authentic_math.jsonl")),
                ("jsonl", os.path.join(data_dir, "v6_stdin_algo_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "teacher_mode1_v2_merged.jsonl")),
                ("jsonl", os.path.join(data_dir, "rlvr_v5_mega_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "rlvr_v4_super_tasks.jsonl")),
            ]
            repo_code_files: list[tuple[str, str]] = _discover_repo_source_files(root_dir) + [
                ("jsonl", os.path.join(data_dir, "code_reveng_mod_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "v5_code_algo_tasks.jsonl")),
                ("jsonl", os.path.join(data_dir, "coding_ood_mix.jsonl")),
            ]
        else:
            prose_files, math_code_files, repo_code_files = [], [], []

        self.src_prose = _DiskCorpusStream(
            domain_name="prose_wiki_science",
            file_entries=prose_files,
            fallback_fn=_generate_unique_prose_paragraph,
            seed=self.seed + 101,
            shared_seen_hashes=self._shared_seen_hashes,
        )
        self.src_math_code = _DiskCorpusStream(
            domain_name="math_code_science_corpus",
            file_entries=math_code_files,
            fallback_fn=_generate_unique_math_code_record,
            seed=self.seed + 202,
            shared_seen_hashes=self._shared_seen_hashes,
        )
        self.src_repo_code = _DiskCorpusStream(
            domain_name="repo_and_algo_code",
            file_entries=repo_code_files,
            fallback_fn=_generate_unique_python_module,
            seed=self.seed + 303,
            shared_seen_hashes=self._shared_seen_hashes,
        )
        self.src_json = _JsonTelemetryStream(seed=self.seed + 404)
        self.src_csv = _CsvObservabilityStream(seed=self.seed + 505)

    def close(self) -> None:
        self.src_prose.close()
        self.src_math_code.close()
        self.src_repo_code.close()

    def milestone_byte_len(self, milestone_idx: int) -> int:
        start = milestone_idx * self.milestone_bytes
        end = min(self.total_bytes, start + self.milestone_bytes)
        return max(0, end - start)

    def _domain_budgets(self, chunk_len: int) -> list[tuple[str, int]]:
        budgets: list[tuple[str, int]] = []
        used = 0
        for i, (dname, share) in enumerate(DOMAIN_SHARES):
            if i == len(DOMAIN_SHARES) - 1:
                b = chunk_len - used
            else:
                b = int(round(chunk_len * share))
                used += b
            budgets.append((dname, max(0, b)))
        return budgets

    def next_milestone(self) -> tuple[bytes, dict[str, Any]]:
        """Generate the next exact UTF-8-valid milestone chunk and metadata dict."""
        if self.milestones_generated >= self.num_milestones:
            raise StopIteration("All milestones already generated")
        mi = self.milestones_generated
        chunk_len = self.milestone_byte_len(mi)
        budgets = self._domain_budgets(chunk_len)

        sources = (
            self.src_prose,
            self.src_math_code,
            self.src_repo_code,
            self.src_json,
            self.src_csv,
        )
        parts: list[bytes] = []
        dom_breakdown: list[dict[str, Any]] = []
        for (dname, dlen), src in zip(budgets, sources):
            b = src.read_exact_utf8(dlen)
            parts.append(b)
            dom_breakdown.append({
                "domain": dname,
                "bytes": len(b),
                "share_pct": round(100.0 * len(b) / max(1, chunk_len), 2),
            })

        chunk = b"".join(parts)
        assert len(chunk) == chunk_len
        chunk.decode("utf-8")

        byte_start = self.bytes_emitted
        byte_end = byte_start + chunk_len
        self.bytes_emitted = byte_end
        self.milestones_generated += 1

        meta = {
            "milestone_index": mi + 1,
            "milestone_key": milestone_key_for(byte_end),
            "byte_start": byte_start,
            "byte_end": byte_end,
            "bytes": chunk_len,
            "cumulative_bytes": byte_end,
            "sha256": hashlib.sha256(chunk).hexdigest(),
            "valid_utf8": True,
            "domains": dom_breakdown,
        }
        return chunk, meta

    def export_state(self) -> dict[str, Any]:
        """Export lightweight JSON-serializable state for exact `--resume` continuity."""
        # Note: seen_hashes is bounded by disk records; we store a deterministic sorted list only if small
        # or rely on file byte offsets (which never re-read prior lines!). Storing seen_hashes keeps
        # cross-file deduplication 100% identical across resume boundaries too!
        return {
            "total_bytes": self.total_bytes,
            "milestone_bytes": self.milestone_bytes,
            "seed": self.seed,
            "use_disk_corpora": self.use_disk_corpora,
            "milestones_generated": self.milestones_generated,
            "bytes_emitted": self.bytes_emitted,
            "src_prose": self.src_prose.export_state(),
            "src_math_code": self.src_math_code.export_state(),
            "src_repo_code": self.src_repo_code.export_state(),
            "src_json": self.src_json.export_state(),
            "src_csv": self.src_csv.export_state(),
            "seen_hashes_count": len(self._shared_seen_hashes),
        }

    def import_state(self, st: dict[str, Any], *, seen_hashes: Sequence[str] | None = None) -> None:
        self.milestones_generated = int(st.get("milestones_generated", 0))
        self.bytes_emitted = int(st.get("bytes_emitted", 0))
        self.src_prose.import_state(st["src_prose"])
        self.src_math_code.import_state(st["src_math_code"])
        self.src_repo_code.import_state(st["src_repo_code"])
        self.src_json.import_state(st["src_json"])
        self.src_csv.import_state(st["src_csv"])
        if seen_hashes is not None:
            self._shared_seen_hashes.clear()
            self._shared_seen_hashes.update(seen_hashes)

    def config_signature(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "milestone_bytes": self.milestone_bytes,
            "num_milestones": self.num_milestones,
            "seed": self.seed,
            "use_disk_corpora": self.use_disk_corpora,
            "domain_shares": {k: v for k, v in DOMAIN_SHARES},
        }


# ---------------------------------------------------------------------------
# 3. Streaming Classical Baselines (`lzma -9` 64 MiB Dict, `gzip -9`, `zstd -19`)
# ---------------------------------------------------------------------------


def benchmark_classical_streaming(
    gen_factory: Callable[[], StreamingMultiDomainGenerator],
    *,
    verify_sha256: bool = True,
    on_milestone_done: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run streaming classical `lzma -9` (64 MiB dict), `gzip -9`, and optional `zstd -19`
    in strictly `< 150 MB` host RAM with live streaming `SHA-256 == EXACT` verification!"""
    gen = gen_factory()
    t_all = time.perf_counter()

    # Continuous streaming compressors + paired streaming decompressors for O(1)-RAM SHA-256 proof!
    lz_comp = lzma.LZMACompressor(format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS)
    lz_dec = lzma.LZMADecompressor() if verify_sha256 else None
    lz_dec_sha = hashlib.sha256()

    gz_comp = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
    gz_dec = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS) if verify_sha256 else None
    gz_dec_sha = hashlib.sha256()

    has_zstd = _zstd is not None
    zs_comp = _zstd.ZstdCompressor(level=19).compressobj() if has_zstd else None
    zs_dec = _zstd.ZstdDecompressor().decompressobj() if (has_zstd and verify_sha256) else None
    zs_dec_sha = hashlib.sha256()

    orig_sha = hashlib.sha256()
    raw_bytes_total = 0

    lz_cont_bytes = 0
    lz_cont_enc_s = 0.0
    lz_cont_dec_s = 0.0

    gz_cont_bytes = 0
    gz_cont_enc_s = 0.0
    gz_cont_dec_s = 0.0

    zs_cont_bytes = 0
    zs_cont_enc_s = 0.0
    zs_cont_dec_s = 0.0

    per_milestone: dict[str, dict[str, Any]] = {}
    cum_lz_marg_bytes = 0
    cum_gz_marg_bytes = 0
    cum_zs_marg_bytes = 0

    try:
        for _ in range(gen.num_milestones):
            chunk, meta = gen.next_milestone()
            mkey = meta["milestone_key"]
            n_ch = len(chunk)
            raw_bytes_total += n_ch
            orig_sha.update(chunk)

            # 1. Continuous streaming LZMA-9 (64 MiB dict across entire 100 MB / 1 GB stream!)
            t0 = time.perf_counter()
            out_lz = lz_comp.compress(chunk)
            lz_cont_enc_s += time.perf_counter() - t0
            lz_cont_bytes += len(out_lz)
            if lz_dec is not None and out_lz:
                td0 = time.perf_counter()
                lz_dec_sha.update(lz_dec.decompress(out_lz))
                lz_cont_dec_s += time.perf_counter() - td0

            # 2. Continuous streaming gzip-9
            t0 = time.perf_counter()
            out_gz = gz_comp.compress(chunk)
            gz_cont_enc_s += time.perf_counter() - t0
            gz_cont_bytes += len(out_gz)
            if gz_dec is not None and out_gz:
                td0 = time.perf_counter()
                gz_dec_sha.update(gz_dec.decompress(out_gz))
                gz_cont_dec_s += time.perf_counter() - td0

            # 3. Optional continuous streaming zstd-19
            if zs_comp is not None:
                t0 = time.perf_counter()
                out_zs = zs_comp.compress(chunk)
                zs_cont_enc_s += time.perf_counter() - t0
                zs_cont_bytes += len(out_zs)
                if zs_dec is not None and out_zs:
                    td0 = time.perf_counter()
                    zs_dec_sha.update(zs_dec.decompress(out_zs))
                    zs_cont_dec_s += time.perf_counter() - td0

            # 4. Per-milestone marginal anchors (lzma -9, gzip -9, optional zstd -19)
            t_lm0 = time.perf_counter()
            c_lm = lzma.compress(chunk, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS)
            t_lm = time.perf_counter() - t_lm0
            cum_lz_marg_bytes += len(c_lm)

            t_gm0 = time.perf_counter()
            c_gm = zlib.compress(chunk, level=9)
            t_gm = time.perf_counter() - t_gm0
            cum_gz_marg_bytes += len(c_gm)

            zs_marg_b: int | None = None
            if has_zstd:
                c_zm = _zstd.ZstdCompressor(level=19).compress(chunk)
                zs_marg_b = len(c_zm)
                cum_zs_marg_bytes += zs_marg_b

            m_entry: dict[str, Any] = {
                "milestone_index": meta["milestone_index"],
                "milestone_key": mkey,
                "bytes_marginal": n_ch,
                "bytes_cumulative": raw_bytes_total,
                "sha256": meta["sha256"],
                "lzma9_marginal_bytes": len(c_lm),
                "lzma9_marginal_ratio": round(n_ch / max(1, len(c_lm)), 4),
                "lzma9_marginal_bpb": round(8.0 * len(c_lm) / max(1, n_ch), 4),
                "lzma9_cumulative_blockwise_bytes": cum_lz_marg_bytes,
                "lzma9_cumulative_blockwise_ratio": round(raw_bytes_total / max(1, cum_lz_marg_bytes), 4),
                "lzma9_marginal_encode_s": round(t_lm, 3),
                "gzip9_marginal_bytes": len(c_gm),
                "gzip9_marginal_ratio": round(n_ch / max(1, len(c_gm)), 4),
                "gzip9_cumulative_blockwise_bytes": cum_gz_marg_bytes,
                "gzip9_cumulative_blockwise_ratio": round(raw_bytes_total / max(1, cum_gz_marg_bytes), 4),
                "gzip9_marginal_encode_s": round(t_gm, 3),
            }
            if zs_marg_b is not None:
                m_entry["zstd19_marginal_bytes"] = zs_marg_b
                m_entry["zstd19_marginal_ratio"] = round(n_ch / max(1, zs_marg_b), 4)
                m_entry["zstd19_cumulative_blockwise_bytes"] = cum_zs_marg_bytes
            per_milestone[mkey] = m_entry

            if verbose:
                print(
                    f"  [Classical | {mkey:7s}] lzma9_marg={m_entry['lzma9_marginal_ratio']:.2f}x "
                    f"({m_entry['lzma9_marginal_bpb']:.3f} bpb, {t_lm:.2f}s) | "
                    f"gzip9_marg={m_entry['gzip9_marginal_ratio']:.2f}x",
                    flush=True,
                )
            if on_milestone_done is not None:
                on_milestone_done(mkey, m_entry, dict(per_milestone))

        # Finalize continuous streams and verify exact streaming SHA-256!
        t0 = time.perf_counter()
        tail_lz = lz_comp.flush()
        lz_cont_enc_s += time.perf_counter() - t0
        lz_cont_bytes += len(tail_lz)
        if lz_dec is not None:
            td0 = time.perf_counter()
            if tail_lz:
                lz_dec_sha.update(lz_dec.decompress(tail_lz))
            lz_cont_dec_s += time.perf_counter() - td0

        t0 = time.perf_counter()
        tail_gz = gz_comp.flush()
        gz_cont_enc_s += time.perf_counter() - t0
        gz_cont_bytes += len(tail_gz)
        if gz_dec is not None:
            td0 = time.perf_counter()
            if tail_gz:
                gz_dec_sha.update(gz_dec.decompress(tail_gz))
            gz_dec_sha.update(gz_dec.flush())
            gz_cont_dec_s += time.perf_counter() - td0

        if zs_comp is not None:
            t0 = time.perf_counter()
            tail_zs = zs_comp.flush()
            zs_cont_enc_s += time.perf_counter() - t0
            zs_cont_bytes += len(tail_zs)
            if zs_dec is not None and tail_zs:
                td0 = time.perf_counter()
                zs_dec_sha.update(zs_dec.decompress(tail_zs))
                zs_cont_dec_s += time.perf_counter() - td0
    finally:
        gen.close()

    orig_hex = orig_sha.hexdigest()
    lz_exact = (lz_dec_sha.hexdigest() == orig_hex) if verify_sha256 else None
    gz_exact = (gz_dec_sha.hexdigest() == orig_hex) if verify_sha256 else None
    if verify_sha256:
        assert lz_exact, "Streaming lzma -9 SHA-256 verification FAILED!"
        assert gz_exact, "Streaming gzip -9 SHA-256 verification FAILED!"

    lz_ratio = round(raw_bytes_total / max(1, lz_cont_bytes), 4)
    gz_ratio = round(raw_bytes_total / max(1, gz_cont_bytes), 4)

    zstd_summary: dict[str, Any]
    if has_zstd:
        zs_exact = (zs_dec_sha.hexdigest() == orig_hex) if verify_sha256 else None
        if verify_sha256:
            assert zs_exact, "Streaming zstd -19 SHA-256 verification FAILED!"
        zstd_summary = {
            "available": True,
            "level": 19,
            "compressed_bytes": zs_cont_bytes,
            "compression_ratio": round(raw_bytes_total / max(1, zs_cont_bytes), 4),
            "bits_per_byte": round(8.0 * zs_cont_bytes / max(1, raw_bytes_total), 4),
            "encode_s": round(zs_cont_enc_s, 3),
            "decode_s": round(zs_cont_dec_s, 3),
            "encode_mb_s": round((raw_bytes_total / 1e6) / max(1e-9, zs_cont_enc_s), 3),
            "sha256_exact": zs_exact,
        }
    else:
        zstd_summary = {"available": False, "note": "zstandard package not installed"}

    return {
        "raw_bytes": raw_bytes_total,
        "corpus_sha256": orig_hex,
        "lzma_9": {
            "dict_size_bytes": LZMA9_DICT_BYTES,
            "dict_size_mb": 64,
            "compressed_bytes": lz_cont_bytes,
            "compression_ratio": lz_ratio,
            "bits_per_byte": round(8.0 * lz_cont_bytes / max(1, raw_bytes_total), 4),
            "encode_s": round(lz_cont_enc_s, 3),
            "decode_s": round(lz_cont_dec_s, 3),
            "encode_mb_s": round((raw_bytes_total / 1e6) / max(1e-9, lz_cont_enc_s), 3),
            "sha256_exact": lz_exact,
            "ratio_realistic_non_repeating": bool(1.5 <= lz_ratio <= 12.0),
        },
        "gzip_9": {
            "compressed_bytes": gz_cont_bytes,
            "compression_ratio": gz_ratio,
            "bits_per_byte": round(8.0 * gz_cont_bytes / max(1, raw_bytes_total), 4),
            "encode_s": round(gz_cont_enc_s, 3),
            "decode_s": round(gz_cont_dec_s, 3),
            "encode_mb_s": round((raw_bytes_total / 1e6) / max(1e-9, gz_cont_enc_s), 3),
            "sha256_exact": gz_exact,
        },
        "zstd_19": zstd_summary,
        "per_milestone": per_milestone,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }


# ---------------------------------------------------------------------------
# 4. Batched Tiled-Prefill Exact NLL Scorer (B=8 x 2048t/4096t, < 5.0 GB VRAM)
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_tokens_batched_tiled_prefill(
    model: Any,
    token_ids: Sequence[int],
    *,
    batch_size: int = 8,
    chunk_tokens: int = 2048,
    tile_tokens: int = 512,
    bos_token_id: int = 0,
    lm_head_max_rows: int = 128,
    freq_bits: int = DEFAULT_FREQ_BITS,
) -> dict[str, Any]:
    """Score exact FP32 token-level NLL & quantized-CDF code length across `token_ids` using
    parallel batched tiled prefill (`B` concurrent `chunk_tokens` streams, stepped in `tile_tokens`
    tiles with row-capped sliced `lm_head` projection).

    Strictly releases `pkv` at the end of every super-batch so GPU VRAM stays flat `O(1)` across
    arbitrary `100 MB`–`1 GB` streams!
    """
    dev = _infer_model_device(model)
    B = max(1, int(batch_size))
    C = max(1, int(chunk_tokens))
    T = max(1, min(C, int(tile_tokens)))
    use_cache = C > T
    has_split_head = hasattr(model, "model") and hasattr(model, "lm_head")
    slice_t = max(1, min(T, int(lm_head_max_rows) // B))
    total_freq = float(1 << int(freq_bits))
    inv_ln2 = 1.0 / math.log(2.0)

    toks = [int(x) for x in token_ids]
    n_tok = len(toks)
    if n_tok == 0:
        return {
            "n_tokens": 0,
            "num_chunks": 0,
            "shannon_bits": 0.0,
            "quant_cdf_bits": 0.0,
            "forward_s": 0.0,
            "forward_tok_per_s": 0.0,
            "all_finite": True,
            "peak_vram_mb": 0.0,
            "live_vram_mb": 0.0,
        }

    # Partition tokens into independent chunks of length <= C
    chunks: list[list[int]] = [toks[i : i + C] for i in range(0, n_tok, C)]
    num_chunks = len(chunks)

    shannon_bits_total = 0.0
    quant_bits_total = 0.0
    all_finite = True
    forward_s = 0.0

    # Pre-sync before forward timing on CUDA
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    for s0 in range(0, num_chunks, B):
        group = chunks[s0 : s0 + B]
        cur_b = len(group)
        max_len = max(len(c) for c in group)
        if max_len == 0:
            continue

        # Build [cur_b, max_len] input, target, and valid mask on CPU once per super-batch
        inp_cpu = torch.full((cur_b, max_len), int(bos_token_id), dtype=torch.long)
        tgt_cpu = torch.zeros((cur_b, max_len), dtype=torch.long)
        msk_cpu = torch.zeros((cur_b, max_len), dtype=torch.bool)
        for bi, ch in enumerate(group):
            cl = len(ch)
            t_ch = torch.tensor(ch, dtype=torch.long)
            tgt_cpu[bi, :cl] = t_ch
            if cl > 1:
                inp_cpu[bi, 1:cl] = t_ch[:-1]
            msk_cpu[bi, :cl] = True

        pkv: Any = None
        for t0 in range(0, max_len, T):
            t1 = min(max_len, t0 + T)
            tlen = t1 - t0
            inp_tile = inp_cpu[:, t0:t1].to(dev)
            tgt_tile = tgt_cpu[:, t0:t1].to(dev)
            msk_tile = msk_cpu[:, t0:t1].to(dev)
            pos_ids = torch.arange(t0, t1, dtype=torch.long, device=dev).unsqueeze(0).expand(cur_b, -1).contiguous()
            step_use_cache = bool(use_cache and (t1 < max_len))

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            tf0 = time.perf_counter()

            if has_split_head:
                base_out = model.model(
                    input_ids=inp_tile,
                    attention_mask=None,
                    position_ids=pos_ids,
                    past_key_values=pkv,
                    use_cache=step_use_cache,
                )
                pkv = base_out.past_key_values if step_use_cache else None
                h_tile = base_out.last_hidden_state  # [cur_b, tlen, H]

                for c0 in range(0, tlen, slice_t):
                    c1 = min(tlen, c0 + slice_t)
                    z_sub = model.lm_head(h_tile[:, c0:c1, :]).float()  # [cur_b, s, V]
                    V = int(z_sub.shape[-1])
                    budget = total_freq - float(V)
                    z_2d = z_sub.reshape(-1, V)
                    t_1d = tgt_tile[:, c0:c1].reshape(-1)
                    m_1d = msk_tile[:, c0:c1].reshape(-1)

                    lse = torch.logsumexp(z_2d, dim=-1)
                    if not bool(torch.isfinite(lse).all().item()):
                        all_finite = False
                    z_tgt = z_2d[torch.arange(z_2d.shape[0], device=dev), t_1d]
                    log_p = (z_tgt - lse).double()
                    m_f = m_1d.double()

                    nll_bits = (-log_p * inv_ln2) * m_f
                    p_t = torch.exp(log_p).clamp(min=1e-30)
                    freq_est = torch.floor(p_t * budget).clamp(min=0.0) + 1.0
                    q_bits = (-torch.log2(freq_est / total_freq)) * m_f

                    shannon_bits_total += float(nll_bits.sum().item())
                    quant_bits_total += float(q_bits.sum().item())
                    del z_sub, z_2d, lse, z_tgt, log_p
                del base_out, h_tile
            else:
                out = model(
                    input_ids=inp_tile,
                    position_ids=pos_ids,
                    past_key_values=pkv,
                    use_cache=step_use_cache,
                )
                pkv = out.past_key_values if step_use_cache else None
                z_sub = out.logits.float()
                V = int(z_sub.shape[-1])
                budget = total_freq - float(V)
                z_2d = z_sub.reshape(-1, V)
                t_1d = tgt_tile.reshape(-1)
                m_1d = msk_tile.reshape(-1)

                lse = torch.logsumexp(z_2d, dim=-1)
                if not bool(torch.isfinite(lse).all().item()):
                    all_finite = False
                z_tgt = z_2d[torch.arange(z_2d.shape[0], device=dev), t_1d]
                log_p = (z_tgt - lse).double()
                m_f = m_1d.double()

                nll_bits = (-log_p * inv_ln2) * m_f
                p_t = torch.exp(log_p).clamp(min=1e-30)
                freq_est = torch.floor(p_t * budget).clamp(min=0.0) + 1.0
                q_bits = (-torch.log2(freq_est / total_freq)) * m_f

                shannon_bits_total += float(nll_bits.sum().item())
                quant_bits_total += float(q_bits.sum().item())
                del out, z_sub, z_2d, lse, z_tgt, log_p

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            forward_s += time.perf_counter() - tf0
            del inp_tile, tgt_tile, msk_tile, pos_ids

        del pkv

    bits_finite = math.isfinite(shannon_bits_total) and math.isfinite(quant_bits_total)
    live_vram_mb, peak_vram_mb = _vram_stats_mb(dev)

    return {
        "n_tokens": n_tok,
        "num_chunks": num_chunks,
        "shannon_bits": shannon_bits_total,
        "quant_cdf_bits": quant_bits_total,
        "forward_s": forward_s,
        "forward_tok_per_s": round(n_tok / max(1e-9, forward_s), 2),
        "all_finite": bool(all_finite and bits_finite),
        "live_vram_mb": live_vram_mb,
        "peak_vram_mb": peak_vram_mb,
    }


# ---------------------------------------------------------------------------
# 5. Live Bit-Exact `ArithmeticCodec` `SHA-256` Verification (`MB_1`, `MB_50`, `MB_100`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def verify_bitexact_ac_payload(
    model: Any,
    tok: Any,
    raw_payload: bytes,
    *,
    checkpoint_label: str,
    bos_token_id: int = 0,
    top_k: int = 0,
    n_streams: int | None = None,
    use_cudagraph: bool | None = None,
) -> dict[str, Any]:
    """Run true end-to-end bit-exact Arithmetic Coding (`compress_tokens_turbo` -> bitstream ->
    `decompress_tokens_turbo`) on `raw_payload` and prove:
      1. Exact token recovery AND cryptographic `SHA-256 == EXACT`
      2. Real compressed payload `bpb` matches exact Shannon NLL `bpb` within `< 0.005 bpb`!
    """
    dev = _infer_model_device(model)
    n_raw = len(raw_payload)
    text = raw_payload.decode("utf-8")
    orig_sha = hashlib.sha256(raw_payload).hexdigest()

    token_ids = tok.encode(text, add_special_tokens=False)
    bpe_rt = tok.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False).encode("utf-8")
    bpe_exact = (bpe_rt == raw_payload)

    # Pick n_streams so per-stream <=9-bit flush padding stays strictly << 0.005 bpb!
    if n_streams is None:
        if dev.type == "cuda" and n_raw >= 16384:
            resolved_streams = 4
        elif dev.type == "cuda" and n_raw >= 8192:
            resolved_streams = 2
        else:
            resolved_streams = 1
    else:
        resolved_streams = max(1, int(n_streams))
    resolved_streams = min(resolved_streams, max(1, len(token_ids) // 8))

    cg = (dev.type == "cuda") if use_cudagraph is None else bool(use_cudagraph)
    cfg = TurboCodecConfig(
        n_streams=resolved_streams,
        top_k=int(top_k),
        prefix_len=0,
        mode="exact_symmetric_cg" if cg else "exact_eager",
        use_cudagraph=cg,
        use_causal_temp=False,
        use_suffix_mixer=False,
        bos_token_id=int(bos_token_id),
        cache_margin=32,
    )

    bitstream, enc_stats = compress_tokens_turbo(model, token_ids, cfg, raw_bytes_len=n_raw)
    dec_ids, dec_stats = decompress_tokens_turbo(
        model,
        bitstream,
        use_cudagraph=cfg.resolved_use_cudagraph(),
        raw_bytes_len=n_raw,
        cache_margin=32,
    )

    dec_text = tok.decode(dec_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    dec_bytes = dec_text.encode("utf-8")
    dec_sha = hashlib.sha256(dec_bytes).hexdigest()

    tok_exact = (dec_ids == token_ids)
    sha_exact = bool(tok_exact and bpe_exact and (dec_sha == orig_sha))
    assert sha_exact, (
        f"CRITICAL: Bit-exact AC SHA-256 verification FAILED at {checkpoint_label}! "
        f"tok_exact={tok_exact}, bpe_exact={bpe_exact}, orig={orig_sha[:12]}, dec={dec_sha[:12]}"
    )

    shannon_bits = float(enc_stats["shannon_bits"])
    payload_bytes = int(enc_stats["payload_bytes"])
    total_bytes = int(enc_stats["total_compressed_bytes"])
    shannon_bpb = shannon_bits / max(1, n_raw)
    ac_payload_bpb = 8.0 * payload_bytes / max(1, n_raw)
    ac_total_bpb = 8.0 * total_bytes / max(1, n_raw)
    delta_payload_bpb = abs(ac_payload_bpb - shannon_bpb)
    delta_total_bpb = abs(ac_total_bpb - shannon_bpb)

    return {
        "checkpoint_label": checkpoint_label,
        "raw_bytes": n_raw,
        "n_tokens": len(token_ids),
        "n_streams": resolved_streams,
        "top_k": int(top_k),
        "bpe_exact": bool(bpe_exact),
        "token_exact": bool(tok_exact),
        "sha256_orig": orig_sha,
        "sha256_dec": dec_sha,
        "sha256_exact": bool(sha_exact),
        "shannon_bpb": round(shannon_bpb, 5),
        "ac_payload_bpb": round(ac_payload_bpb, 5),
        "ac_total_bpb": round(ac_total_bpb, 5),
        "delta_payload_bpb": round(delta_payload_bpb, 5),
        "delta_total_bpb": round(delta_total_bpb, 5),
        "bpb_match_within_0005": bool(delta_payload_bpb < 0.005),
        "payload_bytes": payload_bytes,
        "header_bytes": int(enc_stats["header_bytes"]),
        "total_compressed_bytes": total_bytes,
        "compression_ratio": round(n_raw / max(1, total_bytes), 4),
        "coding_overhead_pct": enc_stats["coding_overhead_pct"],
        "encode_s": enc_stats["encode_s"],
        "decode_s": dec_stats["decode_s"],
        "encode_tok_s": enc_stats["encode_tok_s"],
        "decode_tok_s": dec_stats["decode_tok_s"],
    }


# ---------------------------------------------------------------------------
# 6. 30-Second Prefill & VRAM Micro-Sweep (`B=8x512`, `B=8x2048`, `B=4x4096`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_prefill_vram_micro_sweep(
    model: Any,
    sample_tokens: Sequence[int],
    sample_raw_bytes: int,
    *,
    keep_ratio: float = 1.0,
    mlp_weight_format: str = "auto",
    bos_token_id: int = 0,
    lm_head_max_rows: int = 128,
    configs: Sequence[tuple[str, int, int, int]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run a quick micro-sweep comparing `B=8x512`, `B=8x2048`, `B=4x4096`, and (OOM-guarded)
    `B=8x4096` to empirically verify `< 5.0 GB` peak VRAM and measure speed vs context trade-off."""
    dev = _infer_model_device(model)
    sweep_cfgs = list(configs) if configs is not None else [
        ("b8_chunk512_tile512", 8, 512, 512),
        ("b8_chunk2048_tile512", 8, 2048, 512),
        ("b4_chunk4096_tile512", 4, 4096, 512),
        ("b8_chunk4096_tile512", 8, 4096, 512),
    ]
    out: dict[str, Any] = {
        "sample_tokens": len(sample_tokens),
        "sample_raw_bytes": int(sample_raw_bytes),
        "keep_ratio": round(float(keep_ratio), 4),
        "configs": {},
    }
    for cname, bs, ct, tt in sweep_cfgs:
        est = estimate_vram_budget_mb(
            batch_size=bs,
            chunk_tokens=ct,
            tile_tokens=tt,
            keep_ratio=keep_ratio,
            mlp_weight_format=mlp_weight_format,
            lm_head_max_rows=lm_head_max_rows,
        )
        _cleanup_device(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        try:
            t0 = time.perf_counter()
            sc = score_tokens_batched_tiled_prefill(
                model,
                sample_tokens,
                batch_size=bs,
                chunk_tokens=ct,
                tile_tokens=tt,
                bos_token_id=bos_token_id,
                lm_head_max_rows=lm_head_max_rows,
            )
            wall_s = max(1e-9, time.perf_counter() - t0)
            est_bytes = int(math.ceil(sc["quant_cdf_bits"] / 8.0)) + 32
            bpb = 8.0 * est_bytes / max(1, sample_raw_bytes)
            rec: dict[str, Any] = {
                "status": "ok",
                "batch_size": bs,
                "chunk_tokens": ct,
                "tile_tokens": tt,
                "estimated_vram_mb": est["estimated_peak_vram_mb"],
                "peak_vram_mb": sc["peak_vram_mb"],
                "under_5gb": bool(sc["peak_vram_mb"] < VRAM_SAFE_LIMIT_MB),
                "forward_tok_per_s": sc["forward_tok_per_s"],
                "e2e_tok_per_s": round(len(sample_tokens) / wall_s, 2),
                "bpb": round(bpb, 4),
                "ratio": round(sample_raw_bytes / max(1, est_bytes), 4),
                "finite": bool(sc["all_finite"]),
            }
        except RuntimeError as exc:
            if _is_oom_error(exc):
                _cleanup_device(dev)
                rec = {
                    "status": "oom",
                    "batch_size": bs,
                    "chunk_tokens": ct,
                    "tile_tokens": tt,
                    "estimated_vram_mb": est["estimated_peak_vram_mb"],
                    "under_5gb": False,
                    "error": str(exc)[:200],
                }
            else:
                raise
        out["configs"][cname] = rec
        if verbose:
            if rec["status"] == "ok":
                print(
                    f"  [MicroSweep | {cname:21s}] fwd={rec['forward_tok_per_s']:7.1f} tok/s | "
                    f"bpb={rec['bpb']:.4f} ({rec['ratio']:.2f}x) | "
                    f"VRAM={rec['peak_vram_mb']:.0f}MB (est={rec['estimated_vram_mb']:.0f}MB, <5GB={rec['under_5gb']})",
                    flush=True,
                )
            else:
                print(f"  [MicroSweep | {cname:21s}] OOM: {rec.get('error', '')[:100]}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 7. Zero-Drift Audit & Exact 1 GB (10x) + Self-Contained Break-Even Projection
# ---------------------------------------------------------------------------


def compute_zero_drift_audit(ordered_milestones: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute quantitative zero-drift, flat-VRAM, and sustained throughput retention metrics."""
    if not ordered_milestones:
        return {}
    xs = [float(m["milestone_index"]) for m in ordered_milestones]
    bpbs_m = [float(m["bpb_marginal"]) for m in ordered_milestones]
    fwd_ts = [float(m["forward_tok_per_s_marginal"]) for m in ordered_milestones]
    e2e_ts = [float(m["e2e_tok_per_s_marginal"]) for m in ordered_milestones]
    vrams = [float(m["peak_vram_mb"]) for m in ordered_milestones]
    all_finite = all(bool(m.get("finite", True)) for m in ordered_milestones)
    all_bpe_exact = all(bool(m.get("bpe_exact", True)) for m in ordered_milestones)

    bpb_std = statistics.pstdev(bpbs_m) if len(bpbs_m) > 1 else 0.0
    return {
        "num_milestones": len(ordered_milestones),
        "all_finite": bool(all_finite),
        "all_bpe_exact": bool(all_bpe_exact),
        "peak_vram_mb_min": round(min(vrams), 2),
        "peak_vram_mb_max": round(max(vrams), 2),
        "peak_vram_drift_mb": round(max(vrams) - min(vrams), 2),
        "vram_under_5000mb": bool(max(vrams) < VRAM_SAFE_LIMIT_MB),
        "bpb_marginal_first": round(bpbs_m[0], 4),
        "bpb_marginal_last": round(bpbs_m[-1], 4),
        "bpb_marginal_mean": round(sum(bpbs_m) / len(bpbs_m), 4),
        "bpb_marginal_std": round(bpb_std, 4),
        "bpb_slope_per_milestone": round(_ols_slope(xs, bpbs_m), 6),
        "forward_tok_per_s_first": round(fwd_ts[0], 1),
        "forward_tok_per_s_last": round(fwd_ts[-1], 1),
        "forward_tok_per_s_mean": round(sum(fwd_ts) / len(fwd_ts), 1),
        "forward_tok_per_s_retention_pct": round(100.0 * fwd_ts[-1] / max(1e-6, fwd_ts[0]), 2),
        "e2e_tok_per_s_first": round(e2e_ts[0], 1),
        "e2e_tok_per_s_last": round(e2e_ts[-1], 1),
        "e2e_tok_per_s_mean": round(sum(e2e_ts) / len(e2e_ts), 1),
        "e2e_tok_per_s_retention_pct": round(100.0 * e2e_ts[-1] / max(1e-6, e2e_ts[0]), 2),
    }


def compute_1gb_and_breakeven_projection(
    final_milestone: dict[str, Any],
    *,
    keep_ratio: float,
    lzma9_continuous_bytes: int | None = None,
    lzma9_continuous_raw_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute exact `100 MB`, `1 GB` (`10x`), and `10 GB` wall-clock & self-contained archive
    break-even projections vs `lzma -9` using exact `Qwen3.5-4B` physical model sizes."""
    if not final_milestone:
        return {}
    raw_b = max(1, int(final_milestone["bytes_processed"]))
    n_tok = max(1, int(final_milestone["tokens_processed"]))
    nn_b = max(1, int(final_milestone["est_compressed_bytes"]))
    fwd_tok_s = max(1e-6, float(final_milestone["forward_tok_per_s"]))
    e2e_tok_s = max(1e-6, float(final_milestone["e2e_tok_per_s"]))
    bpt_bytes = raw_b / float(n_tok)

    if lzma9_continuous_bytes and lzma9_continuous_raw_bytes and lzma9_continuous_raw_bytes > 0:
        lz_rate = float(lzma9_continuous_bytes) / float(lzma9_continuous_raw_bytes)
        lz_ref_b = int(round(raw_b * lz_rate))
    else:
        lz_ref_b = max(1, int(final_milestone.get("lzma9_bytes_cumulative_blockwise", 0) or raw_b))
        lz_rate = float(lz_ref_b) / float(raw_b)

    nn_rate = float(nn_b) / float(raw_b)
    fp = compute_pruned_qwen35_footprint(keep_ratio)
    ds = fp["disk_size"]

    be_w4w8 = compute_breakeven_metrics(
        raw_bytes=raw_b,
        nn_compressed_bytes=nn_b,
        ref_compressed_bytes=lz_ref_b,
        model_bytes=int(ds["total_w4_body_w8_head_bytes"]),
    )
    be_w4all = compute_breakeven_metrics(
        raw_bytes=raw_b,
        nn_compressed_bytes=nn_b,
        ref_compressed_bytes=lz_ref_b,
        model_bytes=int(ds["total_w4_all_bytes"]),
    )
    be_body = compute_breakeven_metrics(
        raw_bytes=raw_b,
        nn_compressed_bytes=nn_b,
        ref_compressed_bytes=lz_ref_b,
        model_bytes=int(ds["body_int4_bytes"]),
    )

    scales: dict[str, dict[str, Any]] = {}
    for label, target_b in (("100MB", 100_000_000), ("1GB", 1_000_000_000), ("10GB", 10_000_000_000)):
        est_tok = int(round(target_b / max(1e-6, bpt_bytes)))
        fwd_s = est_tok / fwd_tok_s
        e2e_s = est_tok / e2e_tok_s
        est_nn_b = int(round(target_b * nn_rate))
        est_lz_b = int(round(target_b * lz_rate))
        saved_b = est_lz_b - est_nn_b
        self_contained_w4all_b = est_nn_b + int(ds["total_w4_all_bytes"])
        self_contained_w4w8_b = est_nn_b + int(ds["total_w4_body_w8_head_bytes"])
        scales[label] = {
            "target_bytes": target_b,
            "est_tokens": est_tok,
            "est_forward_wall_s": round(fwd_s, 1),
            "est_forward_wall_min": round(fwd_s / 60.0, 2),
            "est_forward_wall_hr": round(fwd_s / 3600.0, 3),
            "est_e2e_wall_s": round(e2e_s, 1),
            "est_e2e_wall_min": round(e2e_s / 60.0, 2),
            "est_e2e_wall_hr": round(e2e_s / 3600.0, 3),
            "est_nn_compressed_mb": round(est_nn_b / 1e6, 2),
            "est_lzma9_compressed_mb": round(est_lz_b / 1e6, 2),
            "net_saved_vs_lzma9_mb": round(saved_b / 1e6, 2),
            "self_contained_w4all_mb": round(self_contained_w4all_b / 1e6, 2),
            "self_contained_w4w8_mb": round(self_contained_w4w8_b / 1e6, 2),
            "self_contained_w4all_beats_lzma9": bool(self_contained_w4all_b < est_lz_b),
            "self_contained_w4w8_beats_lzma9": bool(self_contained_w4w8_b < est_lz_b),
        }

    return {
        "keep_ratio": round(float(keep_ratio), 4),
        "measured_bytes_per_token": round(bpt_bytes, 4),
        "measured_forward_tok_per_s": round(fwd_tok_s, 1),
        "measured_e2e_tok_per_s": round(e2e_tok_s, 1),
        "model_footprint_mb": {
            "body_int4_mb": ds["body_int4_mb"],
            "total_w4_all_mb": ds["total_w4_all_mb"],
            "total_w4_body_w8_head_mb": ds["total_w4_body_w8_head_mb"],
        },
        "breakeven_vs_lzma9_w4w8_total": be_w4w8,
        "breakeven_vs_lzma9_w4all_total": be_w4all,
        "breakeven_vs_lzma9_body_int4": be_body,
        "scale_projections": scales,
    }


# ---------------------------------------------------------------------------
# 8. Full Resume-Safe Batched Streaming Arm Runner
# ---------------------------------------------------------------------------


def run_batched_streaming_arm(
    model: Any,
    tok: Any,
    gen_factory: Callable[[], StreamingMultiDomainGenerator],
    *,
    arm_spec: ArmSpec,
    classical_per_milestone: dict[str, Any] | None = None,
    classical_summary: dict[str, Any] | None = None,
    bos_token_id: int = 0,
    lm_head_max_rows: int = 128,
    ac_verify_bytes: int = 4096,
    ac_verify_top_k: int = 0,
    ac_verify_streams: int | None = None,
    ac_verify_milestones: Sequence[int] | None = None,
    existing_arm_state: dict[str, Any] | None = None,
    on_milestone_done: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute one full batched streaming scaling arm (`MB_10 .. MB_100` / `1 GB`) with:
      - Exact resume from any completed milestone (preserving generator cursor + cumulative sums!)
      - Exact BPE bijection check (`all_bpe_exact`) on every milestone
      - Live bit-exact `ArithmeticCodec` `SHA-256` verification on payloads from `MB_1`, `MB_50`, `MB_100`
      - Per-milestone atomic checkpoint callbacks, zero-drift audit, and `1 GB` break-even projection!
    """
    dev = _infer_model_device(model)
    gen = gen_factory()
    n_ms = gen.num_milestones
    cls_pm = classical_per_milestone or {}

    # Sampled AC verification milestones: first (MB_1 sample), midpoint (MB_50 sample), final (MB_100 sample)
    mid_idx = max(1, (n_ms + 1) // 2)
    if ac_verify_milestones is not None:
        verify_targets: dict[int, str] = {}
        for m_i in ac_verify_milestones:
            mi_int = int(m_i)
            if 1 <= mi_int <= n_ms:
                verify_targets[mi_int] = "MB_1" if mi_int == 1 else f"MB_{mi_int}"
    else:
        verify_targets = {1: "MB_1"}
        if n_ms >= 3:
            verify_targets[mid_idx] = f"MB_{50 if (gen.total_bytes == 100_000_000) else mid_idx}"
        if n_ms >= 2:
            verify_targets[n_ms] = f"MB_{100 if (gen.total_bytes == 100_000_000) else n_ms}"

    milestones_out: dict[str, Any] = {}
    ac_verifications: dict[str, Any] = {}
    start_idx = 0
    resumed_from_milestone = 0

    bytes_cum = 0
    tokens_cum = 0
    shannon_bits_cum = 0.0
    quant_bits_cum = 0.0
    forward_s_cum = 0.0
    e2e_s_cum = 0.0
    tokenize_s_cum = 0.0
    lz_blockwise_cum = 0
    gz_blockwise_cum = 0
    all_finite_ever = True
    all_bpe_exact_ever = True
    peak_vram_max_ever = 0.0

    # Handle --resume cleanly
    if existing_arm_state and isinstance(existing_arm_state.get("milestones"), dict):
        prev_ms = existing_arm_state["milestones"]
        prev_ac = existing_arm_state.get("ac_bitexact_verifications", {})
        if isinstance(prev_ac, dict):
            ac_verifications.update(prev_ac)

        # Find longest contiguous completed prefix
        expected_cum = 0
        for mi in range(n_ms):
            expected_cum += gen.milestone_byte_len(mi)
            mkey = milestone_key_for(expected_cum)
            if mkey in prev_ms and isinstance(prev_ms[mkey], dict):
                milestones_out[mkey] = prev_ms[mkey]
                start_idx = mi + 1
            else:
                break

        if start_idx > 0:
            resumed_from_milestone = start_idx
            last_cum_b = sum(gen.milestone_byte_len(i) for i in range(start_idx))
            last_m = milestones_out[milestone_key_for(last_cum_b)]
            bytes_cum = int(last_m["bytes_processed"])
            tokens_cum = int(last_m["tokens_processed"])
            shannon_bits_cum = float(last_m["shannon_bits_cumulative"])
            quant_bits_cum = float(last_m["quant_cdf_bits_cumulative"])
            forward_s_cum = float(last_m["forward_s_cumulative"])
            e2e_s_cum = float(last_m["e2e_s_cumulative"])
            tokenize_s_cum = float(last_m.get("tokenize_s_cumulative", 0.0))
            lz_blockwise_cum = int(last_m.get("lzma9_bytes_cumulative_blockwise", 0))
            gz_blockwise_cum = int(last_m.get("gzip9_bytes_cumulative_blockwise", 0))
            all_finite_ever = all(bool(m.get("finite", True)) for m in milestones_out.values())
            all_bpe_exact_ever = all(bool(m.get("bpe_exact", True)) for m in milestones_out.values())
            peak_vram_max_ever = max(float(m.get("peak_vram_mb", 0.0)) for m in milestones_out.values())

            # Fast-forward generator to exact start_idx and verify milestone SHA-256 continuity!
            saved_gen_st = existing_arm_state.get("generator_cursor_state")
            if (
                start_idx < n_ms
                and isinstance(saved_gen_st, dict)
                and int(saved_gen_st.get("milestones_generated", -1)) == start_idx
                and int(saved_gen_st.get("seen_hashes_count", -1)) == 0
            ):
                gen.import_state(saved_gen_st)
            elif start_idx < n_ms:
                # Deterministic fast-skip (preserves exact shared_seen_hashes + verifies SHA-256!)
                for skip_i in range(start_idx):
                    _, skip_meta = gen.next_milestone()
                    prev_sha = milestones_out[skip_meta["milestone_key"]].get("sha256")
                    if prev_sha and prev_sha != skip_meta["sha256"]:
                        raise ValueError(
                            f"--resume milestone {skip_meta['milestone_key']} SHA-256 mismatch: "
                            f"saved={prev_sha[:12]} vs current={skip_meta['sha256'][:12]}"
                        )

            if verbose:
                print(
                    f"  [RESUME | {arm_spec.name}] Skipping {start_idx}/{n_ms} completed milestones "
                    f"(cum_bpb={last_m['bpb']:.4f}, cum_ratio={last_m['ratio']:.2f}x)",
                    flush=True,
                )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    try:
        for mi in range(start_idx, n_ms):
            t_e2e0 = time.perf_counter()
            chunk_bytes, meta = gen.next_milestone()
            mkey = meta["milestone_key"]
            m_idx = meta["milestone_index"]
            n_raw_m = len(chunk_bytes)

            # 1. Tokenize + strict BPE bijection verification
            t_tok0 = time.perf_counter()
            text_m = chunk_bytes.decode("utf-8")
            tok_ids = tok.encode(text_m, add_special_tokens=False)
            dec_b = tok.decode(tok_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False).encode("utf-8")
            bpe_exact = (dec_b == chunk_bytes)
            tokenize_s_m = time.perf_counter() - t_tok0
            assert bpe_exact, f"BPE round-trip mismatch at milestone {mkey}!"

            # 2. Batched Tiled Prefill NLL Scoring
            sc = score_tokens_batched_tiled_prefill(
                model,
                tok_ids,
                batch_size=arm_spec.batch_size,
                chunk_tokens=arm_spec.chunk_tokens,
                tile_tokens=arm_spec.tile_tokens,
                bos_token_id=bos_token_id,
                lm_head_max_rows=lm_head_max_rows,
            )

            # 3. Live Bit-Exact Arithmetic Coding SHA-256 verification on sampled checkpoints
            if m_idx in verify_targets and ac_verify_bytes > 0:
                v_label = verify_targets[m_idx]
                v_len = min(int(ac_verify_bytes), n_raw_m)
                raw_sample = _trim_exact_utf8_bytes(chunk_bytes, v_len)
                ac_res = verify_bitexact_ac_payload(
                    model,
                    tok,
                    raw_sample,
                    checkpoint_label=v_label,
                    bos_token_id=bos_token_id,
                    top_k=int(ac_verify_top_k),
                    n_streams=ac_verify_streams,
                    use_cudagraph=(dev.type == "cuda"),
                )
                ac_verifications[v_label] = ac_res
                if verbose:
                    print(
                        f"    [AC Bit-Exact @ {v_label:6s}] SHA256={ac_res['sha256_exact']} | "
                        f"shannon={ac_res['shannon_bpb']:.4f} vs ac_payload={ac_res['ac_payload_bpb']:.4f} "
                        f"(delta={ac_res['delta_payload_bpb']:.5f} < 0.005: {ac_res['bpb_match_within_0005']}) | "
                        f"dec={ac_res['decode_tok_s']:.1f} tok/s",
                        flush=True,
                    )

            # Measure E2E time excluding the separate diagnostic AC round-trip
            # (Wait: compute e2e_s_m purely for the streaming encoding pipeline: gen + tokenize + fwd + accounting!)
            e2e_s_m = max(sc["forward_s"] + tokenize_s_m, time.perf_counter() - t_e2e0)
            if m_idx in verify_targets and ac_verify_bytes > 0:
                ac_r = ac_verifications[verify_targets[m_idx]]
                ac_diag_s = float(ac_r["encode_s"]) + float(ac_r["decode_s"])
                e2e_s_m = max(sc["forward_s"] + tokenize_s_m, e2e_s_m - ac_diag_s)

            # 4. Classical anchor lookup (or compute marginal lzma-9/gzip-9 on the fly if not precomputed)
            if mkey in cls_pm:
                lz_m_b = int(cls_pm[mkey]["lzma9_marginal_bytes"])
                gz_m_b = int(cls_pm[mkey]["gzip9_marginal_bytes"])
            else:
                lz_m_b = len(lzma.compress(chunk_bytes, format=lzma.FORMAT_XZ, filters=_LZMA9_FILTERS))
                gz_m_b = len(zlib.compress(chunk_bytes, level=9))

            # 5. Update cumulative accumulators
            n_tok_m = int(sc["n_tokens"])
            bytes_cum += n_raw_m
            tokens_cum += n_tok_m
            shannon_bits_cum += float(sc["shannon_bits"])
            quant_bits_cum += float(sc["quant_cdf_bits"])
            forward_s_cum += float(sc["forward_s"])
            e2e_s_cum += e2e_s_m
            tokenize_s_cum += tokenize_s_m
            lz_blockwise_cum += lz_m_b
            gz_blockwise_cum += gz_m_b
            all_finite_ever = all_finite_ever and bool(sc["all_finite"])
            all_bpe_exact_ever = all_bpe_exact_ever and bool(bpe_exact)
            peak_vram_max_ever = max(peak_vram_max_ever, float(sc["peak_vram_mb"]))

            # Per-chunk compact container header overhead (8 bytes/chunk)
            est_bytes_m = int(math.ceil(float(sc["quant_cdf_bits"]) / 8.0)) + int(sc["num_chunks"]) * 8
            total_chunks_est = max(1, (tokens_cum + arm_spec.chunk_tokens - 1) // arm_spec.chunk_tokens)
            est_bytes_cum = int(math.ceil(quant_bits_cum / 8.0)) + total_chunks_est * 8

            bpb_m = 8.0 * est_bytes_m / max(1, n_raw_m)
            bpb_cum = 8.0 * est_bytes_cum / max(1, bytes_cum)
            ratio_m = n_raw_m / max(1, est_bytes_m)
            ratio_cum = bytes_cum / max(1, est_bytes_cum)

            lz_ratio_m = n_raw_m / max(1, lz_m_b)
            lz_ratio_cum = bytes_cum / max(1, lz_blockwise_cum)
            vs_lz_m = lz_m_b / max(1, est_bytes_m)
            vs_lz_cum = lz_blockwise_cum / max(1, est_bytes_cum)

            gz_ratio_cum = bytes_cum / max(1, gz_blockwise_cum)
            vs_gz_cum = gz_blockwise_cum / max(1, est_bytes_cum)

            fwd_tok_s_m = n_tok_m / max(1e-9, float(sc["forward_s"]))
            fwd_tok_s_cum = tokens_cum / max(1e-9, forward_s_cum)
            e2e_tok_s_m = n_tok_m / max(1e-9, e2e_s_m)
            e2e_tok_s_cum = tokens_cum / max(1e-9, e2e_s_cum)

            m_entry: dict[str, Any] = {
                "milestone_index": m_idx,
                "milestone_key": mkey,
                "sha256": meta["sha256"],
                "bytes_marginal": n_raw_m,
                "bytes_processed": bytes_cum,
                "tokens_marginal": n_tok_m,
                "tokens_processed": tokens_cum,
                "bytes_per_token": round(bytes_cum / max(1, tokens_cum), 4),
                "shannon_bits_marginal": round(float(sc["shannon_bits"]), 3),
                "shannon_bits_cumulative": round(shannon_bits_cum, 3),
                "quant_cdf_bits_marginal": round(float(sc["quant_cdf_bits"]), 3),
                "quant_cdf_bits_cumulative": round(quant_bits_cum, 3),
                "est_compressed_bytes_marginal": est_bytes_m,
                "est_compressed_bytes": est_bytes_cum,
                "bpb_marginal": round(bpb_m, 4),
                "bpb": round(bpb_cum, 4),
                "shannon_bpb_marginal": round(float(sc["shannon_bits"]) / max(1, n_raw_m), 4),
                "shannon_bpb": round(shannon_bits_cum / max(1, bytes_cum), 4),
                "ratio_marginal": round(ratio_m, 4),
                "ratio": round(ratio_cum, 4),
                "lzma9_bytes_marginal": lz_m_b,
                "lzma9_bytes_cumulative_blockwise": lz_blockwise_cum,
                "lzma9_ratio_marginal": round(lz_ratio_m, 4),
                "lzma9_ratio": round(lz_ratio_cum, 4),
                "vs_lzma9_factor_marginal": round(vs_lz_m, 4),
                "vs_lzma9_factor": round(vs_lz_cum, 4),
                "gzip9_bytes_marginal": gz_m_b,
                "gzip9_bytes_cumulative_blockwise": gz_blockwise_cum,
                "gzip9_ratio": round(gz_ratio_cum, 4),
                "vs_gzip9_factor": round(vs_gz_cum, 4),
                "forward_s_marginal": round(float(sc["forward_s"]), 3),
                "forward_s_cumulative": round(forward_s_cum, 3),
                "tokenize_s_marginal": round(tokenize_s_m, 3),
                "tokenize_s_cumulative": round(tokenize_s_cum, 3),
                "e2e_s_marginal": round(e2e_s_m, 3),
                "e2e_s_cumulative": round(e2e_s_cum, 3),
                "forward_tok_per_s_marginal": round(fwd_tok_s_m, 1),
                "forward_tok_per_s": round(fwd_tok_s_cum, 1),
                "e2e_tok_per_s_marginal": round(e2e_tok_s_m, 1),
                "e2e_tok_per_s": round(e2e_tok_s_cum, 1),
                "peak_vram_mb": float(sc["peak_vram_mb"]),
                "live_vram_mb": float(sc["live_vram_mb"]),
                "finite": bool(sc["all_finite"]),
                "bpe_exact": bool(bpe_exact),
            }
            milestones_out[mkey] = m_entry

            if verbose:
                print(
                    f"  [{arm_spec.name:22s} | {mkey:7s}] bpb={bpb_cum:.4f} ({ratio_cum:5.2f}x, "
                    f"{vs_lz_cum:.2f}x<lzma9) | fwd={fwd_tok_s_m:7.1f} tok/s | "
                    f"e2e={e2e_tok_s_m:7.1f} tok/s | VRAM={sc['peak_vram_mb']:.0f}MB | "
                    f"finite={sc['all_finite']} bpe={bpe_exact}",
                    flush=True,
                )

            if on_milestone_done is not None:
                partial_payload = {
                    "arm_name": arm_spec.name,
                    "canonical_key": arm_spec.canonical_key,
                    "keep_ratio": arm_spec.keep_ratio,
                    "batch_size": arm_spec.batch_size,
                    "chunk_tokens": arm_spec.chunk_tokens,
                    "tile_tokens": arm_spec.tile_tokens,
                    "status": "in_progress",
                    "completed_milestones": len(milestones_out),
                    "total_milestones": n_ms,
                    "milestones": dict(milestones_out),
                    "ac_bitexact_verifications": dict(ac_verifications),
                    "generator_cursor_state": gen.export_state(),
                }
                on_milestone_done(mkey, m_entry, partial_payload)
    finally:
        gen.close()

    ordered_ms = sorted(milestones_out.values(), key=lambda x: int(x["milestone_index"]))
    final_m = ordered_ms[-1] if ordered_ms else {}
    drift_audit = compute_zero_drift_audit(ordered_ms)

    lz_cont_b = (
        int(classical_summary["lzma_9"]["compressed_bytes"])
        if (classical_summary and "lzma_9" in classical_summary)
        else None
    )
    lz_cont_raw = int(classical_summary["raw_bytes"]) if (classical_summary and "raw_bytes" in classical_summary) else None
    proj_1gb = compute_1gb_and_breakeven_projection(
        final_m,
        keep_ratio=arm_spec.keep_ratio,
        lzma9_continuous_bytes=lz_cont_b,
        lzma9_continuous_raw_bytes=lz_cont_raw,
    )

    # Also compute exact vs continuous 64 MiB-dict lzma-9 factor at final milestone
    vs_lz_continuous = None
    if lz_cont_b and final_m:
        vs_lz_continuous = round(lz_cont_b / max(1, int(final_m["est_compressed_bytes"])), 4)

    all_ac_sha_exact = all(bool(v.get("sha256_exact", False)) for v in ac_verifications.values())
    all_ac_bpb_close = all(bool(v.get("bpb_match_within_0005", False)) for v in ac_verifications.values())

    return {
        "arm_name": arm_spec.name,
        "canonical_key": arm_spec.canonical_key,
        "keep_ratio": arm_spec.keep_ratio,
        "batch_size": arm_spec.batch_size,
        "chunk_tokens": arm_spec.chunk_tokens,
        "tile_tokens": arm_spec.tile_tokens,
        "resumed_from_milestone": resumed_from_milestone,
        "completed_milestones": len(ordered_ms),
        "total_milestones": n_ms,
        "status": "complete" if len(ordered_ms) == n_ms else "partial",
        "final": final_m,
        "vs_lzma9_continuous_64mb_factor": vs_lz_continuous,
        "all_bpe_exact": bool(all_bpe_exact_ever),
        "all_finite": bool(all_finite_ever),
        "peak_vram_max_mb": round(peak_vram_max_ever, 2),
        "ac_bitexact_verifications": ac_verifications,
        "ac_all_sha256_exact": bool(all_ac_sha_exact) if ac_verifications else None,
        "ac_all_bpb_within_0005": bool(all_ac_bpb_close) if ac_verifications else None,
        "drift_audit": drift_audit,
        "scaling_1gb_and_breakeven": proj_1gb,
        "milestones": milestones_out,
    }


# ---------------------------------------------------------------------------
# 9. Pure-CPU 2-Layer Mock LM & Exact Bijection Tokenizer (for `--cpu-smoke`)
# ---------------------------------------------------------------------------


class _ExactBytePairMockTokenizer:
    """100% bijective pure-CPU UTF-8 subword tokenizer (`decode(encode(s)) == s`)."""

    _COMMON_SUBWORDS: tuple[bytes, ...] = (
        # Frequent 4-byte ASCII tokens
        b"    ", b"the ", b"and ", b"tion", b"ing ", b"def ", b"self", b"None", b"True", b"true",
        b"2026", b"http", b"gRPC", b"json", b"null", b"from", b"for ", b"with", b"that", b"this",
        # Frequent 3-byte ASCII tokens
        b"ing", b"the", b"and", b"ent", b"ion", b"for", b"tio", b"has", b"not", b"com", b"pro",
        b"res", b"int", b"str", b"def", b"ret", b"val", b"key", b"log", b"lat", b"svc", b"cpu",
        # Frequent 2-byte ASCII tokens
        b"th", b"he", b"in", b"er", b"an", b"re", b"on", b"at", b"en", b"nd", b"ti", b"es",
        b"or", b"te", b"of", b"ed", b"is", b"it", b"al", b"ar", b"st", b"to", b"nt", b"ng",
        b"se", b"ha", b"as", b"ou", b"io", b"le", b"ve", b"co", b"me", b"de", b"hi", b"ri",
        b"ro", b"ic", b"ne", b"ea", b"ra", b"ce", b"li", b"ch", b"ll", b"be", b"ma", b"si",
        b"om", b"ur", b"ca", b"el", b"ta", b"la", b"ns", b"di", b"fo", b"ho", b"pe", b"ec",
        b"pr", b"no", b"ct", b"us", b"ac", b"ot", b"il", b"tr", b"ly", b"nc", b"et", b"ut",
        b"ss", b"so", b"rs", b"un", b"lo", b"wa", b"ge", b"ie", b"wh", b"ee", b"wi", b"em",
        b"ad", b"ol", b"rt", b"po", b"we", b"na", b"ul", b"ni", b"ts", b"mo", b"ow", b"pa",
        b"  ", b"\n ", b'":', b'",', b'{"', b'"}', b": ", b", ", b"00", b"20", b"10", b"==",
        b"lf", b"tu", b"rn", b"__", b"()", b"[]", b"->",
        b"0.", b"1.", b"2.", b"3.", b"4.", b"5.", b"6.", b"7.",
    )

    def __init__(self) -> None:
        uniq: list[bytes] = []
        seen: set[bytes] = set()
        for p in self._COMMON_SUBWORDS:
            if 2 <= len(p) <= 4 and p not in seen and all(b < 128 for b in p):
                seen.add(p)
                uniq.append(p)
        self._id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)] + uniq
        self._by_len: dict[int, dict[bytes, int]] = {2: {}, 3: {}, 4: {}}
        for i, p in enumerate(uniq):
            self._by_len[len(p)][p] = 256 + i
        self.vocab_size = len(self._id_to_bytes)
        self.bos_token_id = 0
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        n = len(raw)
        out: list[int] = []
        i = 0
        m4, m3, m2 = self._by_len[4], self._by_len[3], self._by_len[2]
        while i < n:
            rem = n - i
            if rem >= 4:
                pid = m4.get(raw[i : i + 4])
                if pid is not None:
                    out.append(pid)
                    i += 4
                    continue
            if rem >= 3:
                pid = m3.get(raw[i : i + 3])
                if pid is not None:
                    out.append(pid)
                    i += 3
                    continue
            if rem >= 2:
                pid = m2.get(raw[i : i + 2])
                if pid is not None:
                    out.append(pid)
                    i += 2
                    continue
            out.append(raw[i])
            i += 1
        return out

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        tbl = self._id_to_bytes
        return b"".join(tbl[int(t)] for t in ids).decode("utf-8")


class _MockKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v
        self.is_initialized = True


class _Mock2LayerCache:
    def __init__(self, layers: list[_MockKVLayer]) -> None:
        self.layers = layers

    def get_seq_length(self) -> int:
        if self.layers and isinstance(self.layers[0].keys, torch.Tensor):
            return int(self.layers[0].keys.shape[-2])
        return 0


class _MockCausalBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.H = num_heads
        self.D = d_model // num_heads
        self.d_model = d_model
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff, bias=False)
        self.ff2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_layer: _MockKVLayer | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, _MockKVLayer | None]:
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, T, self.H, self.D).transpose(1, 2)
        k_new = self.wk(h).view(B, T, self.H, self.D).transpose(1, 2)
        v_new = self.wv(h).view(B, T, self.H, self.D).transpose(1, 2)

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
            q_idx = torch.arange(T, device=x.device).view(1, 1, T, 1)
            k_idx = torch.arange(L_kv, device=x.device).view(1, 1, 1, L_kv)
            scores = scores.masked_fill(~(k_idx <= (past_len + q_idx)), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.wo(ctx)
        x = x + self.ff2(torch.nn.functional.silu(self.ff1(self.norm2(x))))
        return x, out_layer


class _Mock2LayerBackbone(nn.Module):
    def __init__(self, vocab_size: int = 384, d_model: int = 32, num_heads: int = 2, d_ff: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            _MockCausalBlock(d_model, num_heads, d_ff),
            _MockCausalBlock(d_model, num_heads, d_ff),
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: _Mock2LayerCache | None = None,
        use_cache: bool = False,
    ) -> Any:
        x = self.emb(input_ids)
        new_layers: list[_MockKVLayer] = []
        for idx, blk in enumerate(self.layers):
            pl = past_key_values.layers[idx] if (past_key_values is not None and idx < len(past_key_values.layers)) else None
            x, nl = blk(x, past_layer=pl, use_cache=use_cache)
            if use_cache and nl is not None:
                new_layers.append(nl)
        h = self.norm(x)
        cache_out = _Mock2LayerCache(new_layers) if use_cache else None
        return SimpleNamespace(last_hidden_state=h, past_key_values=cache_out)


class Mock2LayerBatchedLM(nn.Module):
    """Pure-CPU 2-layer split causal LM (`model.model` + `model.lm_head`) for `--cpu-smoke` & tests."""

    def __init__(self, vocab_size: int = 384, d_model: int = 32, num_heads: int = 2, d_ff: int = 64, seed: int = 20261227) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(vocab_size=vocab_size, hidden_size=d_model, num_hidden_layers=2)
        self.model = _Mock2LayerBackbone(vocab_size=vocab_size, d_model=d_model, num_heads=num_heads, d_ff=d_ff)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: _Mock2LayerCache | None = None,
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
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


def run_cpu_smoke(out_path: str, *, verbose: bool = True) -> dict[str, Any]:
    """End-to-end pure-CPU smoke test (< 15s, zero CUDA calls) exercising EVERY pipeline stage:
      1. 5-domain non-repeating streaming corpus generator (`60 KB` = 3 × `20 KB` milestones)
      2. Exact BPE bijection (`all_bpe_exact=True`)
      3. Streaming `lzma -9` (64 MiB dict) + `gzip -9` with live `SHA-256 == EXACT`
      4. Analytical VRAM estimator (`< 5.0 GB` checks for `full_4b` & `logic_050`)
      5. Mock 2-layer batched tiled prefill micro-sweep + 3-milestone run
      6. Live bit-exact `ArithmeticCodec` `SHA-256` round-trip (`|ac_payload_bpb - shannon_bpb| < 0.005`)
      7. Mid-run atomic JSON checkpoint + `--resume` exact equivalence proof!
    """
    t0 = time.perf_counter()
    if verbose:
        print("\n=== [Stage D-15 (Track C-2p): Pure-CPU Full-Pipeline Smoke Test] ===", flush=True)

    tok = _ExactBytePairMockTokenizer()
    model = Mock2LayerBatchedLM(vocab_size=tok.vocab_size, d_model=16, num_heads=2, d_ff=32)
    model.eval()

    smoke_total = 45_000
    smoke_ms = 15_000

    def _gen_factory() -> StreamingMultiDomainGenerator:
        return StreamingMultiDomainGenerator(
            ROOT,
            total_bytes=smoke_total,
            milestone_bytes=smoke_ms,
            seed=20261227,
            use_disk_corpora=True,
        )

    # 1. VRAM estimator audit for real RTX 4070 configs
    vram_estimates = {
        "full_4b_b8_chunk512_tile512": estimate_vram_budget_mb(batch_size=8, chunk_tokens=512, tile_tokens=512, keep_ratio=1.0),
        "full_4b_b8_chunk2048_tile512": estimate_vram_budget_mb(batch_size=8, chunk_tokens=2048, tile_tokens=512, keep_ratio=1.0),
        "full_4b_b4_chunk4096_tile512": estimate_vram_budget_mb(batch_size=4, chunk_tokens=4096, tile_tokens=512, keep_ratio=1.0),
        "full_4b_b8_chunk4096_tile512": estimate_vram_budget_mb(batch_size=8, chunk_tokens=4096, tile_tokens=512, keep_ratio=1.0),
        "logic_050_bf16_b8_chunk2048": estimate_vram_budget_mb(batch_size=8, chunk_tokens=2048, tile_tokens=512, keep_ratio=0.50, mlp_weight_format="bf16"),
        "logic_050_marlin_b8_chunk2048": estimate_vram_budget_mb(batch_size=8, chunk_tokens=2048, tile_tokens=512, keep_ratio=0.50, mlp_weight_format="marlin_int4"),
    }
    assert vram_estimates["full_4b_b8_chunk2048_tile512"]["fits_under_5gb"] is True
    assert vram_estimates["full_4b_b4_chunk4096_tile512"]["fits_under_5gb"] is True
    assert vram_estimates["logic_050_marlin_b8_chunk2048"]["fits_under_5gb"] is True

    # 2. Streaming classical baselines
    classical = benchmark_classical_streaming(_gen_factory, verify_sha256=True, verbose=verbose)
    assert classical["lzma_9"]["sha256_exact"] is True
    assert classical["gzip_9"]["sha256_exact"] is True

    # 3. Micro-sweep on first 2 KB
    g0 = _gen_factory()
    ch0, _ = g0.next_milestone()
    g0.close()
    sample_raw = _trim_exact_utf8_bytes(ch0, 2048)
    sample_toks = tok.encode(sample_raw.decode("utf-8"), add_special_tokens=False)
    micro_sweep = run_prefill_vram_micro_sweep(
        model,
        sample_toks,
        len(sample_raw),
        bos_token_id=0,
        lm_head_max_rows=64,
        configs=[
            ("b4_chunk64_tile64", 4, 64, 64),
            ("b4_chunk128_tile64", 4, 128, 64),
            ("b2_chunk256_tile64", 2, 256, 64),
        ],
        verbose=verbose,
    )

    # 4. Full uninterrupted 3-milestone run + AC bit-exact SHA-256 verification (2 KB payload, n_streams=1 -> delta < 0.005)
    arm_spec = ArmSpec(
        name="cpu_smoke_mock2l_b4_chunk128",
        canonical_key="cpu_smoke",
        keep_ratio=1.0,
        batch_size=4,
        chunk_tokens=128,
        tile_tokens=64,
    )
    full_res = run_batched_streaming_arm(
        model,
        tok,
        _gen_factory,
        arm_spec=arm_spec,
        classical_per_milestone=classical["per_milestone"],
        classical_summary=classical,
        bos_token_id=0,
        lm_head_max_rows=64,
        ac_verify_bytes=2048,
        ac_verify_top_k=0,
        ac_verify_streams=1,
        ac_verify_milestones=(1, 3),
        verbose=verbose,
    )
    assert full_res["all_bpe_exact"] is True
    assert full_res["all_finite"] is True
    assert full_res["ac_all_sha256_exact"] is True
    assert full_res["ac_all_bpb_within_0005"] is True

    # 5. Checkpoint / Resume verification (simulate stop after milestone 1 -> resume milestones 2..3!)
    interrupted: dict[str, Any] = {}

    class _StopAfter1(RuntimeError):
        pass

    def _cb_stop(mkey: str, _entry: dict[str, Any], payload: dict[str, Any]) -> None:
        interrupted.clear()
        interrupted.update(payload)
        _save_merged_atomic(out_path, "cpu_smoke_resume_checkpoint", payload)
        if len(payload["milestones"]) == 1:
            raise _StopAfter1()

    try:
        run_batched_streaming_arm(
            model,
            tok,
            _gen_factory,
            arm_spec=arm_spec,
            classical_per_milestone=classical["per_milestone"],
            classical_summary=classical,
            bos_token_id=0,
            lm_head_max_rows=64,
            ac_verify_bytes=0,
            on_milestone_done=_cb_stop,
            verbose=False,
        )
    except _StopAfter1:
        pass

    resumed_res = run_batched_streaming_arm(
        model,
        tok,
        _gen_factory,
        arm_spec=arm_spec,
        classical_per_milestone=classical["per_milestone"],
        classical_summary=classical,
        bos_token_id=0,
        lm_head_max_rows=64,
        ac_verify_bytes=0,
        existing_arm_state=interrupted,
        verbose=False,
    )
    assert resumed_res["resumed_from_milestone"] == 1
    assert abs(resumed_res["final"]["shannon_bits_cumulative"] - full_res["final"]["shannon_bits_cumulative"]) < 1e-2
    assert resumed_res["final"]["est_compressed_bytes"] == full_res["final"]["est_compressed_bytes"]
    assert resumed_res["final"]["tokens_processed"] == full_res["final"]["tokens_processed"]

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "mode": "cpu_smoke",
        "status": "passed",
        "elapsed_s": elapsed_s,
        "vram_estimates_rtx4070": vram_estimates,
        "classical_baselines": classical,
        "micro_sweep": micro_sweep,
        "arm_result": full_res,
        "resume_exact_match": True,
    }
    _save_merged_atomic(out_path, "cpu_smoke_report", report)
    if verbose:
        print(
            f"\n[CPU SMOKE PASSED in {elapsed_s:.2f}s] all_bpe_exact=True | "
            f"ac_sha256_exact=True | ac_bpb_delta<0.005=True | resume_match=True -> {out_path}",
            flush=True,
        )
    return report


# ---------------------------------------------------------------------------
# 10. CLI Entrypoint (Lazy-Loads GPU Engine AFTER Argparse for Pure-CPU Safety)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Stage D-15 (Track C-2p): 100 MB–1 GB Batched Streaming Compression Roofline, "
            "Zero-Drift Audit & Live Bit-Exact SHA-256 Verification (< 5.0 GB VRAM)"
        )
    )
    ap.add_argument("--model-dir", default="/home/rdcdt/models/Qwen3.5-4B")
    ap.add_argument("--total-bytes", type=int, default=DEFAULT_TOTAL_BYTES, help="Total bytes to compress (default: 100,000,000; set 1000000000 for 1 GB)")
    ap.add_argument("--milestone-bytes", type=int, default=DEFAULT_MILESTONE_BYTES, help="Checkpoint milestone interval in bytes (default: 10,000,000 = 10 MB)")
    ap.add_argument("--seed", type=int, default=20261227, help="Deterministic corpus stream seed")
    ap.add_argument(
        "--arms",
        default="full_4b,logic_050",
        help=f"Comma-separated GPU arms to run (subset of {list(SUPPORTED_ARM_NAMES)})",
    )
    ap.add_argument("--batch-size", type=int, default=8, help="Concurrent batched prefill streams B (default: 8)")
    ap.add_argument("--chunk-tokens", type=int, default=2048, help="Context reset chunk length per stream (default: 2048; 4096 also supported)")
    ap.add_argument("--tile-tokens", type=int, default=512, help="Prefill tile length per forward pass (default: 512)")
    ap.add_argument("--lm-head-max-rows", type=int, default=128, help="Max B*slice rows projected through lm_head at once (default: 128 -> <=122 MB FP32)")
    ap.add_argument("--logic-weight-format", default="auto", choices=("auto", "bf16", "marlin_int4"), help="Weight format for Logic-Only sliced MLPs (default: auto, enforcing <4.85 GB VRAM)")
    ap.add_argument("--calib-tokens", type=int, default=4096, help="Disjoint Logic/Code/JSON calibration tokens for LogicOnlyMLPPruner")
    ap.add_argument("--ac-verify-bytes", type=int, default=4096, help="Payload size (bytes) for live bit-exact ArithmeticCodec SHA-256 verification at MB_1/MB_50/MB_100 (default: 4096; 16384 also supported)")
    ap.add_argument("--ac-verify-topk", type=int, default=0, help="Top-K for live AC verification (0 = exact Full-V 2^28 CDF for <0.005 bpb match)")
    ap.add_argument("--skip-micro-sweep", action="store_true", help="Skip the 30-second startup VRAM & throughput micro-sweep")
    ap.add_argument("--classical-only", action="store_true", help="Run streaming classical baselines only (pure CPU)")
    ap.add_argument("--cpu-smoke", action="store_true", help="Run full-pipeline pure-CPU smoke test (< 15s, zero CUDA)")
    ap.add_argument("--resume", action="store_true", help="Resume cleanly from last completed 10 MB atomic JSON checkpoint")
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2p_100mb_1gb_scaling.json"),
    )
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        smoke_out = args.out
        if smoke_out == os.path.join(ROOT, "results", "intelligence", "qwen35_track_c2p_100mb_1gb_scaling.json"):
            smoke_out = os.path.join(tempfile.gettempdir(), "qwen35_track_c2p_cpu_smoke.json")
        run_cpu_smoke(smoke_out, verbose=True)
        return

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_specs = [
        resolve_arm_spec(
            a,
            default_batch_size=int(args.batch_size),
            default_chunk_tokens=int(args.chunk_tokens),
            default_tile_tokens=int(args.tile_tokens),
            logic_weight_format=args.logic_weight_format,
        )
        for a in arm_names
    ]

    t_all = time.perf_counter()

    def _gen_factory() -> StreamingMultiDomainGenerator:
        return StreamingMultiDomainGenerator(
            ROOT,
            total_bytes=int(args.total_bytes),
            milestone_bytes=int(args.milestone_bytes),
            seed=int(args.seed),
            use_disk_corpora=True,
        )

    probe_gen = _gen_factory()
    corpus_sig = probe_gen.config_signature()
    probe_gen.close()

    print(
        f"\n=== [Stage D-15 (Track C-2p): {args.total_bytes / 1e6:.1f} MB ({args.total_bytes:,} B) "
        f"Batched Streaming Scaling & Zero-Drift Audit] ===",
        flush=True,
    )

    existing_doc = _load_json_if_exists(args.out) if args.resume else {}
    if args.resume and existing_doc.get("corpus_config"):
        prev_cfg = existing_doc["corpus_config"]
        for k in ("total_bytes", "milestone_bytes", "seed"):
            if prev_cfg.get(k) != corpus_sig.get(k):
                raise ValueError(
                    f"--resume config mismatch on {k}: existing={prev_cfg.get(k)} vs current={corpus_sig.get(k)}"
                )

    _save_merged_atomic(args.out, "corpus_config", corpus_sig)

    # Pre-flight analytical VRAM budget table
    vram_plan = {
        spec.name: estimate_vram_budget_mb(
            batch_size=spec.batch_size,
            chunk_tokens=spec.chunk_tokens,
            tile_tokens=spec.tile_tokens,
            keep_ratio=spec.keep_ratio,
            mlp_weight_format=spec.logic_weight_format,
            lm_head_max_rows=int(args.lm_head_max_rows),
        )
        for spec in arm_specs
    }
    _save_merged_atomic(args.out, "vram_budget_plan", vram_plan)
    for aname, vp in vram_plan.items():
        print(
            f"  [VRAM Plan | {aname:22s}] est={vp['estimated_peak_vram_mb']:.0f} MB "
            f"(weights={vp['weights_mb']:.0f} + KV={vp['kv_cache_mb']:.0f} + GDN={vp['gdn_state_mb']:.0f} "
            f"+ logits={vp['logits_slice_mb']:.0f} + act={vp['activations_mb']:.0f}) | <5GB={vp['fits_under_5gb']}",
            flush=True,
        )

    # 1. Streaming Classical Baselines (`lzma -9` 64 MiB dict, `gzip -9`, optional `zstd -19`)
    cached_cls = existing_doc.get("classical_baselines") if args.resume else None
    if (
        isinstance(cached_cls, dict)
        and int(cached_cls.get("raw_bytes", -1)) == int(args.total_bytes)
        and isinstance(cached_cls.get("lzma_9"), dict)
        and cached_cls["lzma_9"].get("sha256_exact") is True
    ):
        classical = cached_cls
        print("  [RESUME] Reusing cached streaming classical baselines (lzma-9 64MB dict / gzip-9).", flush=True)
    else:
        print("\n=== [Part 1: Streaming Classical Baselines (lzma -9 64MB dict, gzip -9, zstd -19)] ===", flush=True)
        classical = benchmark_classical_streaming(_gen_factory, verify_sha256=True, verbose=True)
        _save_merged_atomic(args.out, "classical_baselines", classical)

    lz_c = classical["lzma_9"]
    gz_c = classical["gzip_9"]
    print(
        f"  [lzma_9 64MB] {lz_c['compressed_bytes']:,} B ({lz_c['compression_ratio']:.2f}x, "
        f"{lz_c['bits_per_byte']:.4f} bpb) | enc={lz_c['encode_s']:.1f}s | SHA256={lz_c['sha256_exact']} | "
        f"realistic_non_repeating={lz_c['ratio_realistic_non_repeating']}",
        flush=True,
    )
    print(
        f"  [gzip_9     ] {gz_c['compressed_bytes']:,} B ({gz_c['compression_ratio']:.2f}x, "
        f"{gz_c['bits_per_byte']:.4f} bpb) | enc={gz_c['encode_s']:.1f}s | SHA256={gz_c['sha256_exact']}",
        flush=True,
    )

    if args.classical_only:
        _save_merged_atomic(args.out, "summary", {
            "status": "classical_only_complete",
            "total_bytes": int(args.total_bytes),
            "corpus_sha256": classical["corpus_sha256"],
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        })
        print(f"\n[Stage D-15 classical-only COMPLETE] -> {args.out}", flush=True)
        return

    # 2. Lazy-load GPU Qwen3.5-4B Marlin W4/W8 engine
    from eval_track_c2f_logic_only_compressor import build_logic_calibration_corpus
    from fast_qwen35_engine import load_fast_qwen35_marlin
    from qwen35_logic_only_pruner import LogicOnlyMLPPruner
    from qwen35_turbo_codec import apply_physically_sliced_logic_mlps, restore_physically_sliced_logic_mlps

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
    dev = _infer_model_device(model)
    bos_id = (
        int(tok.bos_token_id)
        if isinstance(tok.bos_token_id, int)
        else (int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 0)
    )

    # 3. 30-second VRAM & Throughput Micro-Sweep on 16,384 tokens from milestone 1
    if not args.skip_micro_sweep:
        print("\n=== [Part 2: Startup VRAM & Throughput Micro-Sweep (< 5.0 GB Guard)] ===", flush=True)
        g_sw = _gen_factory()
        ch_sw, _ = g_sw.next_milestone()
        g_sw.close()
        raw_sw = _trim_exact_utf8_bytes(ch_sw, min(65536, len(ch_sw)))
        toks_sw = tok.encode(raw_sw.decode("utf-8"), add_special_tokens=False)[:16384]
        raw_sw_exact = tok.decode(toks_sw, skip_special_tokens=False, clean_up_tokenization_spaces=False).encode("utf-8")
        msweep = run_prefill_vram_micro_sweep(
            model,
            toks_sw,
            len(raw_sw_exact),
            keep_ratio=1.0,
            mlp_weight_format="marlin_int4",
            bos_token_id=bos_id,
            lm_head_max_rows=int(args.lm_head_max_rows),
            verbose=True,
        )
        _save_merged_atomic(args.out, "prefill_vram_micro_sweep", msweep)
        _cleanup_device(dev)

    # Calibrate LogicOnlyMLPPruner once if any arm uses keep_ratio < 1.0
    pruner: Any = None
    if any(s.keep_ratio < 0.999 for s in arm_specs):
        print("\n=== [Calibrating LogicOnlyMLPPruner (Disjoint 4,096t Logic/Code/JSON Trace)] ===", flush=True)
        _cleanup_device(dev)
        _, calib_ids, calib_prov = build_logic_calibration_corpus(tok, root=ROOT, target_tokens=int(args.calib_tokens))
        pruner = LogicOnlyMLPPruner(model)
        calib_stats = pruner.calibrate(calib_ids, chunk_size=512, max_ridge_samples=1536, is_hybrid_qwen35=True)
        _save_merged_atomic(args.out, "logic_pruner_calibration", {"provenance": calib_prov, "stats": calib_stats})
        _cleanup_device(dev)

    arms_results: dict[str, Any] = dict(existing_doc.get("neural_streaming_arms", {})) if args.resume else {}

    for spec in arm_specs:
        print(
            f"\n=== [Part 3: Batched Streaming Arm `{spec.name}` "
            f"(keep={spec.keep_ratio:.2f}, B={spec.batch_size}, chunk={spec.chunk_tokens}, tile={spec.tile_tokens})] ===",
            flush=True,
        )
        restore_recs: list[Any] = []
        swap_info: dict[str, Any] | None = None
        try:
            if spec.keep_ratio < 0.999:
                assert pruner is not None
                safe_fmt, safe_est = choose_safe_logic_weight_format(
                    requested_format=spec.logic_weight_format,
                    keep_ratio=spec.keep_ratio,
                    batch_size=spec.batch_size,
                    chunk_tokens=spec.chunk_tokens,
                    tile_tokens=spec.tile_tokens,
                    lm_head_max_rows=int(args.lm_head_max_rows),
                )
                print(
                    f"  [Logic-Only Swap] keep={spec.keep_ratio:.2f}, format={safe_fmt}, "
                    f"est_peak_vram={safe_est['estimated_peak_vram_mb']:.0f} MB",
                    flush=True,
                )
                _cleanup_device(dev)
                swap_info, restore_recs = apply_physically_sliced_logic_mlps(
                    pruner,
                    keep_ratio=spec.keep_ratio,
                    repair_mode="ridge_repaired",
                    weight_format=safe_fmt,
                )
                _cleanup_device(dev)

            prev_arm = arms_results.get(spec.name) if args.resume else None

            def _on_ms(_mkey: str, _entry: dict[str, Any], payload: dict[str, Any], _aname: str = spec.name) -> None:
                if swap_info is not None:
                    payload["logic_swap_info"] = swap_info
                arms_results[_aname] = payload
                _save_merged_atomic(args.out, "neural_streaming_arms", arms_results)

            arm_res = run_batched_streaming_arm(
                model,
                tok,
                _gen_factory,
                arm_spec=spec,
                classical_per_milestone=classical.get("per_milestone"),
                classical_summary=classical,
                bos_token_id=bos_id,
                lm_head_max_rows=int(args.lm_head_max_rows),
                ac_verify_bytes=int(args.ac_verify_bytes),
                ac_verify_top_k=int(args.ac_verify_topk),
                existing_arm_state=prev_arm,
                on_milestone_done=_on_ms,
                verbose=True,
            )
            if swap_info is not None:
                arm_res["logic_swap_info"] = swap_info
            arms_results[spec.name] = arm_res
            _save_merged_atomic(args.out, "neural_streaming_arms", arms_results)
        finally:
            if restore_recs and pruner is not None:
                restore_physically_sliced_logic_mlps(pruner, restore_recs)
            _cleanup_device(dev)

    # Final comparative summary
    comparison: dict[str, Any] = {}
    for aname, ares in arms_results.items():
        fin = ares.get("final", {})
        if not fin:
            continue
        comparison[aname] = {
            "bytes_processed": fin["bytes_processed"],
            "tokens_processed": fin["tokens_processed"],
            "bpb": fin["bpb"],
            "ratio": fin["ratio"],
            "lzma9_continuous_ratio": classical["lzma_9"]["compression_ratio"],
            "vs_lzma9_continuous_factor": ares.get("vs_lzma9_continuous_64mb_factor"),
            "vs_lzma9_blockwise_factor": fin["vs_lzma9_factor"],
            "forward_tok_per_s": fin["forward_tok_per_s"],
            "e2e_tok_per_s": fin["e2e_tok_per_s"],
            "peak_vram_max_mb": ares["peak_vram_max_mb"],
            "all_finite": ares["all_finite"],
            "all_bpe_exact": ares["all_bpe_exact"],
            "ac_all_sha256_exact": ares.get("ac_all_sha256_exact"),
            "ac_all_bpb_within_0005": ares.get("ac_all_bpb_within_0005"),
            "est_1gb_forward_min": ares.get("scaling_1gb_and_breakeven", {}).get("scale_projections", {}).get("1GB", {}).get("est_forward_wall_min"),
            "est_1gb_e2e_min": ares.get("scaling_1gb_and_breakeven", {}).get("scale_projections", {}).get("1GB", {}).get("est_e2e_wall_min"),
            "breakeven_w4all_gb": ares.get("scaling_1gb_and_breakeven", {}).get("breakeven_vs_lzma9_w4all_total", {}).get("breakeven_corpus_gb"),
        }

    _, overall_peak_vram = _vram_stats_mb(dev)
    _save_merged_atomic(args.out, "summary", {
        "status": "complete",
        "total_bytes": int(args.total_bytes),
        "corpus_sha256": classical["corpus_sha256"],
        "arm_comparison": comparison,
        "peak_vram_mb": overall_peak_vram,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    })
    print(
        f"\n[Stage D-15 Track C-2p COMPLETE] Peak VRAM={overall_peak_vram:.1f} MB | "
        f"Elapsed={time.perf_counter() - t_all:.1f}s -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
