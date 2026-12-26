"""Stage D-5 (`Track C-2f`): Knowledge-Cleaned Logic-Only Tiny Model for Compression —
Attention-Preserving Structured MLP Trimming + Closed-Form Ridge Subspace Repair
(`qwen35_logic_only_pruner.py`).

Core thesis:
  In hybrid `Qwen3.5-4B` (`4.206B` tied params; `3.570B` non-embedding body), the `32` SwiGLU MLP
  FFN blocks account for **`2.265B` parameters (`63.44%` of the non-embedding body)** — storing
  vast factual world knowledge (Geva et al., 2021) — while the **`24` Gated-DeltaNet + `8` Full-
  Attention** logic/copying backbone accounts for only `1.305B` parameters (`36.56%`).
  For lossless data compression of structured logs, source code, and cross-referenced archives,
  in-context copying, syntax induction, and algorithmic structure matter far more than memorized
  world trivia.

This module implements zero-gradient, zero-OOM structured MLP trimming + closed-form Ridge repair
compatible with BOTH BF16 `nn.Linear` AND `MarlinLinear` INT4 (`fast_qwen35_engine.py`) on 8 GB GPUs:
  1. `compute_pruned_qwen35_footprint(mlp_keep_ratio)`:
     Exact parameter counts & INT4/INT8/BF16 disk-size accounting (`MB` / `GB`) for `Qwen3.5-4B`
     across any `mlp_keep_ratio in (0, 1]`, keeping 100% of `24 GDN + 8 Full-Attn` intact.
  2. `LogicOnlyMLPPruner`:
     - **Single-pass calibration:** Collects exact Wanda/LayerTrim output-contribution importance
       `score[l, j] = sqrt(E[a_l[:, j]^2]) * ||W_down_l[:, j]||_2` on a strictly disjoint
       Logic/Code/JSON calibration stream (`~4,096` tokens) plus evenly strided CPU FP16 activation
       snapshots `A_calib[l]` (`[N_ridge, d_ff]`) for zero-re-forward Ridge sweeps.
     - **Structured neuron selection (`logic_wanda` vs `random` control):**
       Selects the top `k = round(keep_ratio * d_ff)` logic-essential neurons `K` per layer.
     - **Closed-form residual Ridge subspace repair (`fit_ridge_mlp_repair`, `< 0.1s/layer`):**
       Solves in FP32 around the kept pretrained columns `W0_K = W_down[:, K]`:
         `Delta_W = argmin ||A_K @ Delta_W - R||_F^2 + lam * ||Delta_W||_F^2`,
         where `R = A_D @ W_down[:, D]^T = Y - A_K @ W0_K^T`,
       automatically choosing primal `[k, k]` (`k <= N`) or exact Woodbury dual `[N, N]` (`k > N`)
       with trace-normalized Tikhonov regularization `lam`, producing physically parameter-free
       repaired weights `W_down_repaired = W0_K + Delta_W^T` of exact shape `[d_model, k]`!
     - **`LogicPrunedMLPWrapper` & `PhysicallySlicedSwiGLUMLP`:**
       Drop-in zero-OOM wrapper for live `MarlinLinear` / `nn.Linear` models (keeping `orig_mlp`
       restorable for multi-ratio sweeps on 8 GB VRAM) AND exact physically sliced `[k, d]` / `[d, k]`
       module builder verified bit-identical (`atol=1e-5`).
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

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

try:
    from marlin_qwen3 import MarlinLinear, dequantize_marlin_weight_nk  # noqa: E402
except Exception:  # pragma: no cover
    MarlinLinear = None  # type: ignore[assignment,misc]
    dequantize_marlin_weight_nk = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Exact Physical Parameter & Disk-Size Accounting for Qwen3.5-4B
# ---------------------------------------------------------------------------

QWEN35_4B_ARCH: dict[str, int] = {
    "vocab_size": 248320,
    "hidden_size": 2560,
    "intermediate_size": 9216,
    "num_hidden_layers": 32,
    "num_full_attn_layers": 8,
    "num_gdn_layers": 24,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}


def _marlin_int4_bytes(num_weights: int, group_size: int = 64, has_zp: bool = True) -> float:
    """Exact Marlin INT4 packed bytes: 0.5 B/wt + 2 B FP16/BF16 scale/group (+ 0.5 B int4 zp/group)."""
    n = float(num_weights)
    gs = float(group_size)
    overhead = (2.5 / gs) if has_zp else (2.0 / gs)
    return n * (0.5 + overhead)


def _marlin_int8_bytes(num_weights: int, group_size: int = 128) -> float:
    """Exact Marlin W8A16 packed bytes: 1.0 B/wt + 2 B FP16/BF16 scale/group."""
    return float(num_weights) * (1.0 + 2.0 / float(group_size))


def compute_pruned_qwen35_footprint(
    mlp_keep_ratio: float,
    *,
    arch: dict[str, int] | None = None,
    int4_group_size: int = 64,
    int8_group_size: int = 128,
) -> dict[str, Any]:
    """Compute exact parameter counts & physical deployment disk sizes (`MB` / `GB`) for `Qwen3.5-4B`
    at structured MLP neuron retention `mlp_keep_ratio in (0, 1]`.

    Verified to match `Qwen3_5ForCausalLM` parameter counts to the exact single parameter:
      - `embed_tokens` (tied with `lm_head`): `635,699,200`
      - `24` GDN `linear_attention` layers:   `1,011,356,160` (`42,139,840` / layer)
      - `8` Full-Attention layers (gated Q):  `293,605,376` (`36,700,672` / layer)
      - RMSNorms (`65 x 2560`):               `166,400`
      - `32` SwiGLU MLP blocks (at `1.00`):   `2,264,924,160` (`70,778,880` / layer)
      - Total non-embed body (at `1.00`):     `3,570,052,096`
      - Total tied model (at `1.00`):         `4,205,751,296`
    """
    ratio = float(mlp_keep_ratio)
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"mlp_keep_ratio must be in (0, 1], got {ratio}")

    a = dict(QWEN35_4B_ARCH)
    if arch:
        a.update({k: int(v) for k, v in arch.items()})

    V = a["vocab_size"]
    H = a["hidden_size"]
    D_ff_orig = a["intermediate_size"]
    L = a["num_hidden_layers"]
    L_full = a["num_full_attn_layers"]
    L_gdn = a["num_gdn_layers"]
    assert L_full + L_gdn == L, f"Layer count mismatch: {L_full} + {L_gdn} != {L}"

    D_ff_kept = max(1, int(round(ratio * D_ff_orig)))
    actual_keep_ratio = D_ff_kept / float(D_ff_orig)

    # 1. Embeddings / LM Head (tied in checkpoint)
    embed_params = V * H

    # 2. Full-Attention layers (gated q_proj: 2 * n_q_heads * head_dim)
    q_dim = a["num_attention_heads"] * a["head_dim"]
    kv_dim = a["num_key_value_heads"] * a["head_dim"]
    full_attn_2d_per_layer = (
        H * (2 * q_dim)  # q_proj (gated)
        + H * kv_dim     # k_proj
        + H * kv_dim     # v_proj
        + q_dim * H      # o_proj
    )
    full_attn_1d_per_layer = a["head_dim"] * 2  # q_norm + k_norm
    full_attn_2d_total = L_full * full_attn_2d_per_layer
    full_attn_1d_total = L_full * full_attn_1d_per_layer
    full_attn_params = full_attn_2d_total + full_attn_1d_total

    # 3. Gated-DeltaNet linear_attention layers
    key_dim = a["linear_num_key_heads"] * a["linear_key_head_dim"]
    val_dim = a["linear_num_value_heads"] * a["linear_value_head_dim"]
    conv_dim = 2 * key_dim + val_dim
    num_v_heads = a["linear_num_value_heads"]
    gdn_2d_per_layer = (
        H * conv_dim      # in_proj_qkv
        + H * val_dim     # in_proj_z
        + H * num_v_heads # in_proj_b
        + H * num_v_heads # in_proj_a
        + val_dim * H     # out_proj
    )
    gdn_1d_per_layer = (
        conv_dim * a["linear_conv_kernel_dim"]  # conv1d depthwise weights
        + num_v_heads                           # dt_bias
        + num_v_heads                           # A_log
        + a["linear_value_head_dim"]            # RMSNormGated weight
    )
    gdn_2d_total = L_gdn * gdn_2d_per_layer
    gdn_1d_total = L_gdn * gdn_1d_per_layer
    gdn_params = gdn_2d_total + gdn_1d_total

    # 4. LayerNorms (input_layernorm + post_attention_layernorm per layer + final norm)
    norms_params = (2 * L + 1) * H

    # Total attention + GDN + norms logic backbone (100% preserved!)
    logic_backbone_params = full_attn_params + gdn_params + norms_params
    logic_backbone_2d_params = full_attn_2d_total + gdn_2d_total
    logic_backbone_1d_params = full_attn_1d_total + gdn_1d_total + norms_params

    # 5. SwiGLU MLP blocks (gate_proj, up_proj, down_proj — pruned from D_ff_orig -> D_ff_kept)
    mlp_params_orig = L * 3 * H * D_ff_orig
    mlp_params_per_layer = 3 * H * D_ff_kept
    mlp_params_total = L * mlp_params_per_layer

    # Totals
    non_embed_body_params = logic_backbone_params + mlp_params_total
    non_embed_body_params_orig = logic_backbone_params + mlp_params_orig
    total_tied_params = embed_params + non_embed_body_params
    total_tied_params_orig = embed_params + non_embed_body_params_orig

    # Physical Disk Sizes (exact bytes -> MiB and decimal MB/GB)
    # Note: Report standard binary MB (1024^2 = MiB, matching all Track C-2/C-2c/C-2d scripts) AND GB (1024^3 = GiB).
    MIB = float(1024 ** 2)
    GIB = float(1024 ** 3)

    # Logic backbone: 2D projections in INT4 Marlin (except tiny in_proj_a/b kept BF16 -> 24*2*2560*32 = 3.93M params),
    # 1D norms/conv/dt_bias in BF16 (2 B/param)
    gdn_tiny_proj_params = L_gdn * 2 * H * num_v_heads  # in_proj_a & in_proj_b (out_features=32, not Marlin-64 aligned)
    logic_backbone_marlin_2d = logic_backbone_2d_params - gdn_tiny_proj_params
    logic_backbone_int4_bytes = (
        _marlin_int4_bytes(logic_backbone_marlin_2d, group_size=int4_group_size, has_zp=True)
        + 2.0 * float(gdn_tiny_proj_params + logic_backbone_1d_params)
    )
    mlp_int4_bytes = _marlin_int4_bytes(mlp_params_total, group_size=int4_group_size, has_zp=True)
    mlp_int4_bytes_orig = _marlin_int4_bytes(mlp_params_orig, group_size=int4_group_size, has_zp=True)

    body_int4_bytes = logic_backbone_int4_bytes + mlp_int4_bytes
    body_int4_bytes_orig = logic_backbone_int4_bytes + mlp_int4_bytes_orig

    embed_w8_bytes = _marlin_int8_bytes(embed_params, group_size=int8_group_size)
    embed_w4_bytes = _marlin_int4_bytes(embed_params, group_size=int4_group_size, has_zp=True)
    embed_bf16_bytes = 2.0 * float(embed_params)

    total_w4_body_w8_head_bytes = body_int4_bytes + embed_w8_bytes
    total_w4_body_w8_head_bytes_orig = body_int4_bytes_orig + embed_w8_bytes
    total_w4_all_bytes = body_int4_bytes + embed_w4_bytes
    total_w4_all_bytes_orig = body_int4_bytes_orig + embed_w4_bytes
    total_bf16_bytes = 2.0 * float(total_tied_params)
    total_bf16_bytes_orig = 2.0 * float(total_tied_params_orig)

    # Also compute Marlin-128 padded d_ff (for hardware kernel tile alignment at 0.15)
    d_ff_marlin128 = int(math.ceil(D_ff_kept / 128.0) * 128)

    return {
        "requested_keep_ratio": round(ratio, 4),
        "actual_keep_ratio": round(actual_keep_ratio, 6),
        "d_ff_orig": D_ff_orig,
        "d_ff_kept": D_ff_kept,
        "d_ff_pruned": D_ff_orig - D_ff_kept,
        "d_ff_marlin128_aligned": d_ff_marlin128,
        "params": {
            "embed_tokens_tied": embed_params,
            "lm_head_extra_untied": 0,
            "gdn_24_layers": gdn_params,
            "full_attn_8_layers": full_attn_params,
            "norms_and_misc": norms_params,
            "logic_backbone_total": logic_backbone_params,
            "mlp_32_layers": mlp_params_total,
            "mlp_per_layer": mlp_params_per_layer,
            "non_embed_body": non_embed_body_params,
            "total_tied": total_tied_params,
            "mlp_share_of_body_pct": round(100.0 * mlp_params_total / max(1, non_embed_body_params), 2),
            "logic_share_of_body_pct": round(100.0 * logic_backbone_params / max(1, non_embed_body_params), 2),
            "total_params_reduction_pct": round(
                100.0 * (1.0 - total_tied_params / float(total_tied_params_orig)), 2
            ),
            "body_params_reduction_pct": round(
                100.0 * (1.0 - non_embed_body_params / float(non_embed_body_params_orig)), 2
            ),
        },
        "disk_size": {
            "logic_backbone_int4_mb": round(logic_backbone_int4_bytes / MIB, 2),
            "mlp_int4_mb": round(mlp_int4_bytes / MIB, 2),
            "body_int4_mb": round(body_int4_bytes / MIB, 2),
            "body_int4_gb": round(body_int4_bytes / GIB, 4),
            "body_int4_bytes": int(round(body_int4_bytes)),
            "tied_embed_w8_mb": round(embed_w8_bytes / MIB, 2),
            "tied_embed_w4_mb": round(embed_w4_bytes / MIB, 2),
            "tied_embed_bf16_mb": round(embed_bf16_bytes / MIB, 2),
            "total_w4_body_w8_head_mb": round(total_w4_body_w8_head_bytes / MIB, 2),
            "total_w4_body_w8_head_gb": round(total_w4_body_w8_head_bytes / GIB, 4),
            "total_w4_body_w8_head_bytes": int(round(total_w4_body_w8_head_bytes)),
            "total_w4_all_mb": round(total_w4_all_bytes / MIB, 2),
            "total_w4_all_gb": round(total_w4_all_bytes / GIB, 4),
            "total_w4_all_bytes": int(round(total_w4_all_bytes)),
            "total_bf16_mb": round(total_bf16_bytes / MIB, 2),
            "total_bf16_gb": round(total_bf16_bytes / GIB, 4),
            "body_size_reduction_pct": round(
                100.0 * (1.0 - body_int4_bytes / body_int4_bytes_orig), 2
            ),
            "total_w4w8_size_reduction_pct": round(
                100.0 * (1.0 - total_w4_body_w8_head_bytes / total_w4_body_w8_head_bytes_orig), 2
            ),
            "total_w4all_size_reduction_pct": round(
                100.0 * (1.0 - total_w4_all_bytes / total_w4_all_bytes_orig), 2
            ),
            "total_bf16_size_reduction_pct": round(
                100.0 * (1.0 - total_bf16_bytes / total_bf16_bytes_orig), 2
            ),
        },
    }


def compute_breakeven_metrics(
    *,
    raw_bytes: int,
    nn_compressed_bytes: int,
    ref_compressed_bytes: int,
    model_bytes: int,
) -> dict[str, Any]:
    """Compute exact break-even raw corpus size where `model_bytes + nn_compressed <= ref_compressed`.

    Returns:
      - `bytes_saved_per_mb`: net bytes saved per 1 MiB (`1,048,576` raw bytes) over reference codec.
      - `breakeven_corpus_mb`: minimum raw corpus size in MiB to amortize `model_bytes` (or `None`
        if `nn_compressed_bytes >= ref_compressed_bytes`).
      - `breakeven_corpus_gb`: `breakeven_corpus_mb / 1024.0` (or `None`).
    """
    n_raw = max(1, int(raw_bytes))
    saved_bytes = int(ref_compressed_bytes) - int(nn_compressed_bytes)
    saved_frac = saved_bytes / float(n_raw)
    bytes_saved_per_mb = saved_frac * float(1024 ** 2)
    if bytes_saved_per_mb <= 0.0:
        return {
            "beats_ref": False,
            "bytes_saved_per_mb": round(bytes_saved_per_mb, 2),
            "breakeven_corpus_mb": None,
            "breakeven_corpus_gb": None,
        }
    be_mb = float(model_bytes) / bytes_saved_per_mb
    return {
        "beats_ref": True,
        "bytes_saved_per_mb": round(bytes_saved_per_mb, 2),
        "breakeven_corpus_mb": round(be_mb, 2),
        "breakeven_corpus_gb": round(be_mb / 1024.0, 4),
    }


# ---------------------------------------------------------------------------
# 2. Linear Weight Extraction & Physical Slicing (nn.Linear + MarlinLinear)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_linear_weight_fp32(mod: nn.Module, *, device: torch.device | str | None = None) -> torch.Tensor:
    """Extract dense FP32 `[out_features, in_features]` weight from `nn.Linear` or `MarlinLinear`."""
    if hasattr(mod, "qweight") and hasattr(mod, "scales") and dequantize_marlin_weight_nk is not None:
        w = dequantize_marlin_weight_nk(
            mod.qweight,
            mod.scales,
            mod.qzeros,
            int(mod.in_features),
            int(mod.out_features),
            int(mod.group_size),
            bool(mod.has_zp),
            torch.float32,
        )
        return w.to(device=device, dtype=torch.float32) if device is not None else w.float()
    if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor):
        w = mod.weight.detach()
        return w.to(device=device, dtype=torch.float32) if device is not None else w.float()
    raise TypeError(f"Unsupported linear module for weight extraction: {type(mod).__name__}")


def _infer_linear_device_dtype(mod: nn.Module) -> tuple[torch.device, torch.dtype]:
    if hasattr(mod, "scales") and isinstance(mod.scales, torch.Tensor):
        return mod.scales.device, mod.scales.dtype
    if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor):
        return mod.weight.device, mod.weight.dtype
    for p in mod.parameters():
        return p.device, p.dtype
    for b in mod.buffers():
        return b.device, b.dtype
    return torch.device("cpu"), torch.float32


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate `.layers` across `Qwen3_5ForCausalLM`, VLM wrappers, and mock CPU models."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model.layers
    if hasattr(inner, "layers"):
        return inner.layers
    raise AttributeError(f"Cannot locate decoder `.layers` on {type(model).__name__}")


def _infer_mlp_dims(mlp: nn.Module) -> tuple[int, int]:
    """Return `(hidden_size, intermediate_size)` for a SwiGLU MLP module."""
    if hasattr(mlp, "hidden_size") and hasattr(mlp, "intermediate_size"):
        return int(mlp.hidden_size), int(mlp.intermediate_size)
    down = getattr(mlp, "down_proj")
    if hasattr(down, "in_features") and hasattr(down, "out_features"):
        return int(down.out_features), int(down.in_features)
    w = getattr(down, "weight")
    return int(w.shape[0]), int(w.shape[1])


# ---------------------------------------------------------------------------
# 3. Closed-Form Residual Ridge Subspace Repair (Primal + Exact Woodbury Dual)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_ridge_mlp_repair(
    a_calib: torch.Tensor,
    w_down_full: torch.Tensor,
    keep_indices: torch.Tensor,
    *,
    ridge_alpha: float = 0.05,
    compute_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve exact closed-form residual Ridge repair for pruned SwiGLU `down_proj` in FP32.

    Given calibration intermediate activations `A` (`[N, d_ff]`), full `W_down` (`[d_model, d_ff]`),
    and kept neuron indices `K` (`[k]`), let `D = [0..d_ff) \\ K` be the pruned neurons.
    The exact pruning residual is:
        `R = Y - A_K @ W_down[:, K]^T = A_D @ W_down[:, D]^T`  (`[N, d_model]`).

    We solve the trace-normalized Tikhonov problem around `W0_K = W_down[:, K]`:
        `Delta_W = argmin ||A_K @ Delta_W - R||_F^2 + lam * ||Delta_W||_F^2`,
        `W_down_repaired = W0_K + Delta_W^T`  (`[d_model, k]`).

    Automatically uses:
      - Primal `[k, k]` solve when `k <= N`: `(A_K^T A_K + lam I_k) Delta_W = A_K^T R`
      - Exact Woodbury dual `[N, N]` solve when `k > N`: `Delta_W = A_K^T (A_K A_K^T + lam I_N)^{-1} R`

    Regularizing `Delta_W` (rather than `W_down_new` from scratch) guarantees that uncalibrated
    directions remain anchored at their exact pretrained weights `W0_K`, preventing rank collapse
    when `k > N`!

    Returns `(w_down_repaired_fp32 [d_model, k], repair_metrics)`.
    """
    t0 = time.perf_counter()
    dev = torch.device(compute_device) if compute_device is not None else w_down_full.device
    A = a_calib.detach().to(device=dev, dtype=torch.float32)  # [N, d_ff]
    W = w_down_full.detach().to(device=dev, dtype=torch.float32)  # [d_model, d_ff]
    N, d_ff = int(A.shape[0]), int(A.shape[1])
    d_model = int(W.shape[0])

    idx_k = keep_indices.detach().to(device=dev, dtype=torch.long).reshape(-1)
    k = int(idx_k.numel())
    assert 0 < k <= d_ff, f"Invalid k={k} for d_ff={d_ff}"

    keep_mask = torch.zeros(d_ff, dtype=torch.bool, device=dev)
    keep_mask[idx_k] = True
    idx_d = torch.nonzero(~keep_mask, as_tuple=False).reshape(-1)

    W0_K = W[:, idx_k].contiguous()  # [d_model, k]
    if idx_d.numel() == 0:
        return W0_K, {
            "solver": "noop_full",
            "n_samples": N,
            "k": k,
            "mse_raw": 0.0,
            "mse_repaired": 0.0,
            "mse_reduction_x": 1.0,
            "rel_err_raw": 0.0,
            "rel_err_repaired": 0.0,
            "cos_raw": 1.0,
            "cos_repaired": 1.0,
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    A_K = A[:, idx_k].contiguous()  # [N, k]
    A_D = A[:, idx_d]               # [N, d_ff - k]
    W_D = W[:, idx_d]               # [d_model, d_ff - k]

    # Exact target Y and residual R = Y - Y_raw = A_D @ W_D^T
    Y_raw = A_K @ W0_K.T            # [N, d_model]
    R = A_D @ W_D.T                 # [N, d_model]
    Y_orig = Y_raw + R              # [N, d_model]
    del A_D, W_D

    # Trace-normalized ridge lambda (scale-invariant across layers!)
    alpha = max(1e-8, float(ridge_alpha))
    frob_sq = float((A_K * A_K).sum().item())

    if k <= N:
        solver_name = "primal_kk"
        G = A_K.T @ A_K  # [k, k]
        mean_diag = max(1e-8, frob_sq / float(k))
        lam = alpha * mean_diag
        G.diagonal().add_(lam)
        rhs = A_K.T @ R  # [k, d_model]
        try:
            delta_w_kd = torch.linalg.solve(G, rhs)
        except RuntimeError:
            G.diagonal().add_(lam * 10.0 + 1e-4)
            delta_w_kd = torch.linalg.lstsq(G, rhs).solution
        del G, rhs
    else:
        solver_name = "woodbury_nn"
        K_mat = A_K @ A_K.T  # [N, N]
        mean_diag = max(1e-8, frob_sq / float(N))
        lam = alpha * mean_diag
        K_mat.diagonal().add_(lam)
        try:
            dual = torch.linalg.solve(K_mat, R)  # [N, d_model]
        except RuntimeError:
            K_mat.diagonal().add_(lam * 10.0 + 1e-4)
            dual = torch.linalg.lstsq(K_mat, R).solution
        delta_w_kd = A_K.T @ dual  # [k, d_model]
        del K_mat, dual

    W_repaired = (W0_K + delta_w_kd.T).contiguous()  # [d_model, k]
    Y_rep = A_K @ W_repaired.T

    # Diagnostics on calibration set
    mse_raw = float((R * R).mean().item())
    err_rep = Y_orig - Y_rep
    mse_rep = float((err_rep * err_rep).mean().item())
    y_norm = float(Y_orig.norm().item())
    rel_raw = float(R.norm().item() / max(1e-12, y_norm))
    rel_rep = float(err_rep.norm().item() / max(1e-12, y_norm))
    cos_raw = float(F.cosine_similarity(Y_orig, Y_raw, dim=-1).mean().item())
    cos_rep = float(F.cosine_similarity(Y_orig, Y_rep, dim=-1).mean().item())
    delta_rel_norm = float(delta_w_kd.norm().item() / max(1e-12, float(W0_K.norm().item())))

    return W_repaired, {
        "solver": solver_name,
        "n_samples": N,
        "k": k,
        "lam": float(lam),
        "mse_raw": round(mse_raw, 8),
        "mse_repaired": round(mse_rep, 8),
        "mse_reduction_x": round(mse_raw / max(1e-12, mse_rep), 4),
        "rel_err_raw": round(rel_raw, 5),
        "rel_err_repaired": round(rel_rep, 5),
        "cos_raw": round(cos_raw, 5),
        "cos_repaired": round(cos_rep, 5),
        "delta_w_rel_norm": round(delta_rel_norm, 5),
        "solve_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# ---------------------------------------------------------------------------
# 4. Drop-In Pruned MLP Modules (`LogicPrunedMLPWrapper` & `PhysicallySlicedSwiGLUMLP`)
# ---------------------------------------------------------------------------


class PhysicallySlicedSwiGLUMLP(nn.Module):
    """Exact physically sliced SwiGLU MLP with real reduced shapes:
      `gate_proj: [k, d_model]`, `up_proj: [k, d_model]`, `down_proj: [d_model, k]`.
    """

    def __init__(
        self,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        act_fn: Any,
        *,
        gate_bias: torch.Tensor | None = None,
        up_bias: torch.Tensor | None = None,
        down_bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        k, d_model = int(gate_weight.shape[0]), int(gate_weight.shape[1])
        assert up_weight.shape == (k, d_model)
        assert down_weight.shape == (d_model, k)
        self.hidden_size = d_model
        self.intermediate_size = k
        self.act_fn = act_fn

        self.gate_proj = nn.Linear(d_model, k, bias=(gate_bias is not None))
        self.up_proj = nn.Linear(d_model, k, bias=(up_bias is not None))
        self.down_proj = nn.Linear(k, d_model, bias=(down_bias is not None))
        with torch.no_grad():
            self.gate_proj.weight.copy_(gate_weight)
            self.up_proj.weight.copy_(up_weight)
            self.down_proj.weight.copy_(down_weight)
            if gate_bias is not None and self.gate_proj.bias is not None:
                self.gate_proj.bias.copy_(gate_bias)
            if up_bias is not None and self.up_proj.bias is not None:
                self.up_proj.bias.copy_(up_bias)
            if down_bias is not None and self.down_proj.bias is not None:
                self.down_proj.bias.copy_(down_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a_k = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(a_k)


@torch.no_grad()
def build_physically_sliced_mlp(
    orig_mlp: nn.Module,
    keep_indices: torch.Tensor,
    *,
    repaired_down_weight: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> PhysicallySlicedSwiGLUMLP:
    """Build a physically sliced `PhysicallySlicedSwiGLUMLP` (`[k, d]` & `[d, k]`) from any SwiGLU MLP."""
    ref_dev, ref_dt = _infer_linear_device_dtype(orig_mlp.down_proj)
    tgt_dev = torch.device(device) if device is not None else ref_dev
    tgt_dt = dtype if dtype is not None else ref_dt

    idx = keep_indices.detach().to(device="cpu", dtype=torch.long)
    w_gate = extract_linear_weight_fp32(orig_mlp.gate_proj, device="cpu")[idx, :].to(device=tgt_dev, dtype=tgt_dt)
    w_up = extract_linear_weight_fp32(orig_mlp.up_proj, device="cpu")[idx, :].to(device=tgt_dev, dtype=tgt_dt)
    if repaired_down_weight is not None:
        w_down = repaired_down_weight.detach().to(device=tgt_dev, dtype=tgt_dt)
    else:
        w_down = extract_linear_weight_fp32(orig_mlp.down_proj, device="cpu")[:, idx].to(device=tgt_dev, dtype=tgt_dt)

    gb = getattr(orig_mlp.gate_proj, "bias", None)
    ub = getattr(orig_mlp.up_proj, "bias", None)
    db = getattr(orig_mlp.down_proj, "bias", None)
    gb_s = gb.detach().to(device="cpu")[idx].to(device=tgt_dev, dtype=tgt_dt) if isinstance(gb, torch.Tensor) else None
    ub_s = ub.detach().to(device="cpu")[idx].to(device=tgt_dev, dtype=tgt_dt) if isinstance(ub, torch.Tensor) else None
    db_s = db.detach().to(device=tgt_dev, dtype=tgt_dt) if isinstance(db, torch.Tensor) else None

    return PhysicallySlicedSwiGLUMLP(
        w_gate,
        w_up,
        w_down,
        orig_mlp.act_fn,
        gate_bias=gb_s,
        up_bias=ub_s,
        down_bias=db_s,
    ).to(device=tgt_dev, dtype=tgt_dt)


class LogicPrunedMLPWrapper(nn.Module):
    """Zero-OOM drop-in wrapper around `Qwen3_5MLP` (Marlin INT4 OR BF16/FP32 `nn.Linear`)
    implementing exact structured neuron pruning (`raw_pruned` or `ridge_repaired`).

    Mathematical equivalence to physical slicing:
      Because `act_fn(gate_proj(x)) * up_proj(x)` is elementwise across `d_ff`:
        - `raw_pruned`: masks pruned neurons to exact `0.0` before `orig_mlp.down_proj` (0 extra weight VRAM!)
        - `ridge_repaired`: indexes `a_k = a[..., keep_indices]` and multiplies by the real physically
          sliced & repaired `repaired_down_proj: nn.Linear(k, d_model)` (`0.23 - 1.13 GB` BF16 total across
          all 32 Qwen3.5-4B layers, keeping total RTX 4070 VRAM `< 4.5 GB`!).
    """

    def __init__(
        self,
        orig_mlp: nn.Module,
        keep_indices: torch.Tensor,
        *,
        mode: str = "raw_pruned",
        repaired_down_weight: torch.Tensor | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("raw_pruned", "ridge_repaired"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'raw_pruned' or 'ridge_repaired'")
        self.orig_mlp = orig_mlp
        self.mode = str(mode)
        self.hidden_size, self.d_ff_orig = _infer_mlp_dims(orig_mlp)
        dev, default_dt = _infer_linear_device_dtype(orig_mlp.down_proj)
        dt = compute_dtype if compute_dtype is not None else default_dt

        idx_sorted = torch.sort(keep_indices.detach().to(device=dev, dtype=torch.long).reshape(-1)).values
        self.d_ff_kept = int(idx_sorted.numel())
        self.keep_ratio = self.d_ff_kept / float(self.d_ff_orig)
        self.register_buffer("keep_indices", idx_sorted, persistent=False)

        mask = torch.zeros(self.d_ff_orig, dtype=dt, device=dev)
        mask[idx_sorted] = 1.0
        self.register_buffer("keep_mask", mask, persistent=False)

        self.repaired_down_proj: nn.Linear | None = None
        if self.mode == "ridge_repaired":
            if repaired_down_weight is None:
                raise ValueError("repaired_down_weight is required for mode='ridge_repaired'")
            assert tuple(repaired_down_weight.shape) == (self.hidden_size, self.d_ff_kept), (
                f"Expected repaired_down_weight shape {(self.hidden_size, self.d_ff_kept)}, "
                f"got {tuple(repaired_down_weight.shape)}"
            )
            down_bias = getattr(orig_mlp.down_proj, "bias", None)
            lin = nn.Linear(self.d_ff_kept, self.hidden_size, bias=(down_bias is not None), device=dev, dtype=dt)
            with torch.no_grad():
                lin.weight.copy_(repaired_down_weight.detach().to(device=dev, dtype=dt))
                if down_bias is not None and lin.bias is not None:
                    lin.bias.copy_(down_bias.detach().to(device=dev, dtype=dt))
            lin.requires_grad_(False)
            self.repaired_down_proj = lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.orig_mlp.act_fn(self.orig_mlp.gate_proj(x)) * self.orig_mlp.up_proj(x)
        if self.mode == "ridge_repaired" and self.repaired_down_proj is not None:
            a_k = a.index_select(-1, self.keep_indices)
            w_dt = self.repaired_down_proj.weight.dtype
            if a_k.dtype != w_dt:
                a_k = a_k.to(w_dt)
            out = self.repaired_down_proj(a_k)
            return out.to(x.dtype) if out.dtype != x.dtype else out
        # Exact raw_pruned masking: identical to W_down[:, K] @ a_K
        m = self.keep_mask if self.keep_mask.dtype == a.dtype else self.keep_mask.to(a.dtype)
        return self.orig_mlp.down_proj(a * m)


# ---------------------------------------------------------------------------
# 5. Full-Model Logic-Only MLP Pruner & Calibrator (`LogicOnlyMLPPruner`)
# ---------------------------------------------------------------------------


@dataclass
class CalibrationLayerStats:
    layer_idx: int
    hidden_size: int
    d_ff: int
    n_tokens_seen: int
    n_ridge_samples: int
    importance_scores: torch.Tensor  # [d_ff] FP32 on CPU
    act_rms: torch.Tensor            # [d_ff] FP32 on CPU
    w_down_col_norm: torch.Tensor    # [d_ff] FP32 on CPU
    a_calib_fp16: torch.Tensor       # [n_ridge_samples, d_ff] FP16 on CPU


class LogicOnlyMLPPruner:
    """Single-pass calibrator + multi-ratio structured MLP pruner with Closed-Form Ridge Repair.

    Usage:
      pruner = LogicOnlyMLPPruner(model)
      calib_summary = pruner.calibrate(calib_token_ids, max_ridge_samples=1536)
      apply_info = pruner.apply_pruning(keep_ratio=0.50, repair_mode="ridge_repaired")
      ... # evaluate pruned model
      pruner.restore_original_mlps()
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.decoder_layers = _get_decoder_layers(model)
        self.num_layers = len(self.decoder_layers)
        self._orig_mlps: list[nn.Module] = [lyr.mlp for lyr in self.decoder_layers]
        self._calib_stats: dict[int, CalibrationLayerStats] = {}
        self._active_keep_ratio: float = 1.0
        self._active_repair_mode: str = "unpruned"
        self._active_selection_mode: str = "none"
        self._offloaded_down_proj_devices: dict[int, torch.device] = {}

    @property
    def is_calibrated(self) -> bool:
        return len(self._calib_stats) == self.num_layers

    @torch.no_grad()
    def calibrate(
        self,
        calib_token_ids: Sequence[int] | torch.Tensor,
        *,
        chunk_size: int = 512,
        max_ridge_samples: int = 1536,
        is_hybrid_qwen35: bool = False,
    ) -> dict[str, Any]:
        """Single-pass logic calibration across all decoder layers (zero gradients, low VRAM!).

        Computes:
          - Exact Wanda/LayerTrim output-contribution importance:
              `importance[l, j] = sqrt(E[a_l[:, j]^2]) * ||W_down_l[:, j]||_2`
          - Evenly strided CPU FP16 activation matrix `A_calib[l]` (`[N_ridge, d_ff]`) so all
            subsequent `(keep_ratio, repair_mode)` sweeps solve exact Ridge repair in `~1-2s`
            without re-running the 4B forward pass!
        """
        t0 = time.perf_counter()
        self.restore_original_mlps()

        if isinstance(calib_token_ids, torch.Tensor):
            ids_list = [int(x) for x in calib_token_ids.reshape(-1).tolist()]
        else:
            ids_list = [int(x) for x in calib_token_ids]
        n_total = len(ids_list)
        if n_total < 8:
            raise ValueError(f"Calibration stream too short: {n_total} tokens (need >= 8)")

        # Determine evenly strided global token positions to retain for Ridge subspace repair
        n_keep_ridge = min(n_total, max(16, int(max_ridge_samples)))
        if n_keep_ridge == n_total:
            keep_pos_set = set(range(n_total))
        else:
            step = n_total / float(n_keep_ridge)
            keep_pos_set = {min(n_total - 1, int(round(i * step))) for i in range(n_keep_ridge)}

        # Initialize per-layer accumulators on CPU
        act_sq_sum: dict[int, torch.Tensor] = {}
        tok_counts: dict[int, int] = {}
        a_chunks_cpu: dict[int, list[torch.Tensor]] = {}
        dims_by_layer: dict[int, tuple[int, int]] = {}
        for lidx, mlp in enumerate(self._orig_mlps):
            h_sz, d_ff = _infer_mlp_dims(mlp)
            dims_by_layer[lidx] = (h_sz, d_ff)
            act_sq_sum[lidx] = torch.zeros(d_ff, dtype=torch.float64, device="cpu")
            tok_counts[lidx] = 0
            a_chunks_cpu[lidx] = []

        # Track chunk start offset so hook knows global token indices
        chunk_state = {"offset": 0}
        hooks: list[Any] = []

        def _make_pre_down_hook(layer_idx: int):
            def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                a_in = args[0]  # [B, T, d_ff] = act_fn(gate_proj(x)) * up_proj(x)
                a2d = a_in.detach().reshape(-1, a_in.shape[-1])  # [T_c, d_ff]
                t_c = int(a2d.shape[0])
                # Running squared activation energy in FP64
                sq = (a2d.float() ** 2).sum(dim=0).to(device="cpu", dtype=torch.float64)
                act_sq_sum[layer_idx].add_(sq)
                tok_counts[layer_idx] += t_c

                off = chunk_state["offset"]
                local_sel = [j for j in range(t_c) if (off + j) in keep_pos_set]
                if local_sel:
                    sel_t = torch.tensor(local_sel, dtype=torch.long, device=a2d.device)
                    # Store in FP16 on CPU (~0.9 GB total for 32 layers x 1536 x 9216!)
                    a_chunks_cpu[layer_idx].append(
                        a2d.index_select(0, sel_t).to(device="cpu", dtype=torch.float16).contiguous()
                    )
            return _hook

        for lidx, mlp in enumerate(self._orig_mlps):
            hooks.append(mlp.down_proj.register_forward_pre_hook(_make_pre_down_hook(lidx)))

        # Infer model input device
        first_dev, _ = _infer_linear_device_dtype(self._orig_mlps[0].down_proj)
        # Prefer base.model forward (skips massive 248,320-vocab lm_head logits -> faster & lower VRAM!)
        base_backbone = getattr(self.model, "model", None)
        if base_backbone is not None and hasattr(base_backbone, "language_model"):
            base_backbone = base_backbone.language_model

        try:
            csz = max(1, int(chunk_size))
            for s0 in range(0, n_total, csz):
                seg = ids_list[s0 : s0 + csz]
                chunk_state["offset"] = s0
                inp = torch.tensor([seg], dtype=torch.long, device=first_dev)
                if base_backbone is not None:
                    try:
                        base_backbone(input_ids=inp, use_cache=False)
                    except TypeError:
                        self.model(input_ids=inp, use_cache=False)
                else:
                    self.model(input_ids=inp, use_cache=False)
                del inp
                if first_dev.type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            for h in hooks:
                h.remove()

        # Compute exact W_down column norms one layer at a time & finalize CalibrationLayerStats
        self._calib_stats.clear()
        total_calib_ram_bytes = 0
        gini_scores: list[float] = []
        top50_energy_shares: list[float] = []

        for lidx, mlp in enumerate(self._orig_mlps):
            h_sz, d_ff = dims_by_layer[lidx]
            n_seen = max(1, tok_counts[lidx])
            act_rms = torch.sqrt((act_sq_sum[lidx] / float(n_seen)).clamp(min=0.0)).to(torch.float32)

            w_down_fp32 = extract_linear_weight_fp32(mlp.down_proj, device=first_dev)
            col_norm = torch.linalg.vector_norm(w_down_fp32, ord=2, dim=0).to(device="cpu", dtype=torch.float32)
            del w_down_fp32
            if first_dev.type == "cuda":
                torch.cuda.empty_cache()

            importance = (act_rms * col_norm).contiguous()  # [d_ff] FP32
            a_cat = (
                torch.cat(a_chunks_cpu[lidx], dim=0).contiguous()
                if a_chunks_cpu[lidx]
                else torch.zeros((0, d_ff), dtype=torch.float16)
            )
            a_chunks_cpu[lidx].clear()
            total_calib_ram_bytes += int(a_cat.numel() * a_cat.element_size())

            # Summary sparsity metric: fraction of total squared output energy in top 50% neurons
            energy_sq = importance.double() ** 2
            tot_e = float(energy_sq.sum().item())
            if tot_e > 0.0:
                sorted_e, _ = torch.sort(energy_sq, descending=True)
                top50_energy_shares.append(float(sorted_e[: max(1, d_ff // 2)].sum().item() / tot_e))
                # Gini-like concentration index
                asc_e = torch.flip(sorted_e, dims=[0])
                idx_g = torch.arange(1, d_ff + 1, dtype=torch.float64)
                gini = float((2.0 * (idx_g * asc_e).sum().item()) / (d_ff * tot_e) - (d_ff + 1.0) / d_ff)
                gini_scores.append(gini)

            self._calib_stats[lidx] = CalibrationLayerStats(
                layer_idx=lidx,
                hidden_size=h_sz,
                d_ff=d_ff,
                n_tokens_seen=n_seen,
                n_ridge_samples=int(a_cat.shape[0]),
                importance_scores=importance,
                act_rms=act_rms,
                w_down_col_norm=col_norm,
                a_calib_fp16=a_cat,
            )

        elapsed_s = time.perf_counter() - t0
        return {
            "num_layers": self.num_layers,
            "calib_tokens": n_total,
            "ridge_samples_per_layer": int(self._calib_stats[0].n_ridge_samples) if self._calib_stats else 0,
            "calib_buffer_ram_mb": round(total_calib_ram_bytes / (1024 ** 2), 2),
            "mean_top50_output_energy_share": round(
                sum(top50_energy_shares) / max(1, len(top50_energy_shares)), 4
            ),
            "mean_neuron_energy_gini": round(
                sum(gini_scores) / max(1, len(gini_scores)), 4
            ),
            "elapsed_s": round(elapsed_s, 3),
        }

    def select_keep_indices(
        self,
        layer_idx: int,
        keep_ratio: float,
        *,
        selection_mode: str = "logic_wanda",
        seed: int = 202605,
    ) -> torch.Tensor:
        """Return sorted `LongTensor` of kept neuron indices `[k]` for `layer_idx`."""
        ratio = float(keep_ratio)
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {ratio}")
        if layer_idx not in self._calib_stats:
            raise RuntimeError("Call calibrate() before select_keep_indices()")

        st = self._calib_stats[layer_idx]
        d_ff = st.d_ff
        k = max(1, min(d_ff, int(round(ratio * d_ff))))
        if k >= d_ff:
            return torch.arange(d_ff, dtype=torch.long)

        if selection_mode == "logic_wanda":
            scores = st.importance_scores
            top_idx = torch.topk(scores, k=k, largest=True, sorted=False).indices
            return torch.sort(top_idx).values
        if selection_mode == "weight_norm":
            top_idx = torch.topk(st.w_down_col_norm, k=k, largest=True, sorted=False).indices
            return torch.sort(top_idx).values
        if selection_mode == "random":
            g = torch.Generator(device="cpu").manual_seed(int(seed) + 1009 * int(layer_idx))
            perm = torch.randperm(d_ff, generator=g)[:k]
            return torch.sort(perm).values
        raise ValueError(f"Unknown selection_mode={selection_mode!r}")

    @torch.no_grad()
    def restore_original_mlps(self) -> None:
        """Restore all decoder layers to their exact unpruned original MLPs and free wrapper memory."""
        for lidx, orig_mlp in enumerate(self._orig_mlps):
            if lidx in self._offloaded_down_proj_devices:
                orig_dev = self._offloaded_down_proj_devices.pop(lidx)
                orig_mlp.down_proj.to(orig_dev)
            self.decoder_layers[lidx].mlp = orig_mlp
        self._active_keep_ratio = 1.0
        self._active_repair_mode = "unpruned"
        self._active_selection_mode = "none"
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    @torch.no_grad()
    def apply_pruning(
        self,
        keep_ratio: float,
        *,
        repair_mode: str = "ridge_repaired",
        selection_mode: str = "logic_wanda",
        ridge_alpha: float = 0.05,
        seed: int = 202605,
        offload_unused_down_proj_to_cpu: bool = True,
    ) -> dict[str, Any]:
        """Apply structured MLP pruning (+ optional closed-form Ridge repair) across all layers.

        Always restores & frees previous wrappers first so VRAM stays bounded across sweeps!
        When `keep_ratio >= 1.0`, restores the exact unpruned model with zero wrapper overhead.
        """
        t0 = time.perf_counter()
        self.restore_original_mlps()

        ratio = float(keep_ratio)
        if ratio >= 1.0 - 1e-9:
            return {
                "keep_ratio": 1.0,
                "repair_mode": "unpruned",
                "selection_mode": "none",
                "num_layers": self.num_layers,
                "mean_mse_raw": 0.0,
                "mean_mse_repaired": 0.0,
                "mean_mse_reduction_x": 1.0,
                "mean_cos_raw": 1.0,
                "mean_cos_repaired": 1.0,
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }

        if not self.is_calibrated:
            raise RuntimeError("Call calibrate() before apply_pruning()")
        if repair_mode not in ("raw_pruned", "ridge_repaired"):
            raise ValueError(f"Unsupported repair_mode={repair_mode!r}")

        layer_metrics: list[dict[str, Any]] = []
        mse_raws: list[float] = []
        mse_reps: list[float] = []
        cos_raws: list[float] = []
        cos_reps: list[float] = []
        repaired_vram_bytes = 0

        for lidx, orig_mlp in enumerate(self._orig_mlps):
            dev, dt = _infer_linear_device_dtype(orig_mlp.down_proj)
            keep_idx = self.select_keep_indices(
                lidx, ratio, selection_mode=selection_mode, seed=seed
            )
            st = self._calib_stats[lidx]

            repaired_w: torch.Tensor | None = None
            rmet: dict[str, Any] = {"layer_idx": lidx, "k": int(keep_idx.numel()), "d_ff": st.d_ff}

            if repair_mode == "ridge_repaired":
                w_down_fp32 = extract_linear_weight_fp32(orig_mlp.down_proj, device=dev)
                w_rep_fp32, fit_m = fit_ridge_mlp_repair(
                    st.a_calib_fp16,
                    w_down_fp32,
                    keep_idx,
                    ridge_alpha=ridge_alpha,
                    compute_device=dev,
                )
                repaired_w = w_rep_fp32.to(device=dev, dtype=dt).contiguous()
                del w_down_fp32, w_rep_fp32
                rmet.update(fit_m)
                mse_raws.append(float(fit_m["mse_raw"]))
                mse_reps.append(float(fit_m["mse_repaired"]))
                cos_raws.append(float(fit_m["cos_raw"]))
                cos_reps.append(float(fit_m["cos_repaired"]))
                repaired_vram_bytes += int(repaired_w.numel() * repaired_w.element_size())

                # Wrap BEFORE optionally moving unused orig_mlp.down_proj to CPU (saves ~407 MB VRAM on 4B!)
                wrapper = LogicPrunedMLPWrapper(
                    orig_mlp,
                    keep_idx,
                    mode="ridge_repaired",
                    repaired_down_weight=repaired_w,
                    compute_dtype=dt,
                )
                del repaired_w
                if offload_unused_down_proj_to_cpu and dev.type == "cuda":
                    self._offloaded_down_proj_devices[lidx] = dev
                    orig_mlp.down_proj.to("cpu")
            else:
                # Measure calibration raw pruning MSE & cosine cleanly when requested
                if st.n_ridge_samples > 0:
                    w_down_fp32 = extract_linear_weight_fp32(orig_mlp.down_proj, device=dev)
                    A_dev = st.a_calib_fp16.to(device=dev, dtype=torch.float32)
                    idx_dev = keep_idx.to(device=dev)
                    Y_orig = A_dev @ w_down_fp32.T
                    Y_raw = A_dev[:, idx_dev] @ w_down_fp32[:, idx_dev].T
                    R = Y_orig - Y_raw
                    mse_r = float((R * R).mean().item())
                    cos_r = float(F.cosine_similarity(Y_orig, Y_raw, dim=-1).mean().item())
                    rmet["mse_raw"] = round(mse_r, 8)
                    rmet["cos_raw"] = round(cos_r, 5)
                    mse_raws.append(mse_r)
                    mse_reps.append(mse_r)
                    cos_raws.append(cos_r)
                    cos_reps.append(cos_r)
                    del w_down_fp32, A_dev, Y_orig, Y_raw, R
                wrapper = LogicPrunedMLPWrapper(
                    orig_mlp,
                    keep_idx,
                    mode="raw_pruned",
                    compute_dtype=dt,
                )

            self.decoder_layers[lidx].mlp = wrapper
            layer_metrics.append(rmet)
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        self._active_keep_ratio = ratio
        self._active_repair_mode = repair_mode
        self._active_selection_mode = selection_mode

        mean_mse_raw = sum(mse_raws) / max(1, len(mse_raws))
        mean_mse_rep = sum(mse_reps) / max(1, len(mse_reps))
        mean_cos_raw = sum(cos_raws) / max(1, len(cos_raws))
        mean_cos_rep = sum(cos_reps) / max(1, len(cos_reps))

        return {
            "keep_ratio": round(ratio, 4),
            "repair_mode": repair_mode,
            "selection_mode": selection_mode,
            "ridge_alpha": float(ridge_alpha),
            "num_layers": self.num_layers,
            "d_ff_orig": self._calib_stats[0].d_ff,
            "d_ff_kept": int(layer_metrics[0]["k"]),
            "repaired_down_proj_mb": round(repaired_vram_bytes / (1024 ** 2), 2),
            "mean_mse_raw": round(mean_mse_raw, 8),
            "mean_mse_repaired": round(mean_mse_rep, 8),
            "mean_mse_reduction_x": round(mean_mse_raw / max(1e-12, mean_mse_rep), 4),
            "mean_cos_raw": round(mean_cos_raw, 5),
            "mean_cos_repaired": round(mean_cos_rep, 5),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "layers_summary": [
                {
                    "layer_idx": m["layer_idx"],
                    "k": m["k"],
                    "mse_raw": m.get("mse_raw"),
                    "mse_repaired": m.get("mse_repaired", m.get("mse_raw")),
                    "cos_raw": m.get("cos_raw"),
                    "cos_repaired": m.get("cos_repaired", m.get("cos_raw")),
                }
                for m in layer_metrics
            ],
        }

    def export_physically_sliced_layer(
        self,
        layer_idx: int,
        keep_ratio: float,
        *,
        repair_mode: str = "ridge_repaired",
        selection_mode: str = "logic_wanda",
        ridge_alpha: float = 0.05,
        seed: int = 202605,
    ) -> PhysicallySlicedSwiGLUMLP:
        """Export a single layer as a physically sliced `[k, d]` / `[d, k]` `PhysicallySlicedSwiGLUMLP`."""
        orig_mlp = self._orig_mlps[layer_idx]
        dev, dt = _infer_linear_device_dtype(orig_mlp.down_proj)
        keep_idx = self.select_keep_indices(layer_idx, keep_ratio, selection_mode=selection_mode, seed=seed)
        repaired_w: torch.Tensor | None = None
        if repair_mode == "ridge_repaired":
            w_down_fp32 = extract_linear_weight_fp32(orig_mlp.down_proj, device=dev)
            repaired_w, _ = fit_ridge_mlp_repair(
                self._calib_stats[layer_idx].a_calib_fp16,
                w_down_fp32,
                keep_idx,
                ridge_alpha=ridge_alpha,
                compute_device=dev,
            )
        return build_physically_sliced_mlp(
            orig_mlp,
            keep_idx,
            repaired_down_weight=repaired_w,
            dtype=dt,
            device=dev,
        )
