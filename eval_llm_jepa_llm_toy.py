"""Track A: Controlled `LLM -> Procrustes (Plato's Key) -> StepJEPA-V2 -> Inverse Procrustes -> LLM`
Transposition Benchmark (`eval_llm_jepa_llm_toy.py`).

Inspired by Stanford's **Plato's Key** (closed-form Orthogonal Procrustes rotation `R` + global
scalar scale `s` aligning two independently trained models' latent geometries) and **ThinkJEPA**:

  1. Independently train and 100% FREEZE two separate models with DIFFERENT random seeds and
     zero shared weights (NEVER jointly trained):
       - `llm`: Explicit CoT Causal Transformer (`CausalTransformerBackbone`)
       - `jepa`: `StepJEPA-V2` Rollout-Conditioned World Model (`StepJEPAV2Model`)
  2. Collect paired step representations `(H_llm, Z_jepa)` from `N_align` training deduction steps
     (matching `llm`'s middle-layer hidden state at each `STEP_SEP` boundary with `StepJEPA-V2`'s
     encoded step latent `z_t`) and fit 3 bridges strictly on train pairs:
       - `Procrustes (Plato's Key)`: thin-SVD orthogonal rotation `R` + scalar scale `s` after
         mean-centering (`z = s * (h - mu_h) @ R + mu_z`; exact isometric inverse
         `h_hat = mu_h + (1/s) * (z - mu_z) @ R^T`).
       - `Ridge`: closed-form L2-regularized linear map (`lambda = 1.0`).
       - `MLP`: 2-layer GELU MLP trained with AdamW.
     Evaluate held-out ID & OOD alignment and roundtrip fidelity (cosine, relative L2, and exact
     next-token KL divergence of `llm` when replacing `h_mid` with `InvBridge(Bridge(h_mid))`).
  3. Evaluate 5 closed-loop live residual-injection arms during autoregressive CoT decoding:
       - Arm 1 (`frozen_cot_baseline`): Frozen `llm` alone (`alpha = 0`).
       - Arm 2 (`procrustes_identity_control`): `LLM -> Procrustes -> InvProcrustes -> LLM` (no JEPA step).
       - Arm 3 (`random_delta_control`): Norm-matched random direction injection at same `alpha`.
       - Arm 4 (`llm_jepa_llm_zero_grad`): Zero-training closed-form Procrustes transposition of
         `StepJEPA-V2`'s 1-step (`K=1`) & 2-step (`K=2`) autonomous lookahead back into `llm`
         (sweeping `alpha in (0.05, 0.15, 0.30)` on internal val).
       - Arm 5 (`llm_jepa_llm_gated`): Tiny learned scalar/channel residual gate (`< 1K` params,
         `llm` & `jepa` 100% FROZEN!) mapping Procrustes-transposed JEPA lookahead into `llm`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_step_jepa_bench import (
    ANS_SEP,
    EOS_ID,
    PAD_ID,
    STEP_SEP,
    VOCAB_SIZE,
    _train_explicit_cot,
    sample_multihop_batch,
)
from eval_step_jepa_v2_copilot import (
    StepJEPAV2Model,
    eval_step_jepa_v2,
    train_step_jepa_v2,
)
from step_jepa import (
    CausalTransformerBackbone,
    StepJEPAConfig,
    sigreg_loss,
)

STEP_TOKEN_LEN = 5


# ---------------------------------------------------------------------------
# Bridges: Procrustes (Plato's Key) vs Ridge vs MLP
# ---------------------------------------------------------------------------
class ProcrustesBridge:
    """Closed-form Plato's Key Orthogonal Procrustes bridge (`R in O(D)`, scalar `s > 0`).

    Forward:  `z = s * (h - mu_h) @ R + mu_z`
    Inverse:  `h = mu_h + (1 / s) * (z - mu_z) @ R^T`  (exact isometric inverse!)
    """

    def __init__(
        self,
        mu_h: torch.Tensor,
        mu_z: torch.Tensor,
        R: torch.Tensor,
        scale_s: float,
        orthogonality_err: float,
    ) -> None:
        self.mu_h = mu_h
        self.mu_z = mu_z
        self.R = R
        self.scale_s = float(scale_s)
        self.orthogonality_err = float(orthogonality_err)

    def to(self, device: torch.device, dtype: torch.dtype = torch.float32) -> "ProcrustesBridge":
        self.mu_h = self.mu_h.to(device=device, dtype=dtype)
        self.mu_z = self.mu_z.to(device=device, dtype=dtype)
        self.R = self.R.to(device=device, dtype=dtype)
        return self

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        mu_h = self.mu_h.to(device=h.device, dtype=h.dtype)
        mu_z = self.mu_z.to(device=h.device, dtype=h.dtype)
        R = self.R.to(device=h.device, dtype=h.dtype)
        return self.scale_s * ((h - mu_h) @ R) + mu_z

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        mu_h = self.mu_h.to(device=z.device, dtype=z.dtype)
        mu_z = self.mu_z.to(device=z.device, dtype=z.dtype)
        R = self.R.to(device=z.device, dtype=z.dtype)
        inv_s = 1.0 / max(self.scale_s, 1e-12)
        return mu_h + inv_s * ((z - mu_z) @ R.transpose(-1, -2))


def fit_procrustes_bridge(H: torch.Tensor, Z: torch.Tensor, eps: float = 1e-12) -> ProcrustesBridge:
    """Fit closed-form Orthogonal Procrustes (Plato's Key) in float64 via thin SVD.

    Args:
        H: `[N, D]` source representations (`H_llm`).
        Z: `[N, D]` target representations (`Z_jepa`).
    """
    assert H.ndim == 2 and Z.ndim == 2 and H.shape == Z.shape, f"Shape mismatch: {H.shape} vs {Z.shape}"
    H64 = H.detach().to(dtype=torch.float64)
    Z64 = Z.detach().to(dtype=torch.float64)

    mu_h = H64.mean(dim=0)
    mu_z = Z64.mean(dim=0)
    Hc = H64 - mu_h
    Zc = Z64 - mu_z

    # Cross-covariance M = Hc^T Zc in R^{D x D}; thin SVD M = U diag(S) V^T -> R = U V^T
    M = Hc.transpose(0, 1) @ Zc
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    R = U @ Vh

    denom = float(Hc.pow(2).sum().item())
    scale_s = float(S.sum().item()) / max(denom, eps)
    if not math.isfinite(scale_s) or scale_s <= 1e-12:
        scale_s = 1.0

    eye = torch.eye(R.shape[0], device=R.device, dtype=torch.float64)
    ortho_err = float((R.transpose(0, 1) @ R - eye).norm().item())

    return ProcrustesBridge(
        mu_h=mu_h.to(dtype=H.dtype),
        mu_z=mu_z.to(dtype=Z.dtype),
        R=R.to(dtype=H.dtype),
        scale_s=scale_s,
        orthogonality_err=ortho_err,
    )


class RidgeBridge:
    """Closed-form L2-regularized linear bridge (`lambda = 1.0`) fitted in both directions."""

    def __init__(
        self,
        mu_h: torch.Tensor,
        mu_z: torch.Tensor,
        W_fwd: torch.Tensor,
        W_inv: torch.Tensor,
        lam: float = 1.0,
    ) -> None:
        self.mu_h = mu_h
        self.mu_z = mu_z
        self.W_fwd = W_fwd
        self.W_inv = W_inv
        self.lam = float(lam)

    def to(self, device: torch.device, dtype: torch.dtype = torch.float32) -> "RidgeBridge":
        self.mu_h = self.mu_h.to(device=device, dtype=dtype)
        self.mu_z = self.mu_z.to(device=device, dtype=dtype)
        self.W_fwd = self.W_fwd.to(device=device, dtype=dtype)
        self.W_inv = self.W_inv.to(device=device, dtype=dtype)
        return self

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        mu_h = self.mu_h.to(device=h.device, dtype=h.dtype)
        mu_z = self.mu_z.to(device=h.device, dtype=h.dtype)
        W = self.W_fwd.to(device=h.device, dtype=h.dtype)
        return (h - mu_h) @ W + mu_z

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        mu_h = self.mu_h.to(device=z.device, dtype=z.dtype)
        mu_z = self.mu_z.to(device=z.device, dtype=z.dtype)
        W = self.W_inv.to(device=z.device, dtype=z.dtype)
        return (z - mu_z) @ W + mu_h


def fit_ridge_bridge(H: torch.Tensor, Z: torch.Tensor, lam: float = 1.0) -> RidgeBridge:
    """Closed-form Ridge regression bridge (`(X^T X + lam * I)^{-1} X^T Y`) in float64."""
    assert H.ndim == 2 and Z.ndim == 2 and H.shape == Z.shape
    H64 = H.detach().to(dtype=torch.float64)
    Z64 = Z.detach().to(dtype=torch.float64)
    D = H64.shape[1]

    mu_h = H64.mean(dim=0)
    mu_z = Z64.mean(dim=0)
    Hc = H64 - mu_h
    Zc = Z64 - mu_z
    eye = torch.eye(D, device=H64.device, dtype=torch.float64)

    W_fwd = torch.linalg.solve(Hc.transpose(0, 1) @ Hc + float(lam) * eye, Hc.transpose(0, 1) @ Zc)
    W_inv = torch.linalg.solve(Zc.transpose(0, 1) @ Zc + float(lam) * eye, Zc.transpose(0, 1) @ Hc)

    return RidgeBridge(
        mu_h=mu_h.to(dtype=H.dtype),
        mu_z=mu_z.to(dtype=Z.dtype),
        W_fwd=W_fwd.to(dtype=H.dtype),
        W_inv=W_inv.to(dtype=H.dtype),
        lam=lam,
    )


class MLPBridge(nn.Module):
    """2-layer GELU MLP bridge (`fwd_net: H -> Z`, `inv_net: Z -> H`) trained with AdamW."""

    def __init__(self, dim: int, mu_h: torch.Tensor, mu_z: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mu_h", mu_h.clone())
        self.register_buffer("mu_z", mu_z.clone())
        self.fwd_net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.inv_net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fwd_net(h - self.mu_h.to(h.dtype)) + self.mu_z.to(h.dtype)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return self.inv_net(z - self.mu_z.to(z.dtype)) + self.mu_h.to(z.dtype)


def fit_mlp_bridge(
    H: torch.Tensor,
    Z: torch.Tensor,
    *,
    steps: int = 250,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 707,
) -> tuple[MLPBridge, dict[str, Any]]:
    """Train 2-layer GELU MLP bridge (both forward and inverse directions) with AdamW."""
    torch.manual_seed(seed)
    device = H.device
    N, D = H.shape
    H_f = H.detach().float()
    Z_f = Z.detach().float()
    mu_h = H_f.mean(dim=0)
    mu_z = Z_f.mean(dim=0)

    bridge = MLPBridge(D, mu_h, mu_z).to(device)
    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    bs = min(N, int(batch_size))
    last_loss = 0.0
    for _ in range(int(steps)):
        idx = torch.randint(0, N, (bs,), generator=gen, device=device)
        hb = H_f[idx]
        zb = Z_f[idx]
        opt.zero_grad(set_to_none=True)
        l_fwd = F.mse_loss(bridge.forward(hb), zb)
        l_inv = F.mse_loss(bridge.inverse(zb), hb)
        loss = l_fwd + l_inv
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach().item())

    bridge.eval()
    for p in bridge.parameters():
        p.requires_grad_(False)
    return bridge, {
        "params": sum(p.numel() for p in bridge.parameters()),
        "train_steps": int(steps),
        "final_loss": round(last_loss, 6),
    }


# ---------------------------------------------------------------------------
# Residual Clipping & Tiny (<1K params) Learned Residual Gate (Arm 5)
# ---------------------------------------------------------------------------
def clip_residual_delta(
    delta: torch.Tensor,
    h_ref: torch.Tensor,
    max_rel_norm: float = 1.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Direction-preserving norm clipping: caps `||delta||_2 <= max_rel_norm * ||h_ref||_2`."""
    d_norm = delta.norm(dim=-1, keepdim=True)
    max_norm = float(max_rel_norm) * h_ref.norm(dim=-1, keepdim=True).clamp_min(eps)
    scale = (max_norm / d_norm.clamp_min(eps)).clamp_max(1.0)
    return delta * scale


class TranspositionResidualGate(nn.Module):
    """Tiny (<1K params) channel-wise + confidence-modulated residual gate for Arm 5.

    Maps Procrustes-transposed `StepJEPA-V2` 1-step (`h_jepa_k1`) and 2-step (`h_jepa_k2`)
    lookahead states back into frozen `llm`'s middle layer.
    Total params = `2 * D + 10` (`522` params for `D=256`, `138` params for `D=64`).
    """

    def __init__(self, dim: int, init_scale: float = 0.05) -> None:
        super().__init__()
        self.dim = int(dim)
        self.w_k1 = nn.Parameter(torch.full((dim,), float(init_scale)))
        self.w_k2 = nn.Parameter(torch.full((dim,), float(init_scale) * 0.5))
        self.conf_proj = nn.Linear(4, 2)
        nn.init.zeros_(self.conf_proj.weight)
        nn.init.zeros_(self.conf_proj.bias)

    def forward(
        self,
        h_mid: torch.Tensor,
        h_jepa_k1: torch.Tensor,
        h_jepa_k2: torch.Tensor,
        max_rel_norm: float = 1.5,
    ) -> torch.Tensor:
        d1 = clip_residual_delta(h_jepa_k1 - h_mid, h_mid, max_rel_norm=max_rel_norm)
        d2 = clip_residual_delta(h_jepa_k2 - h_mid, h_mid, max_rel_norm=max_rel_norm)
        h_norm = h_mid.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        r1 = torch.log((d1.norm(dim=-1, keepdim=True) / h_norm).clamp_min(1e-4))
        r2 = torch.log((d2.norm(dim=-1, keepdim=True) / h_norm).clamp_min(1e-4))
        c1 = F.cosine_similarity(h_mid, h_jepa_k1, dim=-1).unsqueeze(-1)
        c2 = F.cosine_similarity(h_mid, h_jepa_k2, dim=-1).unsqueeze(-1)
        feats = torch.cat([r1, r2, c1, c2], dim=-1)
        mods = 2.0 * torch.sigmoid(self.conf_proj(feats))
        delta = mods[..., 0:1] * (self.w_k1 * d1) + mods[..., 1:2] * (self.w_k2 * d2)
        return h_mid + delta


# ---------------------------------------------------------------------------
# Middle-Layer Hook & StepJEPA-V2 Causal Evolution Helpers
# ---------------------------------------------------------------------------
def get_mid_layer_idx(llm: CausalTransformerBackbone) -> int:
    """Return middle layer count `mid_layer = max(1, num_layers // 2)` (hook after `blocks[mid_layer - 1]`)."""
    return max(1, len(llm.blocks) // 2)


def forward_llm_with_mid_hook(
    llm: CausalTransformerBackbone,
    input_ids: torch.LongTensor,
    mid_layer: int,
    hook_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run `llm.forward_tokens(input_ids)` with an optional native PyTorch forward hook after
    `llm.blocks[mid_layer - 1]`. When `hook_fn` is None or returns its input tensor unmodified,
    output is bit-exact (`max_abs_diff == 0.0`) with unhooked `llm.forward_tokens(input_ids)`.
    """
    if hook_fn is None:
        return llm.forward_tokens(input_ids)

    target_block = llm.blocks[mid_layer - 1]

    def _pt_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
        return hook_fn(out)

    handle = target_block.register_forward_hook(_pt_hook)
    try:
        return llm.forward_tokens(input_ids)
    finally:
        handle.remove()


@torch.no_grad()
def extract_llm_mid_hiddens(
    llm: CausalTransformerBackbone,
    input_ids: torch.LongTensor,
    mid_layer: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(logits, h_mid)` from a single forward pass of `llm`."""
    captured: list[torch.Tensor] = []

    def _cap(h: torch.Tensor) -> torch.Tensor:
        captured.append(h.detach())
        return h

    logits = forward_llm_with_mid_hook(llm, input_ids, mid_layer, hook_fn=_cap)
    return logits, captured[0]


@torch.no_grad()
def jepa_evolve_from_transposed_states(
    jepa: StepJEPAV2Model,
    q_ids: torch.LongTensor,  # [B, L_q]
    z_llm: torch.Tensor,      # [B, T, D]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `StepJEPA-V2` causally on Procrustes-transposed LLM states `z_llm`:

      - `z_hat_k1[:, t, :]`: 1-step JEPA transition conditioned on `[q_emb, bot_blk, z_llm[:, :t]]`
        (for `t=0`, conditioned on `[q_emb, bot_blk]`). Strictly causal!
      - `z_hat_k2[:, t, :]`: 2-step autonomous JEPA unroll conditioned on `[q_emb, bot_blk, z_hat_k1[:, :t]]`
        (takes a second autonomous step in JEPA's latent manifold!). Strictly causal!

    Supports `block_size == 1` directly (exact `R^D` bijection) and general `block_size >= 1` via mean pool.
    """
    B, T, D = z_llm.shape
    device = z_llm.device
    K_b = jepa.cfg.block_size
    assert T >= 1

    q_emb = jepa.backbone.embed(q_ids)  # [B, L_q, D]
    bot_blk = jepa.bot_embed.expand(B, K_b, D)

    def _expand_blocks(z_seq: torch.Tensor) -> torch.Tensor:
        # [B, M, D] -> [B, M * K_b, D]
        if z_seq.shape[1] == 0:
            return torch.empty((B, 0, D), device=device, dtype=q_emb.dtype)
        return z_seq.unsqueeze(2).expand(B, z_seq.shape[1], K_b, D).reshape(B, z_seq.shape[1] * K_b, D)

    def _step_parallel(z_prefix: torch.Tensor) -> torch.Tensor:
        seq = torch.cat([q_emb, bot_blk, _expand_blocks(z_prefix)], dim=1)
        if seq.shape[1] > jepa.cfg.max_seq_len:
            seq = seq[:, -jepa.cfg.max_seq_len :]
        h = jepa.backbone.forward_embeds(seq)
        h_blks = h[:, -T * K_b :, :].reshape(B, T, K_b, D)
        z_hat_blks = jepa._param_free_ln(jepa.pred_head(h_blks))  # [B, T, K_b, D]
        return z_hat_blks.mean(dim=2) if K_b > 1 else z_hat_blks.squeeze(2)

    z_hat_k1 = _step_parallel(z_llm[:, : T - 1, :])
    z_hat_k2 = _step_parallel(z_hat_k1[:, : T - 1, :])
    return z_hat_k1, z_hat_k2


def make_step_sep_injection_hook(
    *,
    input_ids: torch.LongTensor,
    q_ids: torch.LongTensor,
    jepa: StepJEPAV2Model | None,
    bridge: Any | None,
    mode: str,
    alpha: float = 0.0,
    k_steps: int = 1,
    max_rel_norm: float = 1.5,
    gate: TranspositionResidualGate | None = None,
    rand_generator: torch.Generator | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Construct a middle-layer hook applied at EVERY `STEP_SEP` boundary in `input_ids`.

    Modes:
      - `baseline`: returns `h` untouched (bit-exact `max_abs_diff == 0.0`).
      - `identity`: replaces `h_mid[STEP_SEP]` with `bridge.inverse(bridge.forward(h_mid[STEP_SEP]))`.
      - `zero_grad`: `h_new = h_mid + alpha * clip(h_jepa - h_mid)` using `k_steps in (1, 2)`.
      - `random_delta`: norm-matched random direction injection at same `alpha` as `zero_grad`.
      - `gated`: `h_new = gate(h_mid, h_jepa_k1, h_jepa_k2)` (`llm` & `jepa` frozen, grads into `gate` only).
    """
    def _hook(h: torch.Tensor) -> torch.Tensor:
        if mode == "baseline" or (mode in ("zero_grad", "random_delta") and float(alpha) == 0.0):
            return h

        B, L, D = h.shape
        # Check whether all rows share identical STEP_SEP positions (fast fully-batched path!)
        step_mask = input_ids == STEP_SEP  # [B, L]
        if not bool(step_mask.any().item()):
            return h

        first_mask = step_mask[0]
        all_aligned = bool((step_mask == first_mask.unsqueeze(0)).all().item())

        if all_aligned:
            pos = first_mask.nonzero(as_tuple=False).squeeze(-1)  # [T]
            if pos.numel() == 0:
                return h
            h_steps = h[:, pos, :]  # [B, T, D]
            h_new_steps = _compute_step_update(
                h_steps=h_steps,
                q_ids=q_ids,
                jepa=jepa,
                bridge=bridge,
                mode=mode,
                alpha=alpha,
                k_steps=k_steps,
                max_rel_norm=max_rel_norm,
                gate=gate,
                rand_generator=rand_generator,
            )
            h_out = h.clone()
            h_out[:, pos, :] = h_new_steps.to(dtype=h.dtype)
            return h_out

        # General per-row fallback when free OOD decoding produces ragged STEP_SEP positions
        h_out = h.clone()
        for b in range(B):
            pos_b = step_mask[b].nonzero(as_tuple=False).squeeze(-1)
            if pos_b.numel() == 0:
                continue
            h_steps_b = h[b : b + 1, pos_b, :]  # [1, T_b, D]
            h_new_b = _compute_step_update(
                h_steps=h_steps_b,
                q_ids=q_ids[b : b + 1],
                jepa=jepa,
                bridge=bridge,
                mode=mode,
                alpha=alpha,
                k_steps=k_steps,
                max_rel_norm=max_rel_norm,
                gate=gate,
                rand_generator=rand_generator,
            )
            h_out[b : b + 1, pos_b, :] = h_new_b.to(dtype=h.dtype)
        return h_out

    return _hook


def _compute_step_update(
    *,
    h_steps: torch.Tensor,  # [B, T, D]
    q_ids: torch.LongTensor,
    jepa: StepJEPAV2Model | None,
    bridge: Any | None,
    mode: str,
    alpha: float,
    k_steps: int,
    max_rel_norm: float,
    gate: TranspositionResidualGate | None,
    rand_generator: torch.Generator | None,
) -> torch.Tensor:
    if mode == "identity":
        assert bridge is not None
        with torch.no_grad():
            z_cur = bridge.forward(h_steps)
            h_rt = bridge.inverse(z_cur)
        return h_rt

    assert jepa is not None and bridge is not None
    with torch.no_grad():
        z_llm = bridge.forward(h_steps)
        z_hat_k1, z_hat_k2 = jepa_evolve_from_transposed_states(jepa, q_ids, z_llm)
        h_jepa_k1 = bridge.inverse(z_hat_k1)
        h_jepa_k2 = bridge.inverse(z_hat_k2)

    if mode == "gated":
        assert gate is not None
        return gate(h_steps, h_jepa_k1, h_jepa_k2, max_rel_norm=max_rel_norm)

    h_jepa = h_jepa_k1 if int(k_steps) == 1 else h_jepa_k2
    delta = clip_residual_delta(h_jepa - h_steps, h_steps, max_rel_norm=max_rel_norm)

    if mode == "random_delta":
        noise = torch.randn(
            delta.shape,
            generator=rand_generator,
            device=delta.device,
            dtype=delta.dtype,
        )
        noise_unit = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        delta_norm = delta.norm(dim=-1, keepdim=True)
        delta = noise_unit * delta_norm

    return h_steps + float(alpha) * delta


# ---------------------------------------------------------------------------
# Dataset Pre-Generation & Paired Step Representation Collection
# ---------------------------------------------------------------------------
@dataclass
class PairedStepData:
    H_llm: torch.Tensor   # [N, D]
    Z_jepa: torch.Tensor  # [N, D]
    batches: list[dict[str, Any]]


@torch.no_grad()
def collect_paired_step_representations(
    llm: CausalTransformerBackbone,
    jepa: StepJEPAV2Model,
    *,
    depths: tuple[int, ...],
    n_batches_per_depth: int,
    batch_size: int,
    seed: int,
    mod_p: int,
    device: torch.device,
    mid_layer: int,
    pregenerated_batches: list[dict[str, Any]] | None = None,
) -> PairedStepData:
    """Collect paired `(H_llm, Z_jepa)` step representations across `depths`.

    For each ground-truth CoT trajectory, pairs:
      - `H_llm[t]`: `llm`'s middle-layer hidden state at `STEP_SEP` of step `t` (`pos = L_q + 5*t`).
      - `Z_jepa[t]`: `StepJEPA-V2`'s encoded latent representation of step `t` (`encode_step_sequence`).
    """
    llm.eval()
    jepa.eval()
    rng = random.Random(seed)
    batches: list[dict[str, Any]] = []
    H_list: list[torch.Tensor] = []
    Z_list: list[torch.Tensor] = []

    if pregenerated_batches is not None:
        source_batches = pregenerated_batches
    else:
        source_batches = []
        for d in depths:
            for _ in range(int(n_batches_per_depth)):
                source_batches.append(sample_multihop_batch(rng, batch_size, d, device, mod_p=mod_p))

    for batch in source_batches:
        batches.append(batch)
        cot_ids = batch["cot_ids"]
        plen = int(batch["cot_prompt_len"])
        d = int(batch["depth"])
        step_positions = [plen + t * STEP_TOKEN_LEN for t in range(d)]

        _, h_mid = extract_llm_mid_hiddens(llm, cot_ids, mid_layer)
        h_steps = h_mid[:, step_positions, :]  # [B, d, D]

        z_all = jepa.encode_step_sequence(batch["step_ids"])  # [B, d, K_b, D]
        z_steps = z_all.mean(dim=2) if z_all.shape[2] > 1 else z_all.squeeze(2)  # [B, d, D]

        H_list.append(h_steps.reshape(-1, h_steps.shape[-1]).float())
        Z_list.append(z_steps.reshape(-1, z_steps.shape[-1]).float())

    return PairedStepData(
        H_llm=torch.cat(H_list, dim=0),
        Z_jepa=torch.cat(Z_list, dim=0),
        batches=batches,
    )


@torch.no_grad()
def evaluate_bridge_fidelity(
    bridge: Any,
    llm: CausalTransformerBackbone,
    paired: PairedStepData,
    mid_layer: int,
) -> dict[str, float]:
    """Evaluate forward alignment (`LLM->JEPA`), inverse alignment (`JEPA->LLM`), and roundtrip
    fidelity (`LLM->Bridge->JEPA->InvBridge->LLM`), including exact next-token KL divergence of `llm`!
    """
    H = paired.H_llm
    Z = paired.Z_jepa

    Z_hat = bridge.forward(H)
    H_from_Z = bridge.inverse(Z)
    H_rt = bridge.inverse(Z_hat)

    fwd_cos = float(F.cosine_similarity(Z_hat, Z, dim=-1).mean().item())
    fwd_rel_l2 = float(((Z_hat - Z).norm() / Z.norm().clamp_min(1e-8)).item())
    ss_res = float((Z_hat - Z).pow(2).sum().item())
    ss_tot = float((Z - Z.mean(dim=0, keepdim=True)).pow(2).sum().item())
    fwd_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    inv_cos = float(F.cosine_similarity(H_from_Z, H, dim=-1).mean().item())
    inv_rel_l2 = float(((H_from_Z - H).norm() / H.norm().clamp_min(1e-8)).item())

    rt_cos = float(F.cosine_similarity(H_rt, H, dim=-1).mean().item())
    rt_rel_l2 = float(((H_rt - H).norm() / H.norm().clamp_min(1e-8)).item())

    # Exact next-token KL(P_orig || P_roundtrip) when replacing h_mid at STEP_SEP with InvBridge(Bridge(h_mid))
    kl_sum = 0.0
    top1_agree = 0
    total_pos = 0
    for batch in paired.batches:
        cot_ids = batch["cot_ids"]
        plen = int(batch["cot_prompt_len"])
        d = int(batch["depth"])
        step_positions = [plen + t * STEP_TOKEN_LEN for t in range(d)]

        logits_orig = llm.forward_tokens(cot_ids)
        hook_rt = make_step_sep_injection_hook(
            input_ids=cot_ids,
            q_ids=batch["q_ids"],
            jepa=None,
            bridge=bridge,
            mode="identity",
        )
        logits_rt = forward_llm_with_mid_hook(llm, cot_ids, mid_layer, hook_fn=hook_rt)

        # Measure KL across the entire CoT + answer prediction slice affected by STEP_SEP replacement
        lg_o = logits_orig[:, plen:-1, :].float()
        lg_r = logits_rt[:, plen:-1, :].float()
        log_p = F.log_softmax(lg_o, dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(lg_r, dim=-1)
        kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)  # [B, L_cot]

        kl_sum += float(kl.sum().item())
        top1_agree += int((lg_o.argmax(dim=-1) == lg_r.argmax(dim=-1)).sum().item())
        total_pos += int(kl.numel())

    return {
        "fwd_cosine": round(fwd_cos, 6),
        "fwd_rel_l2": round(fwd_rel_l2, 6),
        "fwd_r2": round(fwd_r2, 6),
        "inv_cosine": round(inv_cos, 6),
        "inv_rel_l2": round(inv_rel_l2, 6),
        "roundtrip_cosine": round(rt_cos, 6),
        "roundtrip_rel_l2": round(rt_rel_l2, 6),
        "roundtrip_next_token_kl": round(kl_sum / max(1, total_pos), 8),
        "roundtrip_top1_agreement": round(top1_agree / max(1, total_pos), 6),
    }


# ---------------------------------------------------------------------------
# Closed-Loop Autoregressive Evaluation + Exact Log-Prob Scoring
# ---------------------------------------------------------------------------
def _extract_answer_from_gen(gen: list[int]) -> int:
    if ANS_SEP in gen:
        idx = gen.index(ANS_SEP)
        if idx + 1 < len(gen):
            return int(gen[idx + 1])
    non_eos = [t for t in gen if t != EOS_ID]
    return int(non_eos[-1]) if non_eos else -1


@torch.no_grad()
def evaluate_arm_on_datasets(
    llm: CausalTransformerBackbone,
    jepa: StepJEPAV2Model | None,
    bridge: Any | None,
    eval_batches_by_depth: dict[int, dict[str, Any]],
    *,
    mid_layer: int,
    mode: str,
    alpha: float = 0.0,
    k_steps: int = 1,
    max_rel_norm: float = 1.5,
    gate: TranspositionResidualGate | None = None,
    rand_seed: int = 31415,
    baseline_by_depth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a live closed-loop arm on pre-generated batches for every depth:
      1. Exact greedy CoT decoding accuracy with live `STEP_SEP` middle-layer hook.
      2. Teacher-forced exact log-probabilities of correct next-step tokens, step result tokens
         (`next_x`), and final answer token, plus paired `Δ log P` vs `frozen_cot_baseline`.
    """
    llm.eval()
    if jepa is not None:
        jepa.eval()
    if gate is not None:
        gate.eval()

    by_depth: dict[str, Any] = {}
    for d, batch in eval_batches_by_depth.items():
        q_ids = batch["q_ids"]      # [B, L_q]
        cot_ids = batch["cot_ids"]  # [B, L_full]
        ans_ids = batch["ans_ids"]  # [B, 2]
        plen = int(batch["cot_prompt_len"])
        B = q_ids.shape[0]
        device = q_ids.device

        # --- (A) Teacher-forced exact log P(correct next-step & answer) ---
        gen_tf = torch.Generator(device=device)
        gen_tf.manual_seed(rand_seed + d * 101)
        hook_tf = make_step_sep_injection_hook(
            input_ids=cot_ids,
            q_ids=q_ids,
            jepa=jepa,
            bridge=bridge,
            mode=mode,
            alpha=alpha,
            k_steps=k_steps,
            max_rel_norm=max_rel_norm,
            gate=gate,
            rand_generator=gen_tf,
        )
        logits_tf = forward_llm_with_mid_hook(llm, cot_ids, mid_layer, hook_fn=hook_tf)
        log_probs = F.log_softmax(logits_tf[:, :-1, :].float(), dim=-1)
        targets = cot_ids[:, 1:]
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, L_full - 1]

        # Next-step body tokens after each STEP_SEP: [x_t, m_{t+1}, c_{t+1}, x_{t+1}]
        step_body_idxs: list[int] = []
        step_result_idxs: list[int] = []
        for t in range(d):
            base_idx = plen + t * STEP_TOKEN_LEN  # tok_lp index predicting token (base_idx + 1)
            step_body_idxs.extend([base_idx, base_idx + 1, base_idx + 2, base_idx + 3])
            step_result_idxs.append(base_idx + 3)
        ans_idx = plen + d * STEP_TOKEN_LEN  # tok_lp index predicting token after ANS_SEP

        next_step_logp = float(tok_lp[:, step_body_idxs].mean().item())
        step_result_logp = float(tok_lp[:, step_result_idxs].mean().item())
        answer_logp = float(tok_lp[:, ans_idx].mean().item())

        # --- (B) Live closed-loop autoregressive greedy CoT decoding ---
        max_new = d * STEP_TOKEN_LEN + 4
        cur = q_ids.clone()
        finished = torch.zeros((B,), dtype=torch.bool, device=device)
        tok_counts = torch.zeros((B,), dtype=torch.long, device=device)
        gen_rows: list[list[int]] = [[] for _ in range(B)]

        gen_dec = torch.Generator(device=device)
        gen_dec.manual_seed(rand_seed + d * 1009 + 7)

        for _ in range(max_new):
            cur_win = cur[:, -llm.cfg.max_seq_len :]
            hook_dec = make_step_sep_injection_hook(
                input_ids=cur_win,
                q_ids=q_ids,
                jepa=jepa,
                bridge=bridge,
                mode=mode,
                alpha=alpha,
                k_steps=k_steps,
                max_rel_norm=max_rel_norm,
                gate=gate,
                rand_generator=gen_dec,
            )
            lg = forward_llm_with_mid_hook(llm, cur_win, mid_layer, hook_fn=hook_dec)[:, -1, :]
            nxt = lg.argmax(dim=-1, keepdim=True)  # [B, 1]

            active = ~finished
            tok_counts = tok_counts + active.long()
            nxt_list = nxt.squeeze(-1).tolist()
            for b in range(B):
                if not bool(finished[b].item()):
                    gen_rows[b].append(int(nxt_list[b]))

            cur = torch.cat([cur, nxt], dim=-1)
            finished = finished | (nxt.squeeze(-1) == EOS_ID)
            if bool(finished.all().item()):
                break

        ok = 0
        for b in range(B):
            pred = _extract_answer_from_gen(gen_rows[b])
            tgt = int(ans_ids[b, 0].item())
            ok += int(pred == tgt)

        row_entry: dict[str, Any] = {
            "acc": round(ok / max(1, B), 4),
            "ok": f"{ok}/{B}",
            "avg_fwd_passes": round(float(tok_counts.float().mean().item()), 2),
            "logp_next_step": round(next_step_logp, 5),
            "logp_step_result": round(step_result_logp, 5),
            "logp_answer": round(answer_logp, 5),
        }
        if baseline_by_depth is not None and str(d) in baseline_by_depth:
            b_row = baseline_by_depth[str(d)]
            row_entry["delta_logp_next_step"] = round(next_step_logp - float(b_row["logp_next_step"]), 5)
            row_entry["delta_logp_step_result"] = round(step_result_logp - float(b_row["logp_step_result"]), 5)
            row_entry["delta_logp_answer"] = round(answer_logp - float(b_row["logp_answer"]), 5)
        else:
            row_entry["delta_logp_next_step"] = 0.0
            row_entry["delta_logp_step_result"] = 0.0
            row_entry["delta_logp_answer"] = 0.0

        by_depth[str(d)] = row_entry

    return by_depth


def summarize_arm_depths(
    by_depth: dict[str, Any],
    train_depths: tuple[int, ...],
    ood_depths: list[int],
) -> dict[str, Any]:
    def _mean(keys: list[int], field: str) -> float:
        vals = [float(by_depth[str(d)][field]) for d in keys]
        return sum(vals) / max(1, len(vals))

    id_list = list(train_depths)
    return {
        "id_mean_acc": round(_mean(id_list, "acc"), 4),
        "ood_mean_acc": round(_mean(ood_depths, "acc"), 4),
        "id_avg_fwd_passes": round(_mean(id_list, "avg_fwd_passes"), 2),
        "ood_avg_fwd_passes": round(_mean(ood_depths, "avg_fwd_passes"), 2),
        "id_delta_logp_next_step": round(_mean(id_list, "delta_logp_next_step"), 5),
        "id_delta_logp_step_result": round(_mean(id_list, "delta_logp_step_result"), 5),
        "id_delta_logp_answer": round(_mean(id_list, "delta_logp_answer"), 5),
        "ood_delta_logp_next_step": round(_mean(ood_depths, "delta_logp_next_step"), 5),
        "ood_delta_logp_step_result": round(_mean(ood_depths, "delta_logp_step_result"), 5),
        "ood_delta_logp_answer": round(_mean(ood_depths, "delta_logp_answer"), 5),
    }


# ---------------------------------------------------------------------------
# Arm 5: Train Tiny Residual Gate (<1K params, LLM & JEPA 100% Frozen!)
# ---------------------------------------------------------------------------
def _param_checksum(model: nn.Module) -> float:
    with torch.no_grad():
        return float(sum(float(p.detach().float().sum().item()) for p in model.parameters()))


def train_transposition_gate(
    llm: CausalTransformerBackbone,
    jepa: StepJEPAV2Model,
    bridge: ProcrustesBridge,
    *,
    mid_layer: int,
    train_depths: tuple[int, ...],
    train_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    mod_p: int,
    device: torch.device,
    max_rel_norm: float = 1.5,
) -> tuple[TranspositionResidualGate, dict[str, Any]]:
    """Train ONLY `TranspositionResidualGate` (`< 1K` params) while `llm` and `jepa` stay 100% FROZEN."""
    llm.eval()
    jepa.eval()
    for p in llm.parameters():
        assert not p.requires_grad, "LLM must be 100% frozen before gate training!"
    for p in jepa.parameters():
        assert not p.requires_grad, "StepJEPA-V2 must be 100% frozen before gate training!"

    llm_chk_before = _param_checksum(llm)
    jepa_chk_before = _param_checksum(jepa)

    torch.manual_seed(seed)
    rng = random.Random(seed)
    gate = TranspositionResidualGate(llm.cfg.hidden_size, init_scale=0.05).to(device)
    gate_params = sum(p.numel() for p in gate.parameters())
    assert gate_params < 1000, f"Gate parameter budget exceeded: {gate_params} >= 1000"

    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, train_steps), eta_min=lr * 0.1)
    t0 = time.perf_counter()
    losses: list[float] = []

    gate.train()
    for st in range(int(train_steps)):
        d = rng.choice(train_depths)
        batch = sample_multihop_batch(rng, batch_size, d, device, mod_p=mod_p)
        cot_ids = batch["cot_ids"]
        plen = int(batch["cot_prompt_len"])

        opt.zero_grad(set_to_none=True)
        hook_gate = make_step_sep_injection_hook(
            input_ids=cot_ids,
            q_ids=batch["q_ids"],
            jepa=jepa,
            bridge=bridge,
            mode="gated",
            max_rel_norm=max_rel_norm,
            gate=gate,
        )
        logits = forward_llm_with_mid_hook(llm, cot_ids, mid_layer, hook_fn=hook_gate)
        sl = logits[:, plen - 1 : -1, :]
        tg = cot_ids[:, plen:]
        loss = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), tg.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        sched.step()
        if st >= max(0, train_steps - 20):
            losses.append(float(loss.detach().item()))

    gate.eval()
    llm_frozen_ok = math.isclose(llm_chk_before, _param_checksum(llm), rel_tol=0.0, abs_tol=1e-9)
    jepa_frozen_ok = math.isclose(jepa_chk_before, _param_checksum(jepa), rel_tol=0.0, abs_tol=1e-9)
    assert llm_frozen_ok and jepa_frozen_ok, "Frozen model weights changed during gate training!"

    return gate, {
        "params": gate_params,
        "llm_frozen_verified": llm_frozen_ok,
        "jepa_frozen_verified": jepa_frozen_ok,
        "train_steps": int(train_steps),
        "train_s": round(time.perf_counter() - t0, 2),
        "final_loss": round(sum(losses) / max(1, len(losses)), 5),
        "w_k1_abs_mean": round(float(gate.w_k1.detach().abs().mean().item()), 5),
        "w_k2_abs_mean": round(float(gate.w_k2.detach().abs().mean().item()), 5),
    }


# ---------------------------------------------------------------------------
# Utilities & Main Benchmark Runner
# ---------------------------------------------------------------------------
def _save_json(out_path: str, payload: dict[str, Any]) -> None:
    out_abs = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    tmp_path = out_abs + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, out_abs)


def _resolve_device(device_arg: str, tiny_smoke: bool) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if tiny_smoke:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _pregenerate_eval_batches(
    depths: tuple[int, ...],
    n_per_depth: int,
    seed: int,
    mod_p: int,
    device: torch.device,
) -> dict[int, dict[str, Any]]:
    rng = random.Random(seed)
    return {
        d: sample_multihop_batch(rng, n_per_depth, d, device, mod_p=mod_p)
        for d in depths
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track A: LLM -> Procrustes (Plato's Key) -> StepJEPA-V2 -> InvProcrustes -> LLM Benchmark"
    )
    ap.add_argument("--mod-p", type=int, default=5, help="Modular arithmetic base P (default 5)")
    ap.add_argument("--steps", type=int, default=1400, help="Training steps per independent model (default 1400)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--n-align-batches", type=int, default=20, help="Alignment train batches per depth")
    ap.add_argument("--gate-steps", type=int, default=250)
    ap.add_argument("--mlp-steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", default="results/world_model/llm_jepa_llm_toy.json")
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast <10s CPU end-to-end verification run")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = _resolve_device(args.device, args.tiny_smoke)

    if args.tiny_smoke:
        hidden = 64
        layers = 2
        heads = 4
        train_steps = 20
        batch_size = 16
        n_eval = 4
        n_val = 2
        n_align_batches = 4
        gate_steps = 15
        mlp_steps = 30
        train_depths = (2, 3)
        eval_depths = (2, 3, 4, 5)
    else:
        hidden = int(args.hidden)
        layers = int(args.layers)
        heads = int(args.heads)
        train_steps = int(args.steps)
        batch_size = int(args.batch_size)
        n_eval = int(args.n_eval)
        n_val = int(args.n_val)
        n_align_batches = int(args.n_align_batches)
        gate_steps = int(args.gate_steps)
        mlp_steps = int(args.mlp_steps)
        train_depths = (2, 3, 4, 5)
        eval_depths = (2, 3, 4, 5, 6, 7, 8, 9, 10)

    id_set = set(train_depths)
    ood_depths = [d for d in eval_depths if d not in id_set]

    # Use block_size=1 so each StepJEPA-V2 step latent z_t lives directly in R^D (exact bijection with LLM h_mid!)
    base_cfg = StepJEPAConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=hidden,
        num_layers=layers,
        num_heads=heads,
        block_size=1,
        sigreg_weight=0.20,
        jepa_weight=1.0,
        halt_weight=0.50,
        decode_weight=0.25,
        sigreg_slices=64 if not args.tiny_smoke else 32,
    )

    llm_seed = int(args.seed)
    jepa_seed = int(args.seed) + 1009

    print(
        f"[Track A: LLM->JEPA->LLM] Device={device} | MOD_P={args.mod_p} | "
        f"train={train_depths} -> OOD={tuple(ood_depths)} | steps={train_steps} | "
        f"llm_seed={llm_seed} vs jepa_seed={jepa_seed}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 1: Independently train & freeze LLM and StepJEPA-V2
    # ------------------------------------------------------------------
    llm, llm_tr = _train_explicit_cot(
        base_cfg,
        device,
        train_depths=train_depths,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=args.lr,
        seed=llm_seed,
        mod_p=args.mod_p,
    )
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    jepa, jepa_tr = train_step_jepa_v2(
        base_cfg,
        device,
        train_depths=train_depths,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=args.lr,
        seed=jepa_seed,
        mod_p=args.mod_p,
    )
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)

    # Verify strict zero-parameter-sharing independence
    llm_ptrs = {p.data_ptr() for p in llm.parameters()}
    jepa_ptrs = {p.data_ptr() for p in jepa.parameters()}
    assert llm_ptrs.isdisjoint(jepa_ptrs), "LLM and StepJEPA-V2 must not share any weights!"

    mid_layer = get_mid_layer_idx(llm)
    jepa_standalone_ev = eval_step_jepa_v2(
        jepa, device, depths=eval_depths, n_per_depth=n_eval, seed=999, mod_p=args.mod_p
    )
    jepa_standalone_summary = {
        "id_mean_acc": round(sum(jepa_standalone_ev[str(d)]["acc"] for d in train_depths) / len(train_depths), 4),
        "ood_mean_acc": round(sum(jepa_standalone_ev[str(d)]["acc"] for d in ood_depths) / len(ood_depths), 4),
    }
    print(
        f"[Models Frozen] LLM(seed={llm_seed}, loss={llm_tr['final_loss']}) | "
        f"StepJEPA-V2(seed={jepa_seed}, standalone={jepa_standalone_summary}) | mid_layer={mid_layer}/{layers}",
        flush=True,
    )

    # Pre-generate fixed held-out validation & test sets shared across ALL arms
    val_batches = _pregenerate_eval_batches(eval_depths, n_val, seed=2025, mod_p=args.mod_p, device=device)
    test_batches = _pregenerate_eval_batches(eval_depths, n_eval, seed=999, mod_p=args.mod_p, device=device)

    # ------------------------------------------------------------------
    # Stage 2: Collect paired (H_llm, Z_jepa) & Fit 3 Bridges (Train-only)
    # ------------------------------------------------------------------
    train_pairs = collect_paired_step_representations(
        llm,
        jepa,
        depths=train_depths,
        n_batches_per_depth=n_align_batches,
        batch_size=batch_size,
        seed=5050,
        mod_p=args.mod_p,
        device=device,
        mid_layer=mid_layer,
    )
    id_test_pairs = collect_paired_step_representations(
        llm,
        jepa,
        depths=train_depths,
        n_batches_per_depth=1,
        batch_size=n_eval,
        seed=999,
        mod_p=args.mod_p,
        device=device,
        mid_layer=mid_layer,
        pregenerated_batches=[test_batches[d] for d in train_depths],
    )
    ood_test_pairs = collect_paired_step_representations(
        llm,
        jepa,
        depths=tuple(ood_depths),
        n_batches_per_depth=1,
        batch_size=n_eval,
        seed=999,
        mod_p=args.mod_p,
        device=device,
        mid_layer=mid_layer,
        pregenerated_batches=[test_batches[d] for d in ood_depths],
    )

    procrustes = fit_procrustes_bridge(train_pairs.H_llm, train_pairs.Z_jepa).to(device)
    ridge = fit_ridge_bridge(train_pairs.H_llm, train_pairs.Z_jepa, lam=1.0).to(device)
    mlp_bridge, mlp_info = fit_mlp_bridge(
        train_pairs.H_llm,
        train_pairs.Z_jepa,
        steps=mlp_steps,
        batch_size=256,
        lr=2e-3,
        seed=args.seed + 707,
    )

    bridge_comparison: dict[str, Any] = {
        "n_train_pairs": int(train_pairs.H_llm.shape[0]),
        "n_id_test_pairs": int(id_test_pairs.H_llm.shape[0]),
        "n_ood_test_pairs": int(ood_test_pairs.H_llm.shape[0]),
        "procrustes": {
            "orthogonality_err": round(procrustes.orthogonality_err, 12),
            "scale_s": round(procrustes.scale_s, 6),
            "id": evaluate_bridge_fidelity(procrustes, llm, id_test_pairs, mid_layer),
            "ood": evaluate_bridge_fidelity(procrustes, llm, ood_test_pairs, mid_layer),
        },
        "ridge": {
            "lambda": 1.0,
            "id": evaluate_bridge_fidelity(ridge, llm, id_test_pairs, mid_layer),
            "ood": evaluate_bridge_fidelity(ridge, llm, ood_test_pairs, mid_layer),
        },
        "mlp": {
            **mlp_info,
            "id": evaluate_bridge_fidelity(mlp_bridge, llm, id_test_pairs, mid_layer),
            "ood": evaluate_bridge_fidelity(mlp_bridge, llm, ood_test_pairs, mid_layer),
        },
    }
    for bname in ("procrustes", "ridge", "mlp"):
        b_id = bridge_comparison[bname]["id"]
        b_ood = bridge_comparison[bname]["ood"]
        print(
            f"[Bridge {bname:10s}] ID(fwd_cos={b_id['fwd_cosine']:.4f}, rt_cos={b_id['roundtrip_cosine']:.5f}, "
            f"rt_l2={b_id['roundtrip_rel_l2']:.5f}, KL={b_id['roundtrip_next_token_kl']:.6f}) | "
            f"OOD(fwd_cos={b_ood['fwd_cosine']:.4f}, rt_cos={b_ood['roundtrip_cosine']:.5f}, "
            f"KL={b_ood['roundtrip_next_token_kl']:.6f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 3: Closed-Loop Live Residual Injection (5 Arms)
    # ------------------------------------------------------------------
    # Arm 1: Frozen CoT Baseline (alpha = 0)
    arm1_by_depth = evaluate_arm_on_datasets(
        llm, jepa, procrustes, test_batches, mid_layer=mid_layer, mode="baseline", alpha=0.0
    )
    arm1_summary = summarize_arm_depths(arm1_by_depth, train_depths, ood_depths)
    print(f"[Arm 1: Frozen CoT Base   ] {json.dumps(arm1_summary)}", flush=True)

    # Arm 2: Procrustes Identity Control (LLM -> Procrustes -> InvProcrustes -> LLM)
    arm2_by_depth = evaluate_arm_on_datasets(
        llm,
        None,
        procrustes,
        test_batches,
        mid_layer=mid_layer,
        mode="identity",
        baseline_by_depth=arm1_by_depth,
    )
    arm2_summary = summarize_arm_depths(arm2_by_depth, train_depths, ood_depths)
    print(f"[Arm 2: Procrustes Ident  ] {json.dumps(arm2_summary)}", flush=True)

    # Arm 4 Val Sweep: Zero-grad Procrustes transposition of StepJEPA-V2 (K=1 & K=2, alpha in 0.05, 0.15, 0.30)
    val_base_by_depth = evaluate_arm_on_datasets(
        llm, jepa, procrustes, val_batches, mid_layer=mid_layer, mode="baseline", alpha=0.0
    )
    alpha_grid = (0.05, 0.15, 0.30)
    val_grid_rows: list[dict[str, Any]] = []
    best_by_k: dict[int, tuple[float, float]] = {}  # k -> (val_score, best_alpha)
    best_overall = (-1e18, 1, 0.05)  # (val_score, best_k, best_alpha)

    for k_steps in (1, 2):
        best_k_score = -1e18
        best_k_alpha = alpha_grid[0]
        for alpha in alpha_grid:
            v_ev = evaluate_arm_on_datasets(
                llm,
                jepa,
                procrustes,
                val_batches,
                mid_layer=mid_layer,
                mode="zero_grad",
                alpha=alpha,
                k_steps=k_steps,
                baseline_by_depth=val_base_by_depth,
            )
            v_sum = summarize_arm_depths(v_ev, train_depths, ood_depths)
            # Composite val score: primary OOD+ID acc, tie-broken cleanly by OOD+ID delta logP
            val_score = (
                0.5 * v_sum["id_mean_acc"]
                + 0.5 * v_sum["ood_mean_acc"]
                + 0.05 * (v_sum["id_delta_logp_answer"] + v_sum["ood_delta_logp_answer"])
                + 0.02 * (v_sum["id_delta_logp_next_step"] + v_sum["ood_delta_logp_next_step"])
            )
            val_grid_rows.append({
                "k_steps": k_steps,
                "alpha": alpha,
                "val_score": round(val_score, 6),
                "summary": v_sum,
            })
            if val_score > best_k_score:
                best_k_score = val_score
                best_k_alpha = alpha
            if val_score > best_overall[0]:
                best_overall = (val_score, k_steps, alpha)
        best_by_k[k_steps] = (best_k_score, best_k_alpha)

    selected_k = int(best_overall[1])
    selected_alpha = float(best_overall[2])

    # Arm 4 Held-Out Test: evaluate BOTH K=1 and K=2 at their val-selected alphas
    arm4_k1_alpha = float(best_by_k[1][1])
    arm4_k2_alpha = float(best_by_k[2][1])
    arm4_k1_by_depth = evaluate_arm_on_datasets(
        llm,
        jepa,
        procrustes,
        test_batches,
        mid_layer=mid_layer,
        mode="zero_grad",
        alpha=arm4_k1_alpha,
        k_steps=1,
        baseline_by_depth=arm1_by_depth,
    )
    arm4_k1_summary = summarize_arm_depths(arm4_k1_by_depth, train_depths, ood_depths)

    arm4_k2_by_depth = evaluate_arm_on_datasets(
        llm,
        jepa,
        procrustes,
        test_batches,
        mid_layer=mid_layer,
        mode="zero_grad",
        alpha=arm4_k2_alpha,
        k_steps=2,
        baseline_by_depth=arm1_by_depth,
    )
    arm4_k2_summary = summarize_arm_depths(arm4_k2_by_depth, train_depths, ood_depths)

    arm4_by_depth = arm4_k1_by_depth if selected_k == 1 else arm4_k2_by_depth
    arm4_summary = arm4_k1_summary if selected_k == 1 else arm4_k2_summary
    print(
        f"[Arm 4: Zero-Grad K={selected_k} a={selected_alpha}] {json.dumps(arm4_summary)}",
        flush=True,
    )
    print(f"  -> K=1 (a={arm4_k1_alpha}): {json.dumps(arm4_k1_summary)}", flush=True)
    print(f"  -> K=2 (a={arm4_k2_alpha}): {json.dumps(arm4_k2_summary)}", flush=True)

    # Arm 3: Norm-matched Random Delta Control at exact same (selected_k, selected_alpha)
    arm3_by_depth = evaluate_arm_on_datasets(
        llm,
        jepa,
        procrustes,
        test_batches,
        mid_layer=mid_layer,
        mode="random_delta",
        alpha=selected_alpha,
        k_steps=selected_k,
        rand_seed=args.seed + 9090,
        baseline_by_depth=arm1_by_depth,
    )
    arm3_summary = summarize_arm_depths(arm3_by_depth, train_depths, ood_depths)
    print(f"[Arm 3: Random Delta Ctrl ] {json.dumps(arm3_summary)}", flush=True)

    # Arm 5: Tiny Learned Residual Gate (<1K params, LLM & JEPA 100% Frozen!)
    gate, gate_info = train_transposition_gate(
        llm,
        jepa,
        procrustes,
        mid_layer=mid_layer,
        train_depths=train_depths,
        train_steps=gate_steps,
        batch_size=batch_size,
        lr=3e-3,
        seed=args.seed + 3030,
        mod_p=args.mod_p,
        device=device,
    )
    arm5_by_depth = evaluate_arm_on_datasets(
        llm,
        jepa,
        procrustes,
        test_batches,
        mid_layer=mid_layer,
        mode="gated",
        gate=gate,
        baseline_by_depth=arm1_by_depth,
    )
    arm5_summary = summarize_arm_depths(arm5_by_depth, train_depths, ood_depths)
    print(
        f"[Arm 5: Gated (<1K={gate_info['params']}) ] {json.dumps(arm5_summary)}",
        flush=True,
    )

    deltas = {
        "identity_minus_baseline_id_acc": round(arm2_summary["id_mean_acc"] - arm1_summary["id_mean_acc"], 4),
        "identity_minus_baseline_ood_acc": round(arm2_summary["ood_mean_acc"] - arm1_summary["ood_mean_acc"], 4),
        "zero_grad_minus_baseline_id_acc": round(arm4_summary["id_mean_acc"] - arm1_summary["id_mean_acc"], 4),
        "zero_grad_minus_baseline_ood_acc": round(arm4_summary["ood_mean_acc"] - arm1_summary["ood_mean_acc"], 4),
        "zero_grad_minus_random_ood_acc": round(arm4_summary["ood_mean_acc"] - arm3_summary["ood_mean_acc"], 4),
        "gated_minus_baseline_id_acc": round(arm5_summary["id_mean_acc"] - arm1_summary["id_mean_acc"], 4),
        "gated_minus_baseline_ood_acc": round(arm5_summary["ood_mean_acc"] - arm1_summary["ood_mean_acc"], 4),
        "gated_minus_zero_grad_ood_acc": round(arm5_summary["ood_mean_acc"] - arm4_summary["ood_mean_acc"], 4),
        "zero_grad_ood_delta_logp_next_step": arm4_summary["ood_delta_logp_next_step"],
        "zero_grad_ood_delta_logp_answer": arm4_summary["ood_delta_logp_answer"],
        "gated_ood_delta_logp_next_step": arm5_summary["ood_delta_logp_next_step"],
        "gated_ood_delta_logp_answer": arm5_summary["ood_delta_logp_answer"],
    }

    payload: dict[str, Any] = {
        "benchmark": "Track A: LLM -> Procrustes (Plato's Key) -> StepJEPA-V2 -> InvProcrustes -> LLM",
        "tiny_smoke": bool(args.tiny_smoke),
        "device": str(device),
        "mod_p": int(args.mod_p),
        "steps": int(train_steps),
        "train_depths": list(train_depths),
        "ood_depths": ood_depths,
        "mid_layer": mid_layer,
        "config": base_cfg.to_dict(),
        "models": {
            "llm_frozen": {"seed": llm_seed, **llm_tr},
            "jepa_v2_frozen": {
                "seed": jepa_seed,
                **jepa_tr,
                "standalone_summary": jepa_standalone_summary,
                "standalone_by_depth": jepa_standalone_ev,
            },
        },
        "bridge_comparison": bridge_comparison,
        "val_sweep_zero_grad": {
            "selected_k": selected_k,
            "selected_alpha": selected_alpha,
            "best_alpha_by_k": {"1": arm4_k1_alpha, "2": arm4_k2_alpha},
            "grid": val_grid_rows,
        },
        "gate_train": gate_info,
        "arms": {
            "frozen_cot_baseline": {
                "summary": arm1_summary,
                "by_depth": arm1_by_depth,
            },
            "procrustes_identity_control": {
                "summary": arm2_summary,
                "by_depth": arm2_by_depth,
            },
            "random_delta_control": {
                "alpha": selected_alpha,
                "k_steps": selected_k,
                "summary": arm3_summary,
                "by_depth": arm3_by_depth,
            },
            "llm_jepa_llm_zero_grad": {
                "selected_k": selected_k,
                "selected_alpha": selected_alpha,
                "summary": arm4_summary,
                "by_depth": arm4_by_depth,
                "k1": {"alpha": arm4_k1_alpha, "summary": arm4_k1_summary, "by_depth": arm4_k1_by_depth},
                "k2": {"alpha": arm4_k2_alpha, "summary": arm4_k2_summary, "by_depth": arm4_k2_by_depth},
            },
            "llm_jepa_llm_gated": {
                "gate_params": gate_info["params"],
                "summary": arm5_summary,
                "by_depth": arm5_by_depth,
            },
        },
        "deltas": deltas,
        "completed_arms": [
            "frozen_cot_baseline",
            "procrustes_identity_control",
            "random_delta_control",
            "llm_jepa_llm_zero_grad",
            "llm_jepa_llm_gated",
        ],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    _save_json(args.out, payload)
    print(f"[Deltas] {json.dumps(deltas)}", flush=True)
    print(f"[Track A: LLM->JEPA->LLM] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
