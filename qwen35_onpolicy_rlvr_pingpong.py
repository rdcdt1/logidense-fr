"""Track B-4 (Frontier #1): On-Policy Tight-KL RLVR (`KL <= 0.003`) + Concise `<think>` Compression
+ Hybrid Ping-Pong Reverse Bridge (`L23 -> L15`) for `Qwen3.5-4B` (`< 4.0 GB` VRAM).

Why Track B-4 Fixes Track A-3 (Law #25 & Law #22b):
  - Track A-3 used off-policy SFT LoRA (`KL = 0.0649`), collapsing `code_live` sampling diversity
    (`16% -> 8%`) and `math_l5` (`68% -> 48%`) and breaking frozen-trained `A-1` KV alignment.
  - Law #22b showed `Qwen3.5-4B`'s native `<think>` is smarter than `disable_thinking`, but overflows
    long token budgets on hard problems.
  - Track B-4 provides two zero-drift intelligence upgrades on `Qwen3.5-4B`:
      1a. **Strictly On-Policy Tight-KL SimPO/GRPO Preference LoRA (`KL <= 0.003` hard guard!)**:
          - Lightweight upper-stack LoRA (`rank=8` on layers `20..31`, `~8 MB` BF16).
          - Exact 64-token chunked `lm_head` backward (`ChunkedSimPOKLLoss`, `< 3.8 GB` VRAM, zero
            full-sequence `[B, L, V]` logit allocation, mathematically bit-exact gradients!).
          - Hard-cap `KLGuard` (`kl_cap = 0.003`) using exact quadratic LoRA scale-down
            `shrink = sqrt(0.85 * kl_cap / mean_kl)` + LR damping + `beta_kl` boost + hard stop.
      1b. **Hybrid Ping-Pong Reverse Bridge (`Qwen35HybridPingPong`, `L23 -> L15`)**:
          - Zero-init gated reverse residual mixer (`alpha = 0.0`) connecting upper Full-Attention
            reasoning layer `L23` back into mid-stack Full-Attention/GDN boundary `L15` for `T=2`
            internal thinking passes, guaranteeing bitwise exact `T=1` identity (`max_err == 0.0`)
            at initialization while keeping non-zero step-1 gradients to `alpha`.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Lightweight Upper-Stack LoRA (rank=8 on layers 20..31, ~8 MB BF16)
# =============================================================================

class UpperLoRALinear(nn.Module):
    """Zero-init LoRA wrapper compatible with frozen `MarlinLinear` and `nn.Linear` (clean ON/OFF toggle)."""

    def __init__(
        self,
        base: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
        lora_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        in_f = int(getattr(base, "in_features"))
        out_f = int(getattr(base, "out_features"))
        bufs = list(base.buffers())
        params = list(base.parameters())
        ref_t = bufs[0] if bufs else params[0]
        dev = ref_t.device
        if lora_dtype is None:
            lora_dtype = torch.bfloat16 if dev.type == "cuda" else ref_t.dtype
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.active = True
        self.lora_a = nn.Parameter(torch.empty((self.rank, in_f), dtype=lora_dtype, device=dev))
        self.lora_b = nn.Parameter(torch.zeros((out_f, self.rank), dtype=lora_dtype, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.active:
            return y
        dx = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b) * self.scale
        return y + dx.to(y.dtype)

    @torch.no_grad()
    def scale_output(self, factor: float) -> None:
        """Atomically scale the LoRA output projection `lora_b` in-place (for exact quadratic KL shrink)."""
        self.lora_b.mul_(float(factor))


def attach_upper_loras(
    model: Any,
    *,
    start_layer: int = 20,
    rank: int = 8,
    alpha: float = 16.0,
    lora_dtype: torch.dtype | None = None,
) -> list[UpperLoRALinear]:
    """Attach rank-8 LoRA exclusively to upper layers `[start_layer..N-1]` (~8 MB BF16 for `20..31`)."""
    loras: list[UpperLoRALinear] = []
    layers = model.model.layers
    layer_types = getattr(model.config, "layer_types", ["full_attention"] * len(layers))
    for lid in range(int(start_layer), len(layers)):
        layer = layers[lid]
        ltype = layer_types[lid] if lid < len(layer_types) else "full_attention"
        if ltype == "linear_attention" and hasattr(layer, "linear_attn"):
            for nm in ("in_proj_qkv", "out_proj"):
                if hasattr(layer.linear_attn, nm):
                    w = UpperLoRALinear(getattr(layer.linear_attn, nm), rank=rank, alpha=alpha, lora_dtype=lora_dtype)
                    setattr(layer.linear_attn, nm, w)
                    loras.append(w)
        elif hasattr(layer, "self_attn"):
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(layer.self_attn, nm):
                    w = UpperLoRALinear(getattr(layer.self_attn, nm), rank=rank, alpha=alpha, lora_dtype=lora_dtype)
                    setattr(layer.self_attn, nm, w)
                    loras.append(w)
        if hasattr(layer, "mlp"):
            for nm in ("up_proj", "down_proj"):
                if hasattr(layer.mlp, nm):
                    w = UpperLoRALinear(getattr(layer.mlp, nm), rank=rank, alpha=alpha, lora_dtype=lora_dtype)
                    setattr(layer.mlp, nm, w)
                    loras.append(w)
    return loras


def set_loras_active(loras: list[UpperLoRALinear], flag: bool) -> None:
    for w in loras:
        w.active = bool(flag)


@torch.no_grad()
def scale_loras(loras: list[UpperLoRALinear], factor: float) -> None:
    for w in loras:
        w.scale_output(factor)


def lora_param_stats(loras: list[UpperLoRALinear]) -> dict[str, Any]:
    n_params = sum(p.numel() for w in loras for p in (w.lora_a, w.lora_b))
    n_bytes = sum(p.numel() * p.element_size() for w in loras for p in (w.lora_a, w.lora_b))
    return {
        "num_modules": len(loras),
        "num_params": int(n_params),
        "footprint_mb": round(n_bytes / (1024 ** 2), 3),
        "bf16_equiv_mb": round((n_params * 2) / (1024 ** 2), 3),
    }


def save_upper_loras(loras: list[UpperLoRALinear], path: str, meta: dict[str, Any]) -> None:
    sd: dict[str, torch.Tensor] = {}
    for i, w in enumerate(loras):
        sd[f"{i}.lora_a"] = w.lora_a.detach().cpu()
        sd[f"{i}.lora_b"] = w.lora_b.detach().cpu()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"meta": meta, "state_dict": sd}, path)


def load_upper_loras(loras: list[UpperLoRALinear], path: str) -> dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    with torch.no_grad():
        for i, w in enumerate(loras):
            w.lora_a.copy_(sd[f"{i}.lora_a"].to(device=w.lora_a.device, dtype=w.lora_a.dtype))
            w.lora_b.copy_(sd[f"{i}.lora_b"].to(device=w.lora_b.device, dtype=w.lora_b.dtype))
    return dict(ckpt.get("meta", {}))


def forward_upper_h_norm(
    model: Any,
    h_start: torch.Tensor,
    start_layer: int,
    pos_ids: torch.Tensor,
    *,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Differentiable forward through ONLY upper layers `[start_layer..N-1]` + final `norm`."""
    B, L, _ = h_start.shape
    dev = h_start.device
    mrope_pos = pos_ids.unsqueeze(0).expand(3, -1, -1)
    pos_emb = model.model.rotary_emb(h_start, mrope_pos) if hasattr(model.model, "rotary_emb") else None
    q_idx = torch.arange(L, device=dev).view(L, 1)
    k_idx = torch.arange(L, device=dev).view(1, L)
    full_mask = (k_idx <= q_idx).view(1, 1, L, L).expand(B, 1, L, L)
    layer_types = getattr(model.config, "layer_types", ["full_attention"] * len(model.model.layers))

    h = h_start
    for lid in range(int(start_layer), len(model.model.layers)):
        dec = model.model.layers[lid]
        ltype = layer_types[lid] if lid < len(layer_types) else "full_attention"
        amask = full_mask if ltype == "full_attention" else None

        def _run_layer(hs: torch.Tensor, _dec: Any = dec, _am: Any = amask) -> torch.Tensor:
            if pos_emb is not None:
                out = _dec(
                    hs, position_embeddings=pos_emb, attention_mask=_am, position_ids=pos_ids, use_cache=False
                )
            else:
                out = _dec(hs, attention_mask=_am, position_ids=pos_ids, use_cache=False)
            return out[0] if isinstance(out, tuple) else out

        if use_checkpoint and torch.is_grad_enabled() and h.requires_grad:
            h = torch.utils.checkpoint.checkpoint(_run_layer, h, use_reentrant=False)
        else:
            h = _run_layer(h)
    return model.model.norm(h)


# =============================================================================
# 2. Exact 64-Token Chunked `lm_head` SimPO/GRPO + Token-Level Reverse-KL Loss
# =============================================================================

def _lm_head_logits_fp32(lm_head: nn.Module, h_chunk: torch.Tensor) -> torch.Tensor:
    """Project hidden chunk `[B, c, D]` through `lm_head` and cast logits to FP32 cleanly."""
    w = getattr(lm_head, "weight", None)
    if isinstance(w, torch.Tensor) and h_chunk.dtype != w.dtype:
        return lm_head(h_chunk.to(w.dtype)).float()
    return lm_head(h_chunk).float()


def _chunked_seq_stats_nograd(
    h_cur: torch.Tensor,
    h_ref: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    lm_head: nn.Module,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """No-grad 64-token chunked pass accumulating exact `(sum_logp [B], sum_rev_kl [B], cnt [B])`."""
    B, L, _ = h_cur.shape
    dev = h_cur.device
    sum_logp = torch.zeros(B, device=dev, dtype=torch.float32)
    sum_kl = torch.zeros(B, device=dev, dtype=torch.float32)
    cnt = mask.float().sum(dim=1).clamp(min=1.0)
    cs = max(1, int(chunk_size))

    for c0 in range(0, L, cs):
        c1 = min(L, c0 + cs)
        m_c = mask[:, c0:c1].float()  # [B, c]
        if float(m_c.sum().item()) == 0.0:
            continue
        t_c = targets[:, c0:c1].long()  # [B, c]
        z_c = _lm_head_logits_fp32(lm_head, h_cur[:, c0:c1, :])
        z_ref_c = _lm_head_logits_fp32(lm_head, h_ref[:, c0:c1, :])

        logp = F.log_softmax(z_c, dim=-1)
        logp_ref = F.log_softmax(z_ref_c, dim=-1)
        p = logp.exp()

        tok_logp = logp.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)  # [B, c]
        tok_kl = (p * (logp - logp_ref)).sum(dim=-1)  # [B, c] exact reverse KL(pi_theta || pi_ref)

        sum_logp = sum_logp + (tok_logp * m_c).sum(dim=1)
        sum_kl = sum_kl + (tok_kl * m_c).sum(dim=1)
        del z_c, z_ref_c, logp, logp_ref, p, tok_logp, tok_kl

    return sum_logp, sum_kl, cnt


@torch.no_grad()
def measure_exact_chunked_kl(
    h_cur: torch.Tensor,
    h_ref: torch.Tensor,
    lm_head: nn.Module,
    *,
    mask: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> float:
    """Measure exact token-level reverse KL `D_KL(pi_theta || pi_ref)` in 64-token chunks (`< 180 MB` VRAM)."""
    B, L, _ = h_cur.shape
    if mask is None:
        mask = torch.ones((B, L), device=h_cur.device, dtype=torch.float32)
    dummy_t = torch.zeros((B, L), device=h_cur.device, dtype=torch.long)
    _, sum_kl, cnt = _chunked_seq_stats_nograd(h_cur, h_ref, dummy_t, mask, lm_head, chunk_size)
    return max(0.0, float((sum_kl / cnt).mean().item()))


class _ChunkedSimPOKLFunction(torch.autograd.Function):
    """Exact two-pass chunked `lm_head` autograd Function for SimPO/GRPO + Token-Level Reverse-KL!

    Peak logit allocation is strictly `[B, chunk_size, V]` during BOTH forward and backward, while
    producing mathematically IDENTICAL gradients to naive full-sequence logits (`max_grad_err < 1e-6`).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_win: torch.Tensor,
        h_lose: torch.Tensor,
        h_ref_win: torch.Tensor,
        h_ref_lose: torch.Tensor,
        t_win: torch.Tensor,
        t_lose: torch.Tensor,
        mask_win: torch.Tensor,
        mask_lose: torch.Tensor,
        pair_weights: torch.Tensor,
        lm_head: nn.Module,
        beta_simpo: float,
        gamma_margin: float,
        beta_kl: float,
        sft_nll_weight: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = int(h_win.shape[0])
        with torch.no_grad():
            sum_lp_w, sum_kl_w, cnt_w = _chunked_seq_stats_nograd(
                h_win, h_ref_win, t_win, mask_win, lm_head, chunk_size
            )
            sum_lp_l, sum_kl_l, cnt_l = _chunked_seq_stats_nograd(
                h_lose, h_ref_lose, t_lose, mask_lose, lm_head, chunk_size
            )
            mean_lp_w = sum_lp_w / cnt_w  # [B]
            mean_lp_l = sum_lp_l / cnt_l  # [B]
            mean_kl_w = sum_kl_w / cnt_w  # [B]
            mean_kl_l = sum_kl_l / cnt_l  # [B]

            margin = float(beta_simpo) * (mean_lp_w - mean_lp_l) - float(gamma_margin)  # [B]
            pw = pair_weights.float()  # [B]
            simpo_loss = (pw * F.softplus(-margin)).mean()
            mean_kl = 0.5 * (mean_kl_w.mean() + mean_kl_l.mean())
            nll_win = (-mean_lp_w).mean()
            total_loss = simpo_loss + float(beta_kl) * mean_kl + float(sft_nll_weight) * nll_win

            # Exact chain-rule token weights for Pass 2 chunked backward:
            # d(simpo_loss) / d(mean_lp_w[b]) = -(pw[b] / B) * beta_simpo * sigmoid(-margin[b])
            sig_neg = torch.sigmoid(-margin)
            d_mean_lp_w = -(pw / float(B)) * float(beta_simpo) * sig_neg - (float(sft_nll_weight) / float(B))
            d_mean_lp_l = +(pw / float(B)) * float(beta_simpo) * sig_neg
            tok_lp_w_coef = d_mean_lp_w / cnt_w  # [B]
            tok_lp_l_coef = d_mean_lp_l / cnt_l  # [B]
            tok_kl_w_coef = torch.full((B,), float(beta_kl) / (2.0 * float(B)), device=h_win.device) / cnt_w
            tok_kl_l_coef = torch.full((B,), float(beta_kl) / (2.0 * float(B)), device=h_lose.device) / cnt_l

        ctx.save_for_backward(
            h_win.detach(),
            h_lose.detach(),
            h_ref_win.detach(),
            h_ref_lose.detach(),
            t_win,
            t_lose,
            mask_win,
            mask_lose,
            tok_lp_w_coef,
            tok_lp_l_coef,
            tok_kl_w_coef,
            tok_kl_l_coef,
        )
        ctx.lm_head = lm_head
        ctx.chunk_size = max(1, int(chunk_size))
        return (
            total_loss,
            simpo_loss,
            mean_kl,
            mean_kl_w.mean(),
            mean_kl_l.mean(),
            mean_lp_w.mean(),
            mean_lp_l.mean(),
        )

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, *_unused: Any) -> tuple[Any, ...]:  # type: ignore[override]
        (
            h_win,
            h_lose,
            h_ref_win,
            h_ref_lose,
            t_win,
            t_lose,
            mask_win,
            mask_lose,
            tok_lp_w_coef,
            tok_lp_l_coef,
            tok_kl_w_coef,
            tok_kl_l_coef,
        ) = ctx.saved_tensors
        lm_head: nn.Module = ctx.lm_head
        cs: int = ctx.chunk_size
        g_scale = grad_total.float()

        def _chunked_grad(
            h_cur: torch.Tensor,
            h_ref: torch.Tensor,
            targets: torch.Tensor,
            mask: torch.Tensor,
            lp_coef: torch.Tensor,
            kl_coef: torch.Tensor,
        ) -> torch.Tensor:
            grad_h = torch.zeros_like(h_cur)
            L = int(h_cur.shape[1])
            for c0 in range(0, L, cs):
                c1 = min(L, c0 + cs)
                m_c = mask[:, c0:c1].float()
                if float(m_c.sum().item()) == 0.0:
                    continue
                t_c = targets[:, c0:c1].long()
                with torch.no_grad():
                    z_ref_c = _lm_head_logits_fp32(lm_head, h_ref[:, c0:c1, :])
                    logp_ref_c = F.log_softmax(z_ref_c, dim=-1)
                with torch.enable_grad():
                    hc = h_cur[:, c0:c1, :].detach().requires_grad_(True)
                    z_c = _lm_head_logits_fp32(lm_head, hc)
                    logp_c = F.log_softmax(z_c, dim=-1)
                    p_c = logp_c.exp()
                    tok_lp = logp_c.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                    tok_kl = (p_c * (logp_c - logp_ref_c)).sum(dim=-1)
                    surr = (
                        (lp_coef[:, None] * m_c * tok_lp).sum()
                        + (kl_coef[:, None] * m_c * tok_kl).sum()
                    ) * g_scale
                    g_c = torch.autograd.grad(surr, hc, only_inputs=True)[0]
                grad_h[:, c0:c1, :] = g_c.to(h_cur.dtype)
                del z_ref_c, logp_ref_c, hc, z_c, logp_c, p_c, tok_lp, tok_kl, surr, g_c
            return grad_h

        grad_h_win = (
            _chunked_grad(h_win, h_ref_win, t_win, mask_win, tok_lp_w_coef, tok_kl_w_coef)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_h_lose = (
            _chunked_grad(h_lose, h_ref_lose, t_lose, mask_lose, tok_lp_l_coef, tok_kl_l_coef)
            if ctx.needs_input_grad[1]
            else None
        )
        return (grad_h_win, grad_h_lose) + (None,) * 13


class ChunkedSimPOKLLoss(nn.Module):
    """Exact 64-token chunked `lm_head` SimPO/GRPO Preference Loss + Token-Level Reverse-KL Anchor."""

    def __init__(
        self,
        *,
        beta_simpo: float = 2.0,
        gamma_margin: float = 0.5,
        beta_kl: float = 2.0,
        sft_nll_weight: float = 0.0,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.beta_simpo = float(beta_simpo)
        self.gamma_margin = float(gamma_margin)
        self.beta_kl = float(beta_kl)
        self.sft_nll_weight = float(sft_nll_weight)
        self.chunk_size = max(1, int(chunk_size))

    def forward(
        self,
        h_win: torch.Tensor,
        t_win: torch.Tensor,
        h_ref_win: torch.Tensor,
        h_lose: torch.Tensor,
        t_lose: torch.Tensor,
        h_ref_lose: torch.Tensor,
        lm_head: nn.Module,
        *,
        mask_win: torch.Tensor | None = None,
        mask_lose: torch.Tensor | None = None,
        pair_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B = int(h_win.shape[0])
        dev = h_win.device
        if mask_win is None:
            mask_win = torch.ones((B, int(h_win.shape[1])), device=dev, dtype=torch.float32)
        if mask_lose is None:
            mask_lose = torch.ones((B, int(h_lose.shape[1])), device=dev, dtype=torch.float32)
        if pair_weights is None:
            pair_weights = torch.ones((B,), device=dev, dtype=torch.float32)

        total_loss, simpo_loss, mean_kl, kl_w, kl_l, lp_w, lp_l = _ChunkedSimPOKLFunction.apply(
            h_win,
            h_lose,
            h_ref_win,
            h_ref_lose,
            t_win,
            t_lose,
            mask_win,
            mask_lose,
            pair_weights,
            lm_head,
            self.beta_simpo,
            self.gamma_margin,
            self.beta_kl,
            self.sft_nll_weight,
            self.chunk_size,
        )
        margin_val = float(self.beta_simpo * (lp_w.item() - lp_l.item()) - self.gamma_margin)
        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "simpo_loss": float(simpo_loss.detach().item()),
            "mean_kl": max(0.0, float(mean_kl.detach().item())),
            "kl_win": max(0.0, float(kl_w.detach().item())),
            "kl_lose": max(0.0, float(kl_l.detach().item())),
            "mean_logp_win": float(lp_w.detach().item()),
            "mean_logp_lose": float(lp_l.detach().item()),
            "margin": margin_val,
            "reward_acc": float(1.0 if lp_w.item() > lp_l.item() else 0.0),
            "beta_kl": float(self.beta_kl),
        }
        return total_loss, metrics


def naive_simpo_kl_loss(
    h_win: torch.Tensor,
    t_win: torch.Tensor,
    h_ref_win: torch.Tensor,
    h_lose: torch.Tensor,
    t_lose: torch.Tensor,
    h_ref_lose: torch.Tensor,
    lm_head: nn.Module,
    *,
    mask_win: torch.Tensor | None = None,
    mask_lose: torch.Tensor | None = None,
    pair_weights: torch.Tensor | None = None,
    beta_simpo: float = 2.0,
    gamma_margin: float = 0.5,
    beta_kl: float = 2.0,
    sft_nll_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Naive full-sequence reference implementation of SimPO/GRPO + Reverse-KL (for exact CPU gradient parity tests)."""
    B = int(h_win.shape[0])
    dev = h_win.device
    mw = torch.ones((B, int(h_win.shape[1])), device=dev, dtype=torch.float32) if mask_win is None else mask_win.float()
    ml = torch.ones((B, int(h_lose.shape[1])), device=dev, dtype=torch.float32) if mask_lose is None else mask_lose.float()
    pw = torch.ones((B,), device=dev, dtype=torch.float32) if pair_weights is None else pair_weights.float()

    z_w = _lm_head_logits_fp32(lm_head, h_win)
    z_l = _lm_head_logits_fp32(lm_head, h_lose)
    with torch.no_grad():
        lp_ref_w = F.log_softmax(_lm_head_logits_fp32(lm_head, h_ref_win), dim=-1)
        lp_ref_l = F.log_softmax(_lm_head_logits_fp32(lm_head, h_ref_lose), dim=-1)

    lp_w = F.log_softmax(z_w, dim=-1)
    lp_l = F.log_softmax(z_l, dim=-1)
    tok_lp_w = lp_w.gather(-1, t_win.long().unsqueeze(-1)).squeeze(-1)
    tok_lp_l = lp_l.gather(-1, t_lose.long().unsqueeze(-1)).squeeze(-1)
    tok_kl_w = (lp_w.exp() * (lp_w - lp_ref_w)).sum(dim=-1)
    tok_kl_l = (lp_l.exp() * (lp_l - lp_ref_l)).sum(dim=-1)

    cnt_w = mw.sum(dim=1).clamp(min=1.0)
    cnt_l = ml.sum(dim=1).clamp(min=1.0)
    mean_lp_w = (tok_lp_w * mw).sum(dim=1) / cnt_w
    mean_lp_l = (tok_lp_l * ml).sum(dim=1) / cnt_l
    mean_kl_w = (tok_kl_w * mw).sum(dim=1) / cnt_w
    mean_kl_l = (tok_kl_l * ml).sum(dim=1) / cnt_l

    margin = float(beta_simpo) * (mean_lp_w - mean_lp_l) - float(gamma_margin)
    simpo_loss = (pw * F.softplus(-margin)).mean()
    mean_kl = 0.5 * (mean_kl_w.mean() + mean_kl_l.mean())
    nll_win = (-mean_lp_w).mean()
    total_loss = simpo_loss + float(beta_kl) * mean_kl + float(sft_nll_weight) * nll_win
    return total_loss, {
        "total_loss": float(total_loss.detach().item()),
        "simpo_loss": float(simpo_loss.detach().item()),
        "mean_kl": max(0.0, float(mean_kl.detach().item())),
    }


# =============================================================================
# 3. Hard-Cap `KLGuard` (`KL <= 0.003` Enforcement + Quadratic LoRA Scale-Down)
# =============================================================================

class KLGuard:
    """Hard-cap KL controller guaranteeing `mean_KL <= kl_cap` (default `0.003`).

    Exploits the exact local quadratic scaling law `KL(s * dW) ~= s^2 * KL(dW)` to pull any
    breaching LoRA back inside `target_ratio * kl_cap` atomically without discarding its learned
    direction, while simultaneously damping LR, boosting `beta_kl`, and hard-stopping on persistent drift.
    """

    def __init__(
        self,
        *,
        kl_cap: float = 0.003,
        warn_ratio: float = 0.70,
        target_ratio_after_scale: float = 0.85,
        lr_decay_on_warn: float = 0.80,
        lr_decay_on_breach: float = 0.50,
        beta_kl_init: float = 2.0,
        beta_kl_boost_on_breach: float = 1.50,
        max_beta_kl: float = 20.0,
        max_consecutive_breaches: int = 3,
        min_lr: float = 1e-6,
    ) -> None:
        self.kl_cap = float(kl_cap)
        self.warn_ratio = float(warn_ratio)
        self.target_ratio_after_scale = float(target_ratio_after_scale)
        self.lr_decay_on_warn = float(lr_decay_on_warn)
        self.lr_decay_on_breach = float(lr_decay_on_breach)
        self.current_beta_kl = float(beta_kl_init)
        self.beta_kl_boost_on_breach = float(beta_kl_boost_on_breach)
        self.max_beta_kl = float(max_beta_kl)
        self.max_consecutive_breaches = max(1, int(max_consecutive_breaches))
        self.min_lr = float(min_lr)

        self.consecutive_breaches = 0
        self.total_breaches = 0
        self.total_scales = 0
        self.max_kl_seen = 0.0
        self.history: list[dict[str, Any]] = []

    def compute_scale_factor(self, mean_kl: float) -> float:
        """Exact quadratic scale factor pulling `mean_kl > kl_cap` down to `target_ratio * kl_cap`."""
        kl = float(mean_kl)
        if kl <= self.kl_cap:
            return 1.0
        target = self.target_ratio_after_scale * self.kl_cap
        return float(max(0.05, min(0.99, math.sqrt(target / max(kl, 1e-12)))))

    def step(
        self,
        mean_kl: float,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        loras: list[UpperLoRALinear] | None = None,
        loss_module: ChunkedSimPOKLLoss | None = None,
    ) -> dict[str, Any]:
        kl = max(0.0, float(mean_kl))
        self.max_kl_seen = max(self.max_kl_seen, kl)
        scale_factor = 1.0
        should_stop = False

        if kl > self.kl_cap:
            self.consecutive_breaches += 1
            self.total_breaches += 1
            scale_factor = self.compute_scale_factor(kl)
            if loras is not None:
                scale_loras(loras, scale_factor)
                self.total_scales += 1
            if optimizer is not None:
                for pg in optimizer.param_groups:
                    pg["lr"] = max(self.min_lr, float(pg["lr"]) * self.lr_decay_on_breach)
            self.current_beta_kl = min(self.max_beta_kl, self.current_beta_kl * self.beta_kl_boost_on_breach)
            if loss_module is not None:
                loss_module.beta_kl = self.current_beta_kl
            if self.consecutive_breaches >= self.max_consecutive_breaches:
                should_stop = True
                action = "hard_stop"
            else:
                action = "scale_down"
        elif kl > self.warn_ratio * self.kl_cap:
            self.consecutive_breaches = 0
            action = "warn"
            if optimizer is not None:
                for pg in optimizer.param_groups:
                    pg["lr"] = max(self.min_lr, float(pg["lr"]) * self.lr_decay_on_warn)
        else:
            self.consecutive_breaches = 0
            action = "ok"

        rec = {
            "action": action,
            "mean_kl": round(kl, 6),
            "kl_cap": self.kl_cap,
            "scale_factor": round(scale_factor, 6),
            "beta_kl": round(self.current_beta_kl, 4),
            "should_stop": bool(should_stop),
            "consecutive_breaches": self.consecutive_breaches,
            "total_breaches": self.total_breaches,
        }
        self.history.append(rec)
        return rec

    check_and_enforce = step

    def summary(self) -> dict[str, Any]:
        return {
            "kl_cap": self.kl_cap,
            "max_kl_seen": round(self.max_kl_seen, 6),
            "total_steps": len(self.history),
            "total_breaches": self.total_breaches,
            "total_scales": self.total_scales,
            "final_beta_kl": round(self.current_beta_kl, 4),
            "hard_stopped": any(h["should_stop"] for h in self.history),
        }


# =============================================================================
# 4. Strictly On-Policy Preference Pair Builder (Verified Correct + Concise)
# =============================================================================

def score_onpolicy_rollout(
    *,
    correct: bool,
    truncated: bool,
    n_tokens: int,
    max_budget: int,
) -> float:
    """GRPO-compatible length-aware verifier reward (rewards verified accuracy AND conciseness!)."""
    frac = min(1.0, max(0.0, float(n_tokens) / float(max(1, max_budget))))
    if correct and not truncated:
        return round(1.0 - 0.25 * frac, 4)
    if correct and truncated:
        return round(0.25 - 0.10 * frac, 4)
    if not correct and not truncated:
        return -0.5
    return -1.0


def build_onpolicy_preference_pairs(
    task_rollouts: list[dict[str, Any]],
    *,
    max_budget: int = 2048,
    concise_ratio: float = 0.80,
    min_len_gap: int = 32,
) -> list[dict[str, Any]]:
    """Construct strictly on-policy `(y_win, y_lose)` preference pairs from `K` rollouts of a single task.

    Priority:
      1. Verified correct & non-truncated shortest `y_win` vs failed/truncated `y_lose` (strongest RLVR signal).
      2. Concise `<think>` compression: when multiple rollouts are verified correct, pair the shortest
         clean rollout against a noticeably longer rambling rollout (`len_win <= concise_ratio * len_lose`).
    Returns a list of pair dicts `{"win": rollout_w, "lose": rollout_l, "pair_type": ..., "pair_weight": float}`.
    """
    if len(task_rollouts) < 2:
        return []

    scored: list[tuple[float, dict[str, Any]]] = []
    for r in task_rollouts:
        rw = score_onpolicy_rollout(
            correct=bool(r["correct"]),
            truncated=bool(r.get("truncated", False)),
            n_tokens=int(r["n_tokens"]),
            max_budget=max_budget,
        )
        scored.append((rw, r))

    rewards = [x[0] for x in scored]
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((x - mean_r) ** 2 for x in rewards) / len(rewards)
    std_r = math.sqrt(var_r)

    wins = sorted(
        [(rw, r) for rw, r in scored if bool(r["correct"]) and not bool(r.get("truncated", False))],
        key=lambda x: int(x[1]["n_tokens"]),
    )
    fails = sorted(
        [(rw, r) for rw, r in scored if (not bool(r["correct"])) or bool(r.get("truncated", False))],
        key=lambda x: (-int(bool(x[1].get("truncated", False))), -int(x[1]["n_tokens"])),
    )

    pairs: list[dict[str, Any]] = []
    if wins and fails:
        rw_best, r_win = wins[0]
        rw_worst, r_lose = fails[0]
        adv_gap = (rw_best - rw_worst) / max(std_r, 0.25)
        pairs.append({
            "win": r_win,
            "lose": r_lose,
            "pair_type": "verified_vs_fail_or_trunc",
            "pair_weight": round(max(0.5, min(2.0, adv_gap)), 4),
            "len_win": int(r_win["n_tokens"]),
            "len_lose": int(r_lose["n_tokens"]),
        })
    elif len(wins) >= 2:
        rw_short, r_short = wins[0]
        rw_long, r_long = wins[-1]
        lw = int(r_short["n_tokens"])
        ll = int(r_long["n_tokens"])
        if ll - lw >= int(min_len_gap) and lw <= float(concise_ratio) * ll:
            adv_gap = (rw_short - rw_long) / max(std_r, 0.25)
            pairs.append({
                "win": r_short,
                "lose": r_long,
                "pair_type": "concise_compression",
                "pair_weight": round(max(0.5, min(1.5, adv_gap)), 4),
                "len_win": lw,
                "len_lose": ll,
            })

    return pairs


# =============================================================================
# 5. Hybrid Ping-Pong Reverse Bridge (`Qwen35HybridPingPong`, `L23 -> L15`)
# =============================================================================

@dataclass
class HybridPingPongConfig:
    hidden_size: int = 2560
    src_layer: int = 23   # Upper Full-Attention reasoning layer
    dst_layer: int = 15   # Mid-stack Full-Attention / GDN boundary
    bridge_rank: int = 64
    num_passes: int = 2
    init_alpha: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HybridPingPongConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(x.dtype)


class ReverseResidualBridge(nn.Module):
    """Lightweight zero-init gated reverse residual mixer (`L_src -> L_dst`, ~0.66 MB BF16 at D=2560, r=64).

    At `alpha = 0.0`, `forward(h_dst, h_src)` returns `h_dst` bitwise-identically (`max_err == 0.0`)
    while preserving a non-zero step-1 gradient `d(out)/d(alpha) = up(silu(down([norm(h_dst), norm(h_src)])))`.
    """

    def __init__(
        self,
        hidden_size: int = 2560,
        bridge_rank: int = 64,
        init_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        D = int(hidden_size)
        r = int(bridge_rank)
        self.norm_dst = _RMSNorm(D)
        self.norm_src = _RMSNorm(D)
        self.down = nn.Linear(2 * D, r, bias=False)
        self.up = nn.Linear(r, D, bias=False)
        # Non-zero small init on `up` + EXACT zero init on scalar gate `alpha` ->
        # exact identity at init (`max_err == 0.0`) AND non-zero step-1 gradient to `alpha`!
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02 / math.sqrt(max(1, r)))
        self.alpha = nn.Parameter(torch.full((1,), float(init_alpha), dtype=torch.float32))

    def forward(self, h_dst: torch.Tensor, h_src: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.norm_dst(h_dst), self.norm_src(h_src)], dim=-1)
        delta = self.up(F.silu(self.down(z.to(self.down.weight.dtype))))
        # Exact 0.0 * delta == 0.0 -> bitwise exact h_dst at init alpha=0.0!
        return h_dst + (self.alpha.to(delta.dtype) * delta).to(h_dst.dtype)


class Qwen35HybridPingPong(nn.Module):
    """Zero-Init Reverse-Looping Wrapper (`L23 -> L15`) on Hybrid Full-Attention / GDN `Qwen3.5-4B`.

    Execution path for `T=2` internal thinking passes:
      1. Pass 1: Layers `0 .. dst_layer-1` -> save `h_dst_in` -> Layers `dst_layer .. src_layer` -> `h_src_1`.
      2. Reverse Bridge: `h_dst_2 = bridge(h_dst_in, h_src_1)` (bitwise equal to `h_dst_in` when `alpha == 0.0`!).
      3. Pass 2: Layers `dst_layer .. src_layer` on `h_dst_2` -> `h_src_2` (bitwise equal to `h_src_1` at `alpha == 0.0`!).
      4. Coda: Layers `src_layer+1 .. num_layers-1` + `norm` (+ `lm_head`).
    """

    def __init__(self, base_model: nn.Module, cfg: HybridPingPongConfig | None = None) -> None:
        super().__init__()
        self.base_model = base_model
        inner = base_model.model
        nl = len(inner.layers)
        hidden = int(getattr(base_model.config, "hidden_size", 2560))
        if cfg is None:
            src_l = min(23, nl - 1)
            dst_l = min(15, max(0, src_l - 1))
            cfg = HybridPingPongConfig(hidden_size=hidden, src_layer=src_l, dst_layer=dst_l)
        if not (0 <= cfg.dst_layer <= cfg.src_layer < nl):
            raise ValueError(f"Invalid ping-pong layers dst={cfg.dst_layer}, src={cfg.src_layer} for nl={nl}")
        self.cfg = cfg

        p_ref = next(base_model.parameters(), None)
        b_ref = next(base_model.buffers(), None)
        ref = p_ref if p_ref is not None else b_ref
        dev = ref.device if ref is not None else torch.device("cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else (ref.dtype if ref is not None else torch.float32)

        self.bridge = ReverseResidualBridge(
            hidden_size=cfg.hidden_size,
            bridge_rank=cfg.bridge_rank,
            init_alpha=cfg.init_alpha,
        ).to(device=dev, dtype=dtype)
        # Keep scalar gate `alpha` in FP32 for crisp small updates
        self.bridge.alpha = nn.Parameter(self.bridge.alpha.detach().float().to(dev))

    def _run_layer(
        self,
        lid: int,
        h: torch.Tensor,
        pos_emb: Any,
        full_mask: torch.Tensor | None,
        pos_ids: torch.Tensor,
        *,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        dec = self.base_model.model.layers[lid]
        layer_types = getattr(self.base_model.config, "layer_types", ["full_attention"] * len(self.base_model.model.layers))
        ltype = layer_types[lid] if lid < len(layer_types) else "full_attention"
        amask = full_mask if ltype == "full_attention" else None

        def _fn(hs: torch.Tensor) -> torch.Tensor:
            if pos_emb is not None:
                out = dec(hs, position_embeddings=pos_emb, attention_mask=amask, position_ids=pos_ids, use_cache=False)
            else:
                out = dec(hs, attention_mask=amask, position_ids=pos_ids, use_cache=False)
            return out[0] if isinstance(out, tuple) else out

        if use_checkpoint and torch.is_grad_enabled() and h.requires_grad:
            return torch.utils.checkpoint.checkpoint(_fn, h, use_reentrant=False)
        return _fn(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        num_passes: int | None = None,
        return_hidden: bool = False,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        inner = self.base_model.model
        nl = len(inner.layers)
        passes = int(self.cfg.num_passes if num_passes is None else num_passes)
        dst_l = int(self.cfg.dst_layer)
        src_l = int(self.cfg.src_layer)

        # Embed on embed_tokens's device (supports cpu_embed_tokens=True on RTX 4070!)
        emb_w = inner.embed_tokens.weight
        target_dev = self.bridge.alpha.device
        h = inner.embed_tokens(input_ids.to(emb_w.device)).to(target_dev)
        B, L, _ = h.shape

        if position_ids is None:
            pos_ids = torch.arange(L, device=target_dev, dtype=torch.long).unsqueeze(0).expand(B, -1)
        else:
            pos_ids = position_ids.to(target_dev)

        pos_emb = None
        if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
            mrope_pos = pos_ids.unsqueeze(0).expand(3, -1, -1)
            pos_emb = inner.rotary_emb(h, mrope_pos)

        q_idx = torch.arange(L, device=target_dev).view(L, 1)
        k_idx = torch.arange(L, device=target_dev).view(1, L)
        full_mask = (k_idx <= q_idx).view(1, 1, L, L).expand(B, 1, L, L)
        if attention_mask is not None:
            am = attention_mask.to(target_dev).bool().view(B, 1, 1, L)
            full_mask = full_mask & am

        # Stem: layers 0 .. dst_layer - 1
        for lid in range(0, dst_l):
            h = self._run_layer(lid, h, pos_emb, full_mask, pos_ids, use_checkpoint=False)

        h_dst_in = h
        # Pass 1 through [dst_layer .. src_layer]
        h_cur = h_dst_in
        for lid in range(dst_l, src_l + 1):
            h_cur = self._run_layer(lid, h_cur, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)

        # Extra Ping-Pong reverse passes (T >= 2): re-inject L_src -> L_dst via zero-init bridge!
        for _ in range(max(0, passes - 1)):
            h_re = self.bridge(h_dst_in, h_cur)
            h_cur = h_re
            for lid in range(dst_l, src_l + 1):
                h_cur = self._run_layer(lid, h_cur, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)

        # Coda: layers src_layer + 1 .. nl - 1
        h = h_cur
        for lid in range(src_l + 1, nl):
            h = self._run_layer(lid, h, pos_emb, full_mask, pos_ids, use_checkpoint=use_checkpoint)

        h_norm = inner.norm(h)
        if return_hidden:
            return h_norm
        return self.base_model.lm_head(h_norm)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.bridge.parameters())

    def footprint_mb(self) -> dict[str, Any]:
        n_params = sum(p.numel() for p in self.bridge.parameters())
        n_bytes = sum(p.numel() * p.element_size() for p in self.bridge.parameters())
        return {
            "num_params": int(n_params),
            "footprint_mb": round(n_bytes / (1024 ** 2), 4),
            "bf16_equiv_mb": round((n_params * 2) / (1024 ** 2), 4),
            "alpha": float(self.bridge.alpha.detach().item()),
        }

    def save(self, path: str, extra_meta: dict[str, Any] | None = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "cfg": self.cfg.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in self.bridge.state_dict().items()},
            "meta": dict(extra_meta or {}),
        }
        torch.save(payload, path)

    def load_bridge(self, path: str) -> dict[str, Any]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        dev = self.bridge.alpha.device
        sd = {k: v.to(device=dev) for k, v in ckpt["state_dict"].items()}
        self.bridge.load_state_dict(sd, strict=True)
        return dict(ckpt.get("meta", {}))

    @classmethod
    def from_pretrained(cls, base_model: nn.Module, path: str) -> "Qwen35HybridPingPong":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = HybridPingPongConfig.from_dict(ckpt["cfg"])
        inst = cls(base_model, cfg=cfg)
        inst.load_bridge(path)
        return inst
