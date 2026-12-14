"""Latent World-Model Co-Pilot (`world_model_copilot.py`) for Frozen Qwen3-4B + CoDA PingPong.

Sits cleanly ALONGSIDE a 100% frozen LLM (`Qwen3-4B` + `PingPongLoopedQwen3` — zero LLM weight
modifications!) and predicts both future reasoning-step latent states and final trajectory success
directly from frozen middle-core chunked hidden states:

  1. `LatentWorldModelCopilot(nn.Module)` (`~1.35M` params at `H_llm=2560, D_lat=256`):
       - **Step Encoder (`E_step`)**: Projects frozen LLM middle-core hidden states (`H_llm -> D_lat`)
         followed by parameter-free LayerNorm (matching `StepJEPA` unit-variance sphere).
       - **JEPA Latent World-Model Predictor (`F_dyn`)**: Lightweight 2-layer Causal Transformer
         forecasting `z_hat_{t+1}` from `[z_q, z_1..z_t]`, PLUS autonomous multi-step lookahead
         rollout `rollout_k(z_prefix, k=3) -> [z_hat_{t+1}, ..., z_hat_{t+k}]` in `< 0.2 ms` on GPU.
       - **Outcome Value & Surprise Critic (`V_head`)**: Predicts
         `P(final_answer_correct | z_t, z_hat_{t+1..t+k}, surprise_t)` where
         `surprise_t = ||z_hat_t - z_t||_2 / sqrt(D_lat)` is the causal JEPA prediction error on
         the observed reasoning steps.
       - **Joint Training Loss (`compute_loss`)**:
           * `L_jepa`: multi-step latent dynamics loss (1-step + 2-step + 3-step autonomous unroll
             MSE + cosine loss against stop-grad true future `z_{t+k}`).
           * `L_sigreg`: `sigreg_loss` (from `step_jepa.py`) applied to BOTH encoded `z` AND
             predicted lookahead `z_hat` (preventing latent collapse with zero EMA!).
           * `L_val`: BCE loss on trajectory outcome (`correct = 1 / 0`) evaluated at EVERY prefix
             step `t = 1..S` using the 3-step lookahead rollout `[z_t, z_hat_{t+1..t+3}, surprise_t]`.
       - **Scoring API (`score_prefix`)**: Returns `lookahead_value`, `mean_surprise`,
         `max_surprise`, and `combined_score`.

  2. `StaticPrefixCritic(nn.Module)` (Matched-Parameter Control WITHOUT World Model!):
       - Identical encoder & matched 2-layer causal backbone parameter budget, trained ONLY with
         `L_val` directly on `h_prefix_steps` (NO JEPA dynamics, NO SIGReg, NO multi-step rollout,
         NO surprise) — isolates whether world-model dynamics & lookahead beat a plain hidden PRM.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from step_jepa import latent_effective_rank, sigreg_loss


@dataclass
class WorldModelCopilotConfig:
    """Configuration for `LatentWorldModelCopilot` and matched `StaticPrefixCritic`."""

    llm_hidden_size: int = 2560
    latent_dim: int = 256
    attn_dim: int = 128
    num_heads: int = 4
    ffn_dim: int = 192
    num_layers: int = 2
    lookahead_k: int = 3
    max_steps: int = 64
    dropout: float = 0.10
    jepa_weight: float = 1.0
    jepa_cos_weight: float = 0.25
    sigreg_weight: float = 0.20
    val_weight: float = 1.0
    sigreg_slices: int = 64
    surprise_penalty: float = 0.05

    def __post_init__(self) -> None:
        if self.attn_dim % self.num_heads != 0:
            raise ValueError(f"attn_dim={self.attn_dim} must be divisible by num_heads={self.num_heads}")
        if self.lookahead_k < 1:
            raise ValueError(f"lookahead_k must be >= 1, got {self.lookahead_k}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_parameters(module: nn.Module) -> int:
    """Count total trainable parameters in a module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _param_free_ln(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Parameter-free LayerNorm projecting latents onto a unit-variance sphere (StepJEPA)."""
    return F.layer_norm(x.float(), (x.shape[-1],), weight=None, bias=None, eps=eps)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)) * self.weight


class _LiteCausalBlock(nn.Module):
    """Parameter-efficient Pre-RMSNorm Causal Transformer block (`< 230K` params at `D=256`)."""

    def __init__(
        self,
        dim: int,
        attn_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.dropout = float(dropout)

        self.n1 = _RMSNorm(dim)
        self.qkv = nn.Linear(dim, attn_dim * 3, bias=False)
        self.o_proj = nn.Linear(attn_dim, dim, bias=False)

        self.n2 = _RMSNorm(dim)
        self.fc1 = nn.Linear(dim, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=False)
        self.drop = nn.Dropout(self.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        dp = self.dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.attn_dim)
        x = x + self.drop(self.o_proj(attn_out))

        h2 = self.n2(x)
        x = x + self.drop(self.fc2(self.drop(F.silu(self.fc1(h2)))))
        return x


class LatentWorldModelCopilot(nn.Module):
    """JEPA Latent World-Model Co-Pilot (`< 1.5M` params) for frozen LLM reasoning trajectories."""

    def __init__(self, cfg: WorldModelCopilotConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or WorldModelCopilotConfig()
        D = self.cfg.latent_dim
        max_pos = self.cfg.max_steps + self.cfg.lookahead_k + 4

        # Step Encoder E_step: H_llm -> D_lat + parameter-free LayerNorm
        self.step_proj = nn.Linear(self.cfg.llm_hidden_size, D)
        self.q_bias = nn.Parameter(torch.zeros(D))
        self.pos_embed = nn.Embedding(max_pos, D)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)

        # JEPA Latent World-Model Predictor F_dyn: 2-layer lightweight Causal Transformer
        self.blocks = nn.ModuleList([
            _LiteCausalBlock(
                dim=D,
                attn_dim=self.cfg.attn_dim,
                num_heads=self.cfg.num_heads,
                ffn_dim=self.cfg.ffn_dim,
                dropout=self.cfg.dropout,
            )
            for _ in range(self.cfg.num_layers)
        ])
        self.dyn_norm = _RMSNorm(D)
        self.pred_head = nn.Linear(D, D)

        # Outcome Value & Surprise Critic V_head:
        # Input: [z_t, z_hat_1, z_hat_mean, z_hat_last, z_q, 5 scalar surprise/dynamics features]
        v_in = 5 * D + 5
        self.v_head = nn.Sequential(
            nn.Linear(v_in, 128),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(128, 1),
        )

    def encode_question(self, h_q: torch.Tensor) -> torch.Tensor:
        """Encode prompt vector `h_q: [..., H_llm]` -> `z_q: [..., D_lat]`."""
        return _param_free_ln(self.step_proj(h_q.float()) + self.q_bias)

    def encode_steps(self, h_steps: torch.Tensor) -> torch.Tensor:
        """Encode step chunks `h_steps: [..., S, H_llm]` -> `z_steps: [..., S, D_lat]`."""
        return _param_free_ln(self.step_proj(h_steps.float()))

    def _run_dynamics_seq(self, z_seq: torch.Tensor) -> torch.Tensor:
        """Causal next-step latent prediction over `z_seq: [B, L, D]` -> `z_hat_next: [B, L, D]`.

        Position `i` predicts the latent state at position `i + 1`.
        """
        B, L, _ = z_seq.shape
        max_idx = self.pos_embed.num_embeddings - 1
        pos = torch.arange(L, device=z_seq.device, dtype=torch.long).clamp(max=max_idx)
        h = z_seq + self.pos_embed(pos).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        delta = self.pred_head(self.dyn_norm(h))
        return _param_free_ln(z_seq + delta)

    def rollout_k(self, z_prefix: torch.Tensor, k: int | None = None) -> torch.Tensor:
        """Autonomous k-step lookahead rollout from `z_prefix = [z_q, z_1..z_t]` (`[B, L, D]`).

        Returns `[B, k, D]` containing `[z_hat_{t+1}, ..., z_hat_{t+k}]` without calling the LLM.
        """
        steps = int(self.cfg.lookahead_k if k is None else k)
        cur = z_prefix
        preds: list[torch.Tensor] = []
        for _ in range(steps):
            z_next = self._run_dynamics_seq(cur)[:, -1:, :]  # [B, 1, D]
            preds.append(z_next)
            cur = torch.cat([cur, z_next], dim=1)
        return torch.cat(preds, dim=1)  # [B, k, D]

    def _value_from_rollout(
        self,
        z_t: torch.Tensor,
        z_roll: torch.Tensor,
        z_q: torch.Tensor,
        surp_cur: torch.Tensor,
        surp_mean: torch.Tensor,
        surp_max: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        """Compute outcome value logit `[B]` from current state, k-step rollout, and surprise."""
        D = float(self.cfg.latent_dim)
        z_hat_1 = z_roll[:, 0, :]
        z_hat_mean = z_roll.mean(dim=1)
        z_hat_last = z_roll[:, -1, :]
        drift = torch.linalg.vector_norm(z_hat_last - z_t, ord=2, dim=-1) / math.sqrt(D)
        step_frac = torch.full_like(
            surp_cur,
            math.log1p(float(step_idx)) / math.log1p(float(max(1, self.cfg.max_steps))),
        )
        scalars = torch.stack([surp_cur, surp_mean, surp_max, drift, step_frac], dim=-1)  # [B, 5]
        feats = torch.cat([z_t, z_hat_1, z_hat_mean, z_hat_last, z_q, scalars], dim=-1)
        return self.v_head(feats).squeeze(-1)

    @staticmethod
    def _jepa_pair_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, cos_w: float) -> torch.Tensor:
        """Masked MSE + (1 - cosine) loss between `pred` and stop-grad `target` (`[B, D]`)."""
        denom = mask.sum().clamp(min=1.0)
        mse = (pred - target.detach()).pow(2).mean(dim=-1)  # [B]
        cos = 1.0 - F.cosine_similarity(pred, target.detach(), dim=-1, eps=1e-6)
        return ((mse + cos_w * cos) * mask).sum() / denom

    def compute_loss(
        self,
        h_q: torch.Tensor,
        h_steps: torch.Tensor,
        lengths: torch.LongTensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor | dict[str, float]]:
        """Joint `L_jepa` (1/2/3-step autonomous unroll) + `L_sigreg` + prefix-wide `L_val`.

        Args:
            h_q: `[B, H_llm]` prompt vectors.
            h_steps: `[B, S, H_llm]` padded step chunk hidden states.
            lengths: `[B]` valid number of step chunks per trajectory (`1 <= len_i <= S`).
            labels: `[B]` binary trajectory correctness (`0.0` or `1.0`).
        """
        B, S, _ = h_steps.shape
        dev = h_steps.device
        D = float(self.cfg.latent_dim)
        K = self.cfg.lookahead_k

        z_q = self.encode_question(h_q)         # [B, D]
        z_steps = self.encode_steps(h_steps)    # [B, S, D]
        seq = torch.cat([z_q.unsqueeze(1), z_steps], dim=1)  # [B, S+1, D]

        step_idx_grid = torch.arange(S, device=dev).unsqueeze(0)  # [1, S]
        valid_mask = step_idx_grid < lengths.unsqueeze(1)         # [B, S]
        valid_f = valid_mask.float()

        # 1. Single causal pass for 1-step predictions & causal observed step surprise
        z_hat_all = self._run_dynamics_seq(seq)  # [B, S+1, D]: pos i predicts seq[:, i+1]
        z_hat_obs = z_hat_all[:, :S, :]          # [B, S, D]: predicts z_1..z_S from preceding states
        surp_all = torch.linalg.vector_norm(z_hat_obs - z_steps, ord=2, dim=-1) / math.sqrt(D)  # [B, S]

        # 1-step JEPA loss on 0 -> 1 (`z_q -> z_1`)
        jepa_losses: list[torch.Tensor] = []
        m0 = valid_f[:, 0]
        if float(m0.sum().item()) > 0:
            jepa_losses.append(self._jepa_pair_loss(z_hat_obs[:, 0, :], z_steps[:, 0, :], m0, self.cfg.jepa_cos_weight))

        # 2. Prefix-by-prefix autonomous k-step lookahead rollout + multi-step JEPA + prefix Value loss
        val_logits_list: list[torch.Tensor] = []
        rollout_latents: list[torch.Tensor] = []
        running_sum = torch.zeros(B, device=dev, dtype=torch.float32)
        running_max = torch.zeros(B, device=dev, dtype=torch.float32)

        for t in range(1, S + 1):
            m_t = valid_f[:, t - 1]
            if float(m_t.sum().item()) == 0:
                val_logits_list.append(torch.zeros(B, device=dev, dtype=torch.float32))
                continue

            surp_t = surp_all[:, t - 1]
            running_sum = running_sum + surp_t * m_t
            surp_mean_t = running_sum / float(t)
            running_max = torch.maximum(running_max, surp_t * m_t)

            # Autonomous K-step rollout starting from [z_q, z_1..z_t]:
            # Step 1 (`z_hat_{t+1}`) is already computed causally in `z_hat_all[:, t:t+1, :]`!
            z_step1 = z_hat_all[:, t : t + 1, :]  # [B, 1, D]
            if K == 1:
                z_roll = z_step1
            else:
                z_rest = self.rollout_k(torch.cat([seq[:, : t + 1, :], z_step1], dim=1), k=K - 1)
                z_roll = torch.cat([z_step1, z_rest], dim=1)  # [B, K, D]
            rollout_latents.append(z_roll[valid_mask[:, t - 1]].reshape(-1, self.cfg.latent_dim))

            # Multi-step JEPA supervision for horizons h = 1..K where t + h <= lengths
            for h_step in range(1, K + 1):
                tgt_pos = t - 1 + h_step  # 0-based index into z_steps (target z_{t+h_step})
                if tgt_pos < S:
                    m_tgt = valid_f[:, tgt_pos]
                    if float(m_tgt.sum().item()) > 0:
                        jepa_losses.append(
                            self._jepa_pair_loss(
                                z_roll[:, h_step - 1, :],
                                z_steps[:, tgt_pos, :],
                                m_tgt,
                                self.cfg.jepa_cos_weight,
                            )
                        )

            v_logit_t = self._value_from_rollout(
                z_t=z_steps[:, t - 1, :],
                z_roll=z_roll,
                z_q=z_q,
                surp_cur=surp_t,
                surp_mean=surp_mean_t,
                surp_max=running_max,
                step_idx=t,
            )
            val_logits_list.append(v_logit_t)

        l_jepa = torch.stack(jepa_losses).mean() if jepa_losses else torch.zeros((), device=dev)

        # 3. Prefix-wide outcome BCE loss (per-trajectory mean over valid prefixes so lengths are balanced)
        val_logits = torch.stack(val_logits_list, dim=1)  # [B, S]
        y_expand = labels.float().unsqueeze(1).expand(B, S)
        bce_all = F.binary_cross_entropy_with_logits(val_logits, y_expand, reduction="none") * valid_f
        per_traj_bce = bce_all.sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        l_val = per_traj_bce.mean()

        # 4. SIGReg collapse prevention on BOTH encoded z AND predicted lookahead z_hat
        valid_z = torch.cat([z_q, z_steps[valid_mask]], dim=0)  # [N_z, D]
        pred_z = torch.cat(rollout_latents, dim=0) if rollout_latents else z_hat_obs[valid_mask]
        if self.cfg.sigreg_weight > 0.0:
            l_sig_enc = sigreg_loss(valid_z, num_slices=self.cfg.sigreg_slices)
            l_sig_pred = sigreg_loss(pred_z, num_slices=self.cfg.sigreg_slices)
            l_sigreg = 0.5 * (l_sig_enc + l_sig_pred)
        else:
            l_sigreg = torch.zeros((), device=dev)

        total = (
            self.cfg.jepa_weight * l_jepa
            + self.cfg.sigreg_weight * l_sigreg
            + self.cfg.val_weight * l_val
        )
        return {
            "loss": total,
            "l_jepa": l_jepa.detach(),
            "l_sigreg": l_sigreg.detach(),
            "l_val": l_val.detach(),
            "z_enc_stats": latent_effective_rank(valid_z.detach()),
            "z_pred_stats": latent_effective_rank(pred_z.detach()),
        }

    @torch.no_grad()
    def score_prefix(
        self,
        h_q: torch.Tensor,
        h_prefix_steps: torch.Tensor,
        *,
        lookahead_k: int | None = None,
        return_latents: bool = False,
    ) -> dict[str, Any]:
        """Score a reasoning prefix `[S, H_llm]` (or batched `[B, S, H_llm]`) with 3-step lookahead.

        Returns dict with `lookahead_value`, `lookahead_logit`, `mean_surprise`, `max_surprise`,
        `last_surprise`, and `combined_score` (scalars if unbatched, lists of floats if batched).
        """
        unbatched = h_q.ndim == 1
        if unbatched:
            hq = h_q.unsqueeze(0)
            hs = h_prefix_steps.unsqueeze(0) if h_prefix_steps.ndim == 2 else h_prefix_steps
        else:
            hq = h_q
            hs = h_prefix_steps

        B, S, _ = hs.shape
        D = float(self.cfg.latent_dim)
        K = int(self.cfg.lookahead_k if lookahead_k is None else lookahead_k)

        z_q = self.encode_question(hq)  # [B, D]
        if S == 0:
            z_steps = torch.empty((B, 0, self.cfg.latent_dim), device=hq.device, dtype=torch.float32)
            seq = z_q.unsqueeze(1)
            z_t = z_q
            surp_cur = torch.zeros(B, device=hq.device, dtype=torch.float32)
            surp_mean = torch.zeros(B, device=hq.device, dtype=torch.float32)
            surp_max = torch.zeros(B, device=hq.device, dtype=torch.float32)
        else:
            z_steps = self.encode_steps(hs)  # [B, S, D]
            seq = torch.cat([z_q.unsqueeze(1), z_steps], dim=1)  # [B, S+1, D]
            z_hat_obs = self._run_dynamics_seq(seq)[:, :S, :]    # [B, S, D]
            surp_all = torch.linalg.vector_norm(z_hat_obs - z_steps, ord=2, dim=-1) / math.sqrt(D)
            z_t = z_steps[:, -1, :]
            surp_cur = surp_all[:, -1]
            surp_mean = surp_all.mean(dim=-1)
            surp_max = surp_all.max(dim=-1).values

        z_roll = self.rollout_k(seq, k=K)  # [B, K, D]
        v_logit = self._value_from_rollout(
            z_t=z_t,
            z_roll=z_roll,
            z_q=z_q,
            surp_cur=surp_cur,
            surp_mean=surp_mean,
            surp_max=surp_max,
            step_idx=max(1, S),
        )
        v_prob = torch.sigmoid(v_logit)
        combined = v_prob - float(self.cfg.surprise_penalty) * surp_mean

        def _fmt(t: torch.Tensor) -> float | list[float]:
            if unbatched:
                return float(t[0].item())
            return [float(x) for x in t.detach().cpu().tolist()]

        out: dict[str, Any] = {
            "lookahead_value": _fmt(v_prob),
            "lookahead_logit": _fmt(v_logit),
            "mean_surprise": _fmt(surp_mean),
            "max_surprise": _fmt(surp_max),
            "last_surprise": _fmt(surp_cur),
            "combined_score": _fmt(combined),
        }
        if return_latents:
            out["z_q"] = z_q.detach()
            out["z_steps"] = z_steps.detach()
            out["z_rollout"] = z_roll.detach()
        return out


class StaticPrefixCritic(nn.Module):
    """Matched-parameter control critic WITHOUT world-model dynamics, rollout, or surprise.

    Shares the exact same `E_step` projection, parameter-free LayerNorm, and 2-layer causal
    backbone as `LatentWorldModelCopilot`, trained purely with outcome BCE `L_val` on prefixes.
    """

    def __init__(self, cfg: WorldModelCopilotConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or WorldModelCopilotConfig()
        D = self.cfg.latent_dim
        max_pos = self.cfg.max_steps + self.cfg.lookahead_k + 4

        self.step_proj = nn.Linear(self.cfg.llm_hidden_size, D)
        self.q_bias = nn.Parameter(torch.zeros(D))
        self.pos_embed = nn.Embedding(max_pos, D)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([
            _LiteCausalBlock(
                dim=D,
                attn_dim=self.cfg.attn_dim,
                num_heads=self.cfg.num_heads,
                ffn_dim=self.cfg.ffn_dim,
                dropout=self.cfg.dropout,
            )
            for _ in range(self.cfg.num_layers)
        ])
        self.enc_norm = _RMSNorm(D)
        self.ctx_proj = nn.Linear(D, D)

        # Matched-budget value head on [z_t, h_ctx_t, z_q, step_frac] -> 3*D + 1
        # Choose hidden width `208` so total param count matches `LatentWorldModelCopilot` within ~1%!
        v_in = 3 * D + 1
        self.v_head = nn.Sequential(
            nn.Linear(v_in, 208),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(208, 1),
        )

    def encode_question(self, h_q: torch.Tensor) -> torch.Tensor:
        return _param_free_ln(self.step_proj(h_q.float()) + self.q_bias)

    def encode_steps(self, h_steps: torch.Tensor) -> torch.Tensor:
        return _param_free_ln(self.step_proj(h_steps.float()))

    def _run_encoder_seq(self, z_seq: torch.Tensor) -> torch.Tensor:
        B, L, _ = z_seq.shape
        max_idx = self.pos_embed.num_embeddings - 1
        pos = torch.arange(L, device=z_seq.device, dtype=torch.long).clamp(max=max_idx)
        h = z_seq + self.pos_embed(pos).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        return self.ctx_proj(self.enc_norm(h))

    def compute_loss(
        self,
        h_q: torch.Tensor,
        h_steps: torch.Tensor,
        lengths: torch.LongTensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor | dict[str, float]]:
        """Outcome-only BCE loss evaluated across all valid prefixes `t = 1..S`."""
        B, S, _ = h_steps.shape
        dev = h_steps.device

        z_q = self.encode_question(h_q)         # [B, D]
        z_steps = self.encode_steps(h_steps)    # [B, S, D]
        seq = torch.cat([z_q.unsqueeze(1), z_steps], dim=1)  # [B, S+1, D]
        h_ctx = self._run_encoder_seq(seq)[:, 1:, :]         # [B, S, D]

        step_idx_grid = torch.arange(S, device=dev).unsqueeze(0)
        valid_mask = step_idx_grid < lengths.unsqueeze(1)
        valid_f = valid_mask.float()

        step_frac = torch.log1p(torch.arange(1, S + 1, device=dev, dtype=torch.float32)) / math.log1p(
            float(max(1, self.cfg.max_steps))
        )
        step_frac = step_frac.view(1, S, 1).expand(B, S, 1)
        z_q_exp = z_q.unsqueeze(1).expand(B, S, -1)

        feats = torch.cat([z_steps, h_ctx, z_q_exp, step_frac], dim=-1)  # [B, S, 3*D+1]
        val_logits = self.v_head(feats).squeeze(-1)                      # [B, S]

        y_expand = labels.float().unsqueeze(1).expand(B, S)
        bce_all = F.binary_cross_entropy_with_logits(val_logits, y_expand, reduction="none") * valid_f
        l_val = (bce_all.sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)).mean()
        zero = torch.zeros((), device=dev)

        valid_z = torch.cat([z_q, z_steps[valid_mask]], dim=0)
        return {
            "loss": l_val,
            "l_jepa": zero,
            "l_sigreg": zero,
            "l_val": l_val.detach(),
            "z_enc_stats": latent_effective_rank(valid_z.detach()),
            "z_pred_stats": {"effective_rank": 0.0, "mean_std": 0.0},
        }

    @torch.no_grad()
    def score_prefix(
        self,
        h_q: torch.Tensor,
        h_prefix_steps: torch.Tensor,
        *,
        lookahead_k: int | None = None,
        return_latents: bool = False,
    ) -> dict[str, Any]:
        """Score prefix using static hidden-state PRM (no rollout / no surprise)."""
        del lookahead_k
        unbatched = h_q.ndim == 1
        if unbatched:
            hq = h_q.unsqueeze(0)
            hs = h_prefix_steps.unsqueeze(0) if h_prefix_steps.ndim == 2 else h_prefix_steps
        else:
            hq = h_q
            hs = h_prefix_steps

        B, S, _ = hs.shape
        z_q = self.encode_question(hq)
        if S == 0:
            z_steps = torch.empty((B, 0, self.cfg.latent_dim), device=hq.device, dtype=torch.float32)
            h_last = self._run_encoder_seq(z_q.unsqueeze(1))[:, -1, :]
            z_t = z_q
        else:
            z_steps = self.encode_steps(hs)
            seq = torch.cat([z_q.unsqueeze(1), z_steps], dim=1)
            h_last = self._run_encoder_seq(seq)[:, -1, :]
            z_t = z_steps[:, -1, :]

        step_frac = torch.full(
            (B, 1),
            math.log1p(float(max(1, S))) / math.log1p(float(max(1, self.cfg.max_steps))),
            device=hq.device,
            dtype=torch.float32,
        )
        feats = torch.cat([z_t, h_last, z_q, step_frac], dim=-1)
        v_logit = self.v_head(feats).squeeze(-1)
        v_prob = torch.sigmoid(v_logit)

        def _fmt(t: torch.Tensor) -> float | list[float]:
            if unbatched:
                return float(t[0].item())
            return [float(x) for x in t.detach().cpu().tolist()]

        zeros = torch.zeros(B, device=hq.device, dtype=torch.float32)
        out: dict[str, Any] = {
            "lookahead_value": _fmt(v_prob),
            "lookahead_logit": _fmt(v_logit),
            "mean_surprise": _fmt(zeros),
            "max_surprise": _fmt(zeros),
            "last_surprise": _fmt(zeros),
            "combined_score": _fmt(v_prob),
        }
        if return_latents:
            out["z_q"] = z_q.detach()
            out["z_steps"] = z_steps.detach()
        return out
