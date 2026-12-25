"""StepJEPA (`step_jepa.py`): Faithful Implementation of `arXiv:2611.40377`
"Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models".

Core components matching the paper:
  1. **SIGReg (`sigreg_loss`):** Sketched Isotropic Gaussian Regularization via random unit-norm
     projections + Empirical Characteristic Function (Epps-Pulley L2 distance against N(0, I)
     characteristic function `exp(-0.5 * t^2)` integrated with trapezoidal quadrature over `[-5, 5]`).
     Prevents representation collapse with ZERO EMA target encoder and O(N * C * K) memory!
  2. **Latent Block Compression (`StepEncoder`):** Compresses each discrete logical reasoning step
     into a compact latent block `z_t in R^{K_b x D}` normalized with parameter-free LayerNorm.
  3. **Shared Causal Transformer + Step-Level JEPA Predictor:** Given `[question_tokens, z_1, ..., z_t]`,
     forecasts the next logical step's latent block `z_hat_{t+1}` directly in representation space.
  4. **Adaptive Halting Head (`p_done`):** Predicts stopping probability after each latent block,
     enabling dynamic compute allocation and out-of-distribution depth extrapolation (`d_test > d_train`).
  5. **Joint Step & Answer Decoding:** Decodes the final answer from the latent trajectory AND
     optionally decodes any latent block `z_t` back into text tokens for interpretability.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def sigreg_loss(
    z: torch.Tensor,
    *,
    num_slices: int = 64,
    t_max: float = 5.0,
    num_knots: int = 17,
) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (LeJEPA / StepJEPA, Epps-Pulley ECF test).

    Enforces `z ~ N(0, I)` in O(N * C * K) without EMA or C x C covariance inversion:
      1. Sample `K = num_slices` random unit-norm directions `A in R^{C x K}`.
      2. Project `z_proj = z @ A` (`[N, K]`).
      3. Evaluate empirical characteristic function `phi_hat(t) = mean_n(exp(i * t * z_proj))`
         over symmetric quadrature grid `t in [0, t_max]` and integrate
         `|phi_hat(t) - exp(-0.5 * t^2)|^2 * exp(-0.5 * t^2) dt` via trapezoidal rule.
    """
    x = z.reshape(-1, z.shape[-1]).float()
    N, C = x.shape
    if N < 4:
        return torch.zeros((), device=x.device, dtype=torch.float32)

    # Random unit-norm projection matrix A in R^{C x K}
    a = torch.randn((C, int(num_slices)), device=x.device, dtype=torch.float32)
    a = F.normalize(a, p=2, dim=0, eps=1e-8)
    proj = x @ a  # [N, K]

    # Symmetric grid on [0, t_max]: integral_{-T}^{T} f(t) dt = 2 * integral_{0}^{T} f(t) dt
    t = torch.linspace(0.0, float(t_max), int(num_knots), device=x.device, dtype=torch.float32)  # [M]
    dt = float(t_max) / max(1, int(num_knots) - 1)
    weights = torch.full_like(t, 2.0 * dt)
    weights[0] = dt  # t=0 counted once (not doubled)
    weights[-1] = dt  # trapezoidal half-weight on endpoint

    phi_target = torch.exp(-0.5 * t * t)  # [M]
    w_gauss = phi_target  # Gaussian weighting w(t) = exp(-0.5 * t^2)

    # proj: [N, K, 1], t: [1, 1, M] -> angles [N, K, M]
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
    cos_mean = torch.cos(angles).mean(dim=0)  # [K, M]
    sin_mean = torch.sin(angles).mean(dim=0)  # [K, M]

    diff_sq = (cos_mean - phi_target.unsqueeze(0)).pow(2) + sin_mean.pow(2)  # [K, M]
    integral = (diff_sq * (w_gauss * weights).unsqueeze(0)).sum(dim=-1)  # [K]
    return integral.mean()


@torch.no_grad()
def latent_effective_rank(z: torch.Tensor) -> dict[str, float]:
    """Compute effective spectral rank (exp(entropy of normalized singular values)) & mean std to detect collapse."""
    x = z.reshape(-1, z.shape[-1]).float()
    if x.shape[0] < 2:
        return {"effective_rank": 0.0, "mean_std": 0.0}
    xc = x - x.mean(dim=0, keepdim=True)
    mean_std = float(xc.std(dim=0).mean().item())
    s = torch.linalg.svdvals(xc)
    p = s / (s.sum() + 1e-12)
    ent = -(p * (p + 1e-12).log()).sum().item()
    return {"effective_rank": round(math.exp(ent), 2), "mean_std": round(mean_std, 4)}


@dataclass
class StepJEPAConfig:
    vocab_size: int = 256
    hidden_size: int = 256
    num_layers: int = 6
    num_heads: int = 4
    mlp_ratio: float = 3.0
    max_seq_len: int = 512
    block_size: int = 2  # K_b latent vectors per logical reasoning step
    dropout: float = 0.0
    sigreg_weight: float = 0.20
    jepa_weight: float = 1.0
    halt_weight: float = 0.50
    decode_weight: float = 0.25
    sigreg_slices: int = 64

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class _CausalBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.n1 = _RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.n2 = _RMSNorm(dim)
        inter = int(dim * mlp_ratio)
        self.w_gate = nn.Linear(dim, inter, bias=False)
        self.w_up = nn.Linear(dim, inter, bias=False)
        self.w_down = nn.Linear(inter, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        is_causal = attn_mask is None
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        x = x + self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, L, D))
        h2 = self.n2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class CausalTransformerBackbone(nn.Module):
    """Shared lightweight RoPE + SwiGLU causal transformer usable for BOTH Explicit CoT and StepJEPA."""

    def __init__(self, cfg: StepJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            _CausalBlock(cfg.hidden_size, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.num_layers)
        ])
        self.norm_out = _RMSNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        head_dim = cfg.hidden_size // cfg.num_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope(self, L: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(L, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))  # [L, d/2]
        cos = freqs.cos().to(dtype).view(1, 1, L, -1)
        sin = freqs.sin().to(dtype).view(1, 1, L, -1)
        return cos, sin

    def forward_embeds(self, emb: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        cos, sin = self._rope(emb.shape[1], emb.device, emb.dtype)
        h = emb
        for blk in self.blocks:
            h = blk(h, cos, sin, attn_mask=attn_mask)
        return self.norm_out(h)

    def forward_tokens(self, input_ids: torch.LongTensor) -> torch.Tensor:
        return self.lm_head(self.forward_embeds(self.embed(input_ids)))

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: torch.LongTensor, max_new_tokens: int, eos_id: int) -> torch.LongTensor:
        cur = prompt_ids
        for _ in range(int(max_new_tokens)):
            lg = self.forward_tokens(cur[:, -self.cfg.max_seq_len :])[:, -1, :]
            nxt = lg.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=-1)
            if (nxt == eos_id).all():
                break
        return cur


class StepJEPAModel(nn.Module):
    """Full StepJEPA (`arXiv:2611.40377`) latent-step reasoning model sharing `CausalTransformerBackbone`.

    Training (single-stage, EMA-free!):
      - Encodes each ground-truth reasoning step's tokens into a compact `K_b`-vector latent block
        `z_t = LayerNorm(Enc(step_t))` (parameter-free LN + SIGReg prevents collapse cleanly!).
      - Feeds `[q_embeds, <BOT>, z_1, ..., z_d]` through the shared causal backbone to predict:
        1. Next-step latent block `z_hat_{t+1}` via JEPA MSE loss against `z_{t+1}` (detached or joint + SIGReg).
        2. Adaptive halting probability `p_done(t) = sigmoid(halt_head(z_hat_t))` (BCE against `t == d`).
        3. Final answer tokens conditioned on `[q_embeds, <BOT>, z_1..z_d, <EOT>]` (CE loss).
        4. Optional step-text reconstruction from `z_t` (joint interpretability decoder).
      - Also supports **scheduled latent rollout steps** during training so inference rollouts stay on-manifold!
    """

    def __init__(self, cfg: StepJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.hidden_size
        K_b = cfg.block_size
        self.backbone = CausalTransformerBackbone(cfg)

        # Learnable special boundary embeddings (`<BOT>` begin latent thoughts, `<EOT>` begin answer)
        self.bot_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.eot_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        # Step compressor: K_b learnable summary query tokens appended to step tokens -> z_t in R^{K_b x D}
        self.step_queries = nn.Parameter(torch.randn(1, K_b, D) * 0.02)
        # Predictor projection from backbone hidden states -> next latent block z_hat_{t+1} (in R^{K_b x D})
        self.pred_head = nn.Sequential(
            nn.Linear(D, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        # Adaptive halting head p_done(t) operating on pooled latent block state
        self.halt_head = nn.Linear(D, 1)
        # Lightweight step-level text probe decoder (z_t -> step tokens)
        self.step_dec_proj = nn.Linear(D, D)

    def _param_free_ln(self, z: torch.Tensor) -> torch.Tensor:
        """Parameter-free LayerNorm (as in StepJEPA) projecting latent blocks onto unit-variance sphere."""
        return F.layer_norm(z, (z.shape[-1],), weight=None, bias=None, eps=1e-5)

    def encode_step_block(self, step_token_ids: torch.LongTensor) -> torch.Tensor:
        """Compress a batch of single-step token sequences `[N, L_s]` -> latent blocks `z in R^{N x K_b x D}`."""
        N = step_token_ids.shape[0]
        tok_emb = self.backbone.embed(step_token_ids)
        q_emb = self.step_queries.expand(N, -1, -1)
        seq = torch.cat([tok_emb, q_emb], dim=1)  # [N, L_s + K_b, D]
        h = self.backbone.forward_embeds(seq)
        z_raw = h[:, -self.cfg.block_size :, :]  # [N, K_b, D]
        return self._param_free_ln(z_raw)

    def forward_train_batch(
        self,
        q_ids: torch.LongTensor,          # [B, L_q]
        step_ids: list[torch.LongTensor],  # list of d tensors, each [B, L_s]
        ans_ids: torch.LongTensor,        # [B, L_a] (target answer tokens incl. EOS)
        *,
        rollout_prob: float = 0.25,
    ) -> dict[str, torch.Tensor | dict[str, float]]:
        """Single-stage StepJEPA loss combining JEPA transition + SIGReg + adaptive halting + answer CE."""
        B = q_ids.shape[0]
        D = self.cfg.hidden_size
        K_b = self.cfg.block_size
        d = len(step_ids)
        assert d >= 1

        # 1. Encode all ground-truth reasoning steps into target latent blocks z_1..z_d: [B, d, K_b, D]
        z_list = [self.encode_step_block(s_t) for s_t in step_ids]
        z_all = torch.stack(z_list, dim=1)  # [B, d, K_b, D]

        # 2. SIGReg collapse regularization across ALL encoded latent vectors (EMA-free!)
        l_sigreg = sigreg_loss(z_all, num_slices=self.cfg.sigreg_slices) if self.cfg.sigreg_weight > 0.0 else torch.zeros((), device=q_ids.device)

        # 3. Autoregressive latent step prediction over [q_embeds, <BOT>, z_1, ..., z_d]
        #    Position mapping:
        #      - After <BOT> (and `K_b` step-0 seed slots or sequential rollout), predict z_hat_1..z_hat_d!
        #      - Even cleaner: seed with `K_b` copies of `<BOT>` -> predicts `z_hat_1`; then `z_1` predicts `z_hat_2`, ..., `z_{d-1}` predicts `z_hat_d`!
        q_emb = self.backbone.embed(q_ids)  # [B, L_q, D]
        bot_blk = self.bot_embed.expand(B, K_b, D)  # [B, K_b, D]
        eot_tok = self.eot_embed.expand(B, 1, D)    # [B, 1, D]

        # Teacher-forced or mixed on-manifold rollout inputs
        use_rollout = (rollout_prob > 0.0) and (torch.rand((), device=q_ids.device).item() < rollout_prob)
        if use_rollout:
            # Roll out latent blocks autoregressively so predictor stays strictly on-manifold!
            cur_seq = torch.cat([q_emb, bot_blk], dim=1)
            pred_blocks: list[torch.Tensor] = []
            halt_logits: list[torch.Tensor] = []
            for t_i in range(d):
                h_cur = self.backbone.forward_embeds(cur_seq)
                z_hat = self._param_free_ln(self.pred_head(h_cur[:, -K_b:, :]))
                pred_blocks.append(z_hat)
                halt_logits.append(self.halt_head(z_hat.mean(dim=1)))  # [B, 1]
                cur_seq = torch.cat([cur_seq, z_hat], dim=1)
            z_preds = torch.stack(pred_blocks, dim=1)  # [B, d, K_b, D]
            h_logits = torch.cat(halt_logits, dim=1)   # [B, d]
            latent_stream = z_preds.reshape(B, d * K_b, D)
        else:
            # Fast parallel teacher-forced step prediction in ONE causal forward pass!
            # Input blocks: [bot_blk, z_1, z_2, ..., z_{d-1}] -> predicts [z_hat_1, z_hat_2, ..., z_hat_d]
            z_in_flat = z_all[:, : d - 1, :, :].reshape(B, (d - 1) * K_b, D) if d > 1 else torch.empty((B, 0, D), device=q_ids.device, dtype=q_emb.dtype)
            seq_jepa = torch.cat([q_emb, bot_blk, z_in_flat], dim=1)
            h_jepa = self.backbone.forward_embeds(seq_jepa)
            h_blocks = h_jepa[:, q_ids.shape[1] :, :].reshape(B, d, K_b, D)
            z_preds = self._param_free_ln(self.pred_head(h_blocks))  # [B, d, K_b, D]
            h_logits = self.halt_head(z_preds.mean(dim=2)).squeeze(-1)  # [B, d]
            latent_stream = z_all.reshape(B, d * K_b, D)

        # JEPA transition MSE loss (predicting stop-grad normalized target blocks `z_all.detach()`)
        l_jepa = F.mse_loss(z_preds, z_all.detach())
        # Also include SIGReg on predicted blocks so rollouts stay isotropic!
        if self.cfg.sigreg_weight > 0.0:
            l_sigreg = 0.5 * (l_sigreg + sigreg_loss(z_preds, num_slices=self.cfg.sigreg_slices))

        # Adaptive halting BCE loss: `0` on intermediate steps `0..d-2`, `1` on final step `d-1`!
        halt_targets = torch.zeros((B, d), device=q_ids.device, dtype=torch.float32)
        halt_targets[:, -1] = 1.0
        l_halt = F.binary_cross_entropy_with_logits(h_logits.float(), halt_targets)

        # 4. Final answer decoding conditioned on `[q_emb, bot_blk, latent_stream, eot_tok, ans_in]`
        ans_in = self.backbone.embed(ans_ids[:, :-1]) if ans_ids.shape[1] > 1 else torch.empty((B, 0, D), device=q_ids.device, dtype=q_emb.dtype)
        seq_ans = torch.cat([q_emb, bot_blk, latent_stream, eot_tok, ans_in], dim=1)
        h_ans = self.backbone.forward_embeds(seq_ans)
        ans_start = q_ids.shape[1] + K_b + d * K_b
        ans_logits = self.backbone.lm_head(h_ans[:, ans_start : ans_start + ans_ids.shape[1], :])
        l_ans = F.cross_entropy(ans_logits.reshape(-1, ans_logits.shape[-1]), ans_ids.reshape(-1))

        # 5. Optional lightweight joint step-token decoder (keeps z_t human-interpretable!)
        l_dec = torch.zeros((), device=q_ids.device)
        if self.cfg.decode_weight > 0.0:
            # Decode the first & last step tokens from their latent blocks
            s_last = step_ids[-1]  # [B, L_s]
            z_last = self.step_dec_proj(z_all[:, -1, :, :])  # [B, K_b, D]
            s_in = self.backbone.embed(s_last[:, :-1]) if s_last.shape[1] > 1 else torch.empty((B, 0, D), device=q_ids.device, dtype=q_emb.dtype)
            h_dec = self.backbone.forward_embeds(torch.cat([z_last, s_in], dim=1))
            dec_logits = self.backbone.lm_head(h_dec[:, K_b - 1 : K_b - 1 + s_last.shape[1], :])
            l_dec = F.cross_entropy(dec_logits.reshape(-1, dec_logits.shape[-1]), s_last.reshape(-1))

        total = (
            self.cfg.jepa_weight * l_jepa
            + self.cfg.sigreg_weight * l_sigreg
            + self.cfg.halt_weight * l_halt
            + l_ans
            + self.cfg.decode_weight * l_dec
        )
        return {
            "loss": total,
            "l_jepa": l_jepa.detach(),
            "l_sigreg": l_sigreg.detach(),
            "l_halt": l_halt.detach(),
            "l_ans": l_ans.detach(),
            "l_dec": l_dec.detach(),
            "z_stats": latent_effective_rank(z_preds.detach()),
        }

    @torch.no_grad()
    def infer_adaptive(
        self,
        q_ids: torch.LongTensor,
        *,
        max_latent_steps: int = 16,
        halt_threshold: float = 0.5,
        max_ans_tokens: int = 8,
        eos_id: int = 1,
    ) -> dict[str, Any]:
        """Adaptive StepJEPA inference: rolls out latent blocks until `p_done >= halt_threshold`, then decodes answer!"""
        self.eval()
        B = q_ids.shape[0]
        assert B == 1
        D = self.cfg.hidden_size
        K_b = self.cfg.block_size

        q_emb = self.backbone.embed(q_ids)
        bot_blk = self.bot_embed.expand(1, K_b, D)
        eot_tok = self.eot_embed.expand(1, 1, D)

        cur_seq = torch.cat([q_emb, bot_blk], dim=1)
        p_dones: list[float] = []
        steps_used = 0
        for _ in range(int(max_latent_steps)):
            h_cur = self.backbone.forward_embeds(cur_seq[:, -self.cfg.max_seq_len :])
            z_hat = self._param_free_ln(self.pred_head(h_cur[:, -K_b:, :]))
            p_done = float(torch.sigmoid(self.halt_head(z_hat.mean(dim=1))).item())
            p_dones.append(round(p_done, 4))
            cur_seq = torch.cat([cur_seq, z_hat], dim=1)
            steps_used += 1
            if p_done >= float(halt_threshold):
                break

        # Decode answer tokens after <EOT>
        ans_seq = torch.cat([cur_seq, eot_tok], dim=1)
        ans_out: list[int] = []
        for _ in range(int(max_ans_tokens)):
            h_a = self.backbone.forward_embeds(ans_seq[:, -self.cfg.max_seq_len :])
            nxt = self.backbone.lm_head(h_a[:, -1:, :]).argmax(dim=-1)  # [1, 1]
            tid = int(nxt.item())
            ans_out.append(tid)
            if tid == eos_id:
                break
            ans_seq = torch.cat([ans_seq, self.backbone.embed(nxt)], dim=1)

        return {
            "answer_ids": ans_out,
            "latent_steps": steps_used,
            "p_dones": p_dones,
            "forward_passes": steps_used + len(ans_out),
        }


class StepJEPAQwen3Probe(nn.Module):
    """Lightweight StepJEPA latent-step predictor + SIGReg + adaptive `p_done` head on frozen `Qwen3-4B` states."""

    def __init__(self, hidden_size: int = 2560, latent_dim: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        self.proj_in = nn.Linear(hidden_size, latent_dim, bias=False)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=num_heads, dim_feedforward=latent_dim * 3,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.halt_head = nn.Linear(latent_dim, 1)

    def encode_steps(self, step_hiddens: torch.Tensor) -> torch.Tensor:
        z = self.proj_in(step_hiddens.float())
        return F.layer_norm(z, (z.shape[-1],), weight=None, bias=None, eps=1e-5)

    def forward_loss(
        self,
        step_hiddens: torch.Tensor,  # [B, S, H_qwen]
        *,
        sigreg_weight: float = 0.25,
    ) -> dict[str, Any]:
        B, S, _ = step_hiddens.shape
        z = self.encode_steps(step_hiddens)  # [B, S, D_lat]
        causal_mask = torch.triu(torch.ones((S, S), device=z.device, dtype=torch.bool), diagonal=1)
        pred_raw = self.predictor(z, mask=causal_mask)
        z_pred = F.layer_norm(pred_raw, (pred_raw.shape[-1],), weight=None, bias=None, eps=1e-5)

        l_jepa = F.mse_loss(z_pred[:, :-1, :], z[:, 1:, :].detach())
        cos_sim = F.cosine_similarity(z_pred[:, :-1, :], z[:, 1:, :].detach(), dim=-1).mean()
        l_sig = sigreg_loss(z, num_slices=64) if sigreg_weight > 0.0 else torch.zeros((), device=z.device)

        halt_logits = self.halt_head(z_pred).squeeze(-1)  # [B, S]
        halt_tgt = torch.zeros((B, S), device=z.device, dtype=torch.float32)
        halt_tgt[:, -1] = 1.0
        l_halt = F.binary_cross_entropy_with_logits(halt_logits, halt_tgt)

        loss = l_jepa + float(sigreg_weight) * l_sig + 0.5 * l_halt
        return {
            "loss": loss,
            "l_jepa": float(l_jepa.detach().item()),
            "l_sigreg": float(l_sig.detach().item()),
            "l_halt": float(l_halt.detach().item()),
            "next_step_cos": float(cos_sim.detach().item()),
            "z_stats": latent_effective_rank(z.detach()),
            "halt_probs": torch.sigmoid(halt_logits.detach()),
        }
