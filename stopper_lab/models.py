"""Decoupled inner Stopper architectures for LogiDense-FR.

Implements every candidate in DESIGN.md with a unified forward / prediction API:
  - LengthFormatDummy             (D0: anti-confounder length/format floor)
  - LastTokenMLPStopper           (B1: standard 2-layer MLP probe baseline)
  - MultiMaxProbeStopper          (A0: DeepMind Kramar et al. 2026 hard-max probe)
  - StepTransformerMultiMaxStopper (Candidate A: HSRM/ReProbe + MultiMax + per-step falsifier)
  - KVCrossAttnStopper            (Candidate B1: Speculative-Probing inspired prompt+draft cross-attn)
  - LoRAStopperAdapter            (Candidate B2: dedicated PEFT r=8 critic on frozen 4B backbone)
"""
from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stopper_lab.step_parser import NUM_STEP_TYPES

DYN_DIM = 5  # [mean_ent, max_ent, min_margin, cos_drift, log_tok_len]
MAX_ROUNDS = 8
MAX_STEPS_POS = 128


def _sinusoidal_pos(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe


def _masked_last(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Gather the last valid (mask==True) position along dim=1 for each batch item."""
    lengths = mask.long().sum(dim=1).clamp(min=1) - 1  # [B]
    idx = lengths.view(-1, 1, 1).expand(-1, 1, x.size(-1))
    return x.gather(1, idx).squeeze(1)


class LayerGateFusion(nn.Module):
    """Learned softmax-weighted fusion across M tapped backbone layers."""

    def __init__(self, n_layers: int, d_lm: int):
        super().__init__()
        self.n_layers = n_layers
        self.logits = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(d_lm)

    def forward(self, h_multi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h_multi: [B, S, M, d_lm] -> fused [B, S, d_lm], weights [M]
        w = F.softmax(self.logits, dim=0)
        fused = (h_multi.float() * w.view(1, 1, -1, 1)).sum(dim=2)
        return self.norm(fused), w


# --------------------------------------------------------------------------- #
# D0: Anti-Confounder Length & Format Dummy Baseline
# --------------------------------------------------------------------------- #
class LengthFormatDummy(nn.Module):
    """Linear logistic baseline on [log_toks, log_steps, round_idx, family_onehot]."""

    def __init__(self, n_families: int = 8):
        super().__init__()
        self.in_dim = 3 + n_families
        self.n_families = n_families
        self.fc = nn.Linear(self.in_dim, 1)
        self.action_fc = nn.Linear(self.in_dim, 3)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        x = batch["meta_feats"].float()
        return {
            "stop_logit": self.fc(x).squeeze(-1),
            "action_logits": self.action_fc(x),
            "step_logits": None,
            "aux": {},
        }


# --------------------------------------------------------------------------- #
# B1: Standard Last-Token 2-Layer MLP Probe Baseline
# --------------------------------------------------------------------------- #
class LastTokenMLPStopper(nn.Module):
    """2-layer GELU MLP over the final step's hidden state (arXiv:2504.05419 style)."""

    def __init__(self, d_lm: int, n_layers: int = 4, hidden_dim: int = 512, dropout: float = 0.15, last_layer_only: bool = False):
        super().__init__()
        self.d_lm = d_lm
        self.n_layers = n_layers
        self.last_layer_only = last_layer_only
        self.layer_fusion = LayerGateFusion(n_layers, d_lm) if not last_layer_only else None
        self.norm = nn.LayerNorm(d_lm)
        self.net = nn.Sequential(
            nn.Linear(d_lm, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.stop_head = nn.Linear(128, 1)
        self.action_head = nn.Linear(128, 3)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        h_multi = batch["step_h"]  # [B, S, M, d_lm]
        mask = batch["step_mask"]  # [B, S] bool
        if self.last_layer_only:
            h = self.norm(h_multi[:, :, -1, :].float())
            w = None
        else:
            h, w = self.layer_fusion(h_multi)
        h_last = _masked_last(h, mask)
        z = self.net(h_last)
        return {
            "stop_logit": self.stop_head(z).squeeze(-1),
            "action_logits": self.action_head(z),
            "step_logits": None,
            "aux": {"layer_weights": w},
        }


# --------------------------------------------------------------------------- #
# A0 (Ablation): MultiMax Probe (DeepMind, Kramar et al. Jan 2026)
# --------------------------------------------------------------------------- #
class MultiMaxProbeStopper(nn.Module):
    """Multi-head hard-max probe over step & window states (zero length dilution).

    Appending arbitrary benign steps/windows never dilutes a localized error spike.
    """

    def __init__(self, d_lm: int, n_layers: int = 4, d_proj: int = 256, n_heads: int = 16, dropout: float = 0.15):
        super().__init__()
        self.d_lm = d_lm
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.layer_fusion = LayerGateFusion(n_layers, d_lm)
        self.per_pos = nn.Sequential(
            nn.Linear(d_lm, d_proj),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_proj, d_proj),
            nn.GELU(),
        )
        # H parallel detector heads evaluated at every position; hard max across sequence
        self.head_scorer = nn.Linear(d_proj, n_heads)
        self.step_valid_head = nn.Linear(d_proj, 1)
        self.stop_head = nn.Sequential(
            nn.Linear(n_heads + 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.action_head = nn.Linear(n_heads + 2, 3)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        h_multi = batch["step_h"]  # [B, S, M, d_lm]
        mask = batch["step_mask"]  # [B, S] bool
        h, w = self.layer_fusion(h_multi)  # [B, S, d_lm]
        z = self.per_pos(h)  # [B, S, d_proj]

        # Per-step validity logits
        step_logits = self.step_valid_head(z).squeeze(-1)  # [B, S]

        # Hard max per head over valid steps only (padding set to -1e9)
        head_scores = self.head_scorer(z)  # [B, S, H]
        neg_inf = torch.tensor(-1e9, device=z.device, dtype=head_scores.dtype)
        masked_scores = head_scores.masked_fill(~mask.unsqueeze(-1), neg_inf)
        multimax = masked_scores.max(dim=1).values  # [B, H]
        # Guard completely empty sequences
        empty = ~mask.any(dim=1, keepdim=True)
        multimax = multimax.masked_fill(empty, 0.0)

        # Min step validity logit (equivalently max error logit!)
        pos_inf = torch.tensor(1e9, device=z.device, dtype=step_logits.dtype)
        min_step_logit = step_logits.masked_fill(~mask, pos_inf).min(dim=1).values
        min_step_logit = min_step_logit.masked_fill(empty.squeeze(-1), 0.0)
        max_err_prob = torch.sigmoid(-min_step_logit)

        feat = torch.cat([multimax, min_step_logit.unsqueeze(-1), max_err_prob.unsqueeze(-1)], dim=-1)
        return {
            "stop_logit": self.stop_head(feat).squeeze(-1),
            "action_logits": self.action_head(feat),
            "step_logits": step_logits,
            "aux": {
                "layer_weights": w,
                "multimax": multimax,
                "min_step_logit": min_step_logit,
            },
        }


# --------------------------------------------------------------------------- #
# Candidate A: Step-Level Mini-Transformer + MultiMax Falsifier (~3.8M params)
# --------------------------------------------------------------------------- #
class StepTransformerMultiMaxStopper(nn.Module):
    """Primary fast inner stopper (<1 ms): multi-layer fusion + logit/drift dynamics
    + 2-layer Transformer Encoder across steps/rounds + Z3-supervised per-step
    falsifier + MultiMax stopping head.
    """

    def __init__(
        self,
        d_lm: int,
        n_layers: int = 4,
        d_model: int = 256,
        nhead: int = 8,
        num_enc_layers: int = 2,
        n_multimax_heads: int = 16,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.d_lm = d_lm
        self.n_layers = n_layers
        self.d_model = d_model
        self.layer_fusion = LayerGateFusion(n_layers, d_lm)
        self.h_proj = nn.Linear(d_lm, d_model)
        self.dyn_norm = nn.LayerNorm(DYN_DIM)
        self.dyn_proj = nn.Linear(DYN_DIM, d_model)
        self.type_emb = nn.Embedding(NUM_STEP_TYPES, d_model)
        self.round_emb = nn.Embedding(MAX_ROUNDS, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)

        # Per-step falsifier head (Z3 step-supervised!)
        self.step_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        # MultiMax hard-max error/pattern detectors over encoded step states
        self.multimax_proj = nn.Linear(d_model, n_multimax_heads)

        readout_dim = d_model + n_multimax_heads + 3  # [z_last, multimax, min_step_logit, max_err_prob, mean_step_logit]
        self.stop_head = nn.Sequential(
            nn.Linear(readout_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.action_head = nn.Sequential(
            nn.Linear(readout_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        h_multi = batch["step_h"]        # [B, S, M, d_lm]
        dyn = batch["step_dyn"].float()  # [B, S, 5]
        stypes = batch["step_types"].clamp(0, NUM_STEP_TYPES - 1)  # [B, S]
        rounds = batch["step_rounds"].clamp(0, MAX_ROUNDS - 1)     # [B, S]
        mask = batch["step_mask"]        # [B, S] bool

        B, S, _, _ = h_multi.shape
        h, w = self.layer_fusion(h_multi)
        pos = _sinusoidal_pos(S, self.d_model, h.device).unsqueeze(0)

        x = (
            self.h_proj(h)
            + self.dyn_proj(self.dyn_norm(dyn))
            + self.type_emb(stypes)
            + self.round_emb(rounds)
            + pos
        )
        x = self.in_drop(self.in_norm(x))

        # Guard against all-False rows in key_padding_mask (PyTorch NaN guard)
        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        z = self.out_norm(self.encoder(x, src_key_padding_mask=~safe_mask))  # [B, S, d_model]
        step_logits = self.step_head(z).squeeze(-1)  # [B, S]

        # MultiMax hard-max pooling over valid steps (zero length dilution)
        mm_raw = self.multimax_proj(z)  # [B, S, H]
        mm = mm_raw.masked_fill(~safe_mask.unsqueeze(-1), -1e9).max(dim=1).values
        mm = mm.masked_fill(empty_rows.unsqueeze(-1), 0.0)

        # Explicit min-step validity & mean-step validity summary
        min_sl = step_logits.masked_fill(~safe_mask, 1e9).min(dim=1).values
        min_sl = min_sl.masked_fill(empty_rows, 0.0)
        max_err = torch.sigmoid(-min_sl)
        mean_sl = (step_logits * safe_mask.float()).sum(dim=1) / safe_mask.float().sum(dim=1).clamp(min=1.0)
        z_last = _masked_last(z, safe_mask)

        feat = torch.cat(
            [z_last, mm, min_sl.unsqueeze(-1), max_err.unsqueeze(-1), mean_sl.unsqueeze(-1)],
            dim=-1,
        )
        return {
            "stop_logit": self.stop_head(feat).squeeze(-1),
            "action_logits": self.action_head(feat),
            "step_logits": step_logits,
            "aux": {
                "layer_weights": w,
                "multimax": mm,
                "min_step_logit": min_sl,
            },
        }


# --------------------------------------------------------------------------- #
# Candidate B1: Prompt+Draft Cross-Attention Stopper (Speculative-Probing Style)
# --------------------------------------------------------------------------- #
class _CrossAttnBlock(nn.Module):
    """Pre-LN Multi-Head Cross-Attention + GELU FFN."""

    def __init__(self, d_model: int, nhead: int = 8, dropout: float = 0.10):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        safe_kv = kv_valid_mask.clone()
        empty = ~safe_kv.any(dim=1)
        if empty.any():
            safe_kv[empty, 0] = True
        qn = self.q_norm(q)
        kvn = self.kv_norm(kv)
        out, _ = self.attn(qn, kvn, kvn, key_padding_mask=~safe_kv, need_weights=False)
        out = out.masked_fill(empty.unsqueeze(-1).unsqueeze(-1), 0.0)
        x = q + self.drop(out)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class KVCrossAttnStopper(nn.Module):
    """Speculative-Probing inspired stopper: draft steps cross-attend directly over
    prompt premise segments (re-reading clues/facts/options!), followed by K=4
    learned [CHECK] query tokens cross-attending over [prompt ; steps ; windows].
    """

    def __init__(
        self,
        d_lm: int,
        n_layers: int = 4,
        d_model: int = 256,
        nhead: int = 8,
        n_check_queries: int = 4,
        n_multimax_heads: int = 16,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.d_lm = d_lm
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_check_queries = n_check_queries

        self.layer_fusion = LayerGateFusion(n_layers, d_lm)
        self.prompt_norm = nn.LayerNorm(d_lm)
        self.prompt_proj = nn.Linear(d_lm, d_model)
        self.win_norm = nn.LayerNorm(d_lm)
        self.win_proj = nn.Linear(d_lm, d_model)

        self.step_proj = nn.Linear(d_lm, d_model)
        self.dyn_norm = nn.LayerNorm(DYN_DIM)
        self.dyn_proj = nn.Linear(DYN_DIM, d_model)
        self.type_emb = nn.Embedding(NUM_STEP_TYPES, d_model)
        self.round_emb = nn.Embedding(MAX_ROUNDS, d_model)
        # Segment source embedding: 0=prompt, 1=step, 2=window
        self.seg_kind_emb = nn.Embedding(3, d_model)

        # Block 1: Every draft step cross-attends directly to prompt premises
        self.step_to_prompt = _CrossAttnBlock(d_model, nhead=nhead, dropout=dropout)
        # Block 2: Self-attention across prompt-grounded draft steps
        self.step_self = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Block 3: K learned [CHECK] queries attend over [prompt ; steps ; rolling windows]
        self.check_queries = nn.Parameter(torch.randn(1, n_check_queries, d_model) * 0.02)
        self.check_to_mem = _CrossAttnBlock(d_model, nhead=nhead, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_model)

        self.step_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.multimax_proj = nn.Linear(d_model, n_multimax_heads)

        readout_dim = n_check_queries * d_model + n_multimax_heads + 3
        self.stop_head = nn.Sequential(
            nn.Linear(readout_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )
        self.action_head = nn.Sequential(
            nn.Linear(readout_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 3),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        h_multi = batch["step_h"]        # [B, S, M, d_lm]
        dyn = batch["step_dyn"].float()  # [B, S, 5]
        stypes = batch["step_types"].clamp(0, NUM_STEP_TYPES - 1)
        rounds = batch["step_rounds"].clamp(0, MAX_ROUNDS - 1)
        s_mask = batch["step_mask"]      # [B, S] bool

        p_h = batch["prompt_h"].float()  # [B, P, d_lm]
        p_mask = batch["prompt_mask"]    # [B, P] bool
        w_h = batch["win_h"].float()     # [B, W, d_lm]
        w_mask = batch["win_mask"]       # [B, W] bool

        B, S, _, _ = h_multi.shape
        P = p_h.size(1)
        W = w_h.size(1)
        dev = h_multi.device

        # Encode prompt premise segments
        p_z = (
            self.prompt_proj(self.prompt_norm(p_h))
            + _sinusoidal_pos(P, self.d_model, dev).unsqueeze(0)
            + self.seg_kind_emb.weight[0].view(1, 1, -1)
        )
        # Encode draft steps
        h_s, lw = self.layer_fusion(h_multi)
        s_z = (
            self.step_proj(h_s)
            + self.dyn_proj(self.dyn_norm(dyn))
            + self.type_emb(stypes)
            + self.round_emb(rounds)
            + _sinusoidal_pos(S, self.d_model, dev).unsqueeze(0)
            + self.seg_kind_emb.weight[1].view(1, 1, -1)
        )
        # Encode rolling token windows
        w_z = (
            self.win_proj(self.win_norm(w_h))
            + _sinusoidal_pos(W, self.d_model, dev).unsqueeze(0)
            + self.seg_kind_emb.weight[2].view(1, 1, -1)
        )

        # 1. Steps cross-attend to prompt premises
        s_z = self.step_to_prompt(s_z, p_z, p_mask)

        # 2. Steps self-attend across reasoning trajectory
        safe_s = s_mask.clone()
        empty_s = ~safe_s.any(dim=1)
        if empty_s.any():
            safe_s[empty_s, 0] = True
        s_z = self.step_self(s_z, src_key_padding_mask=~safe_s)

        # 3. Learned [CHECK] queries attend over [prompt ; steps ; rolling windows]
        mem = torch.cat([p_z, s_z, w_z], dim=1)
        mem_mask = torch.cat([p_mask, safe_s, w_mask], dim=1)
        q = self.check_queries.expand(B, -1, -1)
        q_out = self.out_norm(self.check_to_mem(q, mem, mem_mask))  # [B, K, d_model]

        step_logits = self.step_head(s_z).squeeze(-1)  # [B, S]
        mm = self.multimax_proj(s_z).masked_fill(~safe_s.unsqueeze(-1), -1e9).max(dim=1).values
        mm = mm.masked_fill(empty_s.unsqueeze(-1), 0.0)

        min_sl = step_logits.masked_fill(~safe_s, 1e9).min(dim=1).values.masked_fill(empty_s, 0.0)
        max_err = torch.sigmoid(-min_sl)
        mean_sl = (step_logits * safe_s.float()).sum(dim=1) / safe_s.float().sum(dim=1).clamp(min=1.0)

        feat = torch.cat(
            [q_out.reshape(B, -1), mm, min_sl.unsqueeze(-1), max_err.unsqueeze(-1), mean_sl.unsqueeze(-1)],
            dim=-1,
        )
        return {
            "stop_logit": self.stop_head(feat).squeeze(-1),
            "action_logits": self.action_head(feat),
            "step_logits": step_logits,
            "aux": {
                "layer_weights": lw,
                "multimax": mm,
                "min_step_logit": min_sl,
            },
        }


# --------------------------------------------------------------------------- #
# Candidate B2: Dedicated PEFT LoRA Stopper Critic on Frozen 4B Backbone
# --------------------------------------------------------------------------- #
SYS_STOPPER_AUDIT = (
    "You are a strict formal proof auditor. Check every premise, equation, set "
    "operation, graph edge, ordering constraint, and case split in the draft below "
    "and decide whether the draft is completely sound and ready to commit."
)


def format_stopper_audit_text(tok, prompt: str, clean_draft: str) -> str:
    """Format (prompt, draft) for Candidate B2 without leaking post-CHECK markers."""
    user_body = (
        f"PROBLEM:\n{prompt}\n\n"
        f"DRAFT:\n{clean_draft}\n\n"
        "AUDIT VERDICT:"
    )
    msgs = [
        {"role": "system", "content": SYS_STOPPER_AUDIT},
        {"role": "user", "content": user_body},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class LoRAStopperHead(nn.Module):
    """Tiny scalar/3-way critic readout attached to the final hidden state of
    the dedicated `lora_stopper` PEFT adapter (never materializes full vocab logits!).
    """

    def __init__(self, d_lm: int, hidden_dim: int = 256, dropout: float = 0.10):
        super().__init__()
        self.d_lm = d_lm
        self.norm = nn.LayerNorm(d_lm)
        self.net = nn.Sequential(
            nn.Linear(d_lm, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.stop_head = nn.Linear(hidden_dim, 1)
        self.action_head = nn.Linear(hidden_dim, 3)

    def forward(self, h_last: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.net(self.norm(h_last.float()))
        return {
            "stop_logit": self.stop_head(z).squeeze(-1),
            "action_logits": self.action_head(z),
        }


class LoRAStopperAdapter:
    """Manages a dedicated PEFT adapter (`"stopper"`) + `LoRAStopperHead` on the
    exact same frozen 4B backbone as `"logic"` (+66 MB VRAM, zero base duplication).
    """

    def __init__(
        self,
        model,
        tok,
        head: LoRAStopperHead,
        adapter_name: str = "stopper",
        max_len: int = 1280,
        temp_scale: float = 1.0,
        optimal_tau_stop: float = 0.65,
    ):
        self.model = model
        self.tok = tok
        self.head = head
        self.adapter_name = adapter_name
        self.max_len = max_len
        self.temp_scale = float(temp_scale)
        self.optimal_tau_stop = float(optimal_tau_stop)

    def _base_transformer(self):
        base_causal = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        return base_causal.model

    def forward_ids(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Run 36-layer backbone with `stopper` adapter active; project ONLY the last token."""
        if hasattr(self.model, "set_adapter"):
            self.model.set_adapter(self.adapter_name)
        tr = self._base_transformer()
        out = tr(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h_all = out.last_hidden_state  # [B, L, d_lm] — NO 151k lm_head projection!
        if attention_mask is not None:
            idx = (attention_mask.long().sum(dim=1).clamp(min=1) - 1).view(-1, 1, 1).expand(-1, 1, h_all.size(-1))
            h_last = h_all.gather(1, idx).squeeze(1)
        else:
            h_last = h_all[:, -1, :]
        return self.head(h_last)

    @torch.no_grad()
    def score_draft(self, prompt: str, clean_draft: str, restore_adapter: str | None = None) -> dict[str, Any]:
        """Score a single draft using the dedicated `stopper` adapter, then restore Thinker adapter."""
        dev = next(self.head.parameters()).device
        text = format_stopper_audit_text(self.tok, prompt, clean_draft)
        ids = self.tok(text, add_special_tokens=False, truncation=True, max_length=self.max_len)["input_ids"]
        t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        prev_cache = getattr(self.model.config, "use_cache", True)
        self.model.config.use_cache = False
        try:
            out = self.forward_ids(t_ids)
            raw_logit = float(out["stop_logit"][0].item())
            stop_prob = float(torch.sigmoid(torch.tensor(raw_logit / max(0.1, self.temp_scale))).item())
            act_probs = F.softmax(out["action_logits"][0].float(), dim=-1).tolist()
        finally:
            self.model.config.use_cache = prev_cache
            if restore_adapter and hasattr(self.model, "set_adapter"):
                self.model.set_adapter(restore_adapter)
        return {
            "stop_prob": stop_prob,
            "stop_logit": raw_logit,
            "action_probs": act_probs,
            "action": int(max(range(3), key=lambda i: act_probs[i])),
        }

    def save(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        if hasattr(self.model, "save_pretrained"):
            if self.adapter_name == "default":
                self.model.save_pretrained(out_dir)
            else:
                self.model.save_pretrained(out_dir, selected_adapters=[self.adapter_name])
                # Flatten PEFT's nested `<out_dir>/<adapter_name>/` into `<out_dir>/` if created
                nested = os.path.join(out_dir, self.adapter_name)
                if os.path.isdir(nested) and os.path.exists(os.path.join(nested, "adapter_config.json")):
                    import shutil
                    for fname in os.listdir(nested):
                        shutil.copy2(os.path.join(nested, fname), os.path.join(out_dir, fname))
        torch.save(
            {
                "state_dict": self.head.state_dict(),
                "d_lm": self.head.d_lm,
                "adapter_name": self.adapter_name,
                "max_len": self.max_len,
                "temp_scale": self.temp_scale,
                "optimal_tau_stop": self.optimal_tau_stop,
            },
            os.path.join(out_dir, "stopper_head.pt"),
        )


def resolve_adapter_dir(adapter_dir: str, adapter_name: str = "stopper") -> str:
    """Resolve PEFT adapter directory whether flattened or nested under `<dir>/<adapter_name>`."""
    if os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
        return adapter_dir
    nested = os.path.join(adapter_dir, adapter_name)
    if os.path.exists(os.path.join(nested, "adapter_config.json")):
        return nested
    raise FileNotFoundError(f"Could not find adapter_config.json in {adapter_dir!r} or {nested!r}")


# --------------------------------------------------------------------------- #
# Factory + checkpoint save/load + parameter counting
# --------------------------------------------------------------------------- #
MODEL_REGISTRY = {
    "dummy_len": LengthFormatDummy,
    "mlp_last": LastTokenMLPStopper,
    "multimax": MultiMaxProbeStopper,
    "step_tx_multimax": StepTransformerMultiMaxStopper,
    "kv_cross_attn": KVCrossAttnStopper,
}


def build_stopper(kind: str, d_lm: int, n_layers: int = 4, **kwargs) -> nn.Module:
    if kind == "dummy_len":
        return LengthFormatDummy(n_families=kwargs.get("n_families", 8))
    if kind == "mlp_last":
        return LastTokenMLPStopper(
            d_lm=d_lm,
            n_layers=n_layers,
            hidden_dim=kwargs.get("hidden_dim", 512),
            dropout=kwargs.get("dropout", 0.15),
            last_layer_only=kwargs.get("last_layer_only", False),
        )
    if kind == "multimax":
        return MultiMaxProbeStopper(
            d_lm=d_lm,
            n_layers=n_layers,
            d_proj=kwargs.get("d_proj", 256),
            n_heads=kwargs.get("n_heads", 16),
            dropout=kwargs.get("dropout", 0.15),
        )
    if kind == "step_tx_multimax":
        return StepTransformerMultiMaxStopper(
            d_lm=d_lm,
            n_layers=n_layers,
            d_model=kwargs.get("d_model", 256),
            nhead=kwargs.get("nhead", 8),
            num_enc_layers=kwargs.get("num_enc_layers", 2),
            n_multimax_heads=kwargs.get("n_multimax_heads", 16),
            dropout=kwargs.get("dropout", 0.10),
        )
    if kind == "kv_cross_attn":
        return KVCrossAttnStopper(
            d_lm=d_lm,
            n_layers=n_layers,
            d_model=kwargs.get("d_model", 256),
            nhead=kwargs.get("nhead", 8),
            n_check_queries=kwargs.get("n_check_queries", 4),
            n_multimax_heads=kwargs.get("n_multimax_heads", 16),
            dropout=kwargs.get("dropout", 0.10),
        )
    raise ValueError(f"Unknown stopper kind: {kind!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_stopper_ckpt(model: nn.Module, path: str, config: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"config": config, "state_dict": model.state_dict()}, path)


def load_stopper_ckpt(path: str, map_location: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    blob = torch.load(path, map_location=map_location, weights_only=False)
    cfg = blob["config"]
    model = build_stopper(cfg["kind"], d_lm=cfg["d_lm"], n_layers=cfg.get("n_layers", 4), **cfg.get("kwargs", {}))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, cfg
