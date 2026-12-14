"""Track 1: StepJEPA-V2 Rollout-Conditioned Dynamics Fix & World-Model Co-Pilot for CoT.

Tests 4 arms + 2 multi-sample controls head-to-head on the exact controlled multi-hop modular
deduction task (`train hops 2..5 -> ID test 2..5, OOD test 6..10`, configurable `--mod-p`):

  1. `Explicit CoT (K=1)`: Standard greedy explicit token chain-of-thought baseline.
  2. `StepJEPA-V1 (Teacher-Forced Baseline)`: Reproduces the exposure-bias failure mode
     (`l_ans` on teacher-forced `z_all`, 1-step JEPA, `rollout_prob=0.0`).
  3. `StepJEPA-V2 (Rollout-Conditioned + Multi-Step Autonomous Unroll + SIGReg)`:
     - Performs multi-step autonomous latent rollout (`z_hat_1 -> z_hat_2 -> ... -> z_hat_T`)
       during training with a brief scheduled-mixing warmup into 100% autonomous unroll.
     - Applies `l_jepa` across ALL autonomous unroll steps (plus 1-step transition calibration).
     - Applies `SIGReg` to BOTH target `z_all` AND predicted `z_hat_rollout`.
     - Trains the answer head AND halting head directly on `z_hat_rollout` (zero exposure bias!).
     - Adds a Latent Value / Consistency Critic (`V(z_t)` + transition critic `C(z_t, z_hat_t)`)
       trained with domain-agnostic self-supervised corrupted/swapped negatives.
  4. `Hybrid Co-Pilot (Explicit CoT + World-Model Lookahead Guide)`:
     - Samples `K=4` candidate CoT paths (`T=0.7`) on ID and OOD depths and scores each branch
       using the trained StepJEPA-V2 World Model:
         (a) JEPA transition consistency (low latent surprise `||z_hat_t - z_t||^2`),
         (b) Latent Value / Consistency Critic (`V(z_t)` & `C(z_t, z_hat_t)`),
         (c) Latent Lookahead Answer Agreement (`log p_ans(CoT_answer | z_hat_rollout)`).
     - Evaluated on the EXACT SAME `K=4` candidate pool against `CoT Random-of-4`,
       `CoT Logprob-of-4`, and `CoT Oracle Pass@4`!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any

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
    _eval_explicit_cot,
    _eval_step_jepa,
    _train_explicit_cot,
    sample_multihop_batch,
)
from step_jepa import (
    CausalTransformerBackbone,
    StepJEPAConfig,
    StepJEPAModel,
    latent_effective_rank,
    sigreg_loss,
)

STEP_TOKEN_LEN = 5


# ---------------------------------------------------------------------------
# StepJEPA-V2: Rollout-Conditioned Latent World Model + Value Critic
# ---------------------------------------------------------------------------
class StepJEPAV2Model(nn.Module):
    """Rollout-conditioned StepJEPA-V2 with multi-step autonomous unroll, dual SIGReg,
    rollout-trained answer/halting heads, and Latent Value / Consistency Critic heads.
    """

    def __init__(
        self,
        cfg: StepJEPAConfig,
        *,
        jepa_1step_weight: float = 0.35,
        value_weight: float = 0.50,
        ans_weight: float = 1.50,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.jepa_1step_weight = float(jepa_1step_weight)
        self.value_weight = float(value_weight)
        self.ans_weight = float(ans_weight)

        D = cfg.hidden_size
        K_b = cfg.block_size
        self.backbone = CausalTransformerBackbone(cfg)

        self.bot_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.eot_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.step_queries = nn.Parameter(torch.randn(1, K_b, D) * 0.02)

        self.pred_head = nn.Sequential(
            nn.Linear(D, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        # Halting head sees both contextual rollout state h_cur and predicted block z_hat
        # so halting does NOT conflict with JEPA target alignment on z_hat.
        self.halt_head = nn.Sequential(
            nn.Linear(D * 2, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        self.step_dec_proj = nn.Linear(D, D)

        # Latent Value Critic V(z_t): evaluates whether a single latent step block is valid/on-track
        self.value_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        # Transition Consistency Critic C(z_cand, z_hat): evaluates whether z_cand matches context prediction z_hat
        self.step_critic = nn.Sequential(
            nn.Linear(D * 3, D),
            nn.SiLU(),
            nn.Linear(D, 1),
        )

    def _param_free_ln(self, z: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(z, (z.shape[-1],), weight=None, bias=None, eps=1e-5)

    def encode_step_block(self, step_token_ids: torch.LongTensor) -> torch.Tensor:
        """Encode `[N, L_s]` step token sequences -> normalized latent blocks `[N, K_b, D]`."""
        N = step_token_ids.shape[0]
        tok_emb = self.backbone.embed(step_token_ids)
        q_emb = self.step_queries.expand(N, -1, -1)
        seq = torch.cat([tok_emb, q_emb], dim=1)
        h = self.backbone.forward_embeds(seq)
        z_raw = h[:, -self.cfg.block_size :, :]
        return self._param_free_ln(z_raw)

    def encode_step_sequence(self, step_ids: list[torch.LongTensor]) -> torch.Tensor:
        """Batched 1-pass encoding of `d` step tensors `[B, L_s]` -> `[B, d, K_b, D]`."""
        B = step_ids[0].shape[0]
        d = len(step_ids)
        stacked = torch.stack(step_ids, dim=1)  # [B, d, L_s]
        flat = stacked.reshape(B * d, stacked.shape[-1])
        z_flat = self.encode_step_block(flat)  # [B*d, K_b, D]
        return z_flat.reshape(B, d, self.cfg.block_size, self.cfg.hidden_size)

    def predict_value_logits(self, z: torch.Tensor) -> torch.Tensor:
        """Latent Value Critic `V(z)` returning logits of shape `[...]` for input `[..., K_b, D]`."""
        z_pool = z.mean(dim=-2)  # [..., D]
        return self.value_head(z_pool).squeeze(-1)

    def predict_transition_critic_logits(self, z_cand: torch.Tensor, z_hat: torch.Tensor) -> torch.Tensor:
        """Transition Consistency Critic `C(z_cand, z_hat)` returning logits `[...]` for `[..., K_b, D]`."""
        zc = z_cand.mean(dim=-2)
        zh = z_hat.mean(dim=-2)
        feat = torch.cat([zc, zh, (zc - zh).abs()], dim=-1)
        return self.step_critic(feat).squeeze(-1)

    def _make_corrupted_steps(self, step_ids: list[torch.LongTensor]) -> torch.LongTensor:
        """Domain-agnostic negative step generator: perturbs step output or input value tokens
        using distinct value tokens observed in the batch (zero hardcoded arithmetic formulas!).
        Returns `[B, d, L_s]`.
        """
        steps_all = torch.stack(step_ids, dim=1).clone()  # [B, d, L_s]
        B, d, L_s = steps_all.shape
        device = steps_all.device

        # Corrupt final token (next_x) for first half of positions and input token (prev_x) for second half
        out_toks = steps_all[:, :, -1]  # [B, d]
        uniq_vals = torch.unique(out_toks.reshape(-1))
        if uniq_vals.numel() >= 2:
            r_idx = torch.randint(0, uniq_vals.numel(), (B, d), device=device)
            cand = uniq_vals[r_idx]
            same = cand == out_toks
            if same.any():
                orig_pos = (out_toks.unsqueeze(-1) == uniq_vals.view(1, 1, -1)).long().argmax(dim=-1)
                alt = uniq_vals[(orig_pos + 1) % uniq_vals.numel()]
                cand = torch.where(same, alt, cand)
        else:
            cand = (out_toks + 1) % self.cfg.vocab_size

        # Randomly choose whether to corrupt output token (75%) or input token (25%) per (b, t)
        if L_s >= 3:
            corrupt_in_mask = torch.rand((B, d), device=device) < 0.25
            in_toks = steps_all[:, :, 1]
            if uniq_vals.numel() >= 2:
                r_idx2 = torch.randint(0, uniq_vals.numel(), (B, d), device=device)
                cand_in = uniq_vals[r_idx2]
                same_in = cand_in == in_toks
                if same_in.any():
                    orig_pos2 = (in_toks.unsqueeze(-1) == uniq_vals.view(1, 1, -1)).long().argmax(dim=-1)
                    alt_in = uniq_vals[(orig_pos2 + 1) % uniq_vals.numel()]
                    cand_in = torch.where(same_in, alt_in, cand_in)
            else:
                cand_in = (in_toks + 1) % self.cfg.vocab_size
            steps_all[:, :, -1] = torch.where(corrupt_in_mask, out_toks, cand)
            steps_all[:, :, 1] = torch.where(corrupt_in_mask, cand_in, in_toks)
        else:
            steps_all[:, :, -1] = cand
        return steps_all

    def rollout_autonomous(
        self,
        q_emb: torch.Tensor,
        num_steps: int,
        *,
        z_targets: torch.Tensor | None = None,
        auto_prob: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi-step autonomous latent rollout `z_hat_1 -> z_hat_2 -> ... -> z_hat_T`.

        Args:
            q_emb: `[B, L_q, D]` embedded question tokens.
            num_steps: number of latent blocks `T` to unroll.
            z_targets: optional `[B, T, K_b, D]` target blocks for early scheduled mixing only.
            auto_prob: probability of feeding predicted `z_hat_t` back in (`1.0` = pure autonomous).

        Returns:
            z_hat_rollout: `[B, T, K_b, D]` predicted latent blocks across all steps.
            halt_logits: `[B, T]` halting logits conditioned on rollout state + predicted block.
            v_rollout_logits: `[B, T]` Latent Value Critic logits `V(z_hat_t)`.
        """
        B, _, D = q_emb.shape
        K_b = self.cfg.block_size
        bot_blk = self.bot_embed.expand(B, K_b, D)
        cur_seq = torch.cat([q_emb, bot_blk], dim=1)

        pred_blocks: list[torch.Tensor] = []
        halt_logits_list: list[torch.Tensor] = []
        for t_i in range(int(num_steps)):
            h_cur = self.backbone.forward_embeds(cur_seq[:, -self.cfg.max_seq_len :])
            h_blk = h_cur[:, -K_b:, :]  # [B, K_b, D]
            z_hat = self._param_free_ln(self.pred_head(h_blk))  # [B, K_b, D]
            pred_blocks.append(z_hat)

            halt_in = torch.cat([h_blk.mean(dim=1), z_hat.mean(dim=1)], dim=-1)  # [B, 2D]
            halt_logits_list.append(self.halt_head(halt_in))  # [B, 1]

            # Scheduled mixing curriculum (ramping quickly to 1.0 = pure autonomous unroll)
            if z_targets is not None and auto_prob < 1.0:
                use_auto = (torch.rand((B, 1, 1), device=q_emb.device) < float(auto_prob)).to(z_hat.dtype)
                z_feed = use_auto * z_hat + (1.0 - use_auto) * z_targets[:, t_i, :, :].detach()
            else:
                z_feed = z_hat
            cur_seq = torch.cat([cur_seq, z_feed], dim=1)

        z_hat_rollout = torch.stack(pred_blocks, dim=1)  # [B, T, K_b, D]
        halt_logits = torch.cat(halt_logits_list, dim=1)  # [B, T]
        v_rollout_logits = self.predict_value_logits(z_hat_rollout)  # [B, T]
        return z_hat_rollout, halt_logits, v_rollout_logits

    def _decode_step_loss(self, z_blocks: torch.Tensor, steps_stacked: torch.LongTensor) -> torch.Tensor:
        """Batched step-token reconstruction CE over `[B, d, K_b, D]` -> `[B, d, L_s]`."""
        B, d, K_b, D = z_blocks.shape
        L_s = steps_stacked.shape[-1]
        z_flat = self.step_dec_proj(z_blocks.reshape(B * d, K_b, D))
        s_flat = steps_stacked.reshape(B * d, L_s)
        s_in = (
            self.backbone.embed(s_flat[:, :-1])
            if L_s > 1
            else torch.empty((B * d, 0, D), device=z_blocks.device, dtype=z_blocks.dtype)
        )
        h_dec = self.backbone.forward_embeds(torch.cat([z_flat, s_in], dim=1))
        dec_logits = self.backbone.lm_head(h_dec[:, K_b - 1 : K_b - 1 + L_s, :])
        return F.cross_entropy(dec_logits.reshape(-1, dec_logits.shape[-1]), s_flat.reshape(-1))

    def forward_train_batch(
        self,
        q_ids: torch.LongTensor,
        step_ids: list[torch.LongTensor],
        ans_ids: torch.LongTensor,
        *,
        auto_prob: float = 1.0,
    ) -> dict[str, Any]:
        """Rollout-conditioned StepJEPA-V2 training loss:
        - Multi-step autonomous latent rollout `z_hat_rollout`
        - `l_jepa` across ALL autonomous unroll steps + 1-step transition calibration
        - `SIGReg` on BOTH `z_all` AND `z_hat_rollout`
        - Answer head + Halting head trained directly on `z_hat_rollout`
        - Latent Value / Consistency Critic (`V` + `C`) trained on positive vs corrupted/swapped steps
        """
        B = q_ids.shape[0]
        D = self.cfg.hidden_size
        K_b = self.cfg.block_size
        d = len(step_ids)
        assert d >= 1
        device = q_ids.device

        # 1. Batched encoding of all ground-truth reasoning steps: z_all [B, d, K_b, D]
        z_all = self.encode_step_sequence(step_ids)
        steps_stacked = torch.stack(step_ids, dim=1)  # [B, d, L_s]

        # 2. Multi-step autonomous latent rollout: z_hat_1 -> z_hat_2 -> ... -> z_hat_d
        q_emb = self.backbone.embed(q_ids)  # [B, L_q, D]
        bot_blk = self.bot_embed.expand(B, K_b, D)
        eot_tok = self.eot_embed.expand(B, 1, D)

        z_hat_rollout, halt_logits, _ = self.rollout_autonomous(
            q_emb, d, z_targets=z_all, auto_prob=auto_prob
        )  # [B, d, K_b, D], [B, d]

        # 3. JEPA transition loss across ALL autonomous unroll steps (strict stop-grad on target z_all!)
        #    No reverse pull on z_all so target encoder cannot collapse toward predictor.
        l_jepa_pred = F.mse_loss(z_hat_rollout, z_all.detach())

        # 1-step teacher-forced transition calibration (1 fast parallel pass; sharpens Co-Pilot surprise scoring!)
        z_in_flat = (
            z_all[:, : d - 1, :, :].reshape(B, (d - 1) * K_b, D)
            if d > 1
            else torch.empty((B, 0, D), device=device, dtype=q_emb.dtype)
        )
        seq_tf = torch.cat([q_emb, bot_blk, z_in_flat], dim=1)
        h_tf = self.backbone.forward_embeds(seq_tf)
        h_tf_blocks = h_tf[:, q_ids.shape[1] :, :].reshape(B, d, K_b, D)
        z_hat_tf = self._param_free_ln(self.pred_head(h_tf_blocks))
        l_jepa_1step = F.mse_loss(z_hat_tf, z_all.detach())

        # 4. SIGReg on BOTH z_all AND z_hat_rollout (prevents collapse on encoder AND rollout manifolds!)
        if self.cfg.sigreg_weight > 0.0:
            l_sig_enc = sigreg_loss(z_all, num_slices=self.cfg.sigreg_slices)
            l_sig_roll = sigreg_loss(z_hat_rollout, num_slices=self.cfg.sigreg_slices)
            l_sigreg = l_sig_enc + l_sig_roll
        else:
            l_sigreg = torch.zeros((), device=device)

        # 5. Halting head trained directly on autonomous rollout
        halt_targets = torch.zeros((B, d), device=device, dtype=torch.float32)
        halt_targets[:, -1] = 1.0
        l_halt = F.binary_cross_entropy_with_logits(halt_logits.float(), halt_targets)

        # 6. Answer head trained DIRECTLY on autonomous rollout `z_hat_rollout` (ZERO exposure bias!)
        latent_stream = z_hat_rollout.reshape(B, d * K_b, D)
        ans_in = (
            self.backbone.embed(ans_ids[:, :-1])
            if ans_ids.shape[1] > 1
            else torch.empty((B, 0, D), device=device, dtype=q_emb.dtype)
        )
        seq_ans = torch.cat([q_emb, bot_blk, latent_stream, eot_tok, ans_in], dim=1)
        h_ans = self.backbone.forward_embeds(seq_ans)
        ans_start = q_ids.shape[1] + K_b + d * K_b
        ans_logits = self.backbone.lm_head(h_ans[:, ans_start : ans_start + ans_ids.shape[1], :])
        l_ans = F.cross_entropy(ans_logits.reshape(-1, ans_logits.shape[-1]), ans_ids.reshape(-1))

        # 7. Grounded step-token decoding on BOTH z_all (lossless encoder grounding) and z_hat_rollout (dynamics grounding)
        l_dec = torch.zeros((), device=device)
        if self.cfg.decode_weight > 0.0:
            l_dec_enc = self._decode_step_loss(z_all, steps_stacked)
            l_dec_roll = self._decode_step_loss(z_hat_rollout, steps_stacked)
            l_dec = 1.0 * l_dec_enc + 0.5 * l_dec_roll

        # 8. Latent Value & Transition Consistency Critic (detached latents so critic doesn't distort JEPA)
        corrupt_steps = self._make_corrupted_steps(step_ids)  # [B, d, L_s]
        with torch.no_grad():
            z_corrupt = self.encode_step_block(corrupt_steps.reshape(B * d, corrupt_steps.shape[-1])).reshape(
                B, d, K_b, D
            )
            z_swapped = torch.roll(z_all.detach(), shifts=1, dims=0) if B > 1 else z_corrupt
            roll_step_mse = (z_hat_rollout.detach() - z_all.detach()).pow(2).mean(dim=(-2, -1))  # [B, d]
            roll_on_track = torch.exp(-roll_step_mse).clamp(0.0, 1.0)  # soft on-track target in (0, 1]

        v_pos = self.predict_value_logits(z_all.detach())  # [B, d] -> target 1
        v_neg = self.predict_value_logits(z_corrupt)       # [B, d] -> target 0
        v_roll = self.predict_value_logits(z_hat_rollout.detach())  # [B, d] -> target roll_on_track

        l_val_v = (
            F.binary_cross_entropy_with_logits(v_pos.float(), torch.ones_like(v_pos, dtype=torch.float32))
            + F.binary_cross_entropy_with_logits(v_neg.float(), torch.zeros_like(v_neg, dtype=torch.float32))
            + 0.5 * F.binary_cross_entropy_with_logits(v_roll.float(), roll_on_track.float())
        ) / 2.5

        c_pos = self.predict_transition_critic_logits(z_all.detach(), z_hat_tf.detach())
        c_neg_corrupt = self.predict_transition_critic_logits(z_corrupt, z_hat_tf.detach())
        c_neg_swap = self.predict_transition_critic_logits(z_swapped, z_hat_tf.detach())
        l_val_c = (
            F.binary_cross_entropy_with_logits(c_pos.float(), torch.ones_like(c_pos, dtype=torch.float32))
            + 0.5 * F.binary_cross_entropy_with_logits(c_neg_corrupt.float(), torch.zeros_like(c_neg_corrupt, dtype=torch.float32))
            + 0.5 * F.binary_cross_entropy_with_logits(c_neg_swap.float(), torch.zeros_like(c_neg_swap, dtype=torch.float32))
        ) / 2.0

        l_value = 0.5 * (l_val_v + l_val_c)

        with torch.no_grad():
            critic_acc = float(
                0.5 * ((v_pos > 0).float().mean().item() + (v_neg <= 0).float().mean().item())
            )

        total = (
            self.cfg.jepa_weight * l_jepa_pred
            + self.jepa_1step_weight * l_jepa_1step
            + self.cfg.sigreg_weight * l_sigreg
            + self.cfg.halt_weight * l_halt
            + self.ans_weight * l_ans
            + (self.cfg.decode_weight * 2.0) * l_dec
            + self.value_weight * l_value
        )
        return {
            "loss": total,
            "l_jepa": l_jepa_pred.detach(),
            "l_jepa_1step": l_jepa_1step.detach(),
            "l_sigreg": l_sigreg.detach(),
            "l_halt": l_halt.detach(),
            "l_ans": l_ans.detach(),
            "l_dec": l_dec.detach(),
            "l_value": l_value.detach(),
            "critic_acc": round(critic_acc, 4),
            "z_all_stats": latent_effective_rank(z_all.detach()),
            "z_rollout_stats": latent_effective_rank(z_hat_rollout.detach()),
            "z_hat_rollout": z_hat_rollout.detach(),
        }

    @torch.no_grad()
    def infer_adaptive(
        self,
        q_ids: torch.LongTensor,
        *,
        max_latent_steps: int = 16,
        halt_threshold: float = 0.5,
        max_ans_tokens: int = 8,
        eos_id: int = EOS_ID,
    ) -> dict[str, Any]:
        """Adaptive StepJEPA-V2 inference: rolls out latent blocks autonomously until `p_done >= halt_threshold`,
        tracking Latent Value Critic scores `V(z_hat_t)` and returning answer token log-probabilities.
        """
        self.eval()
        assert q_ids.shape[0] == 1
        D = self.cfg.hidden_size
        K_b = self.cfg.block_size

        q_emb = self.backbone.embed(q_ids)
        bot_blk = self.bot_embed.expand(1, K_b, D)
        eot_tok = self.eot_embed.expand(1, 1, D)

        cur_seq = torch.cat([q_emb, bot_blk], dim=1)
        p_dones: list[float] = []
        v_scores: list[float] = []
        steps_used = 0
        for _ in range(int(max_latent_steps)):
            h_cur = self.backbone.forward_embeds(cur_seq[:, -self.cfg.max_seq_len :])
            h_blk = h_cur[:, -K_b:, :]
            z_hat = self._param_free_ln(self.pred_head(h_blk))
            halt_in = torch.cat([h_blk.mean(dim=1), z_hat.mean(dim=1)], dim=-1)
            p_done = float(torch.sigmoid(self.halt_head(halt_in)).item())
            v_prob = float(torch.sigmoid(self.predict_value_logits(z_hat)).item())
            p_dones.append(round(p_done, 4))
            v_scores.append(round(v_prob, 4))
            cur_seq = torch.cat([cur_seq, z_hat], dim=1)
            steps_used += 1
            if p_done >= float(halt_threshold):
                break

        ans_seq = torch.cat([cur_seq, eot_tok], dim=1)
        ans_out: list[int] = []
        first_ans_log_probs: torch.Tensor | None = None
        for step_a in range(int(max_ans_tokens)):
            h_a = self.backbone.forward_embeds(ans_seq[:, -self.cfg.max_seq_len :])
            logits_a = self.backbone.lm_head(h_a[:, -1:, :])  # [1, 1, V]
            if step_a == 0:
                first_ans_log_probs = F.log_softmax(logits_a[0, 0, :].float(), dim=-1)
            nxt = logits_a.argmax(dim=-1)
            tid = int(nxt.item())
            ans_out.append(tid)
            if tid == eos_id:
                break
            ans_seq = torch.cat([ans_seq, self.backbone.embed(nxt)], dim=1)

        return {
            "answer_ids": ans_out,
            "latent_steps": steps_used,
            "p_dones": p_dones,
            "v_scores": v_scores,
            "forward_passes": steps_used + len(ans_out),
            "first_ans_log_probs": first_ans_log_probs,
        }

    @torch.no_grad()
    def score_cot_candidates(
        self,
        q_ids: torch.LongTensor,
        candidates: list[dict[str, Any]],
        *,
        max_latent_steps: int = 16,
        w_jepa: float = 1.0,
        w_val: float = 1.5,
        w_ans: float = 0.5,
    ) -> dict[str, Any]:
        """World-Model Co-Pilot Scorer: evaluates `K` Explicit CoT candidate trajectories using:
          1. JEPA transition consistency: `-mean_t ||z_hat_t^{(k)} - z_t^{(k)}||^2`
          2. Latent Value / Consistency Critic: `mean_t log V(z_t^{(k)}) + 0.5 * mean_t log C(z_t^{(k)}, z_hat_t^{(k)})`
          3. Latent Lookahead Answer Agreement: `0.5 * log p_ans(a^{(k)} | z_hat_auto) + 0.5 * log p_ans(a^{(k)} | z^{(k)})`
        """
        self.eval()
        assert q_ids.shape[0] == 1
        assert len(candidates) >= 1
        device = q_ids.device
        D = self.cfg.hidden_size
        K_b = self.cfg.block_size

        # 1. Shared autonomous lookahead rollout (1x per question!)
        auto_res = self.infer_adaptive(
            q_ids, max_latent_steps=max_latent_steps, halt_threshold=0.5, max_ans_tokens=2, eos_id=EOS_ID
        )
        auto_ans_lp = auto_res["first_ans_log_probs"]  # [V]
        q_emb = self.backbone.embed(q_ids)
        bot_blk = self.bot_embed.expand(1, K_b, D)
        eot_tok = self.eot_embed.expand(1, 1, D)

        scored: list[dict[str, Any]] = []
        best_idx = 0
        best_score = -1e18

        for idx, cand in enumerate(candidates):
            steps_list: list[list[int]] = cand.get("steps", [])
            pred_ans = int(cand.get("pred_answer", -1))

            if not steps_list:
                jepa_surprise = 10.0
                v_log_mean = -10.0
                c_log_mean = -10.0
                ans_lp_auto = -10.0
                ans_lp_cond = -10.0
                total_score = -1e6
                scored.append({
                    "idx": idx,
                    "pred_answer": pred_ans,
                    "num_steps": 0,
                    "jepa_surprise": jepa_surprise,
                    "v_log_mean": v_log_mean,
                    "c_log_mean": c_log_mean,
                    "ans_lp_auto": ans_lp_auto,
                    "ans_lp_cond": ans_lp_cond,
                    "total_score": total_score,
                })
                if total_score > best_score:
                    best_score = total_score
                    best_idx = idx
                continue

            # Encode all candidate steps in ONE batched pass: [T_k, K_b, D] -> [1, T_k, K_b, D]
            step_tensor = torch.tensor(steps_list, dtype=torch.long, device=device)  # [T_k, STEP_TOKEN_LEN]
            T_k = step_tensor.shape[0]
            z_cand = self.encode_step_block(step_tensor).unsqueeze(0)  # [1, T_k, K_b, D]

            # 1-step JEPA expected latent blocks conditioned on [q_emb, bot_blk, z_1..z_{T_k-1}]
            z_in_flat = (
                z_cand[:, : T_k - 1, :, :].reshape(1, (T_k - 1) * K_b, D)
                if T_k > 1
                else torch.empty((1, 0, D), device=device, dtype=q_emb.dtype)
            )
            seq_wm = torch.cat([q_emb, bot_blk, z_in_flat], dim=1)
            if seq_wm.shape[1] > self.cfg.max_seq_len:
                seq_wm = seq_wm[:, -self.cfg.max_seq_len :]
            h_wm = self.backbone.forward_embeds(seq_wm)
            h_wm_blocks = h_wm[:, -T_k * K_b :, :].reshape(1, T_k, K_b, D)
            z_hat_wm = self._param_free_ln(self.pred_head(h_wm_blocks))  # [1, T_k, K_b, D]

            # (a) JEPA transition surprise (MSE across all steps)
            jepa_surprise = float(F.mse_loss(z_hat_wm, z_cand).item())

            # (b) Latent Value Critic V(z_t) + Transition Consistency Critic C(z_t, z_hat_t)
            v_probs = torch.sigmoid(self.predict_value_logits(z_cand)).clamp(1e-6, 1.0)  # [1, T_k]
            c_probs = torch.sigmoid(self.predict_transition_critic_logits(z_cand, z_hat_wm)).clamp(1e-6, 1.0)
            v_log_mean = float(v_probs.log().mean().item())
            c_log_mean = float(c_probs.log().mean().item())

            # (c) Latent Lookahead Answer Agreement: autonomous rollout + trajectory-conditioned readout
            if auto_ans_lp is not None and 0 <= pred_ans < auto_ans_lp.shape[0]:
                ans_lp_auto = float(auto_ans_lp[pred_ans].item())
            else:
                ans_lp_auto = -10.0

            seq_cond = torch.cat([q_emb, bot_blk, z_cand.reshape(1, T_k * K_b, D), eot_tok], dim=1)
            if seq_cond.shape[1] > self.cfg.max_seq_len:
                seq_cond = seq_cond[:, -self.cfg.max_seq_len :]
            h_cond = self.backbone.forward_embeds(seq_cond)
            cond_lp = F.log_softmax(self.backbone.lm_head(h_cond[:, -1, :])[0].float(), dim=-1)
            if 0 <= pred_ans < cond_lp.shape[0]:
                ans_lp_cond = float(cond_lp[pred_ans].item())
            else:
                ans_lp_cond = -10.0

            total_score = (
                float(w_jepa) * (-jepa_surprise)
                + float(w_val) * (v_log_mean + 0.5 * c_log_mean)
                + float(w_ans) * (0.5 * ans_lp_auto + 0.5 * ans_lp_cond)
            )
            scored.append({
                "idx": idx,
                "pred_answer": pred_ans,
                "num_steps": int(T_k),
                "jepa_surprise": round(jepa_surprise, 4),
                "v_log_mean": round(v_log_mean, 4),
                "c_log_mean": round(c_log_mean, 4),
                "ans_lp_auto": round(ans_lp_auto, 4),
                "ans_lp_cond": round(ans_lp_cond, 4),
                "total_score": round(total_score, 4),
            })
            if total_score > best_score:
                best_score = total_score
                best_idx = idx

        return {
            "best_idx": best_idx,
            "best_score": round(best_score, 4),
            "candidate_scores": scored,
            "auto_lookahead_steps": int(auto_res["latent_steps"]),
            "auto_lookahead_answer": auto_res["answer_ids"][0] if auto_res["answer_ids"] else -1,
        }


# ---------------------------------------------------------------------------
# Explicit CoT Parsing & Batched K-Candidate Sampling
# ---------------------------------------------------------------------------
def parse_cot_generation(gen_ids: list[int], *, step_len: int = STEP_TOKEN_LEN) -> dict[str, Any]:
    """Parse generated CoT token list into fixed-length step chunks and extracted final answer."""
    pred_ans = -1
    has_ans_sep = ANS_SEP in gen_ids
    if has_ans_sep:
        idx = gen_ids.index(ANS_SEP)
        if idx + 1 < len(gen_ids):
            pred_ans = int(gen_ids[idx + 1])
        body = gen_ids[:idx]
    else:
        non_eos = [t for t in gen_ids if t != EOS_ID]
        pred_ans = int(non_eos[-1]) if non_eos else -1
        body = [t for t in gen_ids if t != EOS_ID]

    # Segment body by STEP_SEP into fixed-size `step_len` chunks (padded/truncated cleanly)
    steps: list[list[int]] = []
    cur_step: list[int] = []
    for tok in body:
        if tok == STEP_SEP:
            if cur_step:
                steps.append(_pad_or_trim_step(cur_step, step_len))
            cur_step = [STEP_SEP]
        elif cur_step:
            cur_step.append(int(tok))
    if cur_step:
        steps.append(_pad_or_trim_step(cur_step, step_len))

    return {
        "steps": steps,
        "pred_answer": pred_ans,
        "has_ans_sep": has_ans_sep,
        "raw_len": len(gen_ids),
    }


def _pad_or_trim_step(toks: list[int], step_len: int) -> list[int]:
    if len(toks) >= step_len:
        return toks[:step_len]
    return toks + [PAD_ID] * (step_len - len(toks))


@torch.no_grad()
def generate_cot_candidates_batched(
    cot_model: CausalTransformerBackbone,
    q_ids: torch.LongTensor,
    *,
    num_candidates: int = 4,
    max_new_tokens: int = 60,
    temperature: float = 0.7,
    eos_id: int = EOS_ID,
    generator: torch.Generator | None = None,
) -> list[dict[str, Any]]:
    """Sample `K = num_candidates` CoT trajectories in ONE batched autoregressive decode loop."""
    cot_model.eval()
    assert q_ids.shape[0] == 1
    K = int(num_candidates)
    device = q_ids.device

    cur = q_ids.expand(K, -1).clone()  # [K, L_q]
    finished = torch.zeros((K,), dtype=torch.bool, device=device)
    sum_logp = torch.zeros((K,), dtype=torch.float32, device=device)
    tok_counts = torch.zeros((K,), dtype=torch.long, device=device)
    gen_rows: list[list[int]] = [[] for _ in range(K)]

    temp = max(1e-4, float(temperature))
    for _ in range(int(max_new_tokens)):
        lg = cot_model.forward_tokens(cur[:, -cot_model.cfg.max_seq_len :])[:, -1, :].float()  # [K, V]
        log_probs = F.log_softmax(lg, dim=-1)
        probs = F.softmax(lg / temp, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=generator)  # [K, 1]
        picked_lp = log_probs.gather(-1, nxt).squeeze(-1)  # [K]

        active = ~finished
        sum_logp = sum_logp + torch.where(active, picked_lp, torch.zeros_like(picked_lp))
        tok_counts = tok_counts + active.long()

        nxt_flat = nxt.squeeze(-1).tolist()
        for k in range(K):
            if not bool(finished[k].item()):
                gen_rows[k].append(int(nxt_flat[k]))

        cur = torch.cat([cur, nxt], dim=-1)
        finished = finished | (nxt.squeeze(-1) == eos_id)
        if bool(finished.all().item()):
            break

    candidates: list[dict[str, Any]] = []
    for k in range(K):
        parsed = parse_cot_generation(gen_rows[k])
        cnt = max(1, int(tok_counts[k].item()))
        s_lp = float(sum_logp[k].item())
        candidates.append({
            "gen_ids": gen_rows[k],
            "steps": parsed["steps"],
            "pred_answer": parsed["pred_answer"],
            "has_ans_sep": parsed["has_ans_sep"],
            "sum_logprob": round(s_lp, 4),
            "mean_logprob": round(s_lp / cnt, 4),
            "num_tokens": cnt,
        })
    return candidates


# ---------------------------------------------------------------------------
# Training & Evaluation Routines for Arms 2, 3, and 4 (+ Controls)
# ---------------------------------------------------------------------------
def train_step_jepa_v1_teacher_forced(
    cfg: StepJEPAConfig,
    device: torch.device,
    *,
    train_depths: tuple[int, ...],
    train_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    mod_p: int,
) -> tuple[StepJEPAModel, dict[str, Any]]:
    """Arm 2: Reproduces StepJEPA-V1 exposure-bias baseline (`l_ans` on teacher-forced `z_all`, 1-step JEPA)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = StepJEPAModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    last_stats: dict[str, Any] = {}
    for st in range(train_steps):
        d = rng.choice(train_depths)
        batch = sample_multihop_batch(rng, batch_size, d, device, mod_p=mod_p)
        opt.zero_grad(set_to_none=True)
        out = model.forward_train_batch(batch["q_ids"], batch["step_ids"], batch["ans_ids"], rollout_prob=0.0)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st == train_steps - 1:
            last_stats = {
                "loss": round(float(out["loss"].detach().item()), 4),
                "l_jepa": round(float(out["l_jepa"].item()), 4),
                "l_sigreg": round(float(out["l_sigreg"].item()), 4),
                "l_halt": round(float(out["l_halt"].item()), 4),
                "l_ans": round(float(out["l_ans"].item()), 4),
                "z_stats": out["z_stats"],
            }
    return model, {
        "params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.perf_counter() - t0, 2),
        "rollout_prob": 0.0,
        **last_stats,
    }


def train_step_jepa_v2(
    cfg: StepJEPAConfig,
    device: torch.device,
    *,
    train_depths: tuple[int, ...],
    train_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    mod_p: int,
) -> tuple[StepJEPAV2Model, dict[str, Any]]:
    """Arm 3: Trains StepJEPA-V2 with rollout-conditioned multi-step autonomous unroll,
    dual SIGReg (`z_all` + `z_hat_rollout`), rollout-trained answer/halting heads, and Latent Value Critic.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = StepJEPAV2Model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, train_steps), eta_min=lr * 0.1)
    t0 = time.perf_counter()
    last_stats: dict[str, Any] = {}
    warmup_end = max(1, int(0.20 * train_steps))

    for st in range(train_steps):
        d = rng.choice(train_depths)
        batch = sample_multihop_batch(rng, batch_size, d, device, mod_p=mod_p)
        # Brief scheduled mixing warmup (0.5 -> 1.0 over first 20% steps), then 100% pure autonomous unroll!
        auto_prob = min(1.0, 0.5 + 0.5 * (st / warmup_end)) if st < warmup_end else 1.0

        opt.zero_grad(set_to_none=True)
        out = model.forward_train_batch(batch["q_ids"], batch["step_ids"], batch["ans_ids"], auto_prob=auto_prob)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if st == train_steps - 1:
            last_stats = {
                "loss": round(float(out["loss"].detach().item()), 4),
                "l_jepa": round(float(out["l_jepa"].item()), 4),
                "l_jepa_1step": round(float(out["l_jepa_1step"].item()), 4),
                "l_sigreg": round(float(out["l_sigreg"].item()), 4),
                "l_halt": round(float(out["l_halt"].item()), 4),
                "l_ans": round(float(out["l_ans"].item()), 4),
                "l_dec": round(float(out["l_dec"].item()), 4),
                "l_value": round(float(out["l_value"].item()), 4),
                "critic_acc": out["critic_acc"],
                "z_all_stats": out["z_all_stats"],
                "z_rollout_stats": out["z_rollout_stats"],
            }
    return model, {
        "params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.perf_counter() - t0, 2),
        "final_auto_prob": 1.0,
        **last_stats,
    }


@torch.no_grad()
def eval_step_jepa_v2(
    model: StepJEPAV2Model,
    device: torch.device,
    *,
    depths: tuple[int, ...],
    n_per_depth: int,
    seed: int,
    mod_p: int,
) -> dict[str, Any]:
    """Evaluate standalone StepJEPA-V2 autonomous adaptive rollout on ID and OOD depths."""
    model.eval()
    rng = random.Random(seed)
    by_depth: dict[str, Any] = {}
    for d in depths:
        ok = 0
        fwd_tot = 0
        steps_tot = 0
        val_tot = 0.0
        for _ in range(n_per_depth):
            b = sample_multihop_batch(rng, 1, d, device, mod_p=mod_p)
            tgt = int(b["ans_ids"][0, 0].item())
            res = model.infer_adaptive(
                b["q_ids"], max_latent_steps=max(14, d + 4), halt_threshold=0.5, max_ans_tokens=3, eos_id=EOS_ID
            )
            pred = res["answer_ids"][0] if res["answer_ids"] else -1
            ok += int(pred == tgt)
            fwd_tot += int(res["forward_passes"])
            steps_tot += int(res["latent_steps"])
            val_tot += sum(res["v_scores"]) / max(1, len(res["v_scores"]))
        by_depth[str(d)] = {
            "acc": round(ok / max(1, n_per_depth), 4),
            "ok": f"{ok}/{n_per_depth}",
            "avg_latent_steps": round(steps_tot / max(1, n_per_depth), 2),
            "avg_fwd_passes": round(fwd_tot / max(1, n_per_depth), 2),
            "avg_rollout_value": round(val_tot / max(1, n_per_depth), 4),
        }
    return by_depth


@torch.no_grad()
def eval_hybrid_copilot_and_controls(
    cot_model: CausalTransformerBackbone,
    jepa_v2_model: StepJEPAV2Model,
    device: torch.device,
    *,
    depths: tuple[int, ...],
    n_per_depth: int,
    seed: int,
    mod_p: int,
    num_candidates: int = 4,
    temperature: float = 0.7,
) -> dict[str, dict[str, Any]]:
    """Arm 4 + Multi-Sample Controls on the EXACT SAME `K`-candidate CoT pool (`T=0.7`):
      - `cot_random_of_4`: selects candidate 0 (random sample from K=4 pool)
      - `cot_logprob_of_4`: selects candidate with highest mean token log-probability
      - `hybrid_copilot`: selects candidate with highest StepJEPA-V2 World-Model score
      - `cot_oracle_pass_at_4`: upper bound (whether ANY of the K=4 candidates is correct)
    """
    cot_model.eval()
    jepa_v2_model.eval()
    rng = random.Random(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 4242)

    res_random: dict[str, Any] = {}
    res_logprob: dict[str, Any] = {}
    res_copilot: dict[str, Any] = {}
    res_oracle: dict[str, Any] = {}

    for d in depths:
        ok_rand = 0
        ok_lp = 0
        ok_cop = 0
        ok_orc = 0
        fwd_cand_tot = 0
        wm_surprise_win = 0.0
        wm_val_win = 0.0
        max_new = d * 5 + 4

        for _ in range(n_per_depth):
            b = sample_multihop_batch(rng, 1, d, device, mod_p=mod_p)
            q_ids = b["q_ids"]
            tgt = int(b["ans_ids"][0, 0].item())

            cands = generate_cot_candidates_batched(
                cot_model,
                q_ids,
                num_candidates=num_candidates,
                max_new_tokens=max_new,
                temperature=temperature,
                eos_id=EOS_ID,
                generator=gen,
            )
            # Batched K-candidate generation runs max_k(num_tokens) batched forward passes
            fwd_cand_tot += max(c["num_tokens"] for c in cands)

            # Control 1: Random-of-K (index 0 from i.i.d. temperature samples)
            ok_rand += int(cands[0]["pred_answer"] == tgt)

            # Control 2: Logprob-of-K (highest mean LM log-probability)
            lp_idx = max(range(len(cands)), key=lambda i: cands[i]["mean_logprob"])
            ok_lp += int(cands[lp_idx]["pred_answer"] == tgt)

            # Arm 4: World-Model Co-Pilot (StepJEPA-V2 JEPA surprise + Latent Value + Lookahead Answer Agreement)
            wm_out = jepa_v2_model.score_cot_candidates(
                q_ids, cands, max_latent_steps=max(14, d + 4)
            )
            cop_idx = int(wm_out["best_idx"])
            ok_cop += int(cands[cop_idx]["pred_answer"] == tgt)
            win_info = wm_out["candidate_scores"][cop_idx]
            wm_surprise_win += float(win_info["jepa_surprise"])
            wm_val_win += float(math.exp(max(-20.0, float(win_info["v_log_mean"]))))

            # Diagnostic Upper Bound: Oracle Pass@K
            ok_orc += int(any(c["pred_answer"] == tgt for c in cands))

        avg_fwd = round(fwd_cand_tot / max(1, n_per_depth), 2)
        res_random[str(d)] = {
            "acc": round(ok_rand / max(1, n_per_depth), 4),
            "ok": f"{ok_rand}/{n_per_depth}",
            "avg_fwd_passes": avg_fwd,
        }
        res_logprob[str(d)] = {
            "acc": round(ok_lp / max(1, n_per_depth), 4),
            "ok": f"{ok_lp}/{n_per_depth}",
            "avg_fwd_passes": avg_fwd,
        }
        res_copilot[str(d)] = {
            "acc": round(ok_cop / max(1, n_per_depth), 4),
            "ok": f"{ok_cop}/{n_per_depth}",
            "avg_fwd_passes": round(avg_fwd + d + 2, 2),
            "avg_win_jepa_surprise": round(wm_surprise_win / max(1, n_per_depth), 4),
            "avg_win_latent_value": round(wm_val_win / max(1, n_per_depth), 4),
        }
        res_oracle[str(d)] = {
            "acc": round(ok_orc / max(1, n_per_depth), 4),
            "ok": f"{ok_orc}/{n_per_depth}",
            "avg_fwd_passes": avg_fwd,
        }

    return {
        "cot_random_of_4": res_random,
        "cot_logprob_of_4": res_logprob,
        "hybrid_copilot": res_copilot,
        "cot_oracle_pass_at_4": res_oracle,
    }


def _summarize_depths(
    ev: dict[str, Any], train_depths: tuple[int, ...], ood_depths: list[int]
) -> dict[str, Any]:
    id_accs = [ev[str(d)]["acc"] for d in train_depths]
    ood_accs = [ev[str(d)]["acc"] for d in ood_depths]
    id_fwd = [ev[str(d)]["avg_fwd_passes"] for d in train_depths]
    ood_fwd = [ev[str(d)]["avg_fwd_passes"] for d in ood_depths]
    return {
        "id_mean_acc": round(sum(id_accs) / max(1, len(id_accs)), 4),
        "ood_mean_acc": round(sum(ood_accs) / max(1, len(ood_accs)), 4),
        "id_avg_fwd_passes": round(sum(id_fwd) / max(1, len(id_fwd)), 2),
        "ood_avg_fwd_passes": round(sum(ood_fwd) / max(1, len(ood_fwd)), 2),
    }


def _save_checkpoint(out_path: str, payload: dict[str, Any]) -> None:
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


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Track 1: StepJEPA-V2 Rollout-Conditioned Fix & World-Model Co-Pilot Benchmark"
    )
    ap.add_argument("--mod-p", type=int, default=5, help="Modular arithmetic base P (default 5; also supports 19)")
    ap.add_argument("--steps", type=int, default=1800, help="Training steps per arm (default 1800)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--num-candidates", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", default="results/world_model/step_jepa_v2_copilot.json")
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast ~5-10s CPU end-to-end verification run")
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
        train_depths = (2, 3)
        eval_depths = (2, 3, 4, 5)
    else:
        hidden = args.hidden
        layers = args.layers
        heads = args.heads
        train_steps = args.steps
        batch_size = args.batch_size
        n_eval = args.n_eval
        train_depths = (2, 3, 4, 5)
        eval_depths = (2, 3, 4, 5, 6, 7, 8, 9, 10)

    id_set = set(train_depths)
    ood_depths = [d for d in eval_depths if d not in id_set]

    base_cfg = StepJEPAConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=hidden,
        num_layers=layers,
        num_heads=heads,
        block_size=2,
        sigreg_weight=0.20,
        jepa_weight=1.0,
        halt_weight=0.50,
        decode_weight=0.25,
        sigreg_slices=64,
    )

    payload: dict[str, Any] = {
        "benchmark": "StepJEPA-V2 Rollout-Conditioned Dynamics & World-Model Co-Pilot",
        "tiny_smoke": bool(args.tiny_smoke),
        "device": str(device),
        "mod_p": int(args.mod_p),
        "steps": int(train_steps),
        "num_candidates": int(args.num_candidates),
        "temperature": float(args.temperature),
        "train_depths": list(train_depths),
        "ood_depths": ood_depths,
        "config": base_cfg.to_dict(),
        "completed_arms": [],
        "arms": {},
        "controls": {},
    }

    print(
        f"[StepJEPA-V2 Co-Pilot] Device={device} | MOD_P={args.mod_p} | "
        f"train={train_depths} -> OOD={tuple(ood_depths)} | steps={train_steps} | K={args.num_candidates}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 1: Explicit CoT (K=1 greedy)
    # ------------------------------------------------------------------
    cot_m, cot_tr = _train_explicit_cot(
        base_cfg,
        device,
        train_depths=train_depths,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=args.lr,
        seed=args.seed,
        mod_p=args.mod_p,
    )
    cot_ev = _eval_explicit_cot(
        cot_m, device, depths=eval_depths, n_per_depth=n_eval, seed=999, mod_p=args.mod_p
    )
    payload["arms"]["explicit_cot_k1"] = {
        "train": cot_tr,
        "summary": _summarize_depths(cot_ev, train_depths, ood_depths),
        "by_depth": cot_ev,
    }
    payload["completed_arms"].append("explicit_cot_k1")
    payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _save_checkpoint(args.out, payload)
    print(f"[Arm 1: Explicit CoT K=1 ] summary={json.dumps(payload['arms']['explicit_cot_k1']['summary'])}", flush=True)

    # ------------------------------------------------------------------
    # Arm 2: StepJEPA-V1 (Teacher-Forced Exposure-Bias Baseline)
    # ------------------------------------------------------------------
    v1_m, v1_tr = train_step_jepa_v1_teacher_forced(
        base_cfg,
        device,
        train_depths=train_depths,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=args.lr,
        seed=args.seed,
        mod_p=args.mod_p,
    )
    v1_ev = _eval_step_jepa(
        v1_m, device, depths=eval_depths, n_per_depth=n_eval, seed=999, mod_p=args.mod_p
    )
    payload["arms"]["stepjepa_v1_teacher_forced"] = {
        "train": v1_tr,
        "summary": _summarize_depths(v1_ev, train_depths, ood_depths),
        "by_depth": v1_ev,
    }
    payload["completed_arms"].append("stepjepa_v1_teacher_forced")
    payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _save_checkpoint(args.out, payload)
    print(
        f"[Arm 2: StepJEPA-V1 (TF) ] summary={json.dumps(payload['arms']['stepjepa_v1_teacher_forced']['summary'])} "
        f"| l_ans={v1_tr.get('l_ans')} | l_jepa={v1_tr.get('l_jepa')}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 3: StepJEPA-V2 (Rollout-Conditioned + Multi-Step Autonomous Unroll + SIGReg + Critic)
    # ------------------------------------------------------------------
    v2_m, v2_tr = train_step_jepa_v2(
        base_cfg,
        device,
        train_depths=train_depths,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=args.lr,
        seed=args.seed,
        mod_p=args.mod_p,
    )
    v2_ev = eval_step_jepa_v2(
        v2_m, device, depths=eval_depths, n_per_depth=n_eval, seed=999, mod_p=args.mod_p
    )
    payload["arms"]["stepjepa_v2_rollout_conditioned"] = {
        "train": v2_tr,
        "summary": _summarize_depths(v2_ev, train_depths, ood_depths),
        "by_depth": v2_ev,
    }
    payload["completed_arms"].append("stepjepa_v2_rollout_conditioned")
    payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _save_checkpoint(args.out, payload)
    print(
        f"[Arm 3: StepJEPA-V2 (RC) ] summary={json.dumps(payload['arms']['stepjepa_v2_rollout_conditioned']['summary'])} "
        f"| l_ans={v2_tr.get('l_ans')} | l_jepa={v2_tr.get('l_jepa')} | critic_acc={v2_tr.get('critic_acc')}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 4: Hybrid Co-Pilot (Explicit CoT + StepJEPA-V2 World-Model Lookahead) + Controls
    # ------------------------------------------------------------------
    t_cop = time.perf_counter()
    cop_pack = eval_hybrid_copilot_and_controls(
        cot_m,
        v2_m,
        device,
        depths=eval_depths,
        n_per_depth=n_eval,
        seed=999,
        mod_p=args.mod_p,
        num_candidates=args.num_candidates,
        temperature=args.temperature,
    )
    cop_eval_s = round(time.perf_counter() - t_cop, 2)

    payload["arms"]["hybrid_copilot"] = {
        "eval_s": cop_eval_s,
        "summary": _summarize_depths(cop_pack["hybrid_copilot"], train_depths, ood_depths),
        "by_depth": cop_pack["hybrid_copilot"],
    }
    for ctrl_name in ("cot_random_of_4", "cot_logprob_of_4", "cot_oracle_pass_at_4"):
        payload["controls"][ctrl_name] = {
            "summary": _summarize_depths(cop_pack[ctrl_name], train_depths, ood_depths),
            "by_depth": cop_pack[ctrl_name],
        }

    # Explicit head-to-head deltas for clear scientific verification
    cot_k1_ood = payload["arms"]["explicit_cot_k1"]["summary"]["ood_mean_acc"]
    lp4_ood = payload["controls"]["cot_logprob_of_4"]["summary"]["ood_mean_acc"]
    cop_ood = payload["arms"]["hybrid_copilot"]["summary"]["ood_mean_acc"]
    v1_id = payload["arms"]["stepjepa_v1_teacher_forced"]["summary"]["id_mean_acc"]
    v2_id = payload["arms"]["stepjepa_v2_rollout_conditioned"]["summary"]["id_mean_acc"]
    payload["deltas"] = {
        "v2_minus_v1_id_acc": round(v2_id - v1_id, 4),
        "copilot_minus_cot_k1_ood_acc": round(cop_ood - cot_k1_ood, 4),
        "copilot_minus_logprob4_ood_acc": round(cop_ood - lp4_ood, 4),
    }

    payload["completed_arms"].append("hybrid_copilot")
    payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _save_checkpoint(args.out, payload)

    print(f"[Arm 4: Hybrid Co-Pilot  ] summary={json.dumps(payload['arms']['hybrid_copilot']['summary'])}", flush=True)
    print(f"[Ctrl : CoT Random-of-4  ] summary={json.dumps(payload['controls']['cot_random_of_4']['summary'])}", flush=True)
    print(f"[Ctrl : CoT Logprob-of-4 ] summary={json.dumps(payload['controls']['cot_logprob_of_4']['summary'])}", flush=True)
    print(f"[Bound: CoT Oracle@4     ] summary={json.dumps(payload['controls']['cot_oracle_pass_at_4']['summary'])}", flush=True)
    print(f"[Deltas                  ] {json.dumps(payload['deltas'])}", flush=True)
    print(f"[StepJEPA-V2 Co-Pilot] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
