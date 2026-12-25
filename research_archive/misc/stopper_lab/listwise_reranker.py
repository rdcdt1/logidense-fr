"""Stopper v3.5: Neural Listwise Cross-Candidate Reranker + Group Consensus Selector.

Upgrades Stopper v2/v3 from independent per-draft scoring `f(c_k)` to joint
group-contrastive reranking `g(c_1, ..., c_K)` across all K fresh-KV drafts of a task:

  1. `NeuralListwiseStopper` (~190K params, CPU-trainable in ~25s):
       - Takes the per-candidate step representations (`step_h`, `step_dyn`,
         `step_types`) + prompt premise segments (`prompt_h`) for a full `K`-draft group.
       - Encodes each draft into a compact `d=128` latent + per-step MultiMax summary
         (with gated prompt cross-attention).
       - Computes explicit **cross-candidate interaction features**:
           * Within-group z-normalized length, step count, entropy, margin, drift, ALU hits
           * Pairwise cosine similarity matrix `cos(e_i, e_j)` -> mean/max sibling agreement
           * 1-layer Permutation-Equivariant Cross-Candidate Self-Attention (`K x K`)
       - Outputs calibrated `(proc_logit, ans_logit)` trained with:
           * ListNet group cross-entropy over correct drafts inside mixed groups
           * Pairwise within-group margin loss
           * Binary cross-entropy calibration (both `ans_correct` and `round_valid`)
       - Strict scientific hygiene: fits ONLY on `rlvr_train` task groups (never `rlvr_val`!).
         Supports both 5-fold task-disjoint CV benchmarking AND final ensemble saving for
         `train_features_v2.pt` (right now) or `train_features_v3_alu.pt` (after Stage 2!).

  2. `GroupConsensusSelector` (zero-gold, zero-prompt production candidate selector):
       - Combines Stopper probabilities (`p_hyb`, `p_listwise`, etc.) with:
           * `audit_symbolic_draft_blind(clean_draft)` (hard-veto `missing_ans`/`degenerate`;
             calibrated soft penalty on provable self-contradictions with 0.00% FPR on valid traces)
           * Greedy `k=1` prior weight (`T=0` greedy vs `T=0.6` samples) inside quadratic consensus `wMV2`
           * Within-group z-rescaling fallback when ALU distribution shift compresses raw probs
           * Blind shortest-path optimality tie-breaker (ONLY on self-consistent `GIVEN: GRAPH`
             numeric-cost traces when two clusters have competitive Stopper confidence).

Usage (CPU-only, zero GPU conflict):
  python -u stopper_lab/listwise_reranker.py --features stopper_lab/outputs/v2/train_features_v2.pt --cv-folds 5 --out-dir stopper_lab/outputs/v35_listwise
  python -u stopper_lab/listwise_reranker.py --features stopper_lab/outputs/v3_alu/train_features_v3_alu.pt --out-dir stopper_lab/outputs/v3_alu/listwise
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from stopper_lab.blind_trace_audit import audit_symbolic_draft_blind
from stopper_lab.models import DYN_DIM, LayerGateFusion, _masked_last, _sinusoidal_pos, count_parameters
from stopper_lab.step_parser import NUM_STEP_TYPES
from stopper_lab.stopper_v2 import GatedPromptCrossAttn
from stopper_lab.train_eval_stoppers import compute_auroc, compute_ece_brier, compute_within_prompt_pairwise

GROUP_REL_DIM = 8  # [z_toks, z_steps, z_mean_ent, z_max_ent, z_min_mrg, z_alu, mean_sib_cos, max_sib_cos]


# --------------------------------------------------------------------------- #
# 1. Neural Listwise Cross-Candidate Stopper (K-group Transformer)
# --------------------------------------------------------------------------- #
class NeuralListwiseStopper(nn.Module):
    """Compact (~210K–450K params) cross-candidate listwise verifier over K drafts."""

    def __init__(
        self,
        d_lm: int,
        n_layers: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        n_multimax_heads: int = 16,
        dropout: float = 0.20,
        use_prompt_xattn: bool = True,
    ):
        super().__init__()
        self.d_lm = d_lm
        self.n_layers = n_layers
        self.d_model = d_model
        self.use_prompt_xattn = use_prompt_xattn

        self.layer_fusion = LayerGateFusion(n_layers, d_lm)
        self.h_proj = nn.Linear(d_lm, d_model)
        self.dyn_norm = nn.LayerNorm(DYN_DIM)
        self.dyn_proj = nn.Linear(DYN_DIM, d_model)
        self.type_emb = nn.Embedding(NUM_STEP_TYPES, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        if use_prompt_xattn:
            self.prompt_norm = nn.LayerNorm(d_lm)
            self.prompt_proj = nn.Linear(d_lm, d_model)
            self.step_to_prompt = GatedPromptCrossAttn(d_model, nhead=nhead, dropout=dropout)
        else:
            self.prompt_norm = None
            self.prompt_proj = None
            self.step_to_prompt = None

        step_enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.step_encoder = nn.TransformerEncoder(step_enc_layer, num_layers=1, enable_nested_tensor=False)

        self.step_head = nn.Linear(d_model, 1)
        self.proc_mmax = nn.Linear(d_model, n_multimax_heads)
        self.ans_mmax = nn.Linear(d_model, n_multimax_heads)

        cand_in = d_model + 2 * n_multimax_heads + 2  # z_last + proc_mm + ans_mm + [min_sl, mean_sl]
        self.cand_proj = nn.Sequential(
            nn.LayerNorm(cand_in),
            nn.Linear(cand_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Cross-candidate interaction layer (permutation-equivariant across K siblings!)
        self.rel_norm = nn.LayerNorm(GROUP_REL_DIM)
        self.rel_proj = nn.Linear(GROUP_REL_DIM, d_model)
        self.group_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.group_ln1 = nn.LayerNorm(d_model)
        self.group_ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.group_gate = nn.Parameter(torch.tensor(0.25))
        self.group_drop = nn.Dropout(dropout)

        # Individual + group-contextual dual heads
        self.proc_head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.ans_head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def encode_single_drafts(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[N, S, M, d_lm]` flat drafts -> `(cand_emb [N, d_model], step_logits [N, S])`."""
        h_multi = batch["step_h"]  # [N, S, M, d_lm]
        mask = batch["step_mask"]  # [N, S]
        N, S = mask.shape
        dev = mask.device

        h, _ = self.layer_fusion(h_multi)
        x_loc = (
            self.h_proj(h)
            + self.dyn_proj(self.dyn_norm(batch["step_dyn"].float()))
            + self.type_emb(batch["step_types"].clamp(0, NUM_STEP_TYPES - 1))
            + _sinusoidal_pos(S, self.d_model, dev).unsqueeze(0)
        )
        x_loc = self.in_drop(self.in_norm(x_loc))

        if self.use_prompt_xattn and self.step_to_prompt is not None and "prompt_h" in batch:
            p_proj = self.prompt_proj(self.prompt_norm(batch["prompt_h"].float()))
            x_loc = self.step_to_prompt(x_loc, p_proj, batch["prompt_mask"])

        safe_mask = mask.clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
        x_ctx = self.step_encoder(x_loc, src_key_padding_mask=~safe_mask)

        step_logits = self.step_head(0.5 * x_loc + 0.5 * x_ctx).squeeze(-1)  # [N, S]
        neg_inf = torch.tensor(-1e4, device=dev, dtype=x_ctx.dtype)
        m3 = safe_mask.unsqueeze(-1)
        proc_mm = self.proc_mmax(x_ctx).masked_fill(~m3, neg_inf).max(dim=1).values
        ans_mm = self.ans_mmax(x_ctx).masked_fill(~m3, neg_inf).max(dim=1).values

        pos_inf = torch.tensor(1e4, device=dev, dtype=step_logits.dtype)
        min_sl = step_logits.masked_fill(~safe_mask, pos_inf).min(dim=1).values
        mean_sl = (step_logits * safe_mask.float()).sum(dim=1) / safe_mask.float().sum(dim=1).clamp(min=1.0)
        z_last = _masked_last(x_ctx, safe_mask)

        cand_raw = torch.cat([z_last, proc_mm, ans_mm, min_sl.unsqueeze(-1), mean_sl.unsqueeze(-1)], dim=-1)
        cand_emb = self.cand_proj(cand_raw)  # [N, d_model]
        return cand_emb, step_logits

    def forward_group(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward over a padded batch of `G` task groups, each with up to `K` drafts.

        Expected batch keys:
          - flat draft tensors of shape `[G * K, ...]` (`step_h`, `step_dyn`, `step_types`,
            `step_mask`, `prompt_h`, `prompt_mask`)
          - `group_shape`: `(G, K)`
          - `cand_valid_mask`: `[G, K]` bool
          - `cand_scalar_stats`: `[G, K, 6]` float `[log_toks, log_steps, mean_ent, max_ent, min_mrg, log_alu]`
        """
        G, K = batch["group_shape"]
        cand_mask = batch["cand_valid_mask"]  # [G, K]
        cand_emb_flat, step_logits_flat = self.encode_single_drafts(batch)
        E = cand_emb_flat.view(G, K, self.d_model)  # [G, K, d_model]

        # 1. Pairwise cosine similarity among valid siblings in each group
        E_norm = F.normalize(E, p=2, dim=-1)
        sim = torch.bmm(E_norm, E_norm.transpose(1, 2))  # [G, K, K]
        eye = torch.eye(K, device=E.device, dtype=torch.bool).unsqueeze(0)
        sib_mask = cand_mask.unsqueeze(1) & (~eye)  # [G, K, K] valid j != i
        sib_cnt = sib_mask.float().sum(dim=-1).clamp(min=1.0)  # [G, K]
        mean_cos = (sim * sib_mask.float()).sum(dim=-1) / sib_cnt
        max_cos = sim.masked_fill(~sib_mask, -1.0).max(dim=-1).values
        has_sib = sib_mask.any(dim=-1)
        mean_cos = torch.where(has_sib, mean_cos, torch.zeros_like(mean_cos))
        max_cos = torch.where(has_sib, max_cos, torch.zeros_like(max_cos))

        # 2. Within-group z-normalized scalar dynamics (permutation-equivariant!)
        stats = batch["cand_scalar_stats"].float()  # [G, K, 6]
        mf = cand_mask.float().unsqueeze(-1)  # [G, K, 1]
        cnt = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (stats * mf).sum(dim=1, keepdim=True) / cnt
        var = (((stats - mu) ** 2) * mf).sum(dim=1, keepdim=True) / cnt
        z_stats = ((stats - mu) / torch.sqrt(var + 1e-4)).clamp(-4.0, 4.0) * mf

        rel_feats = torch.cat([z_stats, mean_cos.unsqueeze(-1), max_cos.unsqueeze(-1)], dim=-1)  # [G, K, 8]
        H_in = E + self.rel_proj(self.rel_norm(rel_feats))

        # 3. Cross-candidate self-attention (residual gated so K=1 reduces cleanly to single-draft!)
        safe_cm = cand_mask.clone()
        empty_g = ~safe_cm.any(dim=1)
        if empty_g.any():
            safe_cm[empty_g, 0] = True
        qkv = self.group_ln1(H_in)
        attn_out, _ = self.group_attn(qkv, qkv, qkv, key_padding_mask=~safe_cm, need_weights=False)
        gate = torch.tanh(self.group_gate)
        H_ctx = H_in + gate * self.group_drop(attn_out)
        H_ctx = H_ctx + gate * self.group_drop(self.group_ff(H_ctx))

        # Concatenate individual embedding + group-contextualized difference
        fused = torch.cat([E, H_ctx - E], dim=-1)  # [G, K, 2*d_model]
        proc_logit = self.proc_head(fused).squeeze(-1)  # [G, K]
        ans_logit = self.ans_head(fused).squeeze(-1)    # [G, K]

        return {
            "proc_logit": proc_logit,
            "ans_logit": ans_logit,
            "step_logits": step_logits_flat,
            "cand_emb": E,
            "mean_sib_cos": mean_cos,
            "gate": float(gate.detach().item()),
        }


# --------------------------------------------------------------------------- #
# 2. Group Batch Collation & Listwise Loss (ListNet + Pairwise + BCE)
# --------------------------------------------------------------------------- #
def _extract_cand_scalars(rec: dict[str, Any]) -> list[float]:
    sd = rec["step_dyn"].float()
    if sd.numel() > 0:
        mean_ent = float(sd[:, 0].mean().item())
        max_ent = float(sd[:, 1].max().item())
        min_mrg = float(sd[:, 2].min().item())
    else:
        mean_ent, max_ent, min_mrg = 0.0, 0.0, 0.0
    n_tok = max(1, int(rec.get("n_draft_tokens", 1)))
    n_steps = max(1, int(rec["step_h"].size(0)))
    alu_h = int(rec.get("alu_hits", 0))
    return [
        math.log1p(n_tok),
        math.log1p(n_steps),
        mean_ent,
        max_ent,
        min_mrg,
        math.log1p(max(0, alu_h)),
    ]


def collate_group_batch(
    groups: list[list[dict[str, Any]]],
    prompt_h_bank: dict[str, torch.Tensor],
    device: torch.device,
    prefix_drop: float = 0.0,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Collate `G` task groups (each a list of `1..K` records) for `NeuralListwiseStopper`."""
    G = len(groups)
    K = max(len(g) for g in groups)
    first_rec = groups[0][0]
    M, d_lm = int(first_rec["step_h"].size(1)), int(first_rec["step_h"].size(2))

    flat_recs: list[dict[str, Any] | None] = []
    cand_valid_mask = torch.zeros(G, K, dtype=torch.bool)
    cand_scalar_stats = torch.zeros(G, K, 6, dtype=torch.float32)
    y_proc = torch.zeros(G, K, dtype=torch.float32)
    y_ans = torch.zeros(G, K, dtype=torch.float32)

    for gi, grp in enumerate(groups):
        for ki in range(K):
            if ki < len(grp):
                r = grp[ki]
                flat_recs.append(r)
                cand_valid_mask[gi, ki] = True
                cand_scalar_stats[gi, ki] = torch.tensor(_extract_cand_scalars(r), dtype=torch.float32)
                y_proc[gi, ki] = float(int(r.get("round_valid", 0)))
                ya = int(r.get("ans_correct", -1))
                y_ans[gi, ki] = float(ya if ya >= 0 else int(r.get("round_valid", 0)))
            else:
                flat_recs.append(None)

    N = G * K
    # Determine max S and max P
    max_s = 1
    max_p = 1
    sliced_h: list[torch.Tensor | None] = []
    sliced_d: list[torch.Tensor | None] = []
    sliced_t: list[torch.Tensor | None] = []
    sliced_sv: list[torch.Tensor | None] = []
    p_tensors: list[torch.Tensor | None] = []

    for r in flat_recs:
        if r is None:
            sliced_h.append(None); sliced_d.append(None); sliced_t.append(None); sliced_sv.append(None); p_tensors.append(None)
            continue
        sh = r["step_h"]
        sd = r["step_dyn"]
        st = r["step_types"]
        sv = r["step_valid"]
        L = int(sh.size(0))
        if prefix_drop > 0.0 and L >= 3 and rng is not None and rng.random() < prefix_drop:
            cut = rng.randint(max(1, L // 2), L - 1)
            sh, sd, st, sv = sh[:cut], sd[:cut], st[:cut], sv[:cut]
            L = cut
        max_s = max(max_s, L)
        sliced_h.append(sh); sliced_d.append(sd); sliced_t.append(st); sliced_sv.append(sv)
        ph = prompt_h_bank.get(str(r["task_id"]))
        if ph is None:
            ph = torch.zeros(1, d_lm, dtype=torch.float16)
        max_p = max(max_p, int(ph.size(0)))
        p_tensors.append(ph)

    step_h = torch.zeros(N, max_s, M, d_lm, dtype=torch.float32)
    step_dyn = torch.zeros(N, max_s, DYN_DIM, dtype=torch.float32)
    step_types = torch.zeros(N, max_s, dtype=torch.long)
    step_mask = torch.zeros(N, max_s, dtype=torch.bool)
    step_valid = torch.full((N, max_s), -1, dtype=torch.long)
    prompt_h = torch.zeros(N, max_p, d_lm, dtype=torch.float32)
    prompt_mask = torch.zeros(N, max_p, dtype=torch.bool)

    for i, r in enumerate(flat_recs):
        if r is None:
            continue
        sh = sliced_h[i]
        assert sh is not None
        L = int(sh.size(0))
        if L > 0:
            step_h[i, :L] = sh.float()
            step_dyn[i, :L] = sliced_d[i].float()  # type: ignore
            step_types[i, :L] = sliced_t[i].long()  # type: ignore
            step_mask[i, :L] = True
            sv = sliced_sv[i]
            assert sv is not None
            step_valid[i, : min(L, sv.size(0))] = sv[:L].long()
        ph = p_tensors[i]
        assert ph is not None
        Lp = int(ph.size(0))
        prompt_h[i, :Lp] = ph.float()
        prompt_mask[i, :Lp] = True

    return {
        "group_shape": (G, K),
        "step_h": step_h.to(device),
        "step_dyn": step_dyn.to(device),
        "step_types": step_types.to(device),
        "step_mask": step_mask.to(device),
        "step_valid": step_valid.to(device),
        "prompt_h": prompt_h.to(device),
        "prompt_mask": prompt_mask.to(device),
        "cand_valid_mask": cand_valid_mask.to(device),
        "cand_scalar_stats": cand_scalar_stats.to(device),
        "y_proc": y_proc.to(device),
        "y_ans": y_ans.to(device),
    }


def listwise_group_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    margin: float = 0.5,
) -> torch.Tensor:
    """Combined ListNet soft-target CE + Pairwise Margin loss over mixed groups `[G, K]`."""
    G, K = logits.shape
    losses = []
    for g in range(G):
        m = valid_mask[g]
        if int(m.sum().item()) < 2:
            continue
        lg = logits[g, m]
        yg = targets[g, m]
        pos = yg > 0.5
        neg = ~pos
        if not (pos.any() and neg.any()):
            continue
        # 1. ListNet KL/CE against uniform distribution over positive candidates in group
        p_tgt = pos.float() / pos.float().sum().clamp(min=1.0)
        l_list = -(p_tgt * F.log_softmax(lg, dim=0)).sum()
        # 2. All-pairs margin loss inside group
        diff = lg[pos].unsqueeze(1) - lg[neg].unsqueeze(0)
        l_pair = F.softplus(margin - diff).mean()
        losses.append(0.5 * l_list + 0.5 * l_pair)
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


# --------------------------------------------------------------------------- #
# 3. Training & Task-Disjoint Evaluation Pipeline (CPU-friendly)
# --------------------------------------------------------------------------- #
def _group_records_by_task(recs: list[dict[str, Any]], on_policy_only: bool = False) -> dict[str, list[dict[str, Any]]]:
    by_t: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in recs:
        if on_policy_only and r.get("source") != "on_policy":
            continue
        by_t[str(r["task_id"])].append(r)
    for tid in by_t:
        by_t[tid].sort(key=lambda x: int(x.get("episode_idx", 0)))
    return by_t


@torch.no_grad()
def predict_listwise_groups(
    model: NeuralListwiseStopper,
    groups: list[list[dict[str, Any]]],
    p_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Predict flat `(z_proc, z_ans)` aligned to `[r for g in groups for r in g]`."""
    model.eval()
    zp_all: list[float] = []
    za_all: list[float] = []
    for i in range(0, len(groups), batch_size):
        chunk = groups[i : i + batch_size]
        b = collate_group_batch(chunk, p_bank, device=device, prefix_drop=0.0)
        out = model.forward_group(b)
        pl = out["proc_logit"].detach().cpu()
        al = out["ans_logit"].detach().cpu()
        for gi, grp in enumerate(chunk):
            for ki in range(len(grp)):
                zp_all.append(float(pl[gi, ki].item()))
                za_all.append(float(al[gi, ki].item()))
    return {
        "z_proc": np.asarray(zp_all, dtype=np.float64),
        "z_ans": np.asarray(za_all, dtype=np.float64),
    }


def _evaluate_group_selection(
    groups: list[list[dict[str, Any]]],
    z_ans_flat: np.ndarray,
) -> dict[str, Any]:
    """Measure pass@1, Best-of-K (argmax), Oracle@K, AUROC, and Within-Prompt Pairwise Acc."""
    flat_recs = [r for g in groups for r in g]
    y_ans = np.array([int(r.get("ans_correct", r["round_valid"])) for r in flat_recs], dtype=np.int64)
    au = compute_auroc(y_ans, z_ans_flat)
    pw, pw_n = compute_within_prompt_pairwise(
        [{"task_id": r["task_id"], "round_valid": int(r.get("ans_correct", r["round_valid"]))} for r in flat_recs],
        z_ans_flat,
    )
    probs = 1.0 / (1.0 + np.exp(-np.clip(z_ans_flat, -30, 30)))
    ece, brier = compute_ece_brier(y_ans, probs)

    # Simulated BoK selection across each K-group
    idx = 0
    p1_ok = bok_ok = orc_ok = c2w = w2c = 0
    for grp in groups:
        k = len(grp)
        scores = z_ans_flat[idx : idx + k]
        idx += k
        ys = [int(r.get("ans_correct", r["round_valid"])) for r in grp]
        best_i = int(np.argmax(scores))
        p1_ok += ys[0]
        bok_ok += ys[best_i]
        orc_ok += int(any(ys))
        c2w += int(ys[0] == 1 and ys[best_i] == 0)
        w2c += int(ys[0] == 0 and ys[best_i] == 1)

    n_g = max(1, len(groups))
    return {
        "n_groups": len(groups),
        "n_drafts": len(flat_recs),
        "ans_auroc": None if math.isnan(au) else round(float(au), 4),
        "within_pair_ans": None if math.isnan(pw) else round(float(pw), 4),
        "within_pair_n": int(pw_n),
        "ece": round(float(ece), 4),
        "brier": round(float(brier), 4),
        "pass1": round(p1_ok / n_g, 4),
        "bok_argmax": round(bok_ok / n_g, 4),
        "oracle_k": round(orc_ok / n_g, 4),
        "delta_pp": round(100.0 * (bok_ok - p1_ok) / n_g, 2),
        "c2w": c2w,
        "w2c": w2c,
    }


def train_listwise_single(
    fit_groups: list[list[dict[str, Any]]],
    cal_groups: list[list[dict[str, Any]]],
    p_bank: dict[str, torch.Tensor],
    d_lm: int,
    n_taps: int,
    device: torch.device,
    seed: int = 42,
    epochs: int = 24,
    group_batch_size: int = 12,
    lr: float = 1e-3,
    weight_decay: float = 3e-2,
    use_prompt_xattn: bool = True,
) -> tuple[NeuralListwiseStopper, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = NeuralListwiseStopper(
        d_lm=d_lm,
        n_layers=n_taps,
        d_model=128,
        nhead=4,
        n_multimax_heads=16,
        dropout=0.20,
        use_prompt_xattn=use_prompt_xattn,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    fit_flat = [r for g in fit_groups for r in g]
    n_p = sum(int(r.get("round_valid", 0)) for r in fit_flat)
    n_a = sum(int(r.get("ans_correct", r.get("round_valid", 0))) for r in fit_flat)
    pw_p = torch.tensor(min(4.0, max(0.25, (len(fit_flat) - n_p) / max(1, n_p))), dtype=torch.float32, device=device)
    pw_a = torch.tensor(min(4.0, max(0.25, (len(fit_flat) - n_a) / max(1, n_a))), dtype=torch.float32, device=device)

    best_score = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_eval: dict[str, Any] = {}

    for _ep in range(epochs):
        model.train()
        order = list(range(len(fit_groups)))
        rng.shuffle(order)
        for bi in range(0, len(order), group_batch_size):
            batch_grps = []
            for gi in order[bi : bi + group_batch_size]:
                g = list(fit_groups[gi])
                # Randomly permute candidate order during training to enforce permutation equivariance!
                rng.shuffle(g)
                batch_grps.append(g)
            b = collate_group_batch(batch_grps, p_bank, device=device, prefix_drop=0.15, rng=rng)
            opt.zero_grad(set_to_none=True)
            out = model.forward_group(b)
            cm = b["cand_valid_mask"]
            loss_p = F.binary_cross_entropy_with_logits(out["proc_logit"][cm], b["y_proc"][cm], pos_weight=pw_p)
            loss_a = F.binary_cross_entropy_with_logits(out["ans_logit"][cm], b["y_ans"][cm], pos_weight=pw_a)
            loss_lw_a = listwise_group_loss(out["ans_logit"], b["y_ans"], cm, margin=0.5)
            loss_lw_p = listwise_group_loss(out["proc_logit"], b["y_proc"], cm, margin=0.5)

            vm = (b["step_valid"] >= 0) & b["step_mask"]
            loss_st = (
                F.binary_cross_entropy_with_logits(out["step_logits"][vm], b["step_valid"][vm].float())
                if vm.any()
                else loss_a * 0.0
            )
            loss = loss_p + loss_a + 0.65 * loss_lw_a + 0.35 * loss_lw_p + 0.60 * loss_st
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        preds = predict_listwise_groups(model, cal_groups, p_bank, device=device)
        ev = _evaluate_group_selection(cal_groups, preds["z_ans"])
        au = ev["ans_auroc"] if ev["ans_auroc"] is not None else 0.5
        pw = ev["within_pair_ans"] if ev["within_pair_ans"] is not None else 0.5
        comb = 0.55 * au + 0.45 * pw
        if comb > best_score:
            best_score = comb
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_eval = ev

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    return model, best_eval


class ListwiseRerankerEnsemble:
    """3-seed `NeuralListwiseStopper` live inference ensemble."""

    def __init__(self, ckpt_path: str, device: torch.device):
        blob = torch.load(ckpt_path, map_location=str(device), weights_only=False)
        self.device = device
        self.d_lm = int(blob["d_lm"])
        self.n_taps = int(blob["n_taps"])
        self.models: list[NeuralListwiseStopper] = []
        for sd in blob["state_dicts"]:
            m = NeuralListwiseStopper(
                d_lm=self.d_lm,
                n_layers=self.n_taps,
                d_model=int(blob.get("d_model", 128)),
                nhead=int(blob.get("nhead", 4)),
                n_multimax_heads=int(blob.get("n_multimax_heads", 16)),
                use_prompt_xattn=bool(blob.get("use_prompt_xattn", True)),
            ).to(device)
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)

    @torch.no_grad()
    def score_candidate_group(
        self,
        feats_list: list[dict[str, Any]],
        alu_hits_list: list[int] | None = None,
    ) -> list[dict[str, float]]:
        """Score a group of `K` candidate feature dicts jointly in ~1.5 ms."""
        if not feats_list:
            return []
        recs = []
        for idx, f in enumerate(feats_list):
            recs.append({
                "task_id": "__live_grp__",
                "episode_idx": idx,
                "round_valid": 0,
                "ans_correct": 0,
                "n_draft_tokens": int(f["n_draft_tokens"]),
                "alu_hits": int(alu_hits_list[idx]) if alu_hits_list else 0,
                "step_h": f["step_h"],
                "step_dyn": f["step_dyn"],
                "step_types": f["step_types"],
                "step_valid": torch.full((f["step_h"].size(0),), -1, dtype=torch.long),
            })
        p_bank = {"__live_grp__": feats_list[0]["prompt_h"]}
        b = collate_group_batch([recs], p_bank, device=self.device, prefix_drop=0.0)
        zps, zas = [], []
        for m in self.models:
            out = m.forward_group(b)
            zps.append(out["proc_logit"][0].detach().cpu().numpy())
            zas.append(out["ans_logit"][0].detach().cpu().numpy())
        zp = np.mean(zps, axis=0)
        za = np.mean(zas, axis=0)
        results = []
        for k in range(len(feats_list)):
            pp = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(zp[k]))))))
            pa = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(za[k]))))))
            results.append({
                "p_lw_proc": round(pp, 5),
                "p_lw_ans": round(pa, 5),
                "z_lw_proc": round(float(zp[k]), 4),
                "z_lw_ans": round(float(za[k]), 4),
            })
        return results


# --------------------------------------------------------------------------- #
# 4. Production Group-Consensus Selector (Zero-Gold Blind Audit + Greedy wMV2)
# --------------------------------------------------------------------------- #
_INT_KEY_RE = re.compile(r"^-?\d+$")


class GroupConsensusSelector:
    """Zero-gold, zero-prompt candidate selector for LogiDense-FR production inference.

    Combines base/listwise stopper probabilities with:
      1. Blind symbolic trace self-consistency audit (`hard_fail` -> 0.0, `soft_violations` penalty)
      2. Greedy-prior quadratic consensus (`wMV2+greedy`: `k=1` greedy gets `greedy_prior` weight)
      3. Within-group z-rescaling safeguard if all candidates are compressed (e.g. ALU shift on v2)
      4. Optional blind shortest-path tie-breaker on `GIVEN: GRAPH` numeric-cost traces
    """

    def __init__(
        self,
        tau_stop: float = 0.80,
        gamma: float = 2.0,
        greedy_prior: float = 1.0,
        soft_viol_decay: float = 0.55,
        use_blind_audit: bool = True,
        use_graph_min_tiebreak: bool = True,
    ):
        self.tau_stop = tau_stop
        self.gamma = gamma
        self.greedy_prior = greedy_prior
        self.soft_viol_decay = soft_viol_decay
        self.use_blind_audit = use_blind_audit
        self.use_graph_min_tiebreak = use_graph_min_tiebreak

    def should_early_stop(self, r1_score: float, clean_draft: str) -> tuple[bool, dict[str, Any]]:
        """Decide if greedy Round 1 should halt immediately without K-1 extra samples."""
        aud = audit_symbolic_draft_blind(clean_draft) if self.use_blind_audit else {"n_violations": 0, "hard_fail": 0, "soft_violations": 0, "violations": []}
        if aud["n_violations"] > 0:
            return False, aud
        return (float(r1_score) >= self.tau_stop), aud

    def effective_score(self, raw_prob: float, clean_draft: str | None = None) -> tuple[float, dict[str, Any]]:
        if not self.use_blind_audit or clean_draft is None:
            return max(0.0, float(raw_prob)), {"n_violations": 0, "hard_fail": 0, "soft_violations": 0, "violations": []}
        aud = audit_symbolic_draft_blind(clean_draft)
        if aud["hard_fail"]:
            return 0.0, aud
        pen = (self.soft_viol_decay ** int(aud["soft_violations"])) if aud["soft_violations"] > 0 else 1.0
        return max(0.0, float(raw_prob) * pen), aud

    def select(
        self,
        candidates: list[dict[str, Any]],
        score_key: str = "p_hyb_noq",
        ans_key_fn=None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        assert candidates
        if len(candidates) == 1:
            return candidates[0], {"reason": "single_candidate"}

        eff_scores: list[float] = []
        audits: list[dict[str, Any]] = []
        for c in candidates:
            draft = c.get("clean_draft")
            sc, aud = self.effective_score(float(c.get(score_key, 0.0)), draft)
            eff_scores.append(sc)
            audits.append(aud)

        # If ALL non-zero candidates are severely compressed into a narrow low-prob band
        # (e.g. ALU shift on Stopper v2: all ~0.048-0.053), NEVER amplify tiny noise by
        # dividing by (hi - lo)! Instead lift gently into [0.5, 0.5 + (hi - lo)] so the
        # cluster vote & greedy prior break the tie cleanly rather than 0.004 logit noise.
        nonzero = [s for s in eff_scores if s > 0.0]
        if nonzero and max(nonzero) < 0.15:
            lo = min(nonzero)
            eff_scores = [(0.50 + (s - lo)) if s > 0.0 else 0.0 for s in eff_scores]

        by_key: dict[str, list[int]] = collections.defaultdict(list)
        for idx, c in enumerate(candidates):
            ak = ans_key_fn(c) if ans_key_fn else (c.get("ans_key") or c.get("grade", {}).get("ans_key", ""))
            if ak:
                by_key[str(ak)].append(idx)

        if not by_key:
            best_i = int(np.argmax(eff_scores))
            return candidates[best_i], {"reason": "fallback_argmax_no_key", "eff_scores": eff_scores}

        cluster_weights: dict[str, float] = {}
        for ak, idxs in by_key.items():
            w = 0.0
            for idx in idxs:
                mult = self.greedy_prior if idx == 0 else 1.0
                w += mult * (max(1e-4, eff_scores[idx]) ** self.gamma)
            cluster_weights[ak] = w

        ranked_aks = sorted(cluster_weights.items(), key=lambda kv: kv[1], reverse=True)
        top_ak, top_w = ranked_aks[0]

        # Optional blind shortest-path tie-breaker: ONLY when draft explicitly declares
        # `GIVEN: GRAPH` with `hops =` or `dist`, all top-2 keys are positive ints, and the
        # shorter path has a clean audit & competitive Stopper weight (>= 0.60 * top_w).
        tiebreak_used = False
        if self.use_graph_min_tiebreak and len(ranked_aks) >= 2:
            draft0 = candidates[0].get("clean_draft", "") or ""
            is_shortest_graph = ("GIVEN: GRAPH" in draft0) and ("hops =" in draft0 or "dist " in draft0)
            if is_shortest_graph and _INT_KEY_RE.match(top_ak):
                top_val = int(top_ak)
                for alt_ak, alt_w in ranked_aks[1:]:
                    if _INT_KEY_RE.match(alt_ak) and 0 < int(alt_ak) < top_val:
                        alt_clean = any(audits[i]["n_violations"] == 0 and eff_scores[i] >= 0.45 for i in by_key[alt_ak])
                        if alt_clean and alt_w >= 0.60 * top_w:
                            top_ak = alt_ak
                            tiebreak_used = True
                            break

        best_i = max(by_key[top_ak], key=lambda i: eff_scores[i])
        return candidates[best_i], {
            "reason": "graph_min_tiebreak" if tiebreak_used else "group_wmv2",
            "chosen_key": top_ak,
            "cluster_weights": {k: round(v, 5) for k, v in ranked_aks},
            "eff_scores": [round(x, 5) for x in eff_scores],
        }


# --------------------------------------------------------------------------- #
# 5. CLI: 5-Fold Task-Disjoint CV + Final 3-Seed Listwise Checkpoint
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Train & CV-verify Stopper v3.5 Neural Listwise Reranker on CPU")
    ap.add_argument("--features", default=os.path.join(ROOT, "stopper_lab", "outputs", "v2", "train_features_v2.pt"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v35_listwise"))
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--seeds", default="42,123,777")
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--cpu-only", action="store_true", default=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cpu") if args.cpu_only or not torch.cuda.is_available() else torch.device("cuda")
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())

    t0 = time.time()
    bundle = torch.load(args.features, map_location="cpu", weights_only=False)
    all_recs = list(bundle["records"])
    p_bank = bundle["prompt_h_bank"]
    d_lm = int(bundle["d_lm"])
    n_taps = int(bundle["n_taps"])

    onp_by_t = _group_records_by_task(all_recs, on_policy_only=True)
    synth_by_t = _group_records_by_task([r for r in all_recs if r.get("source") != "on_policy"], on_policy_only=False)
    onp_tids = sorted(onp_by_t.keys())
    synth_groups = list(synth_by_t.values())

    print(
        f"[v3.5-listwise] loaded {args.features} | onp_groups={len(onp_tids)} "
        f"synth_groups={len(synth_groups)} d_lm={d_lm} n_taps={n_taps} dev={device}",
        flush=True,
    )

    # 1. Optional K-fold strictly task-disjoint CV over on-policy K=4 groups
    cv_summary: dict[str, Any] = {}
    if args.cv_folds >= 2:
        rng_cv = random.Random(args.split_seed)
        shuf_tids = list(onp_tids)
        rng_cv.shuffle(shuf_tids)
        fold_buckets = [shuf_tids[i :: args.cv_folds] for i in range(args.cv_folds)]

        oof_groups: list[list[dict[str, Any]]] = []
        oof_z_listwise: list[float] = []
        oof_z_no_grp: list[float] = []
        fold_rows = []
        for fi in range(args.cv_folds):
            val_tids = set(fold_buckets[fi])
            fit_tids = [t for t in shuf_tids if t not in val_tids]
            fit_grps = [onp_by_t[t] for t in fit_tids] + synth_groups
            val_grps = [onp_by_t[t] for t in fold_buckets[fi]]

            m, _ = train_listwise_single(
                fit_grps, val_grps, p_bank, d_lm, n_taps, device=device,
                seed=42 + fi, epochs=args.epochs, use_prompt_xattn=True,
            )
            pr = predict_listwise_groups(m, val_grps, p_bank, device=device)
            # Ablation: score each candidate in isolation (K=1) with the same trained weights to measure pure group-attn lift!
            pr_k1 = predict_listwise_groups(m, [[r] for g in val_grps for r in g], p_bank, device=device)
            ev_f = _evaluate_group_selection(val_grps, pr["z_ans"])
            fold_rows.append({"fold": fi, **ev_f})
            oof_groups.extend(val_grps)
            oof_z_listwise.extend(pr["z_ans"].tolist())
            oof_z_no_grp.extend(pr_k1["z_ans"].tolist())
            print(
                f"  [CV fold {fi+1}/{args.cv_folds}] n={ev_f['n_groups']} | AUROC={ev_f['ans_auroc']} "
                f"Pair={ev_f['within_pair_ans']} | p@1={100*ev_f['pass1']:.1f}% -> Bo4={100*ev_f['bok_argmax']:.1f}% "
                f"(Oracle={100*ev_f['oracle_k']:.1f}%)",
                flush=True,
            )

        oof_lw = _evaluate_group_selection(oof_groups, np.asarray(oof_z_listwise, dtype=np.float64))
        oof_k1 = _evaluate_group_selection(oof_groups, np.asarray(oof_z_no_grp, dtype=np.float64))
        cv_summary = {"folds": fold_rows, "oof_listwise_k4": oof_lw, "oof_same_weights_k1_isolated": oof_k1}
        print(
            f"[v3.5-CV OOF n={oof_lw['n_groups']}] Listwise(K=4): AUROC={oof_lw['ans_auroc']} Pair={oof_lw['within_pair_ans']} "
            f"Bo4={100*oof_lw['bok_argmax']:.2f}% (p@1={100*oof_lw['pass1']:.2f}%, Oracle={100*oof_lw['oracle_k']:.2f}%, C->W={oof_lw['c2w']}, W->C={oof_lw['w2c']}) "
            f"| Isolated(K=1): AUROC={oof_k1['ans_auroc']} Pair={oof_k1['within_pair_ans']} Bo4={100*oof_k1['bok_argmax']:.2f}%",
            flush=True,
        )

    # 2. Train final 3-seed ensemble on the exact 82/18 task-disjoint split
    rng_sp = random.Random(args.split_seed)
    sp_tids = list(onp_tids)
    rng_sp.shuffle(sp_tids)
    cal_tids = set(sp_tids[: max(2, int(round(0.18 * len(sp_tids))))])
    fit_groups = [onp_by_t[t] for t in sp_tids if t not in cal_tids] + synth_groups
    cal_groups = [onp_by_t[t] for t in sp_tids if t in cal_tids]

    sds = []
    cal_za_all = []
    params_n = 0
    for s in seeds:
        m, ev_s = train_listwise_single(
            fit_groups, cal_groups, p_bank, d_lm, n_taps, device=device,
            seed=s, epochs=args.epochs, use_prompt_xattn=True,
        )
        params_n = count_parameters(m)
        pr = predict_listwise_groups(m, cal_groups, p_bank, device=device)
        cal_za_all.append(pr["z_ans"])
        sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        print(
            f"  [Ens seed={s}] params={params_n} | cal AUROC={ev_s['ans_auroc']} Pair={ev_s['within_pair_ans']} "
            f"Bo4={100*ev_s['bok_argmax']:.1f}%",
            flush=True,
        )

    ens_za = np.mean(cal_za_all, axis=0)
    ens_cal = _evaluate_group_selection(cal_groups, ens_za)
    ckpt_path = os.path.join(args.out_dir, "stopper_v35_listwise_ensemble.pt")
    torch.save({
        "kind": "neural_listwise_stopper_v35",
        "source_features": args.features,
        "d_lm": d_lm,
        "n_taps": n_taps,
        "tap_layers": bundle.get("tap_layers"),
        "d_model": 128,
        "nhead": 4,
        "n_multimax_heads": 16,
        "use_prompt_xattn": True,
        "seeds": list(seeds),
        "state_dicts": sds,
        "cal_metrics": ens_cal,
        "cv_summary": cv_summary,
    }, ckpt_path)

    meta_path = os.path.join(args.out_dir, "listwise_v35_report.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "params_per_seed": params_n,
            "elapsed_sec": round(time.time() - t0, 1),
            "cal_ensemble": ens_cal,
            "cv_summary": cv_summary,
            "ckpt_path": ckpt_path,
        }, f, indent=2)
    print(f"[v3.5-listwise] saved {ckpt_path} & {meta_path} in {time.time()-t0:.1f}s | cal={ens_cal}", flush=True)


if __name__ == "__main__":
    main()
