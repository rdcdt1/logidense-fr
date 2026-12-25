"""Stopper v2: Dual-Head Compact Prompt-Attending Step Stopper + Inline KV Extractor.

Synthesizes all verified findings from Stopper Lab (Candidate A) + 3-seed fusion
ablation + Phase-1 strictly disjoint 3-arm evaluation:
  1. Compact 1-layer d=128 Step-Transformer (~610K params vs 2.36M): higher AUROC,
     lower seed variance, faster CPU/GPU forward (~1.0 ms).
  2. Lightweight gated residual Prompt-Premise Cross-Attention (step -> prompt_h)
     initialized with small residual gate so steps verify prompt constants/clues
     without overfitting small regimes.
  3. True Dual Heads:
       - `proc_logit` -> P(process_valid)  (strict Z3 soundness + correct answer)
       - `ans_logit`  -> P(ans_correct)    (fixes ordering/disjunctive/graph C->W!)
       - `step_logits` computed on a local+contextual residual blend (preserves
         MultiMax's sharp Step-Loc Top-1 while keeping Transformer's set/graph gain)
     with strict current-round-only pooling (`cur_round_mask`) by construction.
  4. Calibrated Late Logistic Stacking (`LateFusionStack`) fit strictly on the
     task-disjoint internal on-policy calibration fold:
       - `s_proc`: [z_proc, z_ans, z_q, 1] -> early halt gating
       - `s_ans`:  [z_proc, z_ans, z_q, 1] -> Adaptive Bo4 & wMV@4 reranking
       - Automatic fallback to 2-head [z_proc, z_ans, 1] when h1_q_t is absent.
  5. `InlineBatchedExtractor`: captures 4 tapped hidden layers + prompt segments +
     exact per-token entropy/margin INLINE during batched KV decoding (0 extra
     forward passes, 0 extra lm_head calls -> ~400x faster live checks!).
"""
from __future__ import annotations

import bisect
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from native_symbolic import SYS_MODE2_HALTING, extract_round_text, score_native
from train_halting import (
    LONG_SUBFAMILIES,
    _halting_messages,
    _make_prealloc_cache,
    _sample_next_tokens_batch,
    _train_mode,
)
from train_native_rlvr import is_degenerate, prompt_string

from stopper_lab.extract_rollouts import FAMILY_TO_ID, NUM_FAMILIES, resolve_tap_layers
from stopper_lab.models import (
    DYN_DIM,
    MAX_ROUNDS,
    LayerGateFusion,
    _masked_last,
    _sinusoidal_pos,
    count_parameters,
)
from stopper_lab.step_parser import (
    NUM_STEP_TYPES,
    STEP_TYPE_TO_ID,
    align_spans_to_tokens,
    label_round_steps,
    parse_prompt_segments,
    parse_round_steps,
    strip_post_check_footer,
)
from stopper_lab.train_eval_stoppers import (
    calibrate_optimal_tau,
    calibrate_temperature,
    compute_auprc,
    compute_auroc,
    compute_ece_brier,
    compute_length_residualized_auroc,
    compute_simulated_best_of_rounds,
    compute_step_localization_acc,
    compute_within_prompt_pairwise,
)


# --------------------------------------------------------------------------- #
# 1. Dual-Head Compact Prompt-Attending Step-Transformer + MultiMax Stopper
# --------------------------------------------------------------------------- #
class GatedPromptCrossAttn(nn.Module):
    """Lightweight gated Pre-LN cross-attention from draft steps to prompt premises.

    The residual gate starts near zero (tanh(0.1) ~= 0.10) so on tiny datasets
    it never degrades step-only accuracy, while opening cleanly as data scales
    to verify ordering clues, arithmetic divisors, and graph edge weights.
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.20):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.tensor(0.10))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
        safe_kv = kv_mask.clone()
        empty = ~safe_kv.any(dim=1)
        if empty.any():
            safe_kv[empty, 0] = True
        out, _ = self.attn(
            self.q_norm(q),
            self.kv_norm(kv),
            self.kv_norm(kv),
            key_padding_mask=~safe_kv,
            need_weights=False,
        )
        out = out.masked_fill(empty.unsqueeze(-1).unsqueeze(-1), 0.0)
        return q + torch.tanh(self.gate) * self.drop(out)


class DualHeadPromptStepStopper(nn.Module):
    """Compact d=128 dual-head Stopper v2 (~610K params).

    Key architectural invariants:
      - Round-isolated pooling: MultiMax, min_step_logit, mean_step_logit, and
        z_last pool ONLY over `pool_mask` (current-round valid steps), never
        letting prior-round broken steps poison current-round scores.
      - Local+ctx blend for `step_head`: preserves sharp per-step localization
        without losing cross-step consistency.
      - Dual readout heads: `proc_logit` (P(round_valid)) AND `ans_logit`
        (P(ans_correct)), plus 3-way `action_logits`.
    """

    def __init__(
        self,
        d_lm: int,
        n_layers: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        num_enc_layers: int = 1,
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
        self.round_emb = nn.Embedding(MAX_ROUNDS, d_model)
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

        if num_enc_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=3 * d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers, enable_nested_tensor=False)
        else:
            self.encoder = None
        self.out_norm = nn.LayerNorm(d_model)

        # Learned blend between local pre-attention step embedding and contextualized embedding
        self.step_loc_alpha = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5
        self.step_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.multimax_proj = nn.Linear(d_model, n_multimax_heads)
        self.ans_multimax_proj = nn.Linear(d_model, n_multimax_heads)

        readout_dim = d_model + 2 * n_multimax_heads + 4  # [z_last, mm_proc, mm_ans, min_sl, max_err, mean_sl, log_n_steps]
        self.proc_head = nn.Sequential(
            nn.Linear(readout_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )
        self.ans_head = nn.Sequential(
            nn.Linear(readout_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )
        self.action_head = nn.Sequential(
            nn.Linear(readout_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 3),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        h_multi = batch["step_h"]        # [B, S, M, d_lm]
        dyn = batch["step_dyn"].float()  # [B, S, 5]
        stypes = batch["step_types"].clamp(0, NUM_STEP_TYPES - 1)
        rounds = batch["step_rounds"].clamp(0, MAX_ROUNDS - 1)
        mask = batch["step_mask"]        # [B, S] bool

        B, S, _, _ = h_multi.shape
        dev = h_multi.device
        h, w = self.layer_fusion(h_multi)
        pos = _sinusoidal_pos(S, self.d_model, dev).unsqueeze(0)

        x_local = (
            self.h_proj(h)
            + self.dyn_proj(self.dyn_norm(dyn))
            + self.type_emb(stypes)
            + self.round_emb(rounds)
            + pos
        )
        x = self.in_drop(self.in_norm(x_local))

        # Optional prompt-premise cross-attention (re-reads clues/constants/edges)
        if self.use_prompt_xattn and "prompt_h" in batch and "prompt_mask" in batch:
            p_h = batch["prompt_h"].float()
            p_mask = batch["prompt_mask"]
            P = p_h.size(1)
            p_z = self.prompt_proj(self.prompt_norm(p_h)) + _sinusoidal_pos(P, self.d_model, dev).unsqueeze(0)
            x = self.step_to_prompt(x, p_z, p_mask)

        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        if self.encoder is not None:
            z = self.out_norm(self.encoder(x, src_key_padding_mask=~safe_mask))
        else:
            z = self.out_norm(x)

        # Step localization branch blends local pre-mixing features with contextual z
        a_loc = torch.sigmoid(self.step_loc_alpha)
        z_step = a_loc * self.in_norm(x_local) + (1.0 - a_loc) * z
        step_logits = self.step_head(z_step).squeeze(-1)

        # Round-isolated pooling mask (prevents prior-round broken steps from poisoning MultiMax/min_sl)
        pool_mask = batch.get("cur_round_mask", mask) & mask
        safe_pool = pool_mask.clone()
        empty_pool = ~safe_pool.any(dim=1)
        if empty_pool.any():
            safe_pool[empty_pool] = safe_mask[empty_pool]

        mm_proc = self.multimax_proj(z).masked_fill(~safe_pool.unsqueeze(-1), -1e9).max(dim=1).values
        mm_proc = mm_proc.masked_fill(empty_rows.unsqueeze(-1), 0.0)

        mm_ans = self.ans_multimax_proj(z).masked_fill(~safe_pool.unsqueeze(-1), -1e9).max(dim=1).values
        mm_ans = mm_ans.masked_fill(empty_rows.unsqueeze(-1), 0.0)

        min_sl = step_logits.masked_fill(~safe_pool, 1e9).min(dim=1).values.masked_fill(empty_rows, 0.0)
        max_err = torch.sigmoid(-min_sl)
        pool_cnt = safe_pool.float().sum(dim=1).clamp(min=1.0)
        mean_sl = (step_logits * safe_pool.float()).sum(dim=1) / pool_cnt
        log_n_steps = torch.log1p(pool_cnt)
        z_last = _masked_last(z, safe_pool)

        feat = torch.cat(
            [
                z_last,
                mm_proc,
                mm_ans,
                min_sl.unsqueeze(-1),
                max_err.unsqueeze(-1),
                mean_sl.unsqueeze(-1),
                log_n_steps.unsqueeze(-1),
            ],
            dim=-1,
        )
        proc_logit = self.proc_head(feat).squeeze(-1)
        ans_logit = self.ans_head(feat).squeeze(-1)
        return {
            "stop_logit": proc_logit,       # backwards-compatible alias
            "proc_logit": proc_logit,
            "ans_logit": ans_logit,
            "action_logits": self.action_head(feat),
            "step_logits": step_logits,
            "aux": {
                "layer_weights": w,
                "multimax": mm_proc,
                "ans_multimax": mm_ans,
                "min_step_logit": min_sl,
                "prompt_gate": float(torch.tanh(self.step_to_prompt.gate).item()) if self.use_prompt_xattn else 0.0,
                "step_loc_alpha": float(a_loc.item()),
            },
        }


# --------------------------------------------------------------------------- #
# 2. Late 4-Parameter Calibrated Logistic Stack (fit strictly on internal cal)
# --------------------------------------------------------------------------- #
def _prob_to_logit(p: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(arr / (1.0 - arr))


def _fit_logistic_stack(X: np.ndarray, y: np.ndarray, l2: float = 0.05) -> tuple[list[float], float]:
    """Fit L2-regularized logistic regression w^T x + b via LBFGS on calibration fold."""
    y_arr = np.asarray(y, dtype=np.float64)
    D = X.shape[1]
    if len(y_arr) < 8 or (y_arr == 1).sum() < 2 or (y_arr == 0).sum() < 2:
        w_def = [1.0] + [0.0] * (D - 1)
        return w_def, 0.0
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y_arr, dtype=torch.float32)
    lin = nn.Linear(D, 1)
    with torch.no_grad():
        init_w = torch.zeros(1, D)
        init_w[0, 0] = 0.6
        if D >= 2:
            init_w[0, 1] = 0.2
        if D >= 3:
            init_w[0, 2] = 0.2
        lin.weight.copy_(init_w)
        lin.bias.zero_()
    opt = torch.optim.LBFGS(lin.parameters(), lr=0.1, max_iter=50)

    def _cl():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lin(Xt).squeeze(-1), yt) + l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(_cl)
    w = [round(float(v), 5) for v in lin.weight[0].detach().tolist()]
    b = round(float(lin.bias[0].detach().item()), 5)
    return w, b


class LateFusionStack:
    """Calibrated late logistic fusion combining (z_proc, z_ans, z_q) into:
      - `score_proc`: P(round_valid)  for early-halt gating
      - `score_ans`:  P(ans_correct)  for Adaptive Bo4 & wMV@4 reranking
    Automatically falls back to 2-feature `(z_proc, z_ans)` when `h1_q_t` is None.
    """

    def __init__(self, params: dict[str, Any] | None = None):
        self.params: dict[str, Any] = params or {
            "proc_w3": [1.0, 0.0, 0.0], "proc_b3": 0.0,
            "proc_w2": [1.0, 0.0],      "proc_b2": 0.0,
            "ans_w3":  [0.0, 1.0, 0.0], "ans_b3":  0.0,
            "ans_w2":  [0.0, 1.0],      "ans_b2":  0.0,
            "tau_stop": 0.75,
        }

    @classmethod
    def fit(
        cls,
        z_proc: np.ndarray,
        z_ans: np.ndarray,
        cal_recs: list[dict],
        l2: float = 0.05,
    ) -> "LateFusionStack":
        # Prefer on-policy rows where h1_q_t is real (not synthetic 0.5 placeholder)
        on_idx = [i for i, r in enumerate(cal_recs) if r.get("source") == "on_policy"]
        if len(on_idx) < 16:
            on_idx = list(range(len(cal_recs)))

        zp = np.asarray(z_proc, dtype=np.float64)
        za = np.asarray(z_ans, dtype=np.float64)
        zq = _prob_to_logit([float(r.get("h1_q_t", 0.5)) for r in cal_recs])
        y_proc = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)
        y_ans_raw = np.array([int(r.get("ans_correct", r["round_valid"])) for r in cal_recs], dtype=np.int64)
        y_ans = np.where(y_ans_raw >= 0, y_ans_raw, y_proc)

        X3_on = np.stack([zp[on_idx], za[on_idx], zq[on_idx]], axis=-1)
        X2_all = np.stack([zp, za], axis=-1)
        pw3, pb3 = _fit_logistic_stack(X3_on, y_proc[on_idx], l2=l2)
        pw2, pb2 = _fit_logistic_stack(X2_all, y_proc, l2=l2)
        aw3, ab3 = _fit_logistic_stack(X3_on, y_ans[on_idx], l2=l2)
        aw2, ab2 = _fit_logistic_stack(X2_all, y_ans, l2=l2)

        # Calibrate precision-weighted stopping threshold strictly on on-policy cal fold
        z_halt_cal = X3_on @ np.asarray(pw3) + pb3
        tau_stop = calibrate_optimal_tau(z_halt_cal, y_proc[on_idx], temp_scale=1.0, beta=0.5)
        tau_stop = max(0.55, min(0.88, float(tau_stop)))

        return cls({
            "proc_w3": pw3, "proc_b3": pb3,
            "proc_w2": pw2, "proc_b2": pb2,
            "ans_w3":  aw3, "ans_b3":  ab3,
            "ans_w2":  aw2, "ans_b2":  ab2,
            "tau_stop": round(tau_stop, 4),
        })

    def score_arrays(
        self,
        z_proc: np.ndarray,
        z_ans: np.ndarray,
        q_t: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        zp = np.asarray(z_proc, dtype=np.float64)
        za = np.asarray(z_ans, dtype=np.float64)
        if q_t is not None:
            zq = _prob_to_logit(q_t)
            X = np.stack([zp, za, zq], axis=-1)
            lp = X @ np.asarray(self.params["proc_w3"]) + float(self.params["proc_b3"])
            la = X @ np.asarray(self.params["ans_w3"]) + float(self.params["ans_b3"])
        else:
            X = np.stack([zp, za], axis=-1)
            lp = X @ np.asarray(self.params["proc_w2"]) + float(self.params["proc_b2"])
            la = X @ np.asarray(self.params["ans_w2"]) + float(self.params["ans_b2"])
        pp = 1.0 / (1.0 + np.exp(-np.clip(lp, -30.0, 30.0)))
        pa = 1.0 / (1.0 + np.exp(-np.clip(la, -30.0, 30.0)))
        return {"proc_logit": lp, "proc_prob": pp, "ans_logit": la, "ans_prob": pa}

    def score_one(self, z_proc: float, z_ans: float, q_t: float | None = None) -> dict[str, float]:
        res = self.score_arrays(
            np.array([z_proc]),
            np.array([z_ans]),
            np.array([q_t]) if q_t is not None else None,
        )
        return {
            "proc_logit": float(res["proc_logit"][0]),
            "proc_prob": float(res["proc_prob"][0]),
            "ans_logit": float(res["ans_logit"][0]),
            "ans_prob": float(res["ans_prob"][0]),
        }


# --------------------------------------------------------------------------- #
# 3. Collation, Training, Calibration, Save/Load
# --------------------------------------------------------------------------- #
def collate_v2_batch(
    recs: list[dict],
    prompt_h_bank: dict[str, torch.Tensor],
    device: torch.device,
    prefix_drop_prob: float = 0.0,
    force_pre_ans: bool = False,
    rng: random.Random | None = None,
) -> dict[str, torch.Tensor]:
    """Collate variable-length batches with `cur_round_mask`, `y_proc`, `y_ans`, and `task_group`."""
    B = len(recs)
    d_lm = int(recs[0]["step_h"].size(-1))
    M = int(recs[0]["step_h"].size(1))
    rng = rng or random.Random(0)
    ans_id = STEP_TYPE_TO_ID["ANS"]

    tid_map: dict[str, int] = {}
    sliced = []
    for r in recs:
        sh = r["step_h"]
        sd = r["step_dyn"]
        st = r["step_types"]
        sr = r["step_rounds"]
        sv = r["step_valid"]
        y_proc = int(r["round_valid"])
        y_ans = int(r.get("ans_correct", -1))
        if y_ans < 0:
            y_ans = y_proc
        y_act = int(r.get("action_label", 0 if y_proc else 1))
        off = int(r.get("cur_round_offset", 0))
        S = sh.size(0)
        off = min(off, max(0, S - 1))

        cur_types = st[off:].tolist()
        ans_rel = next((i for i, t in enumerate(cur_types) if t == ans_id), -1)

        do_trunc = False
        if force_pre_ans and ans_rel >= 1:
            cut = off + ans_rel
            do_trunc = True
        elif prefix_drop_prob > 0.0 and rng.random() < prefix_drop_prob and (S - off) >= 3:
            max_cut = (off + ans_rel) if ans_rel >= 2 else (S - 1)
            if max_cut > off + 1:
                cut = rng.randint(off + 1, max_cut)
                do_trunc = True

        if do_trunc:
            sh = sh[:cut]
            sd = sd[:cut]
            st = st[:cut]
            sr = sr[:cut]
            sv = sv[:cut]
            cur_sv = sv[off:]
            if (cur_sv >= 0).any():
                has_err = bool((cur_sv == 0).any().item())
                y_proc = 0 if has_err else 1
                y_act = 1 if has_err else 0
                if has_err:
                    y_ans = 0

        ph = prompt_h_bank.get(r["task_id"])
        if ph is None or ph.numel() == 0:
            ph = torch.zeros(1, d_lm, dtype=torch.float16)

        tid = str(r["task_id"])
        if tid not in tid_map:
            tid_map[tid] = len(tid_map)
        sliced.append((sh, sd, st, sr, sv, ph, off, y_proc, y_ans, y_act, tid_map[tid]))

    max_S = max(x[0].size(0) for x in sliced)
    max_P = max(x[5].size(0) for x in sliced)

    step_h = torch.zeros(B, max_S, M, d_lm, dtype=torch.float32)
    step_dyn = torch.zeros(B, max_S, 5, dtype=torch.float32)
    step_types = torch.zeros(B, max_S, dtype=torch.long)
    step_rounds = torch.zeros(B, max_S, dtype=torch.long)
    step_mask = torch.zeros(B, max_S, dtype=torch.bool)
    cur_round_mask = torch.zeros(B, max_S, dtype=torch.bool)
    step_valid = torch.full((B, max_S), -1, dtype=torch.long)

    prompt_h = torch.zeros(B, max_P, d_lm, dtype=torch.float32)
    prompt_mask = torch.zeros(B, max_P, dtype=torch.bool)

    y_proc_t = torch.zeros(B, dtype=torch.float32)
    y_ans_t = torch.zeros(B, dtype=torch.float32)
    y_act_t = torch.zeros(B, dtype=torch.long)
    t_grp = torch.zeros(B, dtype=torch.long)

    for i, (sh, sd, st, sr, sv, ph, off, yp, ya, yact, tg) in enumerate(sliced):
        s_len = sh.size(0)
        p_len = ph.size(0)
        step_h[i, :s_len] = sh.float()
        step_dyn[i, :s_len] = sd.float()
        step_types[i, :s_len] = st
        step_rounds[i, :s_len] = sr
        step_mask[i, :s_len] = True
        cur_round_mask[i, min(off, s_len - 1) : s_len] = True
        step_valid[i, :s_len] = sv

        prompt_h[i, :p_len] = ph.float()
        prompt_mask[i, :p_len] = True

        y_proc_t[i] = float(yp)
        y_ans_t[i] = float(ya)
        y_act_t[i] = int(yact)
        t_grp[i] = int(tg)

    return {
        "step_h": step_h.to(device),
        "step_dyn": step_dyn.to(device),
        "step_types": step_types.to(device),
        "step_rounds": step_rounds.to(device),
        "step_mask": step_mask.to(device),
        "cur_round_mask": cur_round_mask.to(device),
        "step_valid": step_valid.to(device),
        "prompt_h": prompt_h.to(device),
        "prompt_mask": prompt_mask.to(device),
        "y_stop": y_proc_t.to(device),
        "y_proc": y_proc_t.to(device),
        "y_ans": y_ans_t.to(device),
        "y_action": y_act_t.to(device),
        "task_group": t_grp.to(device),
    }


def _pairwise_rank_loss(logits: torch.Tensor, y: torch.Tensor, task_group: torch.Tensor) -> torch.Tensor:
    same_task = task_group.unsqueeze(1) == task_group.unsqueeze(0)
    pos_gt_neg = (y.unsqueeze(1) > 0.5) & (y.unsqueeze(0) < 0.5)
    mask = same_task & pos_gt_neg
    if not mask.any():
        return logits.new_tensor(0.0)
    diff = logits.unsqueeze(1) - logits.unsqueeze(0)
    return F.softplus(-diff[mask]).mean()


@torch.no_grad()
def predict_stopper_v2(
    model: DualHeadPromptStepStopper,
    recs: list[dict],
    prompt_h_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 32,
    force_pre_ans: bool = False,
) -> dict[str, Any]:
    model.eval()
    z_proc: list[float] = []
    z_ans: list[float] = []
    step_probs: list[list[float]] = []
    t0 = time.time()
    for i in range(0, len(recs), batch_size):
        chunk = recs[i : i + batch_size]
        b = collate_v2_batch(chunk, prompt_h_bank, device=device, force_pre_ans=force_pre_ans)
        out = model(b)
        z_proc.extend(out["proc_logit"].detach().cpu().tolist())
        z_ans.extend(out["ans_logit"].detach().cpu().tolist())
        sp = torch.sigmoid(out["step_logits"]).detach().cpu()
        for j, rec in enumerate(chunk):
            off = int(rec.get("cur_round_offset", 0))
            ns = int(b["step_mask"][j].sum().item())
            step_probs.append(sp[j, off:ns].tolist() if ns > off else sp[j, :ns].tolist())
    ms = 1000.0 * (time.time() - t0) / max(1, len(recs))
    return {
        "z_proc": np.asarray(z_proc, dtype=np.float64),
        "z_ans": np.asarray(z_ans, dtype=np.float64),
        "step_probs": step_probs,
        "ms_per_check": round(ms, 3),
    }


def evaluate_v2_predictions(
    name: str,
    recs: list[dict],
    proc_probs: np.ndarray,
    ans_probs: np.ndarray,
    step_probs: list[list[float]] | None = None,
    tau_stop: float = 0.70,
    ms_per_check: float = 0.0,
    n_params: int = 0,
    pre_ans_auroc: float = float("nan"),
) -> dict[str, Any]:
    y_proc = np.array([int(r["round_valid"]) for r in recs], dtype=np.int64)
    ans_mask = np.array([int(r.get("ans_correct", -1)) >= 0 for r in recs], dtype=bool)
    y_ans = np.array([int(r["ans_correct"]) for r, m in zip(recs, ans_mask) if m], dtype=np.int64) if ans_mask.any() else y_proc

    pp = np.clip(np.asarray(proc_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pa = np.clip(np.asarray(ans_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    proc_auroc = compute_auroc(y_proc, pp)
    proc_auprc = compute_auprc(y_proc, pp)
    proc_ece, proc_brier = compute_ece_brier(y_proc, pp)

    ans_auroc = compute_auroc(y_ans, pa[ans_mask] if ans_mask.any() else pa)
    ans_ece, ans_brier = compute_ece_brier(y_ans, pa[ans_mask] if ans_mask.any() else pa)

    pw_proc, pw_n = compute_within_prompt_pairwise(recs, pp)
    # Within-prompt pairwise specifically on ans_correct!
    by_t_ans: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r, sc in zip(recs, pa):
        ya = int(r.get("ans_correct", -1))
        if ya >= 0:
            by_t_ans[r["task_id"]].append((ya, float(sc)))
    aw, at = 0.0, 0
    for items in by_t_ans.values():
        pos = [s for yv, s in items if yv == 1]
        neg = [s for yv, s in items if yv == 0]
        for sp_ in pos:
            for sn_ in neg:
                at += 1
                aw += 1.0 if sp_ > sn_ else (0.5 if sp_ == sn_ else 0.0)
    pw_ans = aw / at if at > 0 else float("nan")

    len_res = compute_length_residualized_auroc(recs, pp)
    sim = compute_simulated_best_of_rounds(recs, pp, tau_stop=tau_stop)
    loc = compute_step_localization_acc(recs, step_probs) if step_probs else {
        "step_loc_top1": float("nan"), "step_loc_top2": float("nan"), "n_localized_err": 0
    }

    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_fam[r["family"]].append(i)
    fam_proc = {}
    fam_ans = {}
    for fam, idxs in sorted(by_fam.items()):
        fp = compute_auroc(y_proc[idxs], pp[idxs])
        fam_proc[fam] = None if math.isnan(fp) else round(fp, 4)
        a_idxs = [k for k in idxs if int(recs[k].get("ans_correct", -1)) >= 0]
        if a_idxs:
            fa = compute_auroc(np.array([int(recs[k]["ans_correct"]) for k in a_idxs]), pa[a_idxs])
            fam_ans[fam] = None if math.isnan(fa) else round(fa, 4)
        else:
            fam_ans[fam] = None

    def _r(v):
        return None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 4)

    return {
        "name": name,
        "params": n_params,
        "ms_per_check": round(ms_per_check, 3),
        "auroc": _r(proc_auroc),
        "ans_auroc": _r(ans_auroc),
        "auprc": _r(proc_auprc),
        "ece": _r(proc_ece),
        "brier": _r(proc_brier),
        "ans_ece": _r(ans_ece),
        "ans_brier": _r(ans_brier),
        "within_prompt_pair": _r(pw_proc),
        "within_prompt_ans_pair": _r(pw_ans),
        "len_resid_auroc": _r(len_res),
        "pre_ans_auroc": _r(pre_ans_auroc),
        "step_loc_top1": _r(loc["step_loc_top1"]),
        "step_loc_top2": _r(loc["step_loc_top2"]),
        "tau_stop": round(tau_stop, 4),
        "sim_stop": sim["stop_sim"],
        "sim_c_to_w": sim["c_to_w"],
        "per_family_proc_auroc": fam_proc,
        "per_family_ans_auroc": fam_ans,
    }


def train_stopper_v2(
    train_bundle: dict[str, Any],
    val_bundle: dict[str, Any] | None = None,
    device: torch.device | None = None,
    d_model: int = 128,
    nhead: int = 4,
    num_enc_layers: int = 1,
    dropout: float = 0.20,
    use_prompt_xattn: bool = True,
    use_pair_loss: bool = True,
    epochs: int = 24,
    batch_size: int = 24,
    lr: float = 1e-3,
    weight_decay: float = 3e-2,
    prefix_drop_prob: float = 0.25,
    seed: int = 42,
    ckpt_path: str | None = None,
    fixed_cal_tids: set[str] | None = None,
) -> tuple[DualHeadPromptStepStopper, LateFusionStack, dict[str, Any]]:
    """Train DualHeadPromptStepStopper + LateFusionStack strictly using task-disjoint cal fold."""
    device = device or torch.device("cpu")
    torch.manual_seed(seed)
    rng = random.Random(seed)

    d_lm = int(train_bundle["d_lm"])
    n_taps = int(train_bundle["n_taps"])
    train_recs = list(train_bundle["records"])
    p_train = train_bundle["prompt_h_bank"]

    model = DualHeadPromptStepStopper(
        d_lm=d_lm,
        n_layers=n_taps,
        d_model=d_model,
        nhead=nhead,
        num_enc_layers=num_enc_layers,
        dropout=dropout,
        use_prompt_xattn=use_prompt_xattn,
    ).to(device)

    # Task-disjoint internal calibration fold (never touches val_bundle!)
    if fixed_cal_tids is not None:
        cal_tids = set(fixed_cal_tids)
        fit_recs = [r for r in train_recs if str(r["task_id"]) not in cal_tids] or train_recs
        cal_recs = [r for r in train_recs if str(r["task_id"]) in cal_tids and r.get("source") == "on_policy"]
        if len(cal_recs) < 4:
            cal_recs = [r for r in train_recs if str(r["task_id"]) in cal_tids] or train_recs
    else:
        all_tids = sorted({str(r["task_id"]) for r in train_recs})
        rng.shuffle(all_tids)
        n_cal = max(1, int(0.15 * len(all_tids))) if len(all_tids) >= 6 else 0
        cal_tids = set(all_tids[:n_cal])
        fit_recs = [r for r in train_recs if str(r["task_id"]) not in cal_tids] or train_recs
        cal_recs = [r for r in train_recs if str(r["task_id"]) in cal_tids] or train_recs

    by_tid: dict[str, list[dict]] = defaultdict(list)
    for r in fit_recs:
        by_tid[str(r["task_id"])].append(r)
    fit_tids = list(by_tid.keys())

    # Class balance pos_weights for BOTH heads
    np_pos = sum(int(r["round_valid"]) for r in fit_recs)
    pw_proc = torch.tensor(min(4.0, max(0.25, (len(fit_recs) - np_pos) / max(1, np_pos))), dtype=torch.float32, device=device)
    na_pos = sum(int(r.get("ans_correct", r["round_valid"]) == 1) for r in fit_recs)
    pw_ans = torch.tensor(min(4.0, max(0.25, (len(fit_recs) - na_pos) / max(1, na_pos))), dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    y_cal_proc = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)
    y_cal_ans = np.array(
        [int(r["ans_correct"]) if int(r.get("ans_correct", -1)) >= 0 else int(r["round_valid"]) for r in cal_recs],
        dtype=np.int64,
    )

    best_sel = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        if use_pair_loss:
            rng.shuffle(fit_tids)
            ordered = [r for tid in fit_tids for r in by_tid[tid]]
        else:
            ordered = list(fit_recs)
            rng.shuffle(ordered)

        for i in range(0, len(ordered), batch_size):
            chunk = ordered[i : i + batch_size]
            b = collate_v2_batch(chunk, p_train, device=device, prefix_drop_prob=prefix_drop_prob, rng=rng)
            opt.zero_grad(set_to_none=True)
            out = model(b)
            loss_proc = F.binary_cross_entropy_with_logits(out["proc_logit"], b["y_proc"], pos_weight=pw_proc)
            loss_ans = F.binary_cross_entropy_with_logits(out["ans_logit"], b["y_ans"], pos_weight=pw_ans)
            loss_act = F.cross_entropy(out["action_logits"], b["y_action"])
            loss = 0.65 * loss_proc + 0.65 * loss_ans + 0.25 * loss_act

            vm = (b["step_valid"] >= 0) & b["step_mask"]
            if vm.any():
                loss = loss + 0.70 * F.binary_cross_entropy_with_logits(out["step_logits"][vm], b["step_valid"][vm].float())
            if use_pair_loss:
                loss = loss + 0.35 * _pairwise_rank_loss(out["proc_logit"], b["y_proc"], b["task_group"])
                loss = loss + 0.45 * _pairwise_rank_loss(out["ans_logit"], b["y_ans"], b["task_group"])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Select checkpoint on mean(proc_AUROC, ans_AUROC) strictly on internal cal fold
        pred_c = predict_stopper_v2(model, cal_recs, p_train, device=device, batch_size=batch_size)
        au_p = compute_auroc(y_cal_proc, pred_c["z_proc"])
        au_a = compute_auroc(y_cal_ans, pred_c["z_ans"])
        vals = [v for v in (au_p, au_a) if not math.isnan(v)]
        sel = float(np.mean(vals)) if vals else -float(np.mean((1.0 / (1.0 + np.exp(-np.clip(pred_c["z_proc"], -20, 20))) - y_cal_proc) ** 2))
        if sel > best_sel:
            best_sel = sel
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    # Fit LateFusionStack strictly on internal cal fold
    pred_cal = predict_stopper_v2(model, cal_recs, p_train, device=device, batch_size=batch_size)
    stack = LateFusionStack.fit(pred_cal["z_proc"], pred_cal["z_ans"], cal_recs)
    temp_proc = calibrate_temperature(pred_cal["z_proc"], y_cal_proc)
    temp_ans = calibrate_temperature(pred_cal["z_ans"], y_cal_ans)

    report: dict[str, Any] = {
        "n_params": count_parameters(model),
        "cal_sel_auroc": round(best_sel, 4),
        "temp_proc": round(temp_proc, 4),
        "temp_ans": round(temp_ans, 4),
        "stack_params": stack.params,
        "aux": {
            "prompt_gate": round(float(torch.tanh(model.step_to_prompt.gate).item()), 4) if model.use_prompt_xattn else 0.0,
            "step_loc_alpha": round(float(torch.sigmoid(model.step_loc_alpha).item()), 4),
            "layer_weights": [round(float(v), 4) for v in F.softmax(model.layer_fusion.logits, dim=0).detach().cpu().tolist()],
        },
    }

    if val_bundle is not None and val_bundle.get("records"):
        val_recs = list(val_bundle["records"])
        p_val = val_bundle["prompt_h_bank"]
        pred_v = predict_stopper_v2(model, val_recs, p_val, device=device, batch_size=batch_size)
        pre_v = predict_stopper_v2(model, val_recs, p_val, device=device, batch_size=batch_size, force_pre_ans=True)

        # Pre-ANS ground truth
        y_pre = []
        ans_id = STEP_TYPE_TO_ID["ANS"]
        for r in val_recs:
            off = int(r.get("cur_round_offset", 0))
            cur_t = r["step_types"][off:].tolist()
            ans_rel = next((i for i, t in enumerate(cur_t) if t == ans_id), -1)
            if ans_rel >= 1:
                sv = r["step_valid"][off : off + ans_rel]
                y_pre.append((0 if (sv == 0).any() else 1) if (sv >= 0).any() else int(r["round_valid"]))
            else:
                y_pre.append(int(r["round_valid"]))
        pre_sc = stack.score_arrays(pre_v["z_proc"], pre_v["z_ans"], q_t=None)
        pre_auroc = compute_auroc(np.asarray(y_pre, dtype=np.int64), pre_sc["proc_prob"])

        # Probe-only (no q_t) AND late-stacked (with h1_q_t)
        sc_no_q = stack.score_arrays(pred_v["z_proc"], pred_v["z_ans"], q_t=None)
        q_val = np.array([float(r.get("h1_q_t", 0.5)) for r in val_recs], dtype=np.float64)
        sc_with_q = stack.score_arrays(pred_v["z_proc"], pred_v["z_ans"], q_t=q_val)

        report["val_probe_only"] = evaluate_v2_predictions(
            "stopper_v2_probe_only", val_recs, sc_no_q["proc_prob"], sc_no_q["ans_prob"],
            step_probs=pred_v["step_probs"], tau_stop=stack.params["tau_stop"],
            ms_per_check=pred_v["ms_per_check"], n_params=count_parameters(model), pre_ans_auroc=pre_auroc,
        )
        report["val_late_stack"] = evaluate_v2_predictions(
            "stopper_v2_late_stack", val_recs, sc_with_q["proc_prob"], sc_with_q["ans_prob"],
            step_probs=pred_v["step_probs"], tau_stop=stack.params["tau_stop"],
            ms_per_check=pred_v["ms_per_check"], n_params=count_parameters(model) + 8, pre_ans_auroc=pre_auroc,
        )

    if ckpt_path:
        save_stopper_v2(
            model,
            stack,
            ckpt_path,
            config={
                "kind": "dual_head_prompt_step_v2",
                "d_lm": d_lm,
                "n_layers": n_taps,
                "tap_layers": train_bundle.get("tap_layers"),
                "d_model": d_model,
                "nhead": nhead,
                "num_enc_layers": num_enc_layers,
                "dropout": dropout,
                "use_prompt_xattn": use_prompt_xattn,
                "temp_proc": temp_proc,
                "temp_ans": temp_ans,
                "optimal_tau_stop": stack.params["tau_stop"],
            },
        )
    return model, stack, report


def save_stopper_v2(
    model: DualHeadPromptStepStopper,
    stack: LateFusionStack,
    path: str,
    config: dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "config": config,
            "stack_params": stack.params,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_stopper_v2(
    path: str,
    map_location: str = "cpu",
) -> tuple[DualHeadPromptStepStopper, LateFusionStack, dict[str, Any]]:
    blob = torch.load(path, map_location=map_location, weights_only=False)
    cfg = blob["config"]
    model = DualHeadPromptStepStopper(
        d_lm=int(cfg["d_lm"]),
        n_layers=int(cfg.get("n_layers", 4)),
        d_model=int(cfg.get("d_model", 128)),
        nhead=int(cfg.get("nhead", 4)),
        num_enc_layers=int(cfg.get("num_enc_layers", 1)),
        dropout=float(cfg.get("dropout", 0.20)),
        use_prompt_xattn=bool(cfg.get("use_prompt_xattn", True)),
    )
    model.load_state_dict(blob["state_dict"])
    model.eval()
    stack = LateFusionStack(blob.get("stack_params"))
    return model, stack, cfg


# --------------------------------------------------------------------------- #
# 4. Inline KV-Hooked Batched Generator & Feature Extractor (0 extra passes!)
# --------------------------------------------------------------------------- #
def _build_token_char_ends(tok, gen_ids: list[int], max_chars: int) -> list[int]:
    """Compute exact cumulative character end positions for generated tokens up to max_chars."""
    ends: list[int] = []
    for k in range(len(gen_ids)):
        c_end = len(tok.decode(gen_ids[: k + 1], skip_special_tokens=False))
        ends.append(c_end)
        if c_end >= max_chars + 16:
            break
    return ends


def _assemble_draft_features_from_inline(
    tok,
    gen_ids: list[int],
    taps_cpu: torch.Tensor,   # [L_gen, M, d_lm] fp16
    ents_cpu: list[float],    # [L_gen]
    mrgs_cpu: list[float],    # [L_gen]
    prompt_h: torch.Tensor,   # [P, d_lm] fp16
    raw_text: str,
    steps: list[dict[str, Any]] | None = None,
    round_idx: int = 0,
    win_size: int = 8,
    max_wins: int = 64,
) -> dict[str, Any]:
    """Slice inline-captured per-token taps & free logit dynamics into Stopper v2 step features."""
    clean_draft, _ = strip_post_check_footer(raw_text)
    if steps is None:
        steps = parse_round_steps(clean_draft, strip_footer=False)

    L = int(taps_cpu.size(0))
    if L == 0 or not clean_draft:
        d_lm = int(prompt_h.size(-1))
        M = int(taps_cpu.size(1)) if taps_cpu.ndim == 3 else 4
        return {
            "clean_draft": clean_draft,
            "prompt_h": prompt_h,
            "step_h": torch.zeros(1, M, d_lm, dtype=torch.float16),
            "step_dyn": torch.zeros(1, 5, dtype=torch.float32),
            "step_types": torch.tensor([8], dtype=torch.long),
            "step_rounds": torch.tensor([round_idx], dtype=torch.long),
            "win_h": prompt_h[-1:],
            "n_draft_tokens": 0,
        }

    char_ends = _build_token_char_ends(tok, gen_ids[:L], max_chars=len(clean_draft))
    n_clean_toks = max(1, min(L, bisect.bisect_left(char_ends, len(clean_draft)) + 1))

    if not steps:
        end_idx = n_clean_toks - 1
        step_h = taps_cpu[end_idx : end_idx + 1]
        e_sl = ents_cpu[:n_clean_toks]
        m_sl = mrgs_cpu[:n_clean_toks]
        step_dyn = torch.tensor(
            [[float(np.mean(e_sl)), float(np.max(e_sl)), float(np.min(m_sl)), 1.0, math.log1p(n_clean_toks)]],
            dtype=torch.float32,
        )
        return {
            "clean_draft": clean_draft,
            "prompt_h": prompt_h,
            "step_h": step_h,
            "step_dyn": step_dyn,
            "step_types": torch.tensor([8], dtype=torch.long),
            "step_rounds": torch.tensor([round_idx], dtype=torch.long),
            "win_h": taps_cpu[:n_clean_toks, -1, :].float().mean(dim=0, keepdim=True).to(torch.float16),
            "n_draft_tokens": n_clean_toks,
        }

    step_h_list = []
    step_dyn_list = []
    step_types_list = []
    prev_last_h: torch.Tensor | None = None

    for sp in steps:
        c0 = int(sp["char_start"])
        c1 = max(c0 + 1, int(sp["char_end"]))
        ts = min(n_clean_toks - 1, bisect.bisect_right(char_ends, c0))
        te = max(ts + 1, min(n_clean_toks, bisect.bisect_left(char_ends, c1) + 1))
        end_idx = te - 1

        step_h_list.append(taps_cpu[end_idx])  # [M, d_lm] fp16

        e_sl = ents_cpu[ts:te]
        m_sl = mrgs_cpu[ts:te]
        mean_e = float(sum(e_sl) / len(e_sl)) if e_sl else 0.0
        max_e = float(max(e_sl)) if e_sl else 0.0
        min_m = float(min(m_sl)) if m_sl else 0.0

        cur_h = taps_cpu[end_idx, -1, :].float()
        if prev_last_h is not None:
            cos = float(F.cosine_similarity(cur_h.unsqueeze(0), prev_last_h.unsqueeze(0)).item())
            drift = 1.0 - cos
        else:
            drift = 1.0
        prev_last_h = cur_h
        step_dyn_list.append([mean_e, max_e, min_m, drift, math.log1p(max(1, te - ts))])
        step_types_list.append(int(sp["step_type_id"]))

    h_last_draft = taps_cpu[:n_clean_toks, -1, :]
    stride = max(win_size, (n_clean_toks + max_wins - 1) // max_wins)
    wins = [
        h_last_draft[ws : min(n_clean_toks, ws + stride)].float().mean(dim=0)
        for ws in range(0, n_clean_toks, stride)
    ]
    win_h = torch.stack(wins[:max_wins], dim=0).to(torch.float16)

    return {
        "clean_draft": clean_draft,
        "prompt_h": prompt_h,
        "step_h": torch.stack(step_h_list, dim=0),
        "step_dyn": torch.tensor(step_dyn_list, dtype=torch.float32),
        "step_types": torch.tensor(step_types_list, dtype=torch.long),
        "step_rounds": torch.full((len(step_h_list),), int(round_idx), dtype=torch.long),
        "win_h": win_h,
        "n_draft_tokens": n_clean_toks,
    }


class InlineBatchedExtractor:
    """Generates fresh-KV batches while capturing 4-layer step hidden states,
    prompt premise segments, exact token entropy/margin, and h1_q_t INLINE
    with ZERO extra forward passes and ZERO extra lm_head calls!
    Supports both standard `Qwen3ForCausalLM` (with PEFT LoRA) and `LoopedQwen3`
    with runtime-switchable depth `num_passes` and `loop_cd_omega`.
    """

    def __init__(
        self,
        model,
        tok,
        tap_layers: list[int] | None = None,
        max_len: int = 1280,
        num_passes: int | None = None,
        loop_cd_omega: float | None = None,
    ):
        self.model = model
        self.tok = tok
        self._is_looped = hasattr(model, "causallm") and hasattr(model, "workspace_entry")
        if self._is_looped:
            self.base_causal = model.causallm
        else:
            self.base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.tap_layers = tap_layers if tap_layers is not None else resolve_tap_layers(self.base_causal)
        self.n_taps = len(self.tap_layers)
        self.d_lm = int(self.base_causal.config.hidden_size)
        self.max_len = max_len
        self.num_passes = num_passes
        self.loop_cd_omega = loop_cd_omega

    @torch.no_grad()
    def generate_fresh_batch_with_features(
        self,
        prompt_strs: list[str],
        raw_prompts: list[str],
        caps: list[int],
        htoks: dict[str, Any],
        temp: float = 0.0,
        chunk_size: int = 256,
        cached_prompt_h: list[torch.Tensor | None] | None = None,
        use_alu: bool = False,
        num_passes: int | None = None,
        loop_cd_omega: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run ONE OOM-safe prealloc-KV batched generation capturing all Stopper v2 features inline."""
        B = len(prompt_strs)
        assert B == len(raw_prompts) == len(caps)
        if B == 0:
            return []

        eff_passes = self.num_passes if num_passes is None else num_passes
        eff_omega = self.loop_cd_omega if loop_cd_omega is None else loop_cd_omega

        dev = next(self.base_causal.parameters()).device
        pad_id = int(htoks["pad"])
        eos_id = int(htoks["eos"])
        check_last_id = htoks.get("check_last")
        final_ids = {htoks["final_sp"], htoks["final_raw"]}
        stop_ids = {eos_id, pad_id}

        p_seqs = [self.tok(ps, add_special_tokens=False)["input_ids"] for ps in prompt_strs]
        p_seqs = [s[: self.max_len - 32] for s in p_seqs]
        max_p = max(len(s) for s in p_seqs)
        pad_lens = [max_p - len(s) for s in p_seqs]
        p_ids = [[pad_id] * pad_lens[i] + p_seqs[i] for i in range(B)]
        p_mask = [[0] * pad_lens[i] + [1] * len(p_seqs[i]) for i in range(B)]
        full_p_ids = torch.tensor(p_ids, dtype=torch.long, device=dev)
        attn_mask = torch.tensor(p_mask, dtype=torch.long, device=dev)
        pos_ids = (attn_mask.cumsum(-1) - 1).clamp(min=0)
        next_pos = [len(s) for s in p_seqs]

        max_cap = max(caps)
        init_cap = max_p + max_cap + 16
        if self._is_looped:
            from looped_qwen3 import LoopedDynamicCache

            t_use = int(eff_passes if eff_passes is not None else self.model.cfg.num_passes)
            past_kv = LoopedDynamicCache(self.base_causal.config, num_passes=t_use)
        else:
            past_kv = _make_prealloc_cache(self.model, init_cap=init_cap)

        def _forward_step(in_ids: torch.Tensor, a_mask: torch.Tensor, p_ids_t: torch.Tensor, kv):
            if self._is_looped:
                o = self.model(
                    input_ids=in_ids,
                    attention_mask=a_mask,
                    position_ids=p_ids_t,
                    past_key_values=kv,
                    use_cache=True,
                    num_passes=eff_passes,
                    loop_cd_omega=eff_omega,
                    logits_to_keep=1,
                )
                return o["logits"], o["past_key_values"]
            o = self.model(
                input_ids=in_ids,
                attention_mask=a_mask,
                position_ids=p_ids_t,
                past_key_values=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            return o.logits, o.past_key_values

        # ---- 1. Chunked prefill + optional inline prompt_h capture (final RMSNorm) ----
        need_prompt_h = (cached_prompt_h is None) or any(x is None for x in cached_prompt_h)
        norm_mod = self.base_causal.model.norm
        prefill_h_chunks: list[torch.Tensor] = []
        handles = []
        if need_prompt_h:
            def _prefill_norm_hook(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                prefill_h_chunks.append(h.detach().to(dtype=torch.float16, device="cpu"))
            handles.append(norm_mod.register_forward_hook(_prefill_norm_hook))

        next_logits = None
        try:
            for s in range(0, max_p, chunk_size):
                e = min(s + chunk_size, max_p)
                c_mask = attn_mask[:, :e]
                all_pad = c_mask.sum(dim=1) == 0
                if bool(all_pad.any().item()):
                    c_mask = c_mask.clone()
                    c_mask[all_pad, 0] = 1
                step_logits, past_kv = _forward_step(full_p_ids[:, s:e], c_mask, pos_ids[:, s:e], past_kv)
                if e == max_p:
                    next_logits = step_logits[:, -1, :].clone()
        finally:
            for hdl in handles:
                hdl.remove()

        assert next_logits is not None

        # Extract per-lane prompt premise segment vectors from prefill_h_chunks
        prompt_h_list: list[torch.Tensor] = []
        if need_prompt_h:
            full_prefill_h = torch.cat(prefill_h_chunks, dim=1)  # [B, max_p, d_lm] CPU fp16
            del prefill_h_chunks
            for i in range(B):
                if cached_prompt_h is not None and cached_prompt_h[i] is not None:
                    prompt_h_list.append(cached_prompt_h[i])
                    continue
                h_i = full_prefill_h[i, pad_lens[i] :]  # [Lp_i, d_lm]
                ps = prompt_strs[i]
                rp = raw_prompts[i]
                off = ps.find(rp)
                segs = parse_prompt_segments(rp if off >= 0 else ps, max_segments=32)
                aligned = align_spans_to_tokens(ps, segs, self.tok, char_offset=max(0, off), total_tokens=len(p_seqs[i]))
                if aligned:
                    p_h = torch.stack(
                        [h_i[sp["tok_start"] : sp["tok_end"]].float().mean(dim=0) for sp in aligned], dim=0
                    ).to(torch.float16)
                else:
                    p_h = h_i[-1:]
                prompt_h_list.append(p_h)
            del full_prefill_h
        else:
            prompt_h_list = [x for x in cached_prompt_h]  # type: ignore

        # ---- 2. Batched KV decode with 4 lightweight inline tap hooks ----
        layers = self.base_causal.model.layers
        n_total_layers = len(layers)
        step_taps_buf: dict[int, torch.Tensor] = {}
        dec_handles = []

        def _make_tap_hook(slot: int):
            def _fn(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                step_taps_buf[slot] = h[:, -1, :].detach().to(dtype=torch.float16, device="cpu")
            return _fn

        for slot, l_idx in enumerate(self.tap_layers):
            if slot == self.n_taps - 1 and l_idx == n_total_layers - 1:
                dec_handles.append(norm_mod.register_forward_hook(_make_tap_hook(slot)))
            else:
                dec_handles.append(layers[l_idx].register_forward_hook(_make_tap_hook(slot)))

        out_ids: list[list[int]] = [[] for _ in range(B)]
        reasons: list[str] = ["max_new"] * B
        per_lane_taps: list[list[torch.Tensor]] = [[] for _ in range(B)]
        per_lane_ents: list[list[float]] = [[] for _ in range(B)]
        per_lane_mrgs: list[list[float]] = [[] for _ in range(B)]
        live = [s for s in range(B) if caps[s] > 0]

        pending_inj: list[list[int]] = [[] for _ in range(B)]
        alu_hits: list[int] = [0] * B
        alu_fired_len: list[int] = [-1] * B
        if use_alu:
            from symbolic_alu import check_alu_trigger

        try:
            for step_idx in range(max_cap):
                live = [s for s in live if len(out_ids[s]) < caps[s]]
                if not live:
                    break
                if step_idx > 0 and step_idx % 32 == 0 and dev.type == "cuda":
                    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 700_000_000:
                        torch.cuda.empty_cache()

                live_t = torch.tensor(live, dtype=torch.long, device=dev)
                live_lg = next_logits.index_select(0, live_t).float()  # [n_live, V]

                # Exact predictive entropy & top1-top2 margin for FREE (zero extra lm_head!)
                logp = F.log_softmax(live_lg, dim=-1)
                ent_vec = (-(logp.exp() * logp).sum(dim=-1)).cpu().tolist()
                top2 = live_lg.topk(2, dim=-1).values
                mrg_vec = (top2[:, 0] - top2[:, 1]).cpu().tolist()
                del logp, top2

                step_lanes: list[tuple[int, int, float, float, bool]] = []
                samp_pos: list[int] = []
                for idx_l, s in enumerate(live):
                    if pending_inj[s]:
                        step_lanes.append((s, pending_inj[s].pop(0), float(ent_vec[idx_l]), float(mrg_vec[idx_l]), True))
                    else:
                        samp_pos.append(idx_l)

                if samp_pos:
                    sp_t = torch.tensor(samp_pos, dtype=torch.long, device=dev)
                    sampled = _sample_next_tokens_batch(live_lg.index_select(0, sp_t), temp=temp)
                    for idx_l, tid in zip(samp_pos, sampled):
                        s = live[idx_l]
                        ev, mv = float(ent_vec[idx_l]), float(mrg_vec[idx_l])
                        if tid in stop_ids:
                            reasons[s] = "eos"
                            continue
                        if final_ids and tid in final_ids and out_ids[s]:
                            if "ANS:" in self.tok.decode(out_ids[s], skip_special_tokens=False):
                                reasons[s] = "final_direct"
                                continue
                        step_lanes.append((s, tid, ev, mv, False))
                del live_lg

                if not step_lanes:
                    break

                step_map = {s: (tid, ev, mv) for s, tid, ev, mv, _ in step_lanes}
                step_ids, step_mask, step_pos = [], [], []
                for s in range(B):
                    if s in step_map:
                        tid, ev, mv = step_map[s]
                        out_ids[s].append(tid)
                        per_lane_ents[s].append(ev)
                        per_lane_mrgs[s].append(mv)
                        step_ids.append([tid])
                        step_mask.append([1])
                        step_pos.append([next_pos[s]])
                        next_pos[s] += 1
                    else:
                        step_ids.append([pad_id])
                        step_mask.append([0])
                        step_pos.append([0])

                attn_mask = torch.cat([attn_mask, torch.tensor(step_mask, dtype=torch.long, device=dev)], dim=1)
                step_taps_buf.clear()
                step_logits, past_kv = _forward_step(
                    torch.tensor(step_ids, dtype=torch.long, device=dev),
                    attn_mask,
                    torch.tensor(step_pos, dtype=torch.long, device=dev),
                    past_kv,
                )

                # Record [M, d_lm] fp16 tap for each active lane
                stacked = torch.stack([step_taps_buf[slot] for slot in range(self.n_taps)], dim=1)  # [B, M, d_lm]
                for s, _, _, _, _ in step_lanes:
                    per_lane_taps[s].append(stacked[s])

                if len(step_lanes) == B:
                    next_logits = step_logits[:, -1, :].clone()
                else:
                    for s, _, _, _, _ in step_lanes:
                        next_logits[s] = step_logits[s, -1, :]

                next_live: list[int] = []
                for s, tid, _, _, is_inj in step_lanes:
                    done_s = False
                    if (not is_inj) and (check_last_id is None or tid == check_last_id):
                        r_text = self.tok.decode(out_ids[s], skip_special_tokens=False)
                        ans_pos = r_text.rfind("ANS:")
                        if ans_pos != -1 and "CHECK:" in r_text[ans_pos:]:
                            reasons[s] = "check"
                            done_s = True
                    if (not done_s) and use_alu and (not is_inj) and (not pending_inj[s]) and len(out_ids[s]) > alu_fired_len[s]:
                        t_str = self.tok.decode([tid], skip_special_tokens=False)
                        if t_str.endswith("="):
                            r_text_alu = self.tok.decode(out_ids[s], skip_special_tokens=False)
                            inj_str = check_alu_trigger(r_text_alu)
                            if inj_str:
                                inj_ids = self.tok(inj_str, add_special_tokens=False)["input_ids"]
                                if inj_ids:
                                    pending_inj[s].extend(inj_ids)
                                    alu_fired_len[s] = len(out_ids[s])
                                    alu_hits[s] += 1
                    if not done_s:
                        next_live.append(s)
                live = next_live
        finally:
            for hdl in dec_handles:
                hdl.remove()

        # Extract h1_q_t right from final next_logits
        true_id = int(htoks["true_sp"])
        contra_id = int(htoks["contra_0"])
        results: list[dict[str, Any]] = []
        for s in range(B):
            lt = float(next_logits[s, true_id].float().item())
            lc = float(next_logits[s, contra_id].float().item())
            q_t = float(torch.sigmoid(torch.tensor(lt - lc)).item())
            raw_txt = self.tok.decode(out_ids[s], skip_special_tokens=False)
            taps_s = (
                torch.stack(per_lane_taps[s], dim=0)
                if per_lane_taps[s]
                else torch.zeros(0, self.n_taps, self.d_lm, dtype=torch.float16)
            )
            feats = _assemble_draft_features_from_inline(
                self.tok,
                out_ids[s],
                taps_s,
                per_lane_ents[s],
                per_lane_mrgs[s],
                prompt_h_list[s],
                raw_txt,
                round_idx=0,
            )
            results.append({
                "raw_text": raw_txt,
                "clean_draft": feats["clean_draft"],
                "stop_reason": reasons[s],
                "h1_q_t": q_t,
                "alu_hits": int(alu_hits[s]),
                "n_gen_toks": len(out_ids[s]),
                "feats": feats,
            })

        del past_kv, attn_mask, next_logits
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return results


# --------------------------------------------------------------------------- #
# 5. Live Scoring + Adaptive Bo4 & wMV@4 Inference Helpers
# --------------------------------------------------------------------------- #
@torch.no_grad()
def score_inline_draft_v2(
    model: DualHeadPromptStepStopper,
    stack: LateFusionStack,
    feats: dict[str, Any],
    h1_q_t: float | None = None,
    family: str = "other",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Score a draft in ~1.0 ms from inline-captured features (zero extra LLM forward!)."""
    t0 = time.time()
    dev = device or next(model.parameters()).device
    rec = {
        "task_id": "__live__",
        "family": family,
        "family_id": FAMILY_TO_ID.get(family, FAMILY_TO_ID["other"]),
        "round_idx": 0,
        "round_valid": 0,
        "ans_correct": 0,
        "action_label": 0,
        "cur_round_offset": 0,
        "n_draft_tokens": int(feats["n_draft_tokens"]),
        "n_cur_steps": int(feats["step_h"].size(0)),
        "step_h": feats["step_h"],
        "step_dyn": feats["step_dyn"],
        "step_types": feats["step_types"],
        "step_rounds": torch.zeros_like(feats["step_rounds"]),
        "step_valid": torch.full((feats["step_h"].size(0),), -1, dtype=torch.long),
    }
    b = collate_v2_batch([rec], {"__live__": feats["prompt_h"]}, device=dev)
    out = model(b)
    zp = float(out["proc_logit"][0].item())
    za = float(out["ans_logit"][0].item())
    fused = stack.score_one(zp, za, q_t=h1_q_t)
    no_q = stack.score_one(zp, za, q_t=None)
    sp = torch.sigmoid(out["step_logits"][0]).detach().cpu().tolist()
    min_sp = min(sp) if sp else fused["proc_prob"]
    return {
        "z_proc": zp,
        "z_ans": za,
        "proc_prob": fused["proc_prob"],
        "ans_prob": fused["ans_prob"],
        "probe_proc_prob": no_q["proc_prob"],
        "probe_ans_prob": no_q["ans_prob"],
        "min_step_prob": float(min_sp),
        "step_probs": sp,
        "ms": round(1000.0 * (time.time() - t0), 3),
    }


def select_best_candidate(
    candidates: list[dict[str, Any]],
    score_key: str = "ans_prob",
    mode: str = "wmv",
) -> dict[str, Any]:
    """Select best draft among K fresh-KV candidates (`argmax`, `mv`, or `wmv`)."""
    assert candidates
    if mode == "argmax" or len(candidates) == 1:
        return max(candidates, key=lambda c: float(c[score_key]))
    if mode == "mv":
        cnt = Counter(c["ans_key"] for c in candidates if c.get("ans_key"))
        if not cnt:
            return max(candidates, key=lambda c: float(c[score_key]))
        best_k = max(
            cnt.items(),
            key=lambda kv: (kv[1], max(float(c[score_key]) for c in candidates if c.get("ans_key") == kv[0])),
        )[0]
        return max([c for c in candidates if c.get("ans_key") == best_k], key=lambda c: float(c[score_key]))
    if mode in ("wmv", "wmv2"):
        gamma = 2.0 if mode == "wmv2" else 1.0
        wt: dict[str, float] = defaultdict(float)
        for c in candidates:
            ak = c.get("ans_key")
            if ak:
                wt[ak] += max(1e-4, float(c[score_key])) ** gamma
        if not wt:
            return max(candidates, key=lambda c: float(c[score_key]))
        best_k = max(wt.items(), key=lambda kv: kv[1])[0]
        return max([c for c in candidates if c.get("ans_key") == best_k], key=lambda c: float(c[score_key]))
    raise ValueError(f"Unknown selection mode: {mode!r}")


def load_bbh_ood_tasks_fixed(limit: int = 40, seed: int = 999) -> list[dict]:
    """Fixed BBH OOD loader (`eval.datasets.load_category('bbh')` uses `'question'`, not `'prompt'`)."""
    from eval import datasets as D

    items = D.load_category("bbh", limit=limit, seed=seed, difficulty="hard")
    out = []
    for it in items:
        q = it.get("prompt") or it["question"]
        out.append({
            "id": str(it.get("id", f"bbh-{len(out)}")),
            "family": "bbh",
            "subfamily": "bbh",
            "difficulty": "hard",
            "split": "ood_bbh",
            "prompt": q,
            "question": q,
            "gold": it["gold"],
            "meta": it.get("meta", {}),
            "answer_type": it.get("answer_type", "choice"),
            "valid_choices": it.get("valid_choices", "ABCDEF"),
            "category": "bbh",
            "messages_mode2": [
                {"role": "system", "content": SYS_MODE2_HALTING},
                {"role": "user", "content": q},
            ],
        })
    return out
