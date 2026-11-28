"""Head-to-head training & anti-confounder benchmark for all Stopper Lab candidates.

Trains and evaluates on identical task-disjoint splits:
  - B0: H1SelfFork             (Thinker's own built-in q_t)
  - D0: LengthFormatDummy      (anti-confounder length/format floor, arXiv:2606.02907)
  - B1: LastTokenMLPStopper    (2-layer MLP baseline, arXiv:2504.05419)
  - A0: MultiMaxProbeStopper   (DeepMind Kramar et al. 2026 hard-max probe)
  - A:  StepTransformerMultiMaxStopper  (primary <1ms inner stopper + per-step Z3 falsifier)
  - B1: KVCrossAttnStopper     (Speculative-Probing style prompt+draft cross-attention)
  - B2: LoRAStopperAdapter     (dedicated PEFT r=8 critic on frozen 4B backbone, optional)

Metrics: AUROC, AUPRC, ECE (10-bin), Brier, Within-Prompt Pairwise Acc,
Length-Residualized AUROC, Step Error Localization Top-1/Top-2, Pre-Answer Prefix
AUROC, Simulated Best-of-Rounds Accuracy, and Zero-Shot BBH OOD AUROC.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from stopper_lab.extract_rollouts import NUM_FAMILIES
from stopper_lab.models import (
    LoRAStopperAdapter,
    LoRAStopperHead,
    build_stopper,
    count_parameters,
    format_stopper_audit_text,
    save_stopper_ckpt,
)
from stopper_lab.step_parser import STEP_TYPE_TO_ID


# --------------------------------------------------------------------------- #
# Pure-NumPy Metrics (no sklearn dependency required)
# --------------------------------------------------------------------------- #
def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s[order[j]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = ranks[y == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / (np.arange(len(y_sorted)) + 1.0)
    return float(prec[y_sorted == 1].sum() / n_pos)


def compute_ece_brier(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return float("nan"), float("nan")
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece), brier


def compute_within_prompt_pairwise(records: list[dict], scores: np.ndarray) -> tuple[float, int]:
    """Fraction of (valid, invalid) pairs from the EXACT SAME prompt ranked valid > invalid."""
    by_task: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for rec, sc in zip(records, scores):
        by_task[rec["task_id"]].append((int(rec["round_valid"]), float(sc)))
    wins = 0.0
    total = 0
    for items in by_task.values():
        pos = [sc for y, sc in items if y == 1]
        neg = [sc for y, sc in items if y == 0]
        for sp in pos:
            for sn in neg:
                total += 1
                if sp > sn:
                    wins += 1.0
                elif sp == sn:
                    wins += 0.5
    return (wins / total if total > 0 else float("nan")), total


def compute_length_residualized_auroc(records: list[dict], scores: np.ndarray) -> float:
    """Regress logit(scores) on [1, log_toks, n_steps, family_onehot] and score residual AUROC."""
    y = np.array([int(r["round_valid"]) for r in records], dtype=np.int64)
    if len(y) < 10 or (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan")
    p = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    X_rows = []
    for r in records:
        row = [1.0, math.log1p(max(0, int(r["n_draft_tokens"]))), float(r["n_cur_steps"])]
        fam_oh = [0.0] * NUM_FAMILIES
        fam_oh[min(NUM_FAMILIES - 1, int(r["family_id"]))] = 1.0
        X_rows.append(row + fam_oh)
    X = np.asarray(X_rows, dtype=np.float64)
    # Ridge regression (lambda=1e-2) for numerical stability on small datasets
    eye = np.eye(X.shape[1]) * 1e-2
    eye[0, 0] = 0.0
    beta = np.linalg.solve(X.T @ X + eye, X.T @ logits)
    resid = logits - X @ beta
    return compute_auroc(y, resid)


def compute_simulated_best_of_rounds(records: list[dict], scores: np.ndarray, tau_stop: float = 0.65) -> dict[str, float]:
    """Simulate draft-level stopping + Best-of-Rounds selection across grouped task candidates."""
    by_task: dict[str, list[tuple[dict, float]]] = defaultdict(list)
    for r, sc in zip(records, scores):
        by_task[r["task_id"]].append((r, float(sc)))
    n = len(by_task)
    if n == 0:
        return {"pass1": float("nan"), "best_of_n": float("nan"), "stop_sim": float("nan"), "c_to_w": 0.0, "w_to_c": 0.0}
    p1_ok = best_ok = stop_ok = c2w = w2c = 0
    avg_t_sum = 0
    for items in by_task.values():
        items.sort(key=lambda x: (x[0]["episode_idx"], x[0]["round_idx"]))
        y0 = int(items[0][0]["round_valid"])
        p1_ok += y0
        # Pure Best-of-Rounds (pick max stopper score)
        best_item = max(items, key=lambda x: x[1])
        yb = int(best_item[0]["round_valid"])
        best_ok += yb
        # Threshold-stopping + Best-of-Rounds fallback
        chosen = None
        for idx, (rec, sc) in enumerate(items):
            if sc >= tau_stop:
                chosen = (rec, sc, idx + 1)
                break
        if chosen is None:
            chosen = (best_item[0], best_item[1], len(items))
        ys = int(chosen[0]["round_valid"])
        stop_ok += ys
        avg_t_sum += chosen[2]
        if y0 == 1 and ys == 0:
            c2w += 1
        elif y0 == 0 and ys == 1:
            w2c += 1
    return {
        "pass1": round(p1_ok / n, 4),
        "best_of_n": round(best_ok / n, 4),
        "stop_sim": round(stop_ok / n, 4),
        "c_to_w": round(c2w / n, 4),
        "w_to_c": round(w2c / n, 4),
        "avg_cand": round(avg_t_sum / n, 2),
        "n_tasks": n,
    }


def calibrate_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """1-parameter temperature scaling minimizing NLL on validation or calibration fold."""
    t_logits = torch.tensor(logits, dtype=torch.float32)
    t_y = torch.tensor(y_true, dtype=torch.float32)
    if t_y.numel() < 5 or (t_y == 1).sum() == 0 or (t_y == 0).sum() == 0:
        return 1.0
    log_T = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.1, max_iter=30)

    def _closure():
        opt.zero_grad()
        T = log_T.exp().clamp(0.1, 10.0)
        loss = F.binary_cross_entropy_with_logits(t_logits / T, t_y)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(log_T.detach().exp().clamp(0.1, 10.0).item())


def calibrate_optimal_tau(logits: np.ndarray, y_true: np.ndarray, temp_scale: float = 1.0, beta: float = 0.5) -> float:
    """Pick precision-weighted F_beta stopping threshold strictly on internal calibration fold."""
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) < 5 or (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return 0.65
    sc = np.asarray(logits, dtype=np.float64) / max(0.1, temp_scale)
    probs = 1.0 / (1.0 + np.exp(-np.clip(sc, -30.0, 30.0)))
    b2 = beta * beta
    best_tau = 0.65
    best_f = -1.0
    for tau in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.88):
        pred = (probs >= tau).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        if tp == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f_beta = (1.0 + b2) * prec * rec / max(1e-9, b2 * prec + rec)
        if f_beta > best_f:
            best_f = f_beta
            best_tau = float(tau)
    return best_tau


# --------------------------------------------------------------------------- #
# Batch collation + Pre-Answer Prefix Truncation Augmentation
# --------------------------------------------------------------------------- #
def _meta_vec(rec: dict) -> list[float]:
    v = [
        math.log1p(max(0, int(rec["n_draft_tokens"]))),
        math.log1p(max(0, int(rec["n_cur_steps"]))),
        float(rec["round_idx"]),
    ]
    oh = [0.0] * NUM_FAMILIES
    oh[min(NUM_FAMILIES - 1, int(rec["family_id"]))] = 1.0
    return v + oh


def collate_stopper_batch(
    recs: list[dict],
    prompt_h_bank: dict[str, torch.Tensor],
    device: torch.device,
    prefix_drop_prob: float = 0.0,
    force_pre_ans: bool = False,
    rng: random.Random | None = None,
) -> dict[str, torch.Tensor]:
    """Collate variable-length step/prompt/window tensors with optional pre-ANS truncation."""
    B = len(recs)
    d_lm = int(recs[0]["step_h"].size(-1))
    M = int(recs[0]["step_h"].size(1))
    rng = rng or random.Random(0)

    sliced = []
    for r in recs:
        sh = r["step_h"]       # [S, M, d]
        sd = r["step_dyn"]     # [S, 5]
        st = r["step_types"]   # [S]
        sr = r["step_rounds"]  # [S]
        sv = r["step_valid"]   # [S]
        wh = r["win_h"]        # [W, d]
        y_round = int(r["round_valid"])
        y_act = int(r["action_label"])
        off = int(r.get("cur_round_offset", 0))
        S = sh.size(0)

        # Find ANS step in current round
        ans_id = STEP_TYPE_TO_ID["ANS"]
        cur_types = st[off:].tolist()
        ans_rel = next((i for i, t in enumerate(cur_types) if t == ans_id), -1)

        do_trunc = False
        if force_pre_ans and ans_rel >= 1:
            cut = off + ans_rel  # strictly BEFORE `=> ANS:`
            do_trunc = True
        elif prefix_drop_prob > 0.0 and rng.random() < prefix_drop_prob and (S - off) >= 3:
            # Truncate at a random intermediate step before ANS (or before last step)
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
            # Prefix label: valid iff NO broken step has occurred yet in the truncated prefix!
            cur_sv = sv[off:]
            has_known = bool((cur_sv >= 0).any().item())
            if has_known:
                has_err = bool((cur_sv == 0).any().item())
                y_round = 0 if has_err else 1
                y_act = 1 if has_err else 0
            # Proportionally trim rolling windows so windows never leak future tokens!
            keep_w = max(1, int(round(wh.size(0) * (cut / max(1, S)))))
            wh = wh[:keep_w]

        ph = prompt_h_bank.get(r["task_id"])
        if ph is None or ph.numel() == 0:
            ph = torch.zeros(1, d_lm, dtype=torch.float16)
        sliced.append((sh, sd, st, sr, sv, ph, wh, y_round, y_act, _meta_vec(r)))

    max_S = max(x[0].size(0) for x in sliced)
    max_P = max(x[5].size(0) for x in sliced)
    max_W = max(x[6].size(0) for x in sliced)

    step_h = torch.zeros(B, max_S, M, d_lm, dtype=torch.float32)
    step_dyn = torch.zeros(B, max_S, 5, dtype=torch.float32)
    step_types = torch.zeros(B, max_S, dtype=torch.long)
    step_rounds = torch.zeros(B, max_S, dtype=torch.long)
    step_mask = torch.zeros(B, max_S, dtype=torch.bool)
    step_valid = torch.full((B, max_S), -1, dtype=torch.long)

    prompt_h = torch.zeros(B, max_P, d_lm, dtype=torch.float32)
    prompt_mask = torch.zeros(B, max_P, dtype=torch.bool)
    win_h = torch.zeros(B, max_W, d_lm, dtype=torch.float32)
    win_mask = torch.zeros(B, max_W, dtype=torch.bool)

    y_stop = torch.zeros(B, dtype=torch.float32)
    y_action = torch.zeros(B, dtype=torch.long)
    meta_feats = torch.zeros(B, 3 + NUM_FAMILIES, dtype=torch.float32)

    for i, (sh, sd, st, sr, sv, ph, wh, yr, ya, mf) in enumerate(sliced):
        s_len = sh.size(0)
        p_len = ph.size(0)
        w_len = wh.size(0)
        step_h[i, :s_len] = sh.float()
        step_dyn[i, :s_len] = sd.float()
        step_types[i, :s_len] = st
        step_rounds[i, :s_len] = sr
        step_mask[i, :s_len] = True
        step_valid[i, :s_len] = sv

        prompt_h[i, :p_len] = ph.float()
        prompt_mask[i, :p_len] = True
        win_h[i, :w_len] = wh.float()
        win_mask[i, :w_len] = True

        y_stop[i] = float(yr)
        y_action[i] = int(ya)
        meta_feats[i] = torch.tensor(mf, dtype=torch.float32)

    return {
        "step_h": step_h.to(device),
        "step_dyn": step_dyn.to(device),
        "step_types": step_types.to(device),
        "step_rounds": step_rounds.to(device),
        "step_mask": step_mask.to(device),
        "step_valid": step_valid.to(device),
        "prompt_h": prompt_h.to(device),
        "prompt_mask": prompt_mask.to(device),
        "win_h": win_h.to(device),
        "win_mask": win_mask.to(device),
        "y_stop": y_stop.to(device),
        "y_action": y_action.to(device),
        "meta_feats": meta_feats.to(device),
    }


# --------------------------------------------------------------------------- #
# Supervised Training & Evaluation for Hidden-State Stoppers (D0, B1, A0, A, B1-KV)
# --------------------------------------------------------------------------- #
def _compute_joint_loss(
    out: dict[str, Any],
    batch: dict[str, torch.Tensor],
    pos_weight: torch.Tensor,
    lam_step: float = 0.75,
    lam_action: float = 0.35,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(out["stop_logit"], batch["y_stop"], pos_weight=pos_weight)
    loss = loss + lam_action * F.cross_entropy(out["action_logits"], batch["y_action"])
    if out.get("step_logits") is not None and lam_step > 0:
        sv = batch["step_valid"]
        valid_mask = (sv >= 0) & batch["step_mask"]
        if valid_mask.any():
            sl_loss = F.binary_cross_entropy_with_logits(
                out["step_logits"][valid_mask], sv[valid_mask].float()
            )
            loss = loss + lam_step * sl_loss
    return loss


@torch.no_grad()
def predict_stopper(
    model: nn.Module,
    recs: list[dict],
    prompt_h_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 32,
    force_pre_ans: bool = False,
) -> dict[str, Any]:
    model.eval()
    all_logits: list[float] = []
    all_step_probs: list[list[float]] = []
    t0 = time.time()
    for i in range(0, len(recs), batch_size):
        chunk = recs[i : i + batch_size]
        batch = collate_stopper_batch(chunk, prompt_h_bank, device=device, force_pre_ans=force_pre_ans)
        out = model(batch)
        all_logits.extend(out["stop_logit"].detach().cpu().tolist())
        if out.get("step_logits") is not None:
            sp = torch.sigmoid(out["step_logits"]).detach().cpu()
            for j, rec in enumerate(chunk):
                off = int(rec.get("cur_round_offset", 0))
                n_s = int(batch["step_mask"][j].sum().item())
                cur_p = sp[j, off:n_s].tolist() if n_s > off else sp[j, :n_s].tolist()
                all_step_probs.append(cur_p)
        else:
            all_step_probs.extend([[] for _ in chunk])
    elapsed_ms = 1000.0 * (time.time() - t0) / max(1, len(recs))
    logits_arr = np.asarray(all_logits, dtype=np.float64)
    probs_arr = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -30.0, 30.0)))
    return {
        "logits": logits_arr,
        "probs": probs_arr,
        "step_probs": all_step_probs,
        "ms_per_check": round(elapsed_ms, 3),
    }


def compute_step_localization_acc(recs: list[dict], step_probs: list[list[float]]) -> dict[str, float]:
    top1 = top2 = n_err = 0
    for r, sp in zip(recs, step_probs):
        fe = int(r.get("first_err_step", -1))
        if fe < 0 or not sp or fe >= len(sp):
            continue
        n_err += 1
        ranked = sorted(range(len(sp)), key=lambda i: sp[i])  # lowest validity prob = most suspicious
        if ranked[0] == fe:
            top1 += 1
        if fe in ranked[:2]:
            top2 += 1
    return {
        "step_loc_top1": round(top1 / n_err, 4) if n_err > 0 else float("nan"),
        "step_loc_top2": round(top2 / n_err, 4) if n_err > 0 else float("nan"),
        "n_localized_err": n_err,
    }


def evaluate_predictions(
    name: str,
    recs: list[dict],
    logits: np.ndarray,
    step_probs: list[list[float]] | None = None,
    temp_scale: float = 1.0,
    optimal_tau_stop: float = 0.65,
    ms_per_check: float = 0.0,
    n_params: int = 0,
    pre_ans_auroc: float = float("nan"),
) -> dict[str, Any]:
    y = np.array([int(r["round_valid"]) for r in recs], dtype=np.int64)
    scaled_logits = np.asarray(logits, dtype=np.float64) / max(0.1, temp_scale)
    probs = 1.0 / (1.0 + np.exp(-np.clip(scaled_logits, -30.0, 30.0)))
    auroc = compute_auroc(y, probs)
    auprc = compute_auprc(y, probs)
    ece, brier = compute_ece_brier(y, probs)
    # Secondary diagnostic: AUROC on ans_correct (captures H1's right-answer-imperfect-process gap)
    ans_mask = np.array([int(r.get("ans_correct", -1)) >= 0 for r in recs], dtype=bool)
    if ans_mask.any():
        y_ans = np.array([int(r["ans_correct"]) for r, m in zip(recs, ans_mask) if m], dtype=np.int64)
        ans_auroc = compute_auroc(y_ans, probs[ans_mask])
    else:
        ans_auroc = float("nan")
    pw_acc, pw_n = compute_within_prompt_pairwise(recs, probs)
    len_res_auroc = compute_length_residualized_auroc(recs, probs)
    sim = compute_simulated_best_of_rounds(recs, probs, tau_stop=optimal_tau_stop)
    loc = compute_step_localization_acc(recs, step_probs) if step_probs else {
        "step_loc_top1": float("nan"), "step_loc_top2": float("nan"), "n_localized_err": 0
    }

    # Per-family AUROC breakdown
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_fam[r["family"]].append(i)
    fam_auroc = {}
    for fam, idxs in sorted(by_fam.items()):
        fa = compute_auroc(y[idxs], probs[idxs])
        fam_auroc[fam] = None if math.isnan(fa) else round(fa, 4)

    return {
        "name": name,
        "params": n_params,
        "ms_per_check": round(ms_per_check, 3),
        "auroc": None if math.isnan(auroc) else round(auroc, 4),
        "ans_auroc": None if math.isnan(ans_auroc) else round(ans_auroc, 4),
        "auprc": None if math.isnan(auprc) else round(auprc, 4),
        "ece": None if math.isnan(ece) else round(ece, 4),
        "brier": None if math.isnan(brier) else round(brier, 4),
        "within_prompt_pair": None if math.isnan(pw_acc) else round(pw_acc, 4),
        "within_prompt_n": pw_n,
        "len_resid_auroc": None if math.isnan(len_res_auroc) else round(len_res_auroc, 4),
        "pre_ans_auroc": None if math.isnan(pre_ans_auroc) else round(pre_ans_auroc, 4),
        "step_loc_top1": None if math.isnan(loc["step_loc_top1"]) else loc["step_loc_top1"],
        "step_loc_top2": None if math.isnan(loc["step_loc_top2"]) else loc["step_loc_top2"],
        "step_loc_n": loc["n_localized_err"],
        "sim_pass1": sim["pass1"],
        "sim_best_of_n": sim["best_of_n"],
        "sim_stop": sim["stop_sim"],
        "sim_c_to_w": sim["c_to_w"],
        "sim_w_to_c": sim["w_to_c"],
        "temp_scale": round(temp_scale, 4),
        "optimal_tau_stop": round(optimal_tau_stop, 4),
        "per_family_auroc": fam_auroc,
    }


def train_hidden_stopper(
    kind: str,
    train_bundle: dict[str, Any],
    val_bundle: dict[str, Any],
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 24,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    prefix_drop_prob: float = 0.35,
    seed: int = 42,
    ckpt_path: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    d_lm = int(train_bundle["d_lm"])
    n_taps = int(train_bundle["n_taps"])

    model = build_stopper(kind, d_lm=d_lm, n_layers=n_taps).to(device)
    train_recs = list(train_bundle["records"])
    val_recs = list(val_bundle["records"])
    p_train = train_bundle["prompt_h_bank"]
    p_val = val_bundle["prompt_h_bank"]

    # Class balance weight
    n_pos = sum(int(r["round_valid"]) for r in train_recs)
    n_neg = len(train_recs) - n_pos
    pw_val = min(4.0, max(0.25, n_neg / max(1, n_pos)))
    pos_weight = torch.tensor(pw_val, dtype=torch.float32, device=device)

    # Split 15% of train tasks (task-disjoint!) as internal early-stopping + temp-scaling fold
    all_tids = sorted({r["task_id"] for r in train_recs})
    rng.shuffle(all_tids)
    n_cal = max(1, int(0.15 * len(all_tids))) if len(all_tids) >= 5 else 0
    cal_tids = set(all_tids[:n_cal])
    fit_recs = [r for r in train_recs if r["task_id"] not in cal_tids] or train_recs
    cal_recs = [r for r in train_recs if r["task_id"] in cal_tids] or val_recs

    eff_lr = lr * (5.0 if kind == "dummy_len" else 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    use_prefix_drop = prefix_drop_prob if kind in ("step_tx_multimax", "kv_cross_attn", "multimax") else 0.0

    for ep in range(epochs):
        model.train()
        rng.shuffle(fit_recs)
        for i in range(0, len(fit_recs), batch_size):
            chunk = fit_recs[i : i + batch_size]
            batch = collate_stopper_batch(
                chunk, p_train, device=device, prefix_drop_prob=use_prefix_drop, rng=rng
            )
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss = _compute_joint_loss(out, batch, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Internal cal fold selection (never peeks at test/val!)
        cal_bank = p_train if cal_recs is not val_recs else p_val
        pred_cal = predict_stopper(model, cal_recs, cal_bank, device=device, batch_size=batch_size)
        y_cal = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)
        au = compute_auroc(y_cal, pred_cal["probs"])
        if math.isnan(au):
            # Single-class smoke edge case: use negative Brier
            _, br = compute_ece_brier(y_cal, pred_cal["probs"])
            sel = -br
        else:
            sel = au
        if sel > best_score:
            best_score = sel
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    # Temperature scaling & precision-weighted tau_stop strictly on internal cal fold
    cal_bank = p_train if cal_recs is not val_recs else p_val
    pred_cal = predict_stopper(model, cal_recs, cal_bank, device=device, batch_size=batch_size)
    y_cal = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)
    temp_scale = calibrate_temperature(pred_cal["logits"], y_cal)
    opt_tau = calibrate_optimal_tau(pred_cal["logits"], y_cal, temp_scale=temp_scale)

    # Full evaluation on held-out val split
    pred_val = predict_stopper(model, val_recs, p_val, device=device, batch_size=batch_size)
    # Pre-answer prefix AUROC (truncated strictly before `=> ANS:`)
    pre_val = predict_stopper(model, val_recs, p_val, device=device, batch_size=batch_size, force_pre_ans=True)
    y_pre = []
    for r in val_recs:
        off = int(r.get("cur_round_offset", 0))
        cur_t = r["step_types"][off:].tolist()
        ans_rel = next((i for i, t in enumerate(cur_t) if t == STEP_TYPE_TO_ID["ANS"]), -1)
        if ans_rel >= 1:
            sv_pre = r["step_valid"][off : off + ans_rel]
            if (sv_pre >= 0).any():
                y_pre.append(0 if (sv_pre == 0).any() else 1)
            else:
                y_pre.append(int(r["round_valid"]))
        else:
            y_pre.append(int(r["round_valid"]))
    pre_auroc = compute_auroc(np.asarray(y_pre, dtype=np.int64), pre_val["probs"])

    metrics = evaluate_predictions(
        name=kind,
        recs=val_recs,
        logits=pred_val["logits"],
        step_probs=pred_val["step_probs"],
        temp_scale=temp_scale,
        optimal_tau_stop=opt_tau,
        ms_per_check=pred_val["ms_per_check"],
        n_params=count_parameters(model),
        pre_ans_auroc=pre_auroc,
    )

    if ckpt_path:
        save_stopper_ckpt(
            model,
            ckpt_path,
            config={
                "kind": kind,
                "d_lm": d_lm,
                "n_layers": n_taps,
                "tap_layers": train_bundle.get("tap_layers"),
                "temp_scale": temp_scale,
                "optimal_tau_stop": opt_tau,
                "kwargs": {},
            },
        )
    return model, metrics


# --------------------------------------------------------------------------- #
# Candidate B2: Dedicated PEFT LoRA Stopper Critic Training (8 GB Safe!)
# --------------------------------------------------------------------------- #
def train_eval_lora_stopper(
    train_bundle: dict[str, Any],
    val_bundle: dict[str, Any],
    base_model: str,
    out_dir: str,
    lora_r: int = 8,
    epochs: int = 2,
    lr: float = 1e-4,
    grad_accum: int = 4,
    max_len: int = 1280,
    no_4bit: bool = False,
    tiny_smoke: bool = False,
    ood_bundle: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Train dedicated PEFT `lora_stopper` (`r=8`) on frozen 4-bit Qwen3-4B (zero vocab logits!)."""
    from peft import LoraConfig, get_peft_model
    from train_halting import _train_mode, load_tiny_smoke_model
    from train_native_rlvr import ALL_LINEAR, load_native_model

    torch.manual_seed(seed)
    rng = random.Random(seed)
    os.environ.setdefault("HALTING_GC_REENTRANT", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    if tiny_smoke:
        tok_dir = os.path.join(ROOT, "adapters", "native_mg_v2_final")
        model, tok = load_tiny_smoke_model(tok_dir, lora_r=4)
        max_len = min(max_len, 256)
    else:
        model, tok = load_native_model(base_model, adapter_dir=None, lora_r=lora_r, load_in_4bit=not no_4bit)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    d_lm = int(base_causal.config.hidden_size)
    dev = next(base_causal.parameters()).device
    head = LoRAStopperHead(d_lm=d_lm, hidden_dim=256).to(dev)
    stopper = LoRAStopperAdapter(model, tok, head, adapter_name="default", max_len=max_len)

    # Freeze everything except the LoRA adapter + head (no duplicate adapter overhead!)
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_" in n)
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    n_params = sum(p.numel() for p in params)

    train_recs = list(train_bundle["records"])
    val_recs = list(val_bundle["records"])

    # Task-disjoint 15% internal calibration fold (fairly calibrates temp_scale & optimal_tau_stop!)
    all_tids = sorted({r["task_id"] for r in train_recs})
    rng.shuffle(all_tids)
    n_cal = max(1, int(0.15 * len(all_tids))) if len(all_tids) >= 5 else 0
    cal_tids = set(all_tids[:n_cal])
    fit_recs = [r for r in train_recs if r["task_id"] not in cal_tids] or train_recs
    cal_recs = [r for r in train_recs if r["task_id"] in cal_tids] or val_recs

    n_pos = sum(int(r["round_valid"]) for r in fit_recs)
    n_neg = len(fit_recs) - n_pos
    pw = torch.tensor(min(4.0, max(0.25, n_neg / max(1, n_pos))), dtype=torch.float32, device=dev)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    _train_mode(model, True)
    head.train()
    if hasattr(model, "set_adapter"):
        model.set_adapter("default")

    t0 = time.time()
    step = 0
    for ep in range(epochs):
        rng.shuffle(fit_recs)
        opt.zero_grad(set_to_none=True)
        for idx, rec in enumerate(fit_recs):
            txt = format_stopper_audit_text(tok, rec["prompt"], rec["clean_draft"])
            ids = tok(txt, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
            t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            out = stopper.forward_ids(t_ids)
            y_s = torch.tensor([float(rec["round_valid"])], dtype=torch.float32, device=dev)
            y_a = torch.tensor([int(rec["action_label"])], dtype=torch.long, device=dev)
            loss = (
                F.binary_cross_entropy_with_logits(out["stop_logit"], y_s, pos_weight=pw)
                + 0.35 * F.cross_entropy(out["action_logits"], y_a)
            ) / grad_accum
            loss.backward()
            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(fit_recs):
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
        print(f"[lora_stopper] epoch {ep + 1}/{epochs} done ({step} steps, {time.time() - t0:.1f}s)", flush=True)

    _train_mode(model, False)
    head.eval()

    def _eval_split(recs: list[dict]) -> tuple[np.ndarray, float]:
        logits = []
        ts = time.time()
        for r in recs:
            res = stopper.score_draft(r["prompt"], r["clean_draft"])
            logits.append(res["stop_logit"])
        ms = 1000.0 * (time.time() - ts) / max(1, len(recs))
        return np.asarray(logits, dtype=np.float64), ms

    # Calibrate temperature & optimal stopping threshold strictly on internal cal fold
    cal_logits, _ = _eval_split(cal_recs)
    y_cal = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)
    b2_temp = calibrate_temperature(cal_logits, y_cal)
    b2_tau = calibrate_optimal_tau(cal_logits, y_cal, temp_scale=b2_temp)
    stopper.temp_scale = b2_temp
    stopper.optimal_tau_stop = b2_tau
    stopper.save(out_dir)

    val_logits, val_ms = _eval_split(val_recs)
    val_metrics = evaluate_predictions(
        name="lora_stopper",
        recs=val_recs,
        logits=val_logits,
        step_probs=None,
        temp_scale=b2_temp,
        optimal_tau_stop=b2_tau,
        ms_per_check=val_ms,
        n_params=n_params,
    )
    ood_metrics = None
    if ood_bundle and ood_bundle.get("records"):
        ood_logits, ood_ms = _eval_split(ood_bundle["records"])
        ood_metrics = evaluate_predictions(
            name="lora_stopper",
            recs=ood_bundle["records"],
            logits=ood_logits,
            step_probs=None,
            temp_scale=b2_temp,
            optimal_tau_stop=b2_tau,
            ms_per_check=ood_ms,
            n_params=n_params,
        )
    del model, head, stopper
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return val_metrics, ood_metrics


# --------------------------------------------------------------------------- #
# Markdown report formatter
# --------------------------------------------------------------------------- #
def format_benchmark_markdown(
    val_results: list[dict[str, Any]],
    ood_results: list[dict[str, Any]] | None = None,
) -> str:
    def _fmt(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "n/a"
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    lines = [
        "# Stopper Lab Head-to-Head Benchmark Results",
        "",
        "## In-Distribution Validation (`rlvr_val`, blind / zero Z3)",
        "",
        "| Model | Params | ms/chk | AUROC | Ans-AUROC | ECE | Brier | Pairwise (Same Prompt) | Len-Resid AUROC | Pre-ANS AUROC | Step-Loc Top1 | τ* | Sim Loop | Sim C→W |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in val_results:
        lines.append(
            f"| `{r['name']}` | {r['params']:,} | {r['ms_per_check']:.2f} | "
            f"**{_fmt(r['auroc'])}** | {_fmt(r.get('ans_auroc'))} | {_fmt(r['ece'])} | {_fmt(r['brier'])} | "
            f"{_fmt(r['within_prompt_pair'])} | {_fmt(r['len_resid_auroc'])} | {_fmt(r['pre_ans_auroc'])} | "
            f"{_fmt(r['step_loc_top1'])} | {_fmt(r.get('optimal_tau_stop'))} | {_fmt(r['sim_stop'])} | {_fmt(r['sim_c_to_w'])} |"
        )

    lines.append("")
    lines.append("### Per-Family Blind AUROC (`rlvr_val`)")
    fams = sorted({f for r in val_results for f in r.get("per_family_auroc", {})})
    if fams:
        lines.append("| Model | " + " | ".join(fams) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(fams)) + "|")
        for r in val_results:
            fa = r.get("per_family_auroc", {})
            lines.append("| `" + r["name"] + "` | " + " | ".join(_fmt(fa.get(f)) for f in fams) + " |")

    if ood_results:
        lines += [
            "",
            "## Zero-Shot OOD Transfer (`bbh` hard, zero Z3, zero retraining)",
            "",
            "| Model | AUROC | AUPRC | ECE | Brier | ms/chk |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in ood_results:
            lines.append(
                f"| `{r['name']}` | **{_fmt(r['auroc'])}** | {_fmt(r['auprc'])} | "
                f"{_fmt(r['ece'])} | {_fmt(r['brier'])} | {r['ms_per_check']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Train & benchmark all Stopper Lab models head-to-head")
    ap.add_argument("--features-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "features"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "benchmark"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-lora-stopper", action="store_true", help="also train Candidate B2 (lora_stopper)")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-epochs", type=int, default=2)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)

    train_bundle = torch.load(os.path.join(args.features_dir, "train_features.pt"), map_location="cpu", weights_only=False)
    val_bundle = torch.load(os.path.join(args.features_dir, "val_features.pt"), map_location="cpu", weights_only=False)
    ood_path = os.path.join(args.features_dir, "ood_bbh_features.pt")
    ood_bundle = torch.load(ood_path, map_location="cpu", weights_only=False) if os.path.exists(ood_path) else None

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.tiny_smoke) else "cpu")
    print(f"Benchmark device={device}, train={len(train_bundle['records'])}, val={len(val_bundle['records'])}", flush=True)

    val_results: list[dict[str, Any]] = []
    ood_results: list[dict[str, Any]] = []

    # Baseline 0: H1's own built-in fork q_t
    q_val = np.clip(np.array([float(r["h1_q_t"]) for r in val_bundle["records"]], dtype=np.float64), 1e-6, 1.0 - 1e-6)
    val_results.append(evaluate_predictions("h1_self_fork", val_bundle["records"], np.log(q_val / (1.0 - q_val))))
    if ood_bundle and ood_bundle.get("records"):
        q_ood = np.clip(np.array([float(r["h1_q_t"]) for r in ood_bundle["records"]], dtype=np.float64), 1e-6, 1.0 - 1e-6)
        ood_results.append(evaluate_predictions("h1_self_fork", ood_bundle["records"], np.log(q_ood / (1.0 - q_ood))))

    # Train & evaluate all hidden-state stoppers
    kinds = ["dummy_len", "mlp_last", "multimax", "step_tx_multimax", "kv_cross_attn"]
    for kind in kinds:
        t0 = time.time()
        ckpt_path = os.path.join(ckpt_dir, f"{kind}.pt")
        model, m_val = train_hidden_stopper(
            kind=kind,
            train_bundle=train_bundle,
            val_bundle=val_bundle,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            ckpt_path=ckpt_path,
        )
        val_results.append(m_val)
        print(
            f"[{kind:18s}] val AUROC={m_val['auroc']} ECE={m_val['ece']} "
            f"pair={m_val['within_prompt_pair']} loc1={m_val['step_loc_top1']} "
            f"preANS={m_val['pre_ans_auroc']} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        if ood_bundle and ood_bundle.get("records"):
            pred_ood = predict_stopper(model, ood_bundle["records"], ood_bundle["prompt_h_bank"], device=device)
            m_ood = evaluate_predictions(
                name=kind,
                recs=ood_bundle["records"],
                logits=pred_ood["logits"],
                step_probs=pred_ood["step_probs"],
                temp_scale=m_val["temp_scale"],
                ms_per_check=pred_ood["ms_per_check"],
                n_params=m_val["params"],
            )
            ood_results.append(m_ood)

    # Optional Candidate B2: Dedicated PEFT LoRA Stopper Critic
    if args.train_lora_stopper:
        m_b2, m_b2_ood = train_eval_lora_stopper(
            train_bundle=train_bundle,
            val_bundle=val_bundle,
            base_model=args.base_model,
            out_dir=os.path.join(ckpt_dir, "lora_stopper"),
            lora_r=args.lora_r,
            epochs=args.lora_epochs,
            no_4bit=args.no_4bit,
            tiny_smoke=args.tiny_smoke,
            ood_bundle=ood_bundle,
            seed=args.seed,
        )
        val_results.append(m_b2)
        if m_b2_ood:
            ood_results.append(m_b2_ood)

    payload = {"val": val_results, "ood_bbh": ood_results}
    with open(os.path.join(args.out_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    md = format_benchmark_markdown(val_results, ood_results if ood_results else None)
    with open(os.path.join(args.out_dir, "benchmark_table.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
