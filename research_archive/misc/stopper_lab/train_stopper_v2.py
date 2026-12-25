"""Stopper v2: Scaled K=4 Fresh-KV Extraction + Dual-Head Compact 3-Seed Ensemble + Disjoint Eval.

Combines every empirically verified win from BOTH sessions:
  - From 5b678180 (`ablate_fusion.py`):
      * Compact Step-Transformer + MultiMax (`d_model=128`, 1 enc layer, ~550K params — 4.3x smaller,
        higher AUROC and lower variance than 2.36M `step_tx_256`)
      * Within-prompt pairwise ranking loss (grouped batches with K=4 candidates per prompt)
      * Calibrated 3-param late logistic stacking with Thinker's `h1_q_t` (`graph` AUROC +12.2 pts!)
      * Synthetic `gold_trace_2r` corrupted/clean pairs (+5.5 AUROC over on-policy-only)
  - From 888edaae (Phase-1 Disjoint Ablation):
      * 100% `rlvr_train`-only data (ZERO `rlvr_val` leakage!)
      * Fresh-KV `K=4` (`T=0.6`, `T_max=1`) matching the winning Arm-B Best-of-4 inference regime
      * Dual readout heads: `proc_logit` (Z3 `round_valid`) + `ans_logit` (`ans_correct`), eliminating
        the `graph_weighted_path` right-answer / imperfect-process penalty and unseen `ans_AUROC` gap!
      * 3-seed ensemble + separate calibrated late stacks (`stack_ans` for Bo4/wMV@4, `stack_proc` for tau_stop)
      * Evaluation strictly broken down across `disjoint_all` (n=140), `disjoint_he` (n=80),
        `overlap_s999` (n=60), `full_val` (n=200), and per-family vs Stopper v1 on the EXACT same drafts!

Usage:
  python -u stopper_lab/train_stopper_v2.py --tiny-smoke --stage all
  python -u stopper_lab/train_stopper_v2.py --adapter adapters/native_mg_halt_v2/final --stage all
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

from native_symbolic import extract_round_text, opens_symbolic_native, score_native
from train_halting import (
    LONG_SUBFAMILIES,
    _decode_batched_loop,
    _halting_messages,
    _strip_chat_controls,
    _trim_stop_ids,
    load_tiny_smoke_model,
    resolve_halting_tokens,
)
from train_native_rlvr import is_degenerate, load_native_model, load_tasks, prompt_string

from stopper_lab.extract_rollouts import (
    FAMILY_TO_ID,
    HookedFeatureExtractor,
    extract_synthetic_corrupt_augment,
)
from stopper_lab.models import (
    DYN_DIM,
    MAX_ROUNDS,
    LayerGateFusion,
    _masked_last,
    _sinusoidal_pos,
    count_parameters,
    load_stopper_ckpt,
)
from stopper_lab.phase1_ablation import (
    _prefill_batched_chunked,
    extract_sym_ans_key,
    grade_draft,
    score_draft_cand_a,
)
from stopper_lab.step_parser import NUM_STEP_TYPES, label_round_steps, parse_round_steps, strip_post_check_footer
from stopper_lab.train_eval_stoppers import (
    calibrate_optimal_tau,
    calibrate_temperature,
    collate_stopper_batch,
    compute_auprc,
    compute_auroc,
    compute_ece_brier,
    compute_within_prompt_pairwise,
)


# --------------------------------------------------------------------------- #
# Dual-Head Compact Step-Transformer + MultiMax (~555K params per seed)
# --------------------------------------------------------------------------- #
class DualHeadCompactStepTx(nn.Module):
    """Compact 1-layer Step-Transformer + MultiMax with decoupled process & answer heads."""

    def __init__(
        self,
        d_lm: int,
        n_layers: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        num_enc_layers: int = 1,
        n_multimax_heads: int = 16,
        dropout: float = 0.20,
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
            dim_feedforward=3 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)

        self.step_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.multimax_proj = nn.Linear(d_model, n_multimax_heads)

        readout_dim = d_model + n_multimax_heads + 3  # [z_last, mm, min_sl, max_err, mean_sl]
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

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        h_multi = batch["step_h"]
        dyn = batch["step_dyn"].float()
        stypes = batch["step_types"].clamp(0, NUM_STEP_TYPES - 1)
        rounds = batch["step_rounds"].clamp(0, MAX_ROUNDS - 1)
        mask = batch["step_mask"]

        h, w = self.layer_fusion(h_multi)
        pos = _sinusoidal_pos(h_multi.size(1), self.d_model, h.device).unsqueeze(0)
        x = (
            self.h_proj(h)
            + self.dyn_proj(self.dyn_norm(dyn))
            + self.type_emb(stypes)
            + self.round_emb(rounds)
            + pos
        )
        x = self.in_drop(self.in_norm(x))

        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        z = self.out_norm(self.encoder(x, src_key_padding_mask=~safe_mask))
        step_logits = self.step_head(z).squeeze(-1)

        mm = self.multimax_proj(z).masked_fill(~safe_mask.unsqueeze(-1), -1e9).max(dim=1).values
        mm = mm.masked_fill(empty_rows.unsqueeze(-1), 0.0)
        min_sl = step_logits.masked_fill(~safe_mask, 1e9).min(dim=1).values.masked_fill(empty_rows, 0.0)
        max_err = torch.sigmoid(-min_sl)
        mean_sl = (step_logits * safe_mask.float()).sum(dim=1) / safe_mask.float().sum(dim=1).clamp(min=1.0)
        z_last = _masked_last(z, safe_mask)

        feat = torch.cat([z_last, mm, min_sl.unsqueeze(-1), max_err.unsqueeze(-1), mean_sl.unsqueeze(-1)], dim=-1)
        return {
            "proc_logit": self.proc_head(feat).squeeze(-1),
            "ans_logit": self.ans_head(feat).squeeze(-1),
            "step_logits": step_logits,
            "aux": {"layer_weights": w},
        }


def _pairwise_rank_loss(logits: torch.Tensor, labels: torch.Tensor, task_group: torch.Tensor) -> torch.Tensor:
    same_task = task_group.unsqueeze(1) == task_group.unsqueeze(0)
    pos_gt_neg = (labels.unsqueeze(1) > 0.5) & (labels.unsqueeze(0) < 0.5)
    mask = same_task & pos_gt_neg
    if not mask.any():
        return logits.new_tensor(0.0)
    diff = logits.unsqueeze(1) - logits.unsqueeze(0)
    return F.softplus(-diff[mask]).mean()


def _q_to_logit(q: float) -> float:
    p = min(1.0 - 1e-5, max(1e-5, float(q)))
    return float(math.log(p / (1.0 - p)))


def _fit_late_stack_3(
    z_proc: np.ndarray,
    z_ans: np.ndarray,
    z_q: np.ndarray,
    y: np.ndarray,
    l2: float = 0.05,
) -> dict[str, Any]:
    """Fit 4-param logistic stack: w0*z_proc + w1*z_ans + w2*z_q + b on internal cal fold."""
    y_t = torch.tensor(y, dtype=torch.float32)
    if y_t.numel() < 10 or (y_t == 1).sum() == 0 or (y_t == 0).sum() == 0:
        return {"weights": [0.4, 0.4, 0.2], "bias": 0.0}
    X = torch.tensor(np.stack([z_proc, z_ans, np.clip(z_q, -6.0, 6.0)], axis=-1), dtype=torch.float32)
    lin = nn.Linear(3, 1)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[0.4, 0.4, 0.2]]))
        lin.bias.zero_()
    opt = torch.optim.LBFGS(lin.parameters(), lr=0.1, max_iter=50)

    def _cl():
        opt.zero_grad()
        lg = lin(X).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(lg, y_t) + l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(_cl)
    w = [round(float(x), 5) for x in lin.weight[0].detach().tolist()]
    b = round(float(lin.bias[0].detach().item()), 5)
    return {"weights": w, "bias": b}


def _apply_late_stack(stack: dict[str, Any], z_proc: np.ndarray, z_ans: np.ndarray, z_q: np.ndarray) -> np.ndarray:
    w = stack["weights"]
    b = stack["bias"]
    return w[0] * z_proc + w[1] * z_ans + w[2] * np.clip(z_q, -6.0, 6.0) + b


# --------------------------------------------------------------------------- #
# Stage 1: Scaled Fresh-KV K=4 Feature Extraction (100% rlvr_train ONLY!)
# --------------------------------------------------------------------------- #
def _select_stratified_train_tasks(train_tasks: list[dict], total_n: int, seed: int = 2026) -> list[dict]:
    """Select stratified rlvr_train tasks emphasizing weak/reranker-gap families."""
    rng = random.Random(seed)
    # Emphasize ordering & graph (reranker gap) + arithmetic
    fam_ratios = {
        "ordering": 0.23,
        "graph": 0.23,
        "arithmetic": 0.19,
        "disjunctive": 0.14,
        "set": 0.11,
        "logic": 0.10,
    }
    prio_subfams = {"graph_weighted_path", "arith_composite", "arith_state_trace", "arith_modular", "ordering_rank"}
    by_fam: dict[str, list[dict]] = collections.defaultdict(list)
    for t in train_tasks:
        by_fam[t.get("family", "other")].append(t)

    picked: list[dict] = []
    used: set[str] = set()
    for fam, ratio in fam_ratios.items():
        n_f = max(1, int(round(total_n * ratio)))
        cand = list(by_fam.get(fam, []))
        if not cand:
            continue
        he = [t for t in cand if t.get("difficulty") in ("hard", "extreme")]
        med = [t for t in cand if t.get("difficulty") == "medium"]
        rng.shuffle(he)
        rng.shuffle(med)
        he.sort(key=lambda t: (0 if t.get("subfamily") in prio_subfams else 1))
        n_he = min(len(he), int(round(0.75 * n_f)))
        n_med = min(len(med), n_f - n_he)
        sub = he[:n_he] + med[:n_med]
        if len(sub) < n_f:
            rem = [t for t in (he[n_he:] + med[n_med:]) if t["id"] not in {x["id"] for x in sub}]
            sub.extend(rem[: n_f - len(sub)])
        for t in sub:
            if t["id"] not in used:
                picked.append(t)
                used.add(t["id"])
    rng.shuffle(picked)
    return picked[:total_n]


@torch.no_grad()
def stage_extract_v2(
    model,
    tok,
    htoks: dict[str, Any],
    extractor: HookedFeatureExtractor,
    train_tasks: list[dict],
    out_path: str,
    n_train: int = 260,
    K: int = 4,
    n_synth: int = 120,
    temp: float = 0.60,
    r1_max: int = 384,
    r1_max_long: int = 512,
    rollout_bs: int = 8,
    seed: int = 2026,
) -> dict[str, Any]:
    """Extract K=4 fresh-KV on-policy drafts + gold_trace_2r synth strictly on rlvr_train."""
    # Safety assert: ZERO rlvr_val tasks allowed!
    assert all(t.get("split") == "rlvr_train" for t in train_tasks), "Leakage guard: non-rlvr_train task passed!"
    model.eval()
    dev = next(model.parameters()).device
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    stop_ids = {htoks["eos"], htoks["pad"]}
    pad_id = htoks["pad"]

    partial_path = out_path + ".partial"
    selected = _select_stratified_train_tasks(train_tasks, n_train, seed=seed)
    # Sort by prompt length so batches have minimal left-padding
    selected.sort(key=lambda t: len(t.get("prompt", "")))

    records: list[dict[str, Any]] = []
    prompt_h_bank: dict[str, torch.Tensor] = {}
    start_ti = 0
    if os.path.exists(partial_path):
        prev = torch.load(partial_path, map_location="cpu", weights_only=False)
        records = list(prev.get("records", []))
        prompt_h_bank = dict(prev.get("prompt_h_bank", {}))
        start_ti = int(prev.get("next_ti", 0))
        print(f"[v2-extract] resumed from {partial_path} at {start_ti}/{len(selected)} ({len(records)} records)", flush=True)

    tasks_per_batch = max(1, rollout_bs // max(1, K))
    t0 = time.time()
    total_toks = 0
    fam_dist = collections.Counter(t.get("family") for t in selected)
    print(f"[v2-extract] tasks={len(selected)} x K={K} fresh-KV (T={temp}, bs={tasks_per_batch*K}) | fam={dict(fam_dist)}", flush=True)

    for bi in range(start_ti, len(selected), tasks_per_batch):
        bt = selected[bi : bi + tasks_per_batch]
        p_strs = [prompt_string(tok, _halting_messages(t)) for t in bt]
        p_seqs = [tok(ps, add_special_tokens=False)["input_ids"] for ps in p_strs]

        b_seqs: list[list[int]] = []
        caps: list[int] = []
        meta_lanes: list[tuple[int, int]] = []
        for ti, t in enumerate(bt):
            cap = r1_max_long if t.get("subfamily") in LONG_SUBFAMILIES else r1_max
            for k in range(K):
                b_seqs.append(p_seqs[ti])
                caps.append(cap)
                meta_lanes.append((ti, k))

        past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
            model, b_seqs, pad_id, dev, extra_cap=max(caps) + 16
        )
        # Note: k=0 greedy? No, all K=4 at T=0.6 (or k=0 greedy + k=1..3 at T=0.6 — exact match to Arm B!)
        # Actually, uniform T=0.6 on K=4 gives slightly higher diversity for same-prompt (pos, neg) pairs;
        # even better: run k=0..3 at T=0.6 so all lanes batch in a single _decode_batched_loop call!
        out_ids, reasons, _, _, next_logits, _ = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=temp, eos_id=htoks["eos"], pad_id=pad_id,
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
        )
        # Read h1_q_t at post-ANS CHECK: before freeing next_logits
        q_vals = []
        for slot in range(len(meta_lanes)):
            lt = float(next_logits[slot, htoks["true_sp"]].float().item())
            lc = float(next_logits[slot, htoks["contra_0"]].float().item())
            q_vals.append(float(torch.sigmoid(torch.tensor(lt - lc)).item()))
        del past_kv, attn_mask, next_logits
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Extract hidden states & Z3 labels for each draft
        p_caches = []
        for ti, task in enumerate(bt):
            tid = str(task["id"])
            pc = extractor.extract_prompt_features(p_strs[ti], task.get("prompt", ""))
            prompt_h_bank[tid] = pc["prompt_h"]
            p_caches.append(pc)

        for slot, (ti, k) in enumerate(meta_lanes):
            task = bt[ti]
            tid = str(task["id"])
            fam = task.get("family", "other")
            raw_prompt = task.get("prompt", "")
            r_ids = out_ids[slot]
            total_toks += len(r_ids)
            r_txt = _strip_chat_controls(tok.decode(_trim_stop_ids(r_ids, stop_ids), skip_special_tokens=False))
            lbl = label_round_steps(raw_prompt, r_txt, task, gold_aware=True)
            clean_draft = lbl["clean_draft"]
            feats = extractor.extract_draft_features(
                prompt_str=p_strs[ti],
                raw_prompt=raw_prompt,
                clean_draft=clean_draft,
                steps=lbl["steps"],
                prior_context="",
                round_idx=0,
                prompt_cache=p_caches[ti],
            )
            cur_h = feats["step_h"]
            sv = [(-1 if x is None else int(x)) for x in lbl["step_valid"]]
            if len(sv) != cur_h.size(0):
                sv = (sv + [-1] * cur_h.size(0))[: cur_h.size(0)]

            records.append({
                "task_id": tid,
                "split": "rlvr_train",
                "source": "on_policy",
                "family": fam,
                "family_id": FAMILY_TO_ID.get(fam, FAMILY_TO_ID["other"]),
                "subfamily": task.get("subfamily", fam),
                "difficulty": task.get("difficulty", "hard"),
                "episode_idx": k,
                "round_idx": 0,
                "h1_q_t": round(q_vals[slot], 5),
                "round_valid": int(lbl["round_valid"]),
                "ans_correct": int(bool(lbl["ans_correct"])) if lbl["ans_correct"] is not None else int(lbl["round_valid"]),
                "process_score": float(lbl["process_score"]),
                "degenerate": int(lbl["degenerate"]),
                "action_label": int(lbl["action_label"]),
                "first_err_step": int(lbl["first_err_step"]),
                "cur_round_offset": 0,
                "n_draft_tokens": int(feats["n_draft_tokens"]),
                "n_cur_steps": int(cur_h.size(0)),
                "step_h": cur_h,
                "step_dyn": feats["step_dyn"],
                "step_types": feats["step_types"],
                "step_rounds": torch.zeros_like(feats["step_rounds"]),
                "step_valid": torch.tensor(sv, dtype=torch.long),
                "win_h": feats["win_h"],
            })

        done = min(bi + len(bt), len(selected))
        if done % max(tasks_per_batch * 10, 20) == 0 or done == len(selected):
            dt = max(1e-3, time.time() - t0)
            n_val = sum(r["round_valid"] for r in records)
            n_ans = sum(r["ans_correct"] for r in records)
            print(
                f"[v2-extract] {done}/{len(selected)} tasks -> {len(records)} drafts "
                f"(valid={100*n_val/max(1,len(records)):.1f}%, ans={100*n_ans/max(1,len(records)):.1f}%) "
                f"| {total_toks} toks ({total_toks/dt:.1f} tok/s) | {dt/60:.1f}m",
                flush=True,
            )
            if done < len(selected):
                torch.save({"next_ti": done, "records": records, "prompt_h_bank": prompt_h_bank}, partial_path)

    # Synthetic train-only augmentation from gold_trace_2r (strictly rlvr_train!)
    if n_synth > 0:
        t_sy = time.time()
        synth_recs, synth_pb = extract_synthetic_corrupt_augment(
            model, tok, extractor, train_tasks, limit=n_synth, seed=seed + 7
        )
        for r in synth_recs:
            # Ensure ans_correct & symmetric round_idx=0 for single-round scoring parity
            off = int(r.get("cur_round_offset", 0))
            if off > 0:
                r["step_h"] = r["step_h"][off:]
                r["step_dyn"] = r["step_dyn"][off:]
                r["step_types"] = r["step_types"][off:]
                r["step_valid"] = r["step_valid"][off:]
                r["cur_round_offset"] = 0
            r["step_rounds"] = torch.zeros_like(r["step_rounds"][off:])
            r["round_idx"] = 0
            if int(r.get("ans_correct", -1)) < 0:
                r["ans_correct"] = int(r["round_valid"])
        records.extend(synth_recs)
        prompt_h_bank.update(synth_pb)
        print(f"[v2-extract] +{len(synth_recs)} synthetic gold_trace_2r records in {time.time()-t_sy:.1f}s", flush=True)

    bundle = {
        "split": "rlvr_train_v2",
        "d_lm": extractor.d_lm,
        "tap_layers": extractor.tap_layers,
        "n_taps": extractor.n_taps,
        "prompt_h_bank": prompt_h_bank,
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(bundle, out_path)
    if os.path.exists(partial_path):
        try:
            os.remove(partial_path)
        except OSError:
            pass
    print(f"[v2-extract] saved {len(records)} total records -> {out_path}", flush=True)
    return bundle


# --------------------------------------------------------------------------- #
# Stage 2: Train 3-Seed Dual-Head Compact Ensemble + Calibrated Late Stacks
# --------------------------------------------------------------------------- #
def _build_batch_v2(chunk: list[dict], p_bank: dict[str, torch.Tensor], device: torch.device, prefix_drop: float = 0.0, rng=None):
    b = collate_stopper_batch(chunk, p_bank, device=device, prefix_drop_prob=prefix_drop, rng=rng)
    tid_map: dict[str, int] = {}
    tids = []
    y_ans = []
    for r in chunk:
        tid = str(r["task_id"])
        if tid not in tid_map:
            tid_map[tid] = len(tid_map)
        tids.append(tid_map[tid])
        ya = int(r.get("ans_correct", -1))
        y_ans.append(float(ya if ya >= 0 else int(r["round_valid"])))
    b["task_group"] = torch.tensor(tids, dtype=torch.long, device=device)
    b["y_ans"] = torch.tensor(y_ans, dtype=torch.float32, device=device)
    return b


@torch.no_grad()
def _predict_dual(model: DualHeadCompactStepTx, recs: list[dict], p_bank: dict[str, torch.Tensor], device: torch.device, batch_size: int = 32):
    model.eval()
    p_lg, a_lg = [], []
    for i in range(0, len(recs), batch_size):
        chunk = recs[i : i + batch_size]
        b = _build_batch_v2(chunk, p_bank, device=device, prefix_drop=0.0)
        out = model(b)
        p_lg.extend(out["proc_logit"].detach().cpu().tolist())
        a_lg.extend(out["ans_logit"].detach().cpu().tolist())
    return np.asarray(p_lg, dtype=np.float64), np.asarray(a_lg, dtype=np.float64)


def stage_train_v2(
    feat_path: str,
    ckpt_out: str,
    device: torch.device,
    seeds: tuple[int, ...] = (42, 123, 777),
    epochs: int = 28,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> dict[str, Any]:
    bundle = torch.load(feat_path, map_location="cpu", weights_only=False)
    all_recs = list(bundle["records"])
    p_bank = bundle["prompt_h_bank"]
    d_lm = int(bundle["d_lm"])
    n_taps = int(bundle["n_taps"])

    # Strictly task-disjoint 18% internal calibration holdout inside rlvr_train (prefer on-policy tasks!)
    onp_tids = sorted({str(r["task_id"]) for r in all_recs if r.get("source") == "on_policy"})
    rng_split = random.Random(2026)
    rng_split.shuffle(onp_tids)
    n_cal_t = max(2, int(round(0.18 * len(onp_tids))))
    cal_tids = set(onp_tids[:n_cal_t])

    fit_recs = [r for r in all_recs if str(r["task_id"]) not in cal_tids]
    cal_recs = [r for r in all_recs if str(r["task_id"]) in cal_tids and r.get("source") == "on_policy"]
    if len(cal_recs) < 4:
        cal_recs = [r for r in all_recs if str(r["task_id"]) in cal_tids]

    by_tid: dict[str, list[dict]] = collections.defaultdict(list)
    for r in fit_recs:
        by_tid[str(r["task_id"])].append(r)
    fit_tids = list(by_tid.keys())

    n_vp = sum(int(r["round_valid"]) for r in fit_recs)
    pw_proc = torch.tensor(min(4.0, max(0.25, (len(fit_recs) - n_vp) / max(1, n_vp))), dtype=torch.float32, device=device)
    n_ap = sum(int(r.get("ans_correct", r["round_valid"])) for r in fit_recs)
    pw_ans = torch.tensor(min(4.0, max(0.25, (len(fit_recs) - n_ap) / max(1, n_ap))), dtype=torch.float32, device=device)

    y_cal_proc = np.array([int(r["round_valid"]) for r in cal_recs], dtype=np.int64)
    y_cal_ans = np.array([int(r.get("ans_correct", r["round_valid"])) for r in cal_recs], dtype=np.int64)
    z_cal_q = np.array([_q_to_logit(r.get("h1_q_t", 0.5)) for r in cal_recs], dtype=np.float64)

    print(f"[v2-train] fit={len(fit_recs)} recs ({len(fit_tids)} tasks) | cal={len(cal_recs)} on-policy recs ({len(cal_tids)} tasks) | seeds={seeds}", flush=True)

    state_dicts = []
    cal_p_all, cal_a_all = [], []
    seed_logs = []

    for s in seeds:
        torch.manual_seed(s)
        rng = random.Random(s)
        m = DualHeadCompactStepTx(d_lm=d_lm, n_layers=n_taps, d_model=128, nhead=4, num_enc_layers=1, dropout=0.20).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_score = -1.0
        best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        for ep in range(epochs):
            m.train()
            rng.shuffle(fit_tids)
            ordered = [r for tid in fit_tids for r in by_tid[tid]]
            for i in range(0, len(ordered), batch_size):
                chunk = ordered[i : i + batch_size]
                b = _build_batch_v2(chunk, p_bank, device=device, prefix_drop=0.20, rng=rng)
                opt.zero_grad(set_to_none=True)
                out = m(b)
                loss = F.binary_cross_entropy_with_logits(out["proc_logit"], b["y_stop"], pos_weight=pw_proc)
                loss = loss + F.binary_cross_entropy_with_logits(out["ans_logit"], b["y_ans"], pos_weight=pw_ans)
                vm = (b["step_valid"] >= 0) & b["step_mask"]
                if vm.any():
                    loss = loss + 0.75 * F.binary_cross_entropy_with_logits(out["step_logits"][vm], b["step_valid"][vm].float())
                loss = loss + 0.45 * _pairwise_rank_loss(out["proc_logit"], b["y_stop"], b["task_group"])
                loss = loss + 0.45 * _pairwise_rank_loss(out["ans_logit"], b["y_ans"], b["task_group"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            sched.step()

            cp, ca = _predict_dual(m, cal_recs, p_bank, device)
            au_p = compute_auroc(y_cal_proc, cp)
            au_a = compute_auroc(y_cal_ans, ca)
            comb = 0.5 * (0.5 if math.isnan(au_p) else au_p) + 0.5 * (0.5 if math.isnan(au_a) else au_a)
            if comb > best_score:
                best_score = comb
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        m.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        cp, ca = _predict_dual(m, cal_recs, p_bank, device)
        cal_p_all.append(cp)
        cal_a_all.append(ca)
        state_dicts.append(best_sd)
        au_p, au_a = compute_auroc(y_cal_proc, cp), compute_auroc(y_cal_ans, ca)
        seed_logs.append({"seed": s, "cal_proc_auroc": round(float(au_p), 4) if not math.isnan(au_p) else None, "cal_ans_auroc": round(float(au_a), 4) if not math.isnan(au_a) else None})
        print(f"[v2-train] seed={s} params={count_parameters(m)} | cal proc_AUROC={au_p:.4f} ans_AUROC={au_a:.4f}", flush=True)

    # Ensemble average logits on internal cal fold -> fit 4-param late stacks (proc, ans, h1_q)
    ens_cp = np.mean(cal_p_all, axis=0)
    ens_ca = np.mean(cal_a_all, axis=0)
    stack_proc = _fit_late_stack_3(ens_cp, ens_ca, z_cal_q, y_cal_proc, l2=0.05)
    stack_ans = _fit_late_stack_3(ens_cp, ens_ca, z_cal_q, y_cal_ans, l2=0.05)

    cal_fused_proc = _apply_late_stack(stack_proc, ens_cp, ens_ca, z_cal_q)
    cal_fused_ans = _apply_late_stack(stack_ans, ens_cp, ens_ca, z_cal_q)
    tau_stop_ans = calibrate_optimal_tau(cal_fused_ans, y_cal_ans, temp_scale=1.0, beta=0.5)
    tau_stop_ans = max(0.70, min(0.90, float(tau_stop_ans)))

    au_ep = compute_auroc(y_cal_proc, cal_fused_proc)
    au_ea = compute_auroc(y_cal_ans, cal_fused_ans)
    pw_ans_cal, pw_n = compute_within_prompt_pairwise(
        [{"task_id": r["task_id"], "round_valid": int(r.get("ans_correct", r["round_valid"]))} for r in cal_recs],
        1.0 / (1.0 + np.exp(-np.clip(cal_fused_ans, -30, 30))),
    )
    print(
        f"[v2-train] ENSEMBLE+LATE_STACK internal cal: proc_AUROC={au_ep:.4f} ans_AUROC={au_ea:.4f} "
        f"within_pair(ans)={pw_ans_cal:.4f} (n={pw_n}) | tau_stop={tau_stop_ans:.2f} "
        f"| w_ans={stack_ans['weights']} b={stack_ans['bias']}",
        flush=True,
    )

    payload = {
        "d_lm": d_lm,
        "n_taps": n_taps,
        "d_model": 128,
        "nhead": 4,
        "num_enc_layers": 1,
        "n_multimax_heads": 16,
        "seeds": list(seeds),
        "state_dicts": state_dicts,
        "stack_proc": stack_proc,
        "stack_ans": stack_ans,
        "tau_stop_ans": tau_stop_ans,
        "seed_logs": seed_logs,
        "cal_metrics": {
            "n_cal": len(cal_recs),
            "proc_auroc": None if math.isnan(au_ep) else round(float(au_ep), 4),
            "ans_auroc": None if math.isnan(au_ea) else round(float(au_ea), 4),
            "within_pair_ans": None if math.isnan(pw_ans_cal) else round(float(pw_ans_cal), 4),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_out)), exist_ok=True)
    torch.save(payload, ckpt_out)
    print(f"[v2-train] saved ensemble -> {ckpt_out}", flush=True)
    return payload


# --------------------------------------------------------------------------- #
# Ensemble Live Scorer
# --------------------------------------------------------------------------- #
class StopperV2Ensemble:
    def __init__(self, ckpt_path: str, device: torch.device):
        blob = torch.load(ckpt_path, map_location=str(device), weights_only=False)
        self.device = device
        self.stack_proc = blob["stack_proc"]
        self.stack_ans = blob["stack_ans"]
        self.tau_stop_ans = float(blob.get("tau_stop_ans", 0.85))
        self.models: list[DualHeadCompactStepTx] = []
        for sd in blob["state_dicts"]:
            m = DualHeadCompactStepTx(
                d_lm=int(blob["d_lm"]),
                n_layers=int(blob["n_taps"]),
                d_model=int(blob.get("d_model", 128)),
                nhead=int(blob.get("nhead", 4)),
                num_enc_layers=int(blob.get("num_enc_layers", 1)),
                n_multimax_heads=int(blob.get("n_multimax_heads", 16)),
            ).to(device)
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)

    @torch.no_grad()
    def score_feats(self, feats: dict[str, Any], family: str, h1_q_t: float, p_h: torch.Tensor) -> dict[str, float]:
        cur_h = feats["step_h"]
        rec = {
            "task_id": "__live__",
            "family": family,
            "family_id": FAMILY_TO_ID.get(family, FAMILY_TO_ID["other"]),
            "round_idx": 0,
            "round_valid": 0,
            "action_label": 0,
            "n_draft_tokens": int(feats["n_draft_tokens"]),
            "n_cur_steps": int(cur_h.size(0)),
            "cur_round_offset": 0,
            "step_h": cur_h,
            "step_dyn": feats["step_dyn"],
            "step_types": feats["step_types"],
            "step_rounds": torch.zeros_like(feats["step_rounds"]),
            "step_valid": torch.full((cur_h.size(0),), -1, dtype=torch.long),
            "win_h": feats["win_h"],
        }
        b = collate_stopper_batch([rec], {"__live__": p_h}, device=self.device)
        ps, ans = [], []
        for m in self.models:
            out = m(b)
            ps.append(float(out["proc_logit"][0].item()))
            ans.append(float(out["ans_logit"][0].item()))
        zp = float(np.mean(ps))
        za = float(np.mean(ans))
        zq = _q_to_logit(h1_q_t)
        lp = float(_apply_late_stack(self.stack_proc, np.array([zp]), np.array([za]), np.array([zq]))[0])
        la = float(_apply_late_stack(self.stack_ans, np.array([zp]), np.array([za]), np.array([zq]))[0])
        p_proc = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lp)))))
        p_ans = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, la)))))
        p_ans_noq = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, za)))))
        return {
            "p_ans": round(p_ans, 5),
            "p_proc": round(p_proc, 5),
            "p_ans_noq": round(p_ans_noq, 5),
            "z_proc": round(zp, 4),
            "z_ans": round(za, 4),
        }


# --------------------------------------------------------------------------- #
# Stage 3: Full Unseen Disjoint Evaluation (Thinker v2 + Stopper v2 vs v1)
# --------------------------------------------------------------------------- #
def _eval_candidates_slice(items: list[dict], score_key: str, mode: str, tau_stop: float) -> dict[str, Any]:
    n = max(1, len(items))
    p1_ok = ans_ok = val_ok = c2w = w2c = 0
    sum_T = sum_extra = 0
    for it in items:
        cands = it["candidates"]
        g1 = cands[0]["grade"]
        if mode == "adaptive_bo4":
            used, chosen = [], None
            for c in cands:
                used.append(c)
                if c[score_key] >= tau_stop:
                    chosen = c
                    break
            if chosen is None:
                chosen = max(used, key=lambda c: c[score_key])
            sum_T += len(used)
            sum_extra += sum(int(c["n_gen_toks"]) for c in used[1:])
        elif mode == "full_bo4":
            chosen = max(cands, key=lambda c: c[score_key])
            sum_T += len(cands)
            sum_extra += sum(int(c["n_gen_toks"]) for c in cands[1:])
        elif mode == "wmv4":
            by_k: dict[str, float] = collections.defaultdict(float)
            for c in cands:
                ak = c["grade"]["ans_key"]
                if ak:
                    by_k[ak] += float(c[score_key])
            if by_k:
                top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
                chosen = max([c for c in cands if c["grade"]["ans_key"] == top_ak], key=lambda c: c[score_key])
            else:
                chosen = max(cands, key=lambda c: c[score_key])
            sum_T += len(cands)
            sum_extra += sum(int(c["n_gen_toks"]) for c in cands[1:])
        elif mode == "adaptive_wmv4":
            if cands[0][score_key] >= tau_stop:
                chosen = cands[0]
                sum_T += 1
            else:
                by_k = collections.defaultdict(float)
                for c in cands:
                    ak = c["grade"]["ans_key"]
                    if ak:
                        by_k[ak] += float(c[score_key])
                if by_k:
                    top_ak = max(by_k.items(), key=lambda kv: kv[1])[0]
                    chosen = max([c for c in cands if c["grade"]["ans_key"] == top_ak], key=lambda c: c[score_key])
                else:
                    chosen = max(cands, key=lambda c: c[score_key])
                sum_T += len(cands)
                sum_extra += sum(int(c["n_gen_toks"]) for c in cands[1:])
        elif mode == "mv4":
            cnt = collections.Counter(c["grade"]["ans_key"] for c in cands if c["grade"]["ans_key"])
            if cnt:
                top_ak = max(cnt.items(), key=lambda kv: (kv[1], max(c[score_key] for c in cands if c["grade"]["ans_key"] == kv[0])))[0]
                chosen = max([c for c in cands if c["grade"]["ans_key"] == top_ak], key=lambda c: c[score_key])
            else:
                chosen = max(cands, key=lambda c: c[score_key])
            sum_T += len(cands)
            sum_extra += sum(int(c["n_gen_toks"]) for c in cands[1:])
        elif mode == "oracle":
            chosen = max(cands, key=lambda c: (int(c["grade"]["ans_correct"]), int(c["grade"]["process_valid"]), c[score_key]))
            sum_T += len(cands)
            sum_extra += sum(int(c["n_gen_toks"]) for c in cands[1:])
        else:
            raise ValueError(mode)
        gf = chosen["grade"]
        c1, cf, vf = bool(g1["ans_correct"]), bool(gf["ans_correct"]), bool(gf["process_valid"])
        p1_ok += int(c1)
        ans_ok += int(cf)
        val_ok += int(vf)
        c2w += int(c1 and not cf)
        w2c += int((not c1) and cf)
    return {
        "n": len(items),
        "pass1": round(p1_ok / n, 4),
        "ans": round(ans_ok / n, 4),
        "delta_pp": round(100.0 * (ans_ok - p1_ok) / n, 2),
        "valid": round(val_ok / n, 4),
        "c_to_w": round(c2w / n, 4),
        "w_to_c": round(w2c / n, 4),
        "mean_T": round(sum_T / n, 2),
        "mean_extra_toks": round(sum_extra / n, 1),
    }


@torch.no_grad()
def stage_eval_v2(
    model,
    tok,
    htoks: dict[str, Any],
    extractor: HookedFeatureExtractor,
    stopper_v2: StopperV2Ensemble,
    val_tasks: list[dict],
    stopper_v1_ckpt: str | None,
    out_dir: str,
    K: int = 4,
    bo4_temp: float = 0.60,
    r1_max: int = 384,
    r1_max_long: int = 512,
    rollout_bs: int = 8,
) -> tuple[dict[str, Any], str]:
    """Evaluate Thinker v2 + Stopper v2 (and Stopper v1 head-to-head!) on full n=200 rlvr_val."""
    model.eval()
    dev = next(model.parameters()).device
    final_ids = {htoks["final_sp"], htoks["final_raw"]}
    stop_ids = {htoks["eos"], htoks["pad"]}
    pad_id = htoks["pad"]

    stopper_v1 = v1_cfg = None
    if stopper_v1_ckpt and os.path.exists(stopper_v1_ckpt):
        stopper_v1, v1_cfg = load_stopper_ckpt(stopper_v1_ckpt, map_location=str(dev))
        stopper_v1 = stopper_v1.to(dev).eval()
    tau_v2 = stopper_v2.tau_stop_ans
    tau_v1 = max(0.50, min(0.88, float((v1_cfg or {}).get("optimal_tau_stop", 0.88))))

    # 1. Shared greedy R1 for all val tasks
    p_strs = [prompt_string(tok, _halting_messages(t)) for t in val_tasks]
    p_seqs = [tok(ps, add_special_tokens=False)["input_ids"] for ps in p_strs]
    order = sorted(range(len(val_tasks)), key=lambda i: len(p_seqs[i]))
    r1_raw: list[dict[str, Any] | None] = [None] * len(val_tasks)
    t0 = time.time()
    tot_toks = 0

    for bi in range(0, len(order), max(1, rollout_bs)):
        idxs = order[bi : bi + max(1, rollout_bs)]
        caps = [r1_max_long if val_tasks[i].get("subfamily") in LONG_SUBFAMILIES else r1_max for i in idxs]
        past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
            model, [p_seqs[i] for i in idxs], pad_id, dev, extra_cap=max(caps) + 16
        )
        out_ids, _, _, _, next_logits, _ = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=0.0, eos_id=htoks["eos"], pad_id=pad_id,
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
        )
        for slot, idx in enumerate(idxs):
            r_ids = out_ids[slot]
            tot_toks += len(r_ids)
            r_txt = _strip_chat_controls(tok.decode(_trim_stop_ids(r_ids, stop_ids), skip_special_tokens=False))
            lt = float(next_logits[slot, htoks["true_sp"]].float().item())
            lc = float(next_logits[slot, htoks["contra_0"]].float().item())
            q1 = float(torch.sigmoid(torch.tensor(lt - lc)).item())
            r1_raw[idx] = {"r1_text": r_txt, "h1_q": round(q1, 5), "n_gen_toks": len(r_ids)}
        del past_kv, attn_mask, next_logits
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print(f"[v2-eval] R1 {len(val_tasks)} tasks done in {time.time()-t0:.1f}s ({tot_toks} toks)", flush=True)

    # Score R1 with Stopper v2 AND Stopper v1 (single feature extraction per draft!)
    eval_items: list[dict[str, Any]] = []
    p_caches: list[dict[str, Any]] = []
    jobs: list[tuple[int, int]] = []

    def _score_both(idx: int, clean_draft: str, degen: bool, h1_q: float, p_cache: dict[str, Any]) -> dict[str, float]:
        if degen:
            return {"p_ans_v2": 0.0, "p_proc_v2": 0.0, "p_ans_v2_noq": 0.0, "p_v1": 0.0, "h1_q": h1_q}
        task = val_tasks[idx]
        steps = parse_round_steps(clean_draft, strip_footer=False)
        feats = extractor.extract_draft_features(
            prompt_str=p_strs[idx], raw_prompt=task.get("prompt", ""),
            clean_draft=clean_draft, steps=steps, prior_context="", round_idx=0, prompt_cache=p_cache,
        )
        s2 = stopper_v2.score_feats(feats, task.get("family", "other"), h1_q, p_cache["prompt_h"])
        p_v1 = s2["p_ans"]
        if stopper_v1 is not None:
            rec = {
                "task_id": "__live__", "family": task.get("family", "other"),
                "family_id": FAMILY_TO_ID.get(task.get("family", "other"), FAMILY_TO_ID["other"]),
                "round_idx": 0, "round_valid": 0, "action_label": 0,
                "n_draft_tokens": int(feats["n_draft_tokens"]), "n_cur_steps": int(feats["step_h"].size(0)),
                "cur_round_offset": 0, "step_h": feats["step_h"], "step_dyn": feats["step_dyn"],
                "step_types": feats["step_types"], "step_rounds": torch.zeros_like(feats["step_rounds"]),
                "step_valid": torch.full((feats["step_h"].size(0),), -1, dtype=torch.long),
                "win_h": feats["win_h"],
            }
            b1 = collate_stopper_batch([rec], {"__live__": p_cache["prompt_h"]}, device=dev)
            lg1 = float(stopper_v1(b1)["stop_logit"][0].item())
            t1 = max(0.1, float((v1_cfg or {}).get("temp_scale", 1.0)))
            p_v1 = round(float(torch.sigmoid(torch.tensor(lg1 / t1)).item()), 5)
        return {
            "p_ans_v2": s2["p_ans"],
            "p_proc_v2": s2["p_proc"],
            "p_ans_v2_noq": s2["p_ans_noq"],
            "p_v1": p_v1,
            "h1_q": h1_q,
        }

    for i, task in enumerate(val_tasks):
        raw = r1_raw[i]
        assert raw is not None
        pc = extractor.extract_prompt_features(p_strs[i], task.get("prompt", ""))
        p_caches.append(pc)
        clean_d, _ = strip_post_check_footer(raw["r1_text"])
        degen = bool(is_degenerate(raw["r1_text"]))
        sc = _score_both(i, clean_d, degen, raw["h1_q"], pc)
        g = grade_draft(task, raw["r1_text"])
        eval_items.append({
            "task_id": task.get("id"),
            "family": task.get("family", "other"),
            "subfamily": task.get("subfamily", ""),
            "difficulty": task.get("difficulty", ""),
            "in_stopper_v1_val": bool(task.get("_in_stopper_val", False)),
            "candidates": [{
                "k": 1,
                **sc,
                "n_gen_toks": raw["n_gen_toks"],
                "grade": g,
            }],
        })
        # Generate K-1 extra fresh-KV drafts if EITHER v2 OR v1 did not halt at R1!
        if sc["p_ans_v2"] < tau_v2 or sc["p_v1"] < tau_v1:
            for k in range(2, K + 1):
                jobs.append((i, k))

    jobs.sort(key=lambda j: (len(p_seqs[j[0]]), j[0], j[1]))
    print(f"[v2-eval] generating {len(jobs)} fresh-KV Bo{K} drafts (T={bo4_temp}, bs={rollout_bs})...", flush=True)
    t_b = time.time()
    bo_toks = 0
    for bi in range(0, len(jobs), max(1, rollout_bs)):
        b_jobs = jobs[bi : bi + max(1, rollout_bs)]
        caps = [r1_max_long if val_tasks[idx].get("subfamily") in LONG_SUBFAMILIES else r1_max for idx, _ in b_jobs]
        past_kv, attn_mask, next_logits, next_pos = _prefill_batched_chunked(
            model, [p_seqs[idx] for idx, _ in b_jobs], pad_id, dev, extra_cap=max(caps) + 16
        )
        out_ids, _, _, _, next_logits, _ = _decode_batched_loop(
            model, tok, past_kv, attn_mask, next_logits, next_pos,
            caps=caps, temp=bo4_temp, eos_id=htoks["eos"], pad_id=pad_id,
            stop_on_post_ans_check=True, check_last_id=htoks["check_last"], final_ids=final_ids,
        )
        qs = []
        for slot in range(len(b_jobs)):
            lt = float(next_logits[slot, htoks["true_sp"]].float().item())
            lc = float(next_logits[slot, htoks["contra_0"]].float().item())
            qs.append(round(float(torch.sigmoid(torch.tensor(lt - lc)).item()), 5))
        del past_kv, attn_mask, next_logits
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        for slot, (idx, k) in enumerate(b_jobs):
            r_ids = out_ids[slot]
            bo_toks += len(r_ids)
            r_txt = _strip_chat_controls(tok.decode(_trim_stop_ids(r_ids, stop_ids), skip_special_tokens=False))
            clean_d, _ = strip_post_check_footer(r_txt)
            degen = bool(is_degenerate(r_txt))
            sc = _score_both(idx, clean_d, degen, qs[slot], p_caches[idx])
            g = grade_draft(val_tasks[idx], r_txt)
            eval_items[idx]["candidates"].append({
                "k": k,
                **sc,
                "n_gen_toks": len(r_ids),
                "grade": g,
            })
        done = min(bi + len(b_jobs), len(jobs))
        if done % max(rollout_bs * 6, 48) == 0 or done == len(jobs):
            dt = max(1e-3, time.time() - t_b)
            print(f"[v2-eval] {done}/{len(jobs)} drafts | {bo_toks} toks ({bo_toks/dt:.1f} tok/s) | {dt/60:.1f}m", flush=True)

    for it in eval_items:
        it["candidates"].sort(key=lambda c: c["k"])

    # Compute unseen AUROCs on R1 AND full markdown report
    slices = [
        ("disjoint_all", lambda x: not x["in_stopper_v1_val"]),
        ("disjoint_he", lambda x: (not x["in_stopper_v1_val"]) and x["difficulty"] in ("hard", "extreme")),
        ("overlap_s999", lambda x: x["in_stopper_v1_val"]),
        ("full_val", lambda x: True),
    ]
    summary: dict[str, Any] = {"tau_v2": tau_v2, "tau_v1": tau_v1, "r1_auroc": {}, "slices": {}, "per_family_disjoint": {}}
    md: list[str] = [
        "# Phase-2 Overnight Report: Thinker RLVR v2 + Dual-Head Stopper v2",
        "",
        f"- **Stopper v2:** 3-seed `DualHeadCompactStepTx (d=128)` + calibrated `late_stack(proc, ans, h1_q)` (`tau_stop={tau_v2:.2f}`)",
        "- **Strict Disjointness:** Trained 100% on `rlvr_train` (`0` tasks from `rlvr_val`).",
        "",
        "## Stopper Calibration & Discrimination on R1 (Stopper v2 vs Stopper v1 vs H1 Self-Fork)",
        "",
        "| Slice | n | v2 Ans-AUROC | v2 Val-AUROC | v2(no-q) Ans-AUROC | v1 Ans-AUROC | v1 Val-AUROC | H1 `q_t` Ans-AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sname, pred in slices:
        xs = [x for x in eval_items if pred(x)]
        if not xs:
            continue
        r1s = [x["candidates"][0] for x in xs]
        ya = np.array([int(c["grade"]["ans_correct"]) for c in r1s], dtype=np.int64)
        yv = np.array([int(c["grade"]["process_valid"]) for c in r1s], dtype=np.int64)
        a_v2 = compute_auroc(ya, np.array([c["p_ans_v2"] for c in r1s]))
        v_v2 = compute_auroc(yv, np.array([c["p_proc_v2"] for c in r1s]))
        a_v2nq = compute_auroc(ya, np.array([c["p_ans_v2_noq"] for c in r1s]))
        a_v1 = compute_auroc(ya, np.array([c["p_v1"] for c in r1s]))
        v_v1 = compute_auroc(yv, np.array([c["p_v1"] for c in r1s]))
        a_q = compute_auroc(ya, np.array([c["h1_q"] for c in r1s]))
        def _f(v): return None if math.isnan(v) else round(float(v), 4)
        summary["r1_auroc"][sname] = {"n": len(xs), "v2_ans": _f(a_v2), "v2_val": _f(v_v2), "v2_noq_ans": _f(a_v2nq), "v1_ans": _f(a_v1), "v1_val": _f(v_v1), "h1_q_ans": _f(a_q)}
        def _fmt(v): return "n/a" if math.isnan(v) else f"{v:.4f}"
        md.append(f"| `{sname}` | {len(xs)} | **{_fmt(a_v2)}** | **{_fmt(v_v2)}** | {_fmt(a_v2nq)} | {_fmt(a_v1)} | {_fmt(v_v1)} | {_fmt(a_q)} |")
    md.append("")

    for sname, pred in slices:
        xs = [x for x in eval_items if pred(x)]
        if not xs:
            continue
        rows = {
            "v2_adaptive_bo4": _eval_candidates_slice(xs, "p_ans_v2", "adaptive_bo4", tau_v2),
            "v2_full_bo4": _eval_candidates_slice(xs, "p_ans_v2", "full_bo4", tau_v2),
            "v2_adaptive_wmv4": _eval_candidates_slice(xs, "p_ans_v2", "adaptive_wmv4", tau_v2),
            "v2_wmv4": _eval_candidates_slice(xs, "p_ans_v2", "wmv4", tau_v2),
            "v1_full_bo4": _eval_candidates_slice(xs, "p_v1", "full_bo4", tau_v1),
            "v1_wmv4": _eval_candidates_slice(xs, "p_v1", "wmv4", tau_v1),
            "mv4_unweighted": _eval_candidates_slice(xs, "p_ans_v2", "mv4", tau_v2),
            "oracle_pass4": _eval_candidates_slice(xs, "p_ans_v2", "oracle", tau_v2),
        }
        summary["slices"][sname] = rows
        md.append(f"## Slice: `{sname}` (`n={len(xs)}`)")
        md.append("")
        md.append("| Strategy | pass@1 | Final Ans | Δ (pp) | Valid | C→W | W→C | mean_T | Extra Toks |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rname, m in rows.items():
            md.append(
                f"| `{rname}` | {100*m['pass1']:.2f}% | **{100*m['ans']:.2f}%** | {m['delta_pp']:+.2f} | "
                f"{100*m['valid']:.2f}% | {100*m['c_to_w']:.2f}% | {100*m['w_to_c']:.2f}% | "
                f"{m['mean_T']:.2f} | {m['mean_extra_toks']:.0f} |"
            )
        md.append("")

    # Per-family breakdown on strictly disjoint rlvr_val (n=140)
    fams = sorted({x["family"] for x in eval_items if not x["in_stopper_v1_val"]})
    if fams:
        md.append("## Per-Family Breakdown (Strictly Disjoint `rlvr_val`)")
        md.append("")
        md.append("| Family | n | pass@1 | v2 Bo4 | v2 wMV@4 | v1 Bo4 | Oracle@4 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for fam in fams:
            fx = [x for x in eval_items if (not x["in_stopper_v1_val"]) and x["family"] == fam]
            m_b2 = _eval_candidates_slice(fx, "p_ans_v2", "full_bo4", tau_v2)
            m_w2 = _eval_candidates_slice(fx, "p_ans_v2", "wmv4", tau_v2)
            m_b1 = _eval_candidates_slice(fx, "p_v1", "full_bo4", tau_v1)
            m_or = _eval_candidates_slice(fx, "p_ans_v2", "oracle", tau_v2)
            summary["per_family_disjoint"][fam] = {
                "n": len(fx), "pass1": m_b2["pass1"], "v2_bo4": m_b2["ans"],
                "v2_wmv4": m_w2["ans"], "v1_bo4": m_b1["ans"], "oracle4": m_or["ans"],
            }
            md.append(
                f"| `{fam}` | {len(fx)} | {100*m_b2['pass1']:.1f}% | "
                f"**{100*m_b2['ans']:.1f}% ({m_b2['delta_pp']:+.1f})** | "
                f"**{100*m_w2['ans']:.1f}% ({m_w2['delta_pp']:+.1f})** | "
                f"{100*m_b1['ans']:.1f}% ({m_b1['delta_pp']:+.1f}) | "
                f"{100*m_or['ans']:.1f}% |"
            )
        md.append("")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "eval_items_v2.json"), "w", encoding="utf-8") as f:
        json.dump(eval_items, f, indent=2)
    with open(os.path.join(out_dir, "phase2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    rep_md = "\n".join(md) + "\n"
    with open(os.path.join(out_dir, "PHASE2_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(rep_md)
    print(rep_md, flush=True)
    return summary, rep_md


def main():
    ap = argparse.ArgumentParser(description="Stopper v2: Scaled K=4 Extract + Dual-Head Compact 3-Seed + Disjoint Eval")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=os.path.join(ROOT, "adapters", "native_mg_halt_v2", "final"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "rlvr_tasks_halting.jsonl"))
    ap.add_argument("--stopper-v1-ckpt", default=os.path.join(ROOT, "stopper_lab", "outputs", "benchmark", "ckpts", "step_tx_multimax.pt"))
    ap.add_argument("--stopper-v1-val-feat", default=os.path.join(ROOT, "stopper_lab", "outputs", "features", "val_features.pt"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "stopper_lab", "outputs", "v2"))
    ap.add_argument("--stage", choices=["extract", "train", "eval", "all"], default="all")
    ap.add_argument("--n-train", type=int, default=260)
    ap.add_argument("--n-synth", type=int, default=120)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.60)
    ap.add_argument("--rollout-bs", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--tiny-smoke", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.makedirs(args.out_dir, exist_ok=True)
    feat_path = os.path.join(args.out_dir, "train_features_v2.pt")
    ckpt_path = os.path.join(args.out_dir, "stopper_v2_ensemble.pt")

    all_tasks = load_tasks(args.tasks)
    train_tasks = [t for t in all_tasks if t.get("split") == "rlvr_train"]
    val_tasks = [t for t in all_tasks if t.get("split") == "rlvr_val"]

    v1_val_ids: set[str] = set()
    if os.path.exists(args.stopper_v1_val_feat) and not args.tiny_smoke:
        va = torch.load(args.stopper_v1_val_feat, map_location="cpu", weights_only=False)
        v1_val_ids = {str(r["task_id"]) for r in va.get("records", [])}
        del va
    for t in val_tasks:
        t["_in_stopper_val"] = str(t.get("id")) in v1_val_ids

    model = tok = htoks = extractor = None
    need_lm = args.stage in ("extract", "eval", "all")

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        args.n_train = 8
        args.n_synth = 4
        args.K = 2
        args.rollout_bs = 2
        args.epochs = 4
        r1_max = r1_max_long = 28
        val_tasks = val_tasks[:6]
        for idx, t in enumerate(val_tasks):
            t["_in_stopper_val"] = (idx == 0)
        args.stopper_v1_ckpt = None
        if need_lm:
            model, tok = load_tiny_smoke_model(os.path.join(ROOT, "adapters", "native_mg_v2_final"), lora_r=4)
            htoks = resolve_halting_tokens(tok)
            extractor = HookedFeatureExtractor(model, tok)
        dev = torch.device("cpu")
    else:
        r1_max, r1_max_long = 384, 512
        if need_lm:
            model, tok = load_native_model(args.base_model, adapter_dir=args.adapter, lora_r=16, load_in_4bit=not args.no_4bit)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            htoks = resolve_halting_tokens(tok)
            extractor = HookedFeatureExtractor(model, tok)
            dev = next(model.parameters()).device
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_start = time.time()
    if args.stage in ("extract", "all"):
        stage_extract_v2(
            model, tok, htoks, extractor, train_tasks, feat_path,
            n_train=args.n_train, K=args.K, n_synth=args.n_synth, temp=args.temp,
            r1_max=r1_max, r1_max_long=r1_max_long, rollout_bs=args.rollout_bs,
        )

    if args.stage in ("train", "all"):
        seeds = (42, 123) if args.tiny_smoke else (42, 123, 777)
        stage_train_v2(feat_path, ckpt_path, device=dev, seeds=seeds, epochs=args.epochs)

    if args.stage in ("eval", "all"):
        stopper_v2 = StopperV2Ensemble(ckpt_path, device=dev)
        stage_eval_v2(
            model, tok, htoks, extractor, stopper_v2, val_tasks,
            stopper_v1_ckpt=args.stopper_v1_ckpt, out_dir=args.out_dir,
            K=args.K, bo4_temp=args.temp, r1_max=r1_max, r1_max_long=r1_max_long, rollout_bs=args.rollout_bs,
        )

    print(f"\n[stopper_v2] ALL REQUESTED STAGES ({args.stage}) DONE in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
